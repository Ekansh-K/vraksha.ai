"""Compare tomato disease classifiers trained on full photos and selected leaves."""

import argparse
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from threadpoolctl import threadpool_limits
from torch.utils.data import DataLoader, Dataset

from compare_field_encoders import features, load_encoder
from run_collection_transfer import logistic
from run_field_photo_study import load_cohort
from run_field_source_addition import scan, screen
from vriksha.adaptation import save_json
from vriksha.data import check_manifest, manifest_digest, read_manifest
from vriksha.external import file_sha256, paired_accuracy_change
from vriksha.leaf_diagnostic import target_crop
from vriksha.models import image_config, leaf_candidate, transform
from vriksha.representation import source_class_weights, training_groups
from vriksha.training import partition, summarize


LABELS = ("Tomato___Bacterial_spot", "Tomato___Septoria_leaf_spot", "Tomato___healthy")
HEALTHY = LABELS.index("Tomato___healthy")
RAW_SCORE = 0.90
PREPROCESS = image_config("dinov2", "full", 336)


class PairedPhotos(Dataset):
    def __init__(self, rows):
        self.rows = rows
        self.prepare = transform(PREPROCESS)

    def __len__(self):
        return len(self.rows)

    def views(self, index):
        row = self.rows[index]
        if file_sha256(row["path"]) != row["file_sha256"]:
            raise ValueError("A fitting or test photo differs from its verified bytes")
        with Image.open(row["path"]) as raw:
            image = ImageOps.exif_transpose(raw).convert("RGB")
        box = row.get("reference_box")
        leaf = target_crop(image, box, margin=0.10) if box is not None else leaf_candidate(image)
        return image, leaf

    def __getitem__(self, index):
        image, leaf = self.views(index)
        return torch.stack((self.prepare(image), self.prepare(leaf)))


@torch.inference_mode()
def encode(rows, device, describe=features, dataset=PairedPhotos, encoder_name="dinov2-base"):
    model, identity = load_encoder(encoder_name)
    model.to(device).eval()
    batches = []
    for batch in DataLoader(dataset(rows), batch_size=8):
        with torch.autocast(device_type=device, dtype=torch.float16, enabled=device == "cuda"):
            values = describe(model, encoder_name, batch.flatten(0, 1).to(device))
        batches.append(values.float().cpu().reshape(len(batch), batch.shape[1], -1).numpy())
    values = np.concatenate(batches)
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite photo descriptors")
    return values, identity


def measure(scores, expected, control):
    known = expected >= 0
    predicted = scores.argmax(axis=1)
    accepted = scores.max(axis=1) >= RAW_SCORE
    correct = predicted == expected
    return {
        "known": summarize(scores[known], expected[known], LABELS, 1.01),
        "paired_accuracy_change": paired_accuracy_change(control[known], correct[known]),
        "healthy_called_disease": int(((expected == HEALTHY) & (predicted != HEALTHY)).sum()),
        "at_fixed_raw_score": {
            "accepted": int(accepted.sum()), "correct": int((accepted & correct).sum()),
            "false_healthy_disease_calls": int((accepted & (expected == HEALTHY) & (predicted != HEALTHY)).sum()),
            "unsupported_accepted": int((accepted & ~known).sum()),
        },
    }


def prepare_cases(args):
    check_manifest(args.manifest, development_only=True)
    rows = read_manifest(args.manifest)
    lab = [row for row in rows if row["source"] == "plantvillage" and row["label"] in LABELS]
    fit = [lab[i] for i in training_groups(lab, LABELS, max_per_class=160)]
    refs = rows + [row for path in args.reference for row in read_manifest(path)]
    candidate = json.loads(args.nazirpur.read_bytes())
    with ThreadPoolExecutor(6) as pool:
        scanned = list(pool.map(scan, candidate))
    addition, exclusions = screen(refs, scanned, LABELS)
    fit += addition
    if {row["label"] for row in fit} != set(LABELS) or not addition:
        raise ValueError("The screened fitting data lacks a target class or the field addition")

    boxed = {case["group"]: case for case in load_cohort(args.boxes)["cases"]
             if case["split"] == "val" and case.get("reference_box")}
    test = []
    for index in partition(rows, "val", {"plantdoc", "field_tomato_bd"}):
        row = rows[index]
        if row["crop"] != "tomato":
            continue
        case = boxed.get(row["group"])
        if case and (row["file_sha256"] != case["original_sha256"] or case["label"] != row["label"]):
            raise ValueError("A reference box does not match the held-out row")
        if row["source"] == "plantdoc" and row["label"] in LABELS and case is None:
            continue
        test.append({**row, "reference_box": case["reference_box"] if case else None})
    if {r["group"] for r in fit} & {r["group"] for r in test} or {r["file_sha256"] for r in fit} & {r["file_sha256"] for r in test}:
        raise ValueError("A known fitting photo or group crosses into evaluation")
    return fit, test, rows, refs, exclusions


def run(args):
    fit, test, _, _, exclusions = prepare_cases(args)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    values, encoder = encode(fit + test, device)
    weights = source_class_weights(fit, range(len(fit)))
    truth = np.asarray([LABELS.index(row["label"]) for row in fit])
    expected = np.asarray([LABELS.index(row["label"]) if row["label"] in LABELS else -1 for row in test])
    full, crop = values[:, 0], values[:, 1]
    views = {"whole": full, "leaf_crop": crop, "whole_plus_crop": np.concatenate((full, crop), axis=1) / np.sqrt(2)}
    with threadpool_limits(limits=4):
        scores = {name: logistic(view[:len(fit)], truth, view[len(fit):], weights) for name, view in views.items()}
    control = scores["whole"].argmax(axis=1) == expected
    metrics = {name: measure(probabilities, expected, control) for name, probabilities in scores.items()}
    report = {
        "scope": "Previously inspected development sources; closed-set diagnosis and fixed raw-score stress only",
        "protocol": {
            "head": "C=10, seed 42, balanced by source and class", "encoder": encoder,
            "preprocess": PREPROCESS, "device": device, "raw_score": RAW_SCORE,
            "manifest_sha256": manifest_digest(args.manifest), "runner_sha256": file_sha256(__file__),
            "candidate_sha256": file_sha256(args.nazirpur), "boxes_sha256": file_sha256(args.boxes),
            "reference_sha256": {str(path): manifest_digest(path) for path in args.reference},
        },
        "labels": LABELS, "exclusions": exclusions,
        "train_counts": dict(Counter(f"{row['source']}/{row['label']}" for row in fit)),
        "test_counts": dict(Counter(f"{row['source']}/{row['label']}" for row in test)),
        "reference_crops": sum(row["reference_box"] is not None for row in test),
        "arms": metrics,
        "test_groups": [
            {"group": row["group"], "source": row["source"], "label": row["label"],
             "reference_crop": row["reference_box"] is not None,
             "scores": {name: probabilities[index].tolist() for name, probabilities in scores.items()}}
            for index, row in enumerate(test)
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_json(report, args.output)
    for name, result in metrics.items():
        print(f"{name}: macro F1 {result['known']['macro_f1']:.3f}; false disease calls {result['healthy_called_disease']}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "nazirpur", "boxes", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--reference", nargs="+", required=True, type=Path)
    torch.set_num_threads(2)
    run(parser.parse_args())
