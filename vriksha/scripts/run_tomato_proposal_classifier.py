"""Compare original, proposed, and publisher-marked leaf views with one tomato head."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits
from torch.utils.data import DataLoader

from compare_field_encoders import load_encoder
from run_collection_transfer import fit_logistic
from run_field_photo_study import load_cohort, load_photo
from run_tomato_camera_augmentation import descriptors
from run_tomato_classifier_options import evaluate, label_indices
from run_tomato_dinov2_large import separate_token_blocks
from run_tomato_full_catalog import CATALOG_LABELS
from run_tomato_leaf_classifier import PREPROCESS
from run_tomato_lookalike_study import weights
from run_tomato_siglip2 import prepare_matched_study
from train_leaf_proposals import overlap
from vriksha.adaptation import save_json
from vriksha.external import file_sha256
from vriksha.leaf_diagnostic import target_crop
from vriksha.models import transform


VIEWS = ("whole", "first_suggestion", "confirmed_or_whole", "publisher_crop")


@torch.inference_mode()
def encode_views(cases, records, image_root, device):
    prepare = transform(PREPROCESS)
    pixels, matches = [], []
    for case in cases:
        image = load_photo(image_root, case, "original")
        reference = case["reference_box"]
        saved = records[case["id"]]
        suggestions = saved["suggestions"]
        if saved["label"] != case["label"]:
            raise ValueError("A proposal record changed labels")
        overlaps = overlap(suggestions, reference)
        best = max(range(len(overlaps)), key=overlaps.__getitem__) if overlaps else None
        matches.append(best is not None and overlaps[best] >= 0.5)
        views = [image, target_crop(image, suggestions[0], margin=0.10) if suggestions else image,
                 target_crop(image, suggestions[best], margin=0.10) if matches[-1] else image,
                 target_crop(image, reference, margin=0.10)]
        pixels.extend(prepare(view) for view in views)
    model, identity = load_encoder("dinov2-base")
    model.to(device).eval()
    values = []
    for batch in DataLoader(pixels, batch_size=8):
        with torch.autocast(device_type=device, dtype=torch.float16, enabled=device == "cuda"):
            tokens = model(pixel_values=batch.to(device)).last_hidden_state
            values.append(separate_token_blocks(tokens).cpu().numpy())
    return np.vstack(values).reshape(len(cases), len(VIEWS), -1), identity, matches


def run(args):
    saved = json.loads(args.proposals.read_bytes())
    if file_sha256(args.targets) != saved["targets_sha256"]:
        raise ValueError("The detector report belongs to different reference boxes")
    records = {row["id"]: row for row in saved["plantdoc_target_recall"]["cases"]}
    cases = [case for case in load_cohort(args.targets)["cases"] if case["split"] == "val" and case["reference_box"]]
    if len(cases) != len(records) or {case["id"] for case in cases} != set(records):
        raise ValueError("The recorded proposals do not cover the fixed cohort")
    _, rows, folds = prepare_matched_study(args)
    fit, held = folds["plantdoc_bangladesh"]
    if not {case["group"] for case in cases} <= {rows[i]["group"] for i in held}:
        raise ValueError("The proposal cases must come from the original held-out classifier cohort")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cached, encoder = descriptors(rows, device, args.cache)
    training = [rows[i] for i in fit]
    truth, expected = label_indices(training), label_indices(cases)
    if set(truth) != set(range(len(CATALOG_LABELS))):
        raise ValueError("The matched fitting pool lacks a tomato outcome")
    values, encoder_identity, matched = encode_views(cases, records, args.targets.parent, device)
    if encoder_identity != encoder:
        raise ValueError("Fit and test descriptors use different encoders")
    with threadpool_limits(limits=4):
        head = fit_logistic(cached["balanced"][fit, 0], truth, weights(training))
        predicted = {name: head.predict(values[:, i]) for i, name in enumerate(VIEWS)}
    report = {
        "scope": "Previously inspected PlantDoc development photos. Publisher boxes stand in for intended leaves.",
        "encoder": encoder, "preprocess": PREPROCESS, "labels": CATALOG_LABELS,
        "inputs_sha256": {str(path): file_sha256(path) for path in (args.targets, args.proposals, args.cache, args.previous)},
        "fit_sources": dict(Counter(row["source"] for row in training)),
        "matched_proposals": sum(matched), "whole_photo_fallbacks": len(matched) - sum(matched),
        "arms": {name: evaluate(result, expected, predicted["whole"]) for name, result in predicted.items()},
        "cases": [{"group": case["group"], "label": case["label"], "matched": matched[i],
                   "predictions": {name: CATALOG_LABELS[values[i]] for name, values in predicted.items()}}
                  for i, case in enumerate(cases)],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_json(report, args.output)
    print({name: (row["correct"], row["total"]) for name, row in report["arms"].items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "nazirpur", "boxes", "baseline", "taiwan", "taiwan-archive", "previous", "cache",
                 "targets", "proposals", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--reference", type=Path, nargs="+", required=True)
    torch.set_num_threads(2)
    run(parser.parse_args())
