"""Compare lighting and orientation augmentation on selected tomato leaves."""

import argparse
import hashlib
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from threadpoolctl import threadpool_limits
from torch.utils.data import DataLoader

from compare_field_encoders import load_encoder, token_descriptor
from run_collection_transfer import fit_logistic
from run_tomato_classifier_options import evaluate, label_indices
from run_tomato_dinov2_large import separate_token_blocks
from run_tomato_full_catalog import CATALOG_LABELS
from run_tomato_leaf_classifier import PREPROCESS
from run_tomato_lookalike_study import weights
from run_tomato_siglip2 import SelectedLeaves, prepare_matched_study
from vriksha.adaptation import save_json
from vriksha.augmentation import augment_image
from vriksha.external import file_sha256
from vriksha.models import transform


SEED = 42
RECIPE = "lighting and horizontal flip or 180-degree turn"


class CameraViews(SelectedLeaves):
    def __getitem__(self, index):
        _, leaf = self.views(index)
        seed = int(hashlib.sha256(f"{SEED}:{self.rows[index]['group']}".encode()).hexdigest()[:8], 16)
        variant = augment_image(leaf, seed, "lighting")
        operation = Image.Transpose.FLIP_LEFT_RIGHT if seed % 2 else Image.Transpose.ROTATE_180
        return torch.stack((self.prepare(leaf), self.prepare(variant.transpose(operation))))


@torch.inference_mode()
def descriptors(rows, device, cache):
    identity = {"groups": [[row["group"], row["file_sha256"], row.get("reference_box")] for row in rows],
                "preprocess": PREPROCESS, "recipe": RECIPE, "seed": SEED, "device": device,
                "runner_sha256": file_sha256(__file__)}
    metadata = cache.with_suffix(".json")
    if cache.exists() and metadata.exists():
        old = json.loads(metadata.read_bytes())
        if old["identity"] != identity or old["sha256"] != file_sha256(cache):
            raise ValueError("The camera-view cache does not match the study inputs")
        with np.load(cache, allow_pickle=False) as saved:
            return {name: saved[name] for name in ("legacy", "balanced")}, old["encoder"]

    model, encoder = load_encoder("dinov2-base")
    model.to(device).eval()
    variants = defaultdict(list)
    started = time.perf_counter()
    loader = DataLoader(CameraViews(rows, transform(PREPROCESS)), batch_size=8)
    for i, batch in enumerate(loader, start=1):
        with torch.autocast(device_type=device, dtype=torch.float16, enabled=device == "cuda"):
            tokens = model(pixel_values=batch.flatten(0, 1).to(device)).last_hidden_state
            variants["legacy"].append(token_descriptor(tokens, 1).cpu().reshape(len(batch), 2, -1).numpy())
            variants["balanced"].append(separate_token_blocks(tokens).cpu().reshape(len(batch), 2, -1).numpy())
        if i % 40 == 0 or i == len(loader):
            print(f"Encoded paired views for {min(i * 8, len(rows))}/{len(rows)} photos", flush=True)
    values = {name: np.vstack(batches) for name, batches in variants.items()}
    if any(value.shape != (len(rows), 2, 1536) or not np.isfinite(value).all() for value in values.values()):
        raise ValueError("Camera-view descriptors are incomplete or nonfinite")
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, **values)
    save_json({"identity": identity, "encoder": encoder, "sha256": file_sha256(cache),
               "seconds_with_preprocessing": time.perf_counter() - started}, metadata)
    return values, encoder


def run(args):
    prior, rows, cohorts = prepare_matched_study(args)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Extracting original and augmented selected-leaf features on {device}", flush=True)
    values, encoder = descriptors(rows, device, args.cache)
    report = {"scope": "Previously inspected development images; paired views and all ten labels in each fit",
              "labels": CATALOG_LABELS, "encoder": encoder, "preprocess": PREPROCESS, "device": device,
              "baseline_sha256": file_sha256(args.previous), "feature_cache_sha256": file_sha256(args.cache),
              "recipe": RECIPE, "seed": SEED, "cohorts": {}}
    for name, (train, test) in cohorts.items():
        training = [rows[i] for i in train]
        truth, expected = label_indices(training), label_indices([rows[i] for i in test])
        sample_weight = weights(training)
        predictions, matched = {}, {}
        with threadpool_limits(limits=4):
            for kind, features in values.items():
                clean, augmented = features[:, 0], features[:, 1]
                fixed = fit_logistic(clean[train], truth, sample_weight)
                head = fit_logistic(np.vstack((clean[train], augmented[train])), np.tile(truth, 2),
                                    np.tile(sample_weight / 2, 2))
                clean_scores = head.predict_proba(clean[test])
                matched[kind] = fixed.predict_proba(clean[test]).argmax(1)
                predictions[f"{kind}_clean"] = matched[kind]
                predictions[f"{kind}_augmentation"] = clean_scores.argmax(1)
                predictions[f"{kind}_two_view"] = (clean_scores + head.predict_proba(augmented[test])).argmax(1)
        results = {arm: evaluate(values, expected, matched[arm.split("_")[0]]) for arm, values in predictions.items()}
        report["cohorts"][name] = {"arms": results, "groups": [
            {"group": rows[i]["group"], "label": rows[i]["label"],
             "predictions": {arm: CATALOG_LABELS[values[j]] for arm, values in predictions.items()}}
            for j, i in enumerate(test)]}
        print(name, {arm: (m["correct"], round(m["macro_f1_observed_classes"], 3)) for arm, m in results.items()}, flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_json(report, args.output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "nazirpur", "boxes", "baseline", "taiwan", "taiwan-archive", "previous", "cache", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True, nargs="+")
    torch.set_num_threads(2)
    run(parser.parse_args())
