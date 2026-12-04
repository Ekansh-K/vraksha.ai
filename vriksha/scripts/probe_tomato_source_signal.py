"""Measure whether tomato photo collections are distinguishable within a condition."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from run_collection_transfer import logistic
from run_transfer_refinement import load_features
from vriksha.adaptation import save_json
from vriksha.data import check_manifest, manifest_digest, read_manifest
from vriksha.external import file_sha256
from vriksha.training import partition


CONDITIONS = {
    "healthy": "field_tomato_bd",
    "Bacterial_spot": "plantdoc",
    "Septoria_leaf_spot": "plantdoc",
}


def corner_colors(path):
    with Image.open(path) as raw:
        image = ImageOps.exif_transpose(raw).convert("RGB")
        width, height = image.size
        side = max(1, min(width, height) // 8)
        stats = []
        for x, y in [(0, 0), (width - side, 0), (0, height - side), (width - side, height - side)]:
            crop = image.crop((x, y, x + side, y + side)).resize((16, 16), Image.Resampling.BOX)
            pixels = np.asarray(crop, dtype=float)
            stats.extend((pixels.mean(axis=(0, 1)), pixels.std(axis=(0, 1))))
    return np.concatenate(stats)


def score(train, train_source, validation, validation_source):
    counts = np.bincount(train_source)
    weights = len(train_source) / (2 * counts[train_source])
    with threadpool_limits(limits=4):
        prediction = logistic(train, train_source, validation, weights).argmax(axis=1)
    return {
        "balanced_accuracy": float(balanced_accuracy_score(validation_source, prediction)),
        "confusion_matrix": confusion_matrix(validation_source, prediction, labels=[0, 1]).tolist(),
    }


def run(args):
    check_manifest(args.manifest, development_only=True)
    rows = read_manifest(args.manifest)
    descriptors, feature_hash = load_features(args.manifest, args.features, True, len(rows))
    reporting = {
        "manifest_sha256": manifest_digest(args.manifest),
        "features_sha256": feature_hash,
        "runner_sha256": file_sha256(__file__),
        "field_tomato_rows_by_split": {
            split: dict(Counter(f"{row['source']}/{row['label']}" for row in rows
                               if row["crop"] == "tomato" and row["source"] != "plantvillage" and row["split"] == split))
            for split in ("train", "val")
        },
        "conditions": {},
    }
    for condition, field in CONDITIONS.items():
        name = f"Tomato___{condition}"
        mapping = {"plantvillage": 0, field: 1}
        train, val = (
            np.asarray([i for i in partition(rows, split, mapping) if rows[i]["label"] == name])
            for split in ("train", "val")
        )
        if {rows[i]["group"] for i in train} & {rows[i]["group"] for i in val}:
            raise ValueError(f"Duplicate groups cross the split for {name}")
        y_train, y_val = (np.asarray([mapping[rows[i]["source"]] for i in ids]) for ids in (train, val))
        if set(y_train) != {0, 1} or set(y_val) != {0, 1}:
            raise ValueError(f"Both splits must contain both collections for {name}")
        with ThreadPoolExecutor(8) as pool:
            corners = np.stack(list(pool.map(corner_colors, (rows[i]["path"] for i in np.concatenate((train, val))))))
        train_corners, val_corners = np.split(corners, [len(train)])
        scaler = StandardScaler().fit(train_corners)
        reporting["conditions"][condition] = {
            "source_order": list(mapping),
            "training_groups": np.bincount(y_train).tolist(),
            "validation_groups": np.bincount(y_val).tolist(),
            "dino_features": score(descriptors[train], y_train, descriptors[val], y_val),
            "corner_rgb_mean_and_std": score(scaler.transform(train_corners), y_train, scaler.transform(val_corners), y_val),
        }
        print(condition, reporting["conditions"][condition], flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_json(reporting, args.output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())
