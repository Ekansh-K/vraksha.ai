"""Measure a selected-crop abstention check on held-out development collections."""

import argparse
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from run_collection_transfer import normalize
from run_transfer_refinement import inner_fold, load_features
from vriksha.adaptation import save_json
from vriksha.catalog import CATALOG
from vriksha.data import check_manifest, manifest_digest, read_manifest
from vriksha.generalization import source_fold


def selected_crop_support(reference, query):
    return (query @ reference.T).max(axis=1)


def learn_thresholds(values, rows, labels):
    crops = np.asarray([row["crop"] for row in rows])
    sources = sorted({row["source"] for row in rows} - {"plantvillage"})
    cutoffs = {crop: {} for crop in sorted({info["crop"] for info in CATALOG.values()})}
    for source in sources:
        train, validation = inner_fold(rows, labels, source)
        for crop, results in cutoffs.items():
            fit = train[crops[train] == crop]
            checked = validation[crops[validation] == crop]
            if len(fit) and len(checked) >= 8:
                scores = selected_crop_support(values[fit], values[checked])
                results[source] = {
                    "groups": len(checked),
                    "score": float(np.sort(scores)[len(checked) // 10]),
                }
    return cutoffs


def run(args):
    check_manifest(args.manifest, development_only=True)
    rows, labels = read_manifest(args.manifest), sorted(CATALOG)
    raw, checksum = load_features(args.manifest, args.features, True, len(rows))
    features = normalize(raw)
    sources = sorted({row["source"] for row in rows if row["split"] == "val"} - {"plantvillage"})
    report = {
        "manifest_sha256": manifest_digest(args.manifest),
        "features_sha256": checksum,
        "scope": "Development probe only. The reference bank uses up to 32 groups per condition.",
        "threshold": "Keep at least 90% of correct selections in each available inner field source with eight groups or more.",
        "without_training_support": "Abstain for that selected crop",
        "sources": {},
    }
    for source in sources:
        train, val = source_fold(rows, labels, source, 32)
        train_rows = [rows[i] for i in train]
        train_crops = np.asarray([row["crop"] for row in train_rows])
        correct_crop = np.asarray([rows[i]["crop"] for i in val])
        scores = {}
        with threadpool_limits(limits=4):
            thresholds = learn_thresholds(features[train], train_rows, labels)
            for crop, calibration in thresholds.items():
                accepted = np.zeros(len(val), dtype=bool)
                limit = None
                if calibration:
                    limit = min(entry["score"] for entry in calibration.values())
                    bank = features[train[train_crops == crop]]
                    accepted = selected_crop_support(bank, features[val]) >= limit
                correct_choice = correct_crop == crop
                scores[crop] = {
                    "training_source_thresholds": calibration, "threshold": limit,
                    "correct_choice_cases": int(correct_choice.sum()),
                    "correct_choice_passed": int((accepted & correct_choice).sum()),
                    "wrong_choice_cases": int((~correct_choice).sum()),
                    "wrong_choice_rejected": int((~accepted & ~correct_choice).sum()),
                }
        report["sources"][source] = scores
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise ValueError("Use a new file for another support probe")
    save_json(report, args.output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
