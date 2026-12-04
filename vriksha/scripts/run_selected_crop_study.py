"""Test symptom classifiers routed entirely by a supplied crop."""

import argparse
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from run_collection_transfer import logistic, source_adjusted
from run_transfer_refinement import balanced_marginal, load_features, replace_marginal
from vriksha.adaptation import save_json
from vriksha.catalog import CATALOG
from vriksha.data import check_manifest, manifest_digest, read_manifest
from vriksha.external import file_sha256, paired_accuracy_change
from vriksha.generalization import source_fold
from vriksha.representation import source_class_weights
from vriksha.training import summarize


def crop_scores(train, truth, validation, weights, label_crops, concepts):
    """A crop selects a condition head. No crop model is fitted or queried."""
    crop_heads, pooled = {}, {}
    symptom_probabilities = balanced_marginal(train, concepts[truth], validation, weights)
    for crop in np.unique(label_crops):
        selected = np.flatnonzero(label_crops == crop)
        in_crop = label_crops[truth] == crop
        local_weights = weights[in_crop]
        scores = logistic(train[in_crop], truth[in_crop], validation, local_weights / local_weights.mean())
        supported = np.unique(concepts[selected])
        allowed = symptom_probabilities[:, supported]
        allowed = allowed / allowed.sum(1, keepdims=True)
        crop_heads[crop] = (selected, scores)
        pooled[crop] = (
            selected, replace_marginal(scores, np.searchsorted(supported, concepts[selected]), allowed)
        )
    return crop_heads, pooled


def score_supplied_crops(routes, supplied, labels):
    probabilities = np.zeros((len(supplied), len(labels)))
    for crop, (indices, scores) in routes.items():
        use = supplied == crop
        probabilities[np.ix_(np.flatnonzero(use), indices)] = scores[use]
    if not np.allclose(probabilities.sum(axis=1), 1):
        raise ValueError("Every evaluation case needs a supported supplied crop")
    return probabilities


def run(args):
    check_manifest(args.manifest, development_only=True)
    rows = read_manifest(args.manifest)
    labels = sorted(CATALOG)
    data, feature_hash = load_features(args.manifest, args.features, args.all_data, len(rows))
    allowed_sources = {row["source"] for row in rows if row["split"] == "val"} - {"plantvillage"}
    sources = sorted(set(args.sources) if args.sources else allowed_sources)
    if not set(sources) <= allowed_sources:
        raise ValueError("Use existing development field sources")
    label_crops = np.asarray([CATALOG[label]["crop"] for label in labels])
    concepts = np.asarray([
        0 if label.endswith("___healthy") else 1 if label.endswith("___Bacterial_spot") else 2
        for label in labels
    ])
    targets = np.asarray([labels.index(row["label"]) for row in rows])
    args.output.mkdir(parents=True)
    report = {
        "protocol": {
            "manifest_sha256": manifest_digest(args.manifest),
            "features_sha256": feature_hash,
            "runner_sha256": file_sha256(__file__),
            "training": "all eligible rows" if args.all_data else "at most 96 groups per label",
            "crop_input": "Reference crop supplied to simulate correct user selection",
            "wrong_crop_probe": "Every other supported crop tried on each image; score thresholds are uncalibrated",
            "crop_prediction": False,
            "scope": "Inspected development collections only",
        },
        "labels": labels, "sources": {},
    }
    for source in sources:
        train, val = source_fold(rows, labels, source, 96, all_rows=args.all_data)
        x, v, truth = data[train], data[val], targets[train]
        weights = source_class_weights(rows, train)
        domains = np.asarray([rows[i]["source"] for i in train])
        with threadpool_limits(limits=4):
            direct, pooled = crop_scores(x, truth, v, weights, label_crops, concepts)
            adjusted_x, adjusted_v = source_adjusted(x, v, truth, domains)
            adjusted, pooled_adjusted = crop_scores(
                adjusted_x, truth, adjusted_v, weights, label_crops, concepts
            )
        expected = targets[val]
        supplied = label_crops[expected]
        control = score_supplied_crops(direct, supplied, labels).argmax(1) == expected
        results = {}
        for name, routes in {
            "within_crop": direct,
            "pooled_symptoms": pooled,
            "projection_within_crop": adjusted,
            "projection_with_pooled_symptoms": pooled_adjusted,
        }.items():
            scores = score_supplied_crops(routes, supplied, labels)
            wrong_scores = np.concatenate([
                values[supplied != crop].max(1) for crop, (_, values) in routes.items()
            ])
            results[name] = {
                **summarize(scores, expected, labels, 1.01),
                "paired_against_within_crop": paired_accuracy_change(control, scores.argmax(1) == expected),
                "wrong_crop_inputs": len(wrong_scores),
                "wrong_crop_top_score_at_least_0_80": int((wrong_scores >= .80).sum()),
            }
        report["sources"][source] = {"validation_rows": val.tolist(), "methods": results}
        save_json(report, args.output / "results.json")
        print(source, {name: round(item["macro_f1"], 4) for name, item in results.items()}, flush=True)
    report["mean_source_macro_f1"] = {
        name: float(np.mean([item["methods"][name]["macro_f1"] for item in report["sources"].values()]))
        for name in results
    }
    save_json(report, args.output / "results.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--all-data", action="store_true")
    parser.add_argument("--sources", nargs="+")
    args = parser.parse_args()
    torch.set_num_threads(2)
    run(args)


if __name__ == "__main__":
    main()
