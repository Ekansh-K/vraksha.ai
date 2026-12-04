"""Compare bacterial spot specialists on the existing tomato development folds."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

from run_collection_transfer import logistic, source_adjusted
from run_selected_crop_study import crop_scores
from run_transfer_refinement import load_features
from vriksha.adaptation import save_json
from vriksha.catalog import CATALOG
from vriksha.data import check_manifest, manifest_digest, read_manifest
from vriksha.external import file_sha256, paired_accuracy_change
from vriksha.generalization import source_fold
from vriksha.representation import source_class_weights
from vriksha.training import summarize


TOMATO_SPOT = "Tomato___Bacterial_spot"
PEPPER_SPOT = "Pepper,_bell___Bacterial_spot"
TOMATO_HEALTHY = "Tomato___healthy"
LOOKALIKES = tuple(f"Tomato___{name}" for name in (
    "Early_blight", "Septoria_leaf_spot", "Target_Spot",
))
SOURCES = ("plantdoc", "field_tomato_bd")


def specialist(train, truth, validation, weights, labels, use_pepper=False, hard_negatives=False):
    tomato = np.char.startswith(labels[truth], "Tomato___")
    pepper = np.char.startswith(labels[truth], "Pepper,_bell___")
    selected = tomato | (pepper & use_pepper)
    fit_labels = labels[truth[selected]]
    spot = np.isin(fit_labels, (TOMATO_SPOT, PEPPER_SPOT)).astype(int)
    fit_weights = weights[selected].copy()
    if hard_negatives:
        fit_weights[np.isin(fit_labels, LOOKALIKES)] *= 3
    if use_pepper:
        fit_pepper = pepper[selected]
        for outcome in (0, 1):
            positive = spot == outcome
            pepper_group = positive & fit_pepper
            tomato_group = positive & ~fit_pepper
            fit_weights[pepper_group] *= fit_weights[tomato_group].sum() / fit_weights[pepper_group].sum() / 3
    mass = np.bincount(spot, fit_weights)
    balanced = fit_weights / (2 * mass[spot]) * len(spot)
    return logistic(train[selected], spot, validation, balanced)[:, 1]


def replace_spot_score(control, spot, column):
    combined = control.copy()
    combined[:, column] = 0
    combined *= ((1 - spot) / combined.sum(1))[:, None]
    combined[:, column] = spot
    return combined


def evaluate(scores, expected, labels, spot_column, matched_control):
    spot = expected == spot_column
    predicted = scores.argmax(1)
    spot_score = scores[:, spot_column]
    called_spot = predicted == spot_column
    high_spot = spot_score >= .50
    healthy = np.flatnonzero(labels == TOMATO_HEALTHY).item()
    return {
        **summarize(scores, expected, labels.tolist(), 1.01),
        "spot_average_precision": float(average_precision_score(spot, spot_score)) if spot.any() else None,
        "spot_calls": int(called_spot.sum()),
        "correct_spot_calls": int((called_spot & spot).sum()),
        "false_spot_calls_by_label": {
            label: int((called_spot & (expected == index)).sum())
            for index, label in enumerate(labels) if index != spot_column and (expected == index).any()
        },
        "spot_at_fixed_half_score": {
            "true": int((high_spot & spot).sum()),
            "false": int((high_spot & ~spot).sum()),
        },
        "false_healthy": int(((predicted == healthy) & (expected != healthy)).sum()),
        "paired_accuracy_change": paired_accuracy_change(matched_control, predicted == expected),
    }


def run(args):
    check_manifest(args.manifest, development_only=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    rows, labels = read_manifest(args.manifest), np.asarray(sorted(CATALOG))
    data, feature_hash = load_features(args.manifest, args.features, args.all_data, len(rows))
    targets = np.asarray([np.searchsorted(labels, row["label"]) for row in rows])
    crops = np.asarray([CATALOG[label]["crop"] for label in labels])
    concepts = np.asarray([
        0 if label.endswith("___healthy") else 1 if label.endswith("___Bacterial_spot") else 2
        for label in labels
    ])
    tomato_labels = labels[crops == "tomato"]
    spot_column = np.flatnonzero(tomato_labels == TOMATO_SPOT).item()
    report = {"protocol": {
        "manifest_sha256": manifest_digest(args.manifest),
        "features_sha256": feature_hash,
        "runner_sha256": file_sha256(__file__),
        "control_runner_sha256": file_sha256(Path(__file__).with_name("run_selected_crop_study.py")),
        "training": "all eligible rows" if args.all_data else "at most 96 groups per label",
        "lookalike_negative_weight": 3,
        "pepper_weight_fraction_per_binary_outcome": .25,
        "operating_rule": "Highest tomato condition score. Also report a fixed 0.50 spot-score diagnostic.",
        "scope": "Known crop supplied, inspected development collections only, no threshold fitting",
    }, "labels": tomato_labels.tolist(), "sources": {}}
    for source in SOURCES:
        train, validation = source_fold(rows, labels.tolist(), source, 96, all_rows=args.all_data)
        validation = validation[crops[targets[validation]] == "tomato"]
        x, v, y = data[train], data[validation], targets[train]
        expected = np.searchsorted(tomato_labels, labels[targets[validation]])
        domains = np.asarray([rows[i]["source"] for i in train])
        weights = source_class_weights(rows, train)
        support = defaultdict(set)
        for i in train:
            if rows[i]["label"] == TOMATO_SPOT:
                support[rows[i]["source"]].add(rows[i]["group"])
        with threadpool_limits(limits=4):
            adjusted, adjusted_v = source_adjusted(x, v, y, domains)
            _, routes = crop_scores(adjusted, y, adjusted_v, weights, crops, concepts)
            _, control = routes["tomato"]
            methods = {"selected_crop_control": control}
            for name, pepper, hard in (
                ("tomato_only", False, False),
                ("tomato_lookalikes", False, True),
                ("tomato_and_pepper", True, False),
                ("tomato_and_pepper_lookalikes", True, True),
            ):
                spot = specialist(adjusted, y, adjusted_v, weights, labels, pepper, hard)
                methods[name] = replace_spot_score(control, spot, spot_column)
        matched_control = control.argmax(1) == expected
        report["sources"][source] = {
            "validation_rows": validation.tolist(),
            "training_spot_groups_by_source": {key: len(groups) for key, groups in sorted(support.items())},
            "methods": {
                name: evaluate(scores, expected, tomato_labels, spot_column, matched_control)
                for name, scores in methods.items()
            },
        }
        save_json(report, args.output)
        print(f"Scored {len(validation)} tomato development groups from {source}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--all-data", action="store_true")
    torch.set_num_threads(2)
    run(parser.parse_args())
