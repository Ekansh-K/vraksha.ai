"""Test the fixed tomato camera augmentation recipe on a separate photo collection."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from run_collection_transfer import fit_logistic
from run_tomato_camera_augmentation import RECIPE, SEED, descriptors
from run_tomato_classifier_options import evaluate, label_indices
from run_tomato_dinov2_large import screen_external_tomato
from run_tomato_full_catalog import CATALOG_LABELS
from run_tomato_leaf_classifier import PREPROCESS
from run_tomato_lookalike_study import weights
from run_tomato_siglip2 import prepare_matched_study
from vriksha.adaptation import save_json
from vriksha.external import file_sha256


def fit_augmented(features, truth, sample_weights):
    return fit_logistic(np.vstack((features[:, 0], features[:, 1])), np.tile(truth, 2),
                        np.tile(sample_weights / 2, 2))


def compare_training_addition(augmented, with_addition, rows, folds, fit, features):
    transfer = {}
    for collection in ("nazirpur", "taiwan"):
        old_fit, held = folds[collection]
        if list(old_fit) != list(fit):
            raise ValueError("The transfer comparison requires the same original fitting groups")
        held_rows = [rows[i] for i in held]
        held_values = features[held, 0]
        baseline, candidate = augmented.predict(held_values), with_addition.predict(held_values)
        target = label_indices(held_rows)
        transfer[collection] = {
            "without_addition": evaluate(baseline, target, baseline),
            "with_addition": evaluate(candidate, target, baseline),
            "groups": [{"group": row["group"], "label": row["label"], "baseline": CATALOG_LABELS[baseline[i]],
                        "with_addition": CATALOG_LABELS[candidate[i]]} for i, row in enumerate(held_rows)],
        }
    return transfer


def run(args):
    _, rows, folds = prepare_matched_study(args)
    test, excluded = screen_external_tomato(args, rows)
    fit, _ = folds["taiwan"]
    training = [rows[i] for i in fit]
    truth, expected = label_indices(training), label_indices(test)
    if set(truth) != set(range(len(CATALOG_LABELS))):
        raise ValueError("All ten tomato classes must appear in the fixed training pool")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    existing, encoder = descriptors(rows, device, args.cache)
    validation, test_encoder = descriptors(test, device, args.test_cache)
    if test_encoder != encoder:
        raise ValueError("Training and test descriptors must share the pinned encoder")
    fitting = existing["balanced"][fit]
    original, alternate = validation["balanced"].transpose(1, 0, 2)
    sample_weights = weights(training)
    with threadpool_limits(limits=4):
        control = fit_logistic(fitting[:, 0], truth, sample_weights)
        augmented = fit_augmented(fitting, truth, sample_weights)
        original_scores = augmented.predict_proba(original)
        predictions = {"clean": control.predict(original), "training_augmentation": original_scores.argmax(1),
                       "training_and_test_views": (original_scores + augmented.predict_proba(alternate)).argmax(1)}
        transfer = {}
        if not args.evaluation_only:
            # This separate fit evaluates other collections, keeping the first comparison untouched.
            combined_weights = weights(training + test)
            combined_weights *= sample_weights.sum() / combined_weights.sum()
            with_addition = fit_augmented(np.concatenate((fitting, validation["balanced"])), np.r_[truth, expected],
                                          combined_weights)
            transfer = compare_training_addition(augmented, with_addition, rows, folds, fit, existing["balanced"])
    report = {
        "scope": "External development test with publisher photo labels and a frozen camera augmentation recipe.",
        "encoder": encoder, "preprocess": PREPROCESS, "recipe": RECIPE, "seed": SEED,
        "labels": CATALOG_LABELS, "exclusions": excluded,
        "fit_sources": dict(Counter(row["source"] for row in training)),
        "evaluation_only": args.evaluation_only,
        "inputs_sha256": {str(path): file_sha256(path) for path in
                          (args.cache, args.test_cache, args.external, args.previous, args.manifest, *args.reference)},
        "arms": {name: evaluate(prediction, expected, predictions["clean"]) for name, prediction in predictions.items()},
        "transfer_after_training_addition": transfer,
        "test_groups": [{"group": row["group"], "label": row["label"], "file_sha256": row["file_sha256"],
                         "predictions": {name: CATALOG_LABELS[value[i]] for name, value in predictions.items()}}
                        for i, row in enumerate(test)],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_json(report, args.output)
    print({name: (arm["correct"], arm["total"], round(arm["macro_f1_observed_classes"], 3))
           for name, arm in report["arms"].items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "nazirpur", "boxes", "baseline", "taiwan", "taiwan-archive", "previous", "cache",
                 "external", "test-cache", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--reference", type=Path, nargs="+", required=True)
    parser.add_argument("--evaluation-only", action="store_true", help="Keep the external examples out of every fit")
    torch.set_num_threads(2)
    run(parser.parse_args())
