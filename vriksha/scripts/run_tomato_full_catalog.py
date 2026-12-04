"""Compare ten-condition tomato models on the same selected-leaf development groups."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import confusion_matrix, f1_score
from threadpoolctl import threadpool_limits

from run_collection_transfer import field_weights, fit_logistic, logistic, source_adjusted
from run_tomato_leaf_classifier import LABELS, PREPROCESS, RAW_SCORE, encode
from run_tomato_lookalike_study import OTHER, OTHER_LABELS, pooled_class_mass_weights, prepare_named_cases, weights
from run_transfer_refinement import source_prototypes, variance_scaled
from vriksha.adaptation import save_json
from vriksha.data import manifest_digest
from vriksha.external import file_sha256, paired_accuracy_change


CATALOG_LABELS = (*LABELS, *OTHER_LABELS)


def measure(scores, expected, baseline):
    predicted = scores.argmax(axis=1)
    correct = predicted == expected
    answered = scores.max(axis=1) >= RAW_SCORE
    matrix = confusion_matrix(expected, predicted, labels=range(len(CATALOG_LABELS)))
    return {
        "macro_f1_observed_classes": float(f1_score(expected, predicted, labels=np.unique(expected),
                                                    average="macro", zero_division=0)),
        "paired_accuracy_change": paired_accuracy_change(baseline, correct),
        "correct": int(correct.sum()), "total": len(expected),
        "high_score_correct": int((correct & answered).sum()), "high_score_total": int(answered.sum()),
        "confusion": matrix.tolist(),
        "per_class": {
            label: {"correct": int(matrix[i, i]), "support": int(matrix[i].sum()),
                    "predicted": int(matrix[:, i].sum()),
                    "high_score_correct": int((correct & answered & (expected == i)).sum())}
            for i, label in enumerate(CATALOG_LABELS)
        },
    }


def run(args):
    original_fit, additional_fit, test, _, exclusions = prepare_named_cases(args)
    fitting = original_fit + additional_fit
    print(f"Encoding {len(fitting)} fitting and {len(test)} held-out photo groups", flush=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    values, encoder = encode(original_fit + test + additional_fit, device)
    test_start, test_end = len(original_fit), len(original_fit) + len(test)
    train = np.concatenate((values[:test_start], values[test_end:]))
    validation = values[test_start:test_end]
    crop, test_crop = train[:, 1], validation[:, 1]
    truth = np.asarray([CATALOG_LABELS.index(row["label"]) for row in fitting])
    expected = np.asarray([CATALOG_LABELS.index(row["label"]) for row in test])
    domains = np.asarray([row["source"] for row in fitting])
    equal = weights(fitting)
    pooled = original_fit + [dict(row, label=OTHER) for row in additional_fit]
    earlier = pooled_class_mass_weights(truth, equal, np.minimum(truth, len(LABELS)), weights(pooled))
    with threadpool_limits(limits=4):
        prior_crop = logistic(crop, truth, test_crop, earlier)
        equal_head = fit_logistic(crop, truth, equal)
        adjusted, test_adjusted = source_adjusted(crop, test_crop, truth, domains)
        scaled, test_scaled = variance_scaled(crop, test_crop, truth, equal)
        scores = {
            "previous_class_weights": prior_crop,
            "equal_class_weights": equal_head.predict_proba(test_crop),
            "source_adjusted": logistic(adjusted, truth, test_adjusted, equal),
            "more_field_weight": logistic(crop, truth, test_crop, field_weights(truth, domains, equal)),
            "within_class_scaling": logistic(scaled, truth, test_scaled, equal),
            "source_prototypes": source_prototypes(crop, truth, test_crop, equal, domains),
            "whole_and_leaf": logistic(train.reshape(len(train), -1) / np.sqrt(2), truth,
                                       validation.reshape(len(validation), -1) / np.sqrt(2), equal),
        }

    previous = json.loads(args.named_baseline.read_bytes())
    if [(row["group"], row["source"], row["label"]) for row in test] != [
        (row["group"], row["source"], row["label"]) for row in previous["test_groups"]
    ]:
        raise ValueError("The earlier named model used different test groups")
    collapsed = np.column_stack((prior_crop[:, :3], prior_crop[:, 3:].sum(axis=1)))
    previous_scores = np.asarray([row["scores"]["named_lookalikes"] for row in previous["test_groups"]])
    if not np.allclose(previous_scores, collapsed, atol=1e-4, rtol=1e-4):
        raise ValueError("The earlier model's scores did not reproduce")

    metrics = {arm: measure(predictions, expected, prior_crop.argmax(axis=1) == expected)
               for arm, predictions in scores.items()}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_json({
        "scope": "Previously inspected development cohorts. All ten classes fit; macro F1 uses classes present in evaluation.",
        "protocol": {"encoder": encoder, "preprocess": PREPROCESS, "device": device, "raw_score": RAW_SCORE,
                     "manifest_sha256": manifest_digest(args.manifest), "runner_sha256": file_sha256(__file__),
                     "candidate_sha256": file_sha256(args.nazirpur), "boxes_sha256": file_sha256(args.boxes),
                     "reference_sha256": {str(path): manifest_digest(path) for path in args.reference},
                     "previous_sha256": file_sha256(args.named_baseline),
                     "max_previous_score_difference": float(np.abs(previous_scores - collapsed).max())},
        "labels": CATALOG_LABELS, "exclusions": exclusions,
        "fit_counts": dict(Counter(f"{row['source']}/{row['label']}" for row in fitting)), "arms": metrics,
        "test_groups": [{"group": row["group"], "source": row["source"], "label": row["label"],
                         "scores": {arm: predictions[i].tolist() for arm, predictions in scores.items()}}
                        for i, row in enumerate(test)],
    }, args.output)
    save_json({"encoder": encoder, "preprocess": PREPROCESS, "labels": CATALOG_LABELS,
               "coefficients": equal_head.coef_.tolist(), "intercept": equal_head.intercept_.tolist(),
               "comparison_sha256": file_sha256(args.output)}, args.output.with_name("equal-class-head.json"))
    for name, result in metrics.items():
        print(f"{name}: {result['correct']}/{result['total']}; macro F1 {result['macro_f1_observed_classes']:.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "nazirpur", "boxes", "baseline", "named-baseline", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--reference", nargs="+", required=True, type=Path)
    torch.set_num_threads(2)
    run(parser.parse_args())
