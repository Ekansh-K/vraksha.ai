"""Test whether labeled look-alikes improve bacterial leaf blight recognition."""

import argparse
import json
import math
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, confusion_matrix
from threadpoolctl import threadpool_limits

from compare_field_encoders import PREPROCESS
from run_field_source_addition import encode, scan, screen
from run_rice_blight_study import BLIGHT, LABELS, evaluate
from run_rice_transfer import fit_scores
from run_transfer_refinement import balanced_marginal, replace_marginal
from summarize_crop_results import crop_metrics
from vriksha.adaptation import save_json
from vriksha.data import read_manifest
from vriksha.external import file_sha256
from vriksha.representation import source_class_weights


LOOKALIKES = {"leaf_scald", "narrow_brown_spot"}
RECALL_TARGETS = (0.20, 0.50, 0.80)


def blight_calls(scores, labels, threshold):
    selected = scores[:, BLIGHT] >= threshold
    return {"test_counts": dict(Counter(labels)), "blight_calls": dict(Counter(labels[selected])),
            "no_blight_call": int((~selected).sum())}


def matched_recall(scores, labels, extra_scores, extra_labels):
    blight_scores = np.sort(scores[labels == LABELS[BLIGHT], BLIGHT])[::-1]
    points = []
    for target in RECALL_TARGETS:
        required = math.ceil(target * len(blight_scores))
        threshold = float(blight_scores[required - 1])
        point = {"target_recall": target, "threshold": threshold, "development": blight_calls(scores, labels, threshold)}
        if extra_scores is not None:
            point["transfer"] = blight_calls(extra_scores, extra_labels, threshold)
        points.append(point)
    return points


def evaluate_rejection(scores, truth, labels):
    other = len(LABELS)
    predicted = scores.argmax(axis=1)
    known = truth >= 0
    return {
        "supported_metrics": crop_metrics([*LABELS, "other"],
                                          confusion_matrix(truth[known], predicted[known], labels=range(other + 1))),
        "supported_rejections": int((known & (predicted == other)).sum()),
        "unsupported_rejections": dict(Counter(labels[~known & (predicted == other)])),
        "blight_calls_by_reference": dict(Counter(labels[predicted == BLIGHT])),
        "blight_average_precision": float(average_precision_score(truth == BLIGHT, scores[:, BLIGHT])),
    }


def run(args):
    paths = [*args.train, args.rimi, args.addition, args.holdout]
    if args.extra_test:
        paths.append(args.extra_test)
    collections = [json.loads(path.read_bytes()) for path in paths]
    sources = [{row["source"] for row in collection} for collection in collections]
    if any(len(source) != 1 for source in sources) or len(set.union(*sources)) != len(paths):
        raise ValueError("Every input needs a distinct collection")
    first, second, rimi, addition, holdout, *extra = [next(iter(source)) for source in sources]
    extra_conditions = {row["label"] for row in collections[-1]} if extra else set()
    if extra and (LABELS[BLIGHT] not in extra_conditions or len(extra_conditions) < 2):
        raise ValueError("The transfer source needs bacterial leaf blight and at least one negative condition")
    records = [row for collection in collections for row in collection]
    if len({row["path"] for row in records}) != len(records):
        raise ValueError("Every staged image needs a separate path")
    with ThreadPoolExecutor(6) as pool:
        scanned = list(pool.map(scan, records))
    references = [row for path in args.reference for row in read_manifest(path)]
    rows, excluded = screen(references, scanned, set(LABELS) | LOOKALIKES | extra_conditions)
    domains = np.asarray([row["source"] for row in rows])
    expected = np.asarray([row["label"] for row in rows])
    truth = np.asarray([LABELS.index(label) if label in LABELS else -1 for label in expected])
    baseline = np.flatnonzero(np.isin(domains, (first, second)))
    rimi_blight = np.flatnonzero((domains == rimi) & (truth == BLIGHT))
    extra_blight = np.flatnonzero((domains == addition) & (truth == BLIGHT))
    lookalikes = np.flatnonzero((domains == addition) & np.isin(expected, list(LOOKALIKES)))
    test = np.flatnonzero(domains == holdout)
    extra_test = np.flatnonzero(np.isin(domains, extra))
    if (set(expected[baseline]) != set(LABELS) or set(expected[test]) != set(LABELS) | LOOKALIKES
            or not len(lookalikes) or not len(rimi_blight)):
        raise ValueError("Screened inputs lack one or more required classes or source roles")
    if {rows[i]["group"] for i in test} & {rows[i]["group"] for i in range(len(rows)) if domains[i] != holdout}:
        raise ValueError("A duplicate group spans the test and other collections")
    if extra and set(expected[extra_test]) != extra_conditions:
        raise ValueError("The transfer test lost a class in screening")
    if {rows[i]["group"] for i in extra_test} & {rows[i]["group"] for i in range(len(rows)) if domains[i] not in extra}:
        raise ValueError("A duplicate group spans the transfer test and other collections")
    first_count = int((domains[baseline] == first).sum())
    device = "cuda" if torch.cuda.is_available() else "cpu"
    values, encoder = encode(rows, device)
    supported_fit = np.r_[baseline, extra_blight if len(extra_blight) else rimi_blight]
    scoring = np.r_[test, extra_test]
    arms = {
        "two_source_control": fit_scores(rows, values, truth, baseline, scoring, first_count),
        "rimi_blight_only": fit_scores(rows, values, truth, np.r_[baseline, rimi_blight], scoring, first_count),
    }
    if len(extra_blight):
        arms["addition_blight_only"] = fit_scores(rows, values, truth, supported_fit, scoring, first_count)
    control = arms["addition_blight_only"] if len(extra_blight) else arms["rimi_blight_only"]
    groups = (np.arange(len(LABELS)) == BLIGHT).astype(int)
    with threadpool_limits(limits=4):
        for name, fit in (("binary_control", supported_fit),
                          ("binary_with_lookalikes", np.r_[supported_fit, lookalikes])):
            weights = source_class_weights(rows, fit)
            weights *= first_count / weights.sum()
            binary = balanced_marginal(values[fit], (truth[fit] == BLIGHT).astype(int), values[scoring], weights)
            # Keep the ordering of the other three conditions from the same multiclass head.
            arms[name] = replace_marginal(control, groups, binary)

    known = truth[test] >= 0
    baseline_correct = arms["two_source_control"][:len(test)][known].argmax(axis=1) == truth[test][known]
    reject_fit = np.r_[supported_fit, lookalikes]
    extended_truth = np.where(truth >= 0, truth, len(LABELS))
    reject_scores = fit_scores(rows, values, extended_truth, reject_fit, test, first_count)
    report = {
        "scope": "Development comparison on publisher labels. Both look-alike conditions stay outside the four outputs.",
        "labels": LABELS, "exclusions": excluded, "encoder": encoder, "preprocessing": PREPROCESS, "device": device,
        "inputs_sha256": {str(path): file_sha256(path) for path in [*paths, *args.reference]},
        "runner_sha256": file_sha256(__file__), "weight_total": first_count,
        "binary_blight_addition_source": addition if len(extra_blight) else rimi,
        "test_groups": [{key: rows[i][key] for key in ("group", "file_sha256", "label")} for i in test],
        "counts": {source: dict(Counter(expected[domains == source])) for source in (first, second, rimi, addition, holdout, *extra)},
        "arms": {name: evaluate(scores[:len(test)], truth[test], expected[test], baseline_correct)
                 for name, scores in arms.items()},
        "blight_recall_comparison": {name: matched_recall(scores[:len(test)], expected[test],
                                                         scores[len(test):] if extra else None, expected[extra_test])
                                     for name, scores in arms.items()},
        "transfer_test_groups": [{key: rows[i][key] for key in ("group", "file_sha256", "label")} for i in extra_test],
        "other_outcome": evaluate_rejection(reject_scores, truth[test], expected[test]),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_json(report, args.output)
    for name, arm in report["arms"].items():
        print(name, round(arm["supported_metrics"]["macro_f1"], 3), round(arm["blight_average_precision"], 3), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", nargs=2, type=Path, required=True)
    for argument in ("rimi", "addition", "holdout", "output"):
        parser.add_argument(f"--{argument}", type=Path, required=True)
    parser.add_argument("--extra-test", type=Path)
    parser.add_argument("--reference", nargs="+", type=Path, required=True)
    torch.set_num_threads(2)
    run(parser.parse_args())
