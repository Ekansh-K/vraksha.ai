"""Measure where a northern leaf blight score fails across known maize collections."""

import argparse
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, confusion_matrix
from threadpoolctl import threadpool_limits

from run_collection_transfer import logistic, source_adjusted
from run_field_source_addition import encode, scan, screen
from run_transfer_refinement import balanced_marginal, load_features, replace_marginal
from summarize_crop_results import crop_metrics
from vriksha.adaptation import save_json
from vriksha.catalog import CATALOG
from vriksha.data import check_manifest, read_manifest
from vriksha.external import file_sha256
from vriksha.representation import source_class_weights


LABELS = sorted(label for label, info in CATALOG.items() if info["crop"] == "maize")
BLIGHT = LABELS.index("Corn_(maize)___Northern_Leaf_Blight")
GROUPS = (np.arange(len(LABELS)) == BLIGHT).astype(int)


def fit_scores(rows, train, test, total_weight):
    truth = np.asarray([LABELS.index(row["label"]) for row in rows])
    weights = source_class_weights(rows, range(len(rows)))
    weights *= total_weight / weights.sum()
    train, test = source_adjusted(train, test, truth, np.asarray([row["source"] for row in rows]))
    multi = logistic(train, truth, test, weights)
    binary = balanced_marginal(train, (truth == BLIGHT).astype(int), test, weights)
    return multi, replace_marginal(multi, GROUPS, binary)


def evaluate(scores, expected, reference):
    predictions = scores.argmax(1)
    matrix = confusion_matrix(expected, predictions, labels=range(len(LABELS)))
    positives = expected == BLIGHT
    at_cutoff = scores[:, BLIGHT] >= reference
    return {
        **crop_metrics(LABELS, matrix),
        "blight_average_precision": float(average_precision_score(positives, scores[:, BLIGHT])) if positives.any() else None,
        "cutoff_from_pretoria": reference,
        "blight_threshold_counts": dict(Counter(LABELS[i] for i in expected[at_cutoff])),
        "predictions": [LABELS[i] for i in predictions],
    }


def run(args):
    check_manifest(args.manifest, development_only=True)
    baseline = read_manifest(args.manifest)
    cache, digest = load_features(args.manifest, args.features, True, len(baseline))
    inputs = [args.addition, args.threshold_cohort, *args.transfer]
    cohorts = [json.loads(path.read_bytes()) for path in inputs]
    source_sets = [{r["source"] for r in cohort} for cohort in cohorts]
    if any(len(source) != 1 for source in source_sets) or len(set.union(*source_sets)) != len(inputs):
        raise ValueError("The training addition, threshold cohort, and transfer cohorts must be distinct")
    sources = [next(iter(source)) for source in source_sets]
    if set(sources) & {row["source"] for row in baseline}:
        raise ValueError("Use separate source collections outside the fitting manifest")
    with ThreadPoolExecutor(6) as pool:
        scanned = list(pool.map(scan, [row for cohort in cohorts for row in cohort]))
    references = baseline + [row for path in args.reference for row in read_manifest(path)]
    screened, excluded = screen(references, scanned, LABELS)
    record_sources = np.asarray([row["source"] for row in screened])
    candidate = np.flatnonzero(record_sources == sources[0])
    holdout = np.flatnonzero(record_sources != sources[0])
    if not len(candidate):
        raise ValueError("No added training photos passed overlap screening")
    validation = [screened[i] for i in holdout]
    expected = np.asarray([LABELS.index(row["label"]) for row in validation])
    source = np.asarray([row["source"] for row in validation])
    if set(source) != set(sources[1:]):
        raise ValueError("A requested evaluation source was removed by screening")
    calibration = (source == sources[1]) & (expected == BLIGHT)
    if not calibration.any():
        raise ValueError("The threshold cohort has no northern leaf blight examples")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    features, encoder = encode(screened, device)
    fit = [i for i, row in enumerate(baseline) if row["split"] == "train" and row["label"] in LABELS]
    training = [baseline[i] for i in fit]
    test = features[holdout]
    with threadpool_limits(limits=4):
        pure_multi, pure_binary = fit_scores(training, cache[fit], test, len(fit))
        add_multi, add_binary = fit_scores(training + [screened[i] for i in candidate],
                                           np.concatenate((cache[fit], features[candidate])), test, len(fit))
    arms = {"four_class": pure_multi, "four_class_with_tari": add_multi,
            "binary_blight": pure_binary, "binary_blight_with_tari": add_binary}
    cutoff_index = (int(calibration.sum()) - 1) // 2
    results = {}
    for name, scores in arms.items():
        cutoff = float(np.sort(scores[calibration, BLIGHT])[::-1][cutoff_index])
        results[name] = {key: evaluate(scores[source == key], expected[source == key], cutoff) for key in sources[1:]}
    report = {
        "scope": "Development only. A binary blight score is compared at fixed Pretoria recall before transfer.",
        "encoder": encoder, "features_sha256": digest, "excluded": excluded,
        "inputs_sha256": {str(path): file_sha256(path) for path in [args.manifest, *inputs, *args.reference]},
        "test_groups": [{k: row[k] for k in ("group", "label", "source", "file_sha256")} for row in validation],
        "arms": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_json(report, args.output)
    print({name: {key: (arm["correct"], arm["groups"], arm["blight_threshold_counts"]) for key, arm in result.items()}
           for name, result in results.items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "features", "addition", "threshold-cohort", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--reference", type=Path, nargs="+", required=True)
    parser.add_argument("--transfer", type=Path, nargs="+", required=True)
    torch.set_num_threads(2)
    run(parser.parse_args())
