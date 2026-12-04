"""Compare fixed rice blight methods on one held-out research collection."""

import argparse
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

from compare_field_encoders import PREPROCESS
from run_collection_transfer import logistic, source_adjusted
from run_field_source_addition import encode, scan, screen
from vriksha.adaptation import save_json
from vriksha.data import manifest_digest, read_manifest
from vriksha.external import file_sha256, paired_accuracy_change
from vriksha.representation import source_class_weights
from vriksha.training import summarize


LABELS = ("bacterial_leaf_blight", "brown_spot", "healthy", "leaf_blast")
BLIGHT = LABELS.index("bacterial_leaf_blight")
HEALTHY = LABELS.index("healthy")
SCORE_CUTOFF = 0.90


def separate_healthy(train, truth, test, weights):
    healthy = truth == HEALTHY
    # Give healthy and disease equal total weight for the binary decision.
    target = healthy.astype(int)
    total_weight = weights.sum()
    mass = np.bincount(target, weights)
    binary_weights = weights / mass[target] * (total_weight / 2)
    healthy_score = logistic(train, healthy, test, binary_weights)[:, 1]
    disease_weights = weights[~healthy].copy()
    disease_weights *= total_weight / disease_weights.sum()
    disease_scores = logistic(train[~healthy], truth[~healthy], test, disease_weights)
    probabilities = np.empty((len(test), len(LABELS)))
    probabilities[:, HEALTHY] = healthy_score
    disease_columns = [i for i in range(len(LABELS)) if i != HEALTHY]
    probabilities[:, disease_columns] = disease_scores * (1 - healthy_score[:, None])
    return probabilities


def evaluate(scores, truth, expected, control_correct):
    known = truth >= 0
    blight = truth == BLIGHT
    predicted = scores.argmax(axis=1)
    accepted = scores.max(axis=1) >= SCORE_CUTOFF
    correct = known & (predicted == truth)
    return {
        "supported_metrics": summarize(scores[known], truth[known], LABELS, 1.01),
        "paired_accuracy_change": paired_accuracy_change(control_correct, correct[known]),
        "blight_average_precision": float(average_precision_score(blight, scores[:, BLIGHT])),
        "blight_called_healthy": int((blight & (predicted == HEALTHY)).sum()),
        "blight_calls_by_reference": dict(Counter(expected[predicted == BLIGHT])),
        "at_fixed_raw_score": {
            "attempts": len(truth),
            "accepted": int(accepted.sum()),
            "wrong": int((accepted & ~correct).sum()),
            "unsupported_accepted": dict(Counter(expected[accepted & ~known])),
        },
    }


def run(args):
    paths = (args.train[0], args.holdout, args.train[1])
    collections = [json.loads(path.read_bytes()) for path in paths]
    sources = [{row["source"] for row in collection} for collection in collections]
    if any(len(source) != 1 for source in sources) or len(set.union(*sources)) != len(paths):
        raise ValueError("Use two distinct training collections and a separate held-out collection")
    training_first, holdout, training_second = [next(iter(source)) for source in sources]
    unsupported = set(args.unsupported)
    if unsupported.intersection(LABELS):
        raise ValueError("Look-alikes require labels outside the four fitted outcomes")
    records = [row for collection in collections for row in collection]
    if len({row["path"] for row in records}) != len(records):
        raise ValueError("Every staged image requires a separate path")
    with ThreadPoolExecutor(6) as pool:
        scanned = list(pool.map(scan, records))
    references = [row for path in args.reference for row in read_manifest(path)]
    rows, excluded = screen(references, scanned, [*LABELS, *unsupported])
    domains = np.asarray([row["source"] for row in rows])
    expected = np.asarray([row["label"] for row in rows])
    train = np.flatnonzero(np.isin(domains, (training_first, training_second)))
    test = np.flatnonzero(domains == holdout)
    if set(expected[train]) != set(LABELS) or not {"healthy", "bacterial_leaf_blight", *unsupported} <= set(expected[test]):
        raise ValueError("The screened inputs lack a required condition or use unsupported training labels")
    if {row["group"] for row in rows if row["source"] == holdout} & {rows[i]["group"] for i in train}:
        raise ValueError("A duplicate group spans fitting and testing")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    features, encoder = encode(rows, device)
    truth = np.asarray([LABELS.index(label) if label in LABELS else -1 for label in expected])
    x, y, validation = features[train], truth[train], features[test]
    weights = source_class_weights(rows, train)
    first_count = int((domains[train] == training_first).sum())
    weights *= first_count / weights.sum()
    blight_weights = weights * np.where(y == BLIGHT, 2.0, 1.0)
    blight_weights *= first_count / blight_weights.sum()
    with threadpool_limits(limits=4):
        adjusted_train, adjusted_test = source_adjusted(x, validation, y, domains[train], rank=4, shrinkage=0.75)
        scores = {
            "matched_joint": logistic(x, y, validation, weights),
            "double_blight_weight": logistic(x, y, validation, blight_weights),
            "separate_healthy_head": separate_healthy(x, y, validation, weights),
            "source_adjusted": logistic(adjusted_train, y, adjusted_test, weights),
        }
    known = truth[test] >= 0
    control_correct = scores["matched_joint"][known].argmax(axis=1) == truth[test][known]
    report = {
        "protocol": {
            "scope": "Fixed development comparison with previously inspected research collections",
            "encoder": encoder,
            "preprocessing": PREPROCESS,
            "device": device,
            "head": "Weighted logistic regression, C=10, 1000 iterations, seed 42",
            "score_cutoff": SCORE_CUTOFF,
            "inputs_sha256": {str(path): file_sha256(path) for path in paths},
            "references_sha256": {str(path): manifest_digest(path) for path in args.reference},
            "runner_sha256": file_sha256(__file__),
        },
        "labels": LABELS,
        "exclusions": excluded,
        "fitting_counts": {source: dict(Counter(expected[domains == source])) for source in (training_first, training_second)},
        "collection": holdout,
        "test_counts": dict(Counter(expected[test])),
        "test_groups": [{key: rows[i][key] for key in ("group", "file_sha256", "label")} for i in test],
        "arms": {
            name: evaluate(values, truth[test], expected[test], control_correct)
            for name, values in scores.items()
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_json(report, args.output)
    for name, result in report["arms"].items():
        metrics = result["supported_metrics"]
        print(f"{holdout} / {name}: macro F1 {metrics['macro_f1']:.3f}, blight AP {result['blight_average_precision']:.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, nargs=2, required=True)
    parser.add_argument("--holdout", type=Path, required=True)
    parser.add_argument("--reference", type=Path, nargs="+", required=True)
    parser.add_argument("--unsupported", nargs="*", default=[])
    parser.add_argument("--output", type=Path, required=True)
    torch.set_num_threads(2)
    run(parser.parse_args())
