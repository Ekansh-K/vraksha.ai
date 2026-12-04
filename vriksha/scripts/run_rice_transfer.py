"""Fit rice classifiers on one collection and test on another."""

import argparse
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from compare_field_encoders import PREPROCESS
from run_collection_transfer import logistic
from run_field_source_addition import encode, scan, screen
from vriksha.adaptation import save_json
from vriksha.data import manifest_digest, read_manifest
from vriksha.external import file_sha256, paired_accuracy_change
from vriksha.representation import source_class_weights
from vriksha.training import summarize


def fit_scores(rows, values, truth, train, test, total_weight):
    weights = source_class_weights(rows, train)
    weights *= total_weight / weights.sum()
    with threadpool_limits(limits=4):
        return logistic(values[train], truth[train], values[test], weights)


def unsupported_counts(scores, test_labels, unsupported, labels):
    counts = {}
    for label in sorted(unsupported):
        selected = scores[test_labels == label]
        counts[label] = {
            "groups": len(selected),
            "highest_raw_score_at_least_0_90": int((selected.max(axis=1) >= 0.90).sum()),
            "top_predictions": dict(Counter(labels[i] for i in selected.argmax(axis=1))),
        }
    return counts


def run(args):
    inputs = [*args.sources, *args.training_addition]
    sources = [json.loads(path.read_bytes()) for path in inputs]
    names_by_input = [{row["source"] for row in source} for source in sources]
    if any(len(names) != 1 for names in names_by_input) or len(set.union(*names_by_input)) != len(inputs):
        raise ValueError("Use distinct whole collections")
    source_names = [next(iter(names)) for names in names_by_input]
    first, second = source_names[:2]
    labels = sorted(set(args.label))
    unsupported = set(args.unsupported_label)
    if len(labels) < 2 or unsupported.intersection(labels):
        raise ValueError("Select at least two shared conditions")
    if (args.training_addition or unsupported) and not args.forward_only:
        raise ValueError("Use a forward-only test for training additions or unsupported conditions")
    if args.final_addition_label and (not args.training_addition or args.final_addition_label not in labels):
        raise ValueError("A targeted comparison needs a final training addition and a supported label")
    if any(row["label"] in unsupported for source in [sources[0], *sources[2:]] for row in source):
        raise ValueError("Unsupported conditions must come from the held-out collection")
    records = [row for source in sources for row in source]
    if len({record["path"] for record in records}) != len(records):
        raise ValueError("Every staged rice image requires a distinct path")
    with ThreadPoolExecutor(6) as pool:
        scanned = list(pool.map(scan, records))
    references = [row for path in args.reference for row in read_manifest(path)]
    rows, exclusions = screen(references, scanned, [*labels, *unsupported])
    folds = {
        source: np.asarray([i for i, row in enumerate(rows) if row["source"] == source], dtype=int)
        for source in source_names
    }
    for name in (first, second):
        if {rows[i]["label"] for i in folds[name]} - unsupported != set(labels):
            raise ValueError(f"{name} lacks at least one requested label after screening")
    if unsupported - {rows[i]["label"] for i in folds[second]}:
        raise ValueError("The held-out collection lacks a requested unsupported condition after screening")
    if any(not len(folds[name]) for name in source_names[2:]):
        raise ValueError("A requested training addition did not pass screening")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    values, encoder = encode(rows, device)
    truth = np.asarray([labels.index(row["label"]) if row["label"] in labels else -1 for row in rows])
    report = {
        "protocol": {
            "scope": "Research with publisher folder labels, no field release qualification",
            "encoder": encoder,
            "preprocessing": PREPROCESS,
            "device": device,
            "head": "weighted logistic regression, C=10, 1000 iterations, seed 42",
            "inputs_sha256": {str(path): file_sha256(path) for path in inputs},
            "reference_sha256": {str(path): manifest_digest(path) for path in args.reference},
            "runner_sha256": file_sha256(__file__),
        },
        "labels": labels,
        "screen_exclusions": exclusions,
        "tests": {},
    }
    directions = [(first, second)] if args.forward_only else [(first, second), (second, first)]
    for source, test_source in directions:
        train = folds[source]
        test = folds[test_source]
        known = truth[test] >= 0
        test_labels = np.asarray([rows[i]["label"] for i in test])
        scores = fit_scores(rows, values, truth, train, test, len(train))
        metrics = summarize(scores[known], truth[test][known], labels, 1.01)
        result = {
            "training_source": source,
            "training_groups_by_label": dict(Counter(rows[i]["label"] for i in train)),
            "test_groups": [{key: rows[i][key] for key in ("label", "group", "file_sha256")} for i in test[known]],
            **metrics,
        }
        if unsupported:
            result["unsupported_test_groups"] = [
                {key: rows[i][key] for key in ("label", "group", "file_sha256")} for i in test[~known]
            ]
            result["unsupported_diagnostics"] = unsupported_counts(scores, test_labels, unsupported, labels)
        def measure_addition(name, additional, prior):
            combined = np.concatenate((train, additional))
            fitted = fit_scores(rows, values, truth, combined, test, len(train))
            arm = {
                "source": name,
                "added_groups_by_label": dict(Counter(rows[i]["label"] for i in additional)),
                "metrics": summarize(fitted[known], truth[test][known], labels, 1.01),
                "paired_accuracy_change": paired_accuracy_change(
                    prior[known].argmax(1) == truth[test][known], fitted[known].argmax(1) == truth[test][known],
                ),
            }
            if unsupported:
                arm["unsupported_diagnostics"] = unsupported_counts(fitted, test_labels, unsupported, labels)
            return arm, fitted

        previous = scores
        additions = {}
        for name in source_names[2:]:
            if args.final_addition_label and name == source_names[-1]:
                selected = folds[name][truth[folds[name]] == labels.index(args.final_addition_label)]
                if not len(selected):
                    raise ValueError("No images of the targeted label passed the overlap screen")
                targeted = np.concatenate([*additions.values(), selected])
                arm, _ = measure_addition(name, targeted, previous)
                result["with_targeted_final_addition"] = {**arm, "added_label": args.final_addition_label}
            additions[name] = folds[name]
            arm, previous = measure_addition(name, np.concatenate(list(additions.values())), previous)
            if len(additions) == 1:
                result["with_training_addition"] = arm
            else:
                arm["training_additions"] = list(additions)
                result.setdefault("with_further_training_additions", {})[name] = arm
        report["tests"][test_source] = result
        print(f"{source} to {test_source}: {known.sum()} test groups, macro F1 {metrics['macro_f1']:.3f}", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_json(report, args.output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, nargs=2, required=True)
    parser.add_argument("--reference", type=Path, nargs="+", required=True)
    parser.add_argument("--label", nargs="+", required=True)
    parser.add_argument("--forward-only", action="store_true", help="Use the second collection for testing only")
    parser.add_argument("--training-addition", type=Path, action="append", default=[])
    parser.add_argument("--final-addition-label", help="Also test using only this label from the final addition")
    parser.add_argument("--unsupported-label", nargs="*", default=[])
    parser.add_argument("--output", type=Path, required=True)
    torch.set_num_threads(2)
    run(parser.parse_args())
