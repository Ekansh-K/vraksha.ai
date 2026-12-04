"""Compare crop-routed heads on screened publisher-labeled images from a new collection."""

import argparse
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import confusion_matrix
from threadpoolctl import threadpool_limits

from run_collection_transfer import source_adjusted
from run_field_source_addition import encode, scan, screen
from run_potato_head_check import conditional_blight
from run_selected_crop_study import crop_scores
from run_transfer_refinement import load_features
from summarize_crop_results import crop_metrics
from vriksha.adaptation import save_json
from vriksha.catalog import CATALOG
from vriksha.data import check_manifest, read_manifest
from vriksha.external import file_sha256, paired_accuracy_change
from vriksha.representation import source_class_weights


def fit_heads(rows, features, validation, crop, all_labels):
    truth = np.asarray([all_labels.index(row["label"]) for row in rows])
    crops = np.asarray([CATALOG[label]["crop"] for label in all_labels])
    concepts = np.asarray([
        0 if label.endswith("___healthy") else 1 if label.endswith("___Bacterial_spot") else 2
        for label in all_labels
    ])
    domains = np.asarray([row["source"] for row in rows])
    weights = source_class_weights(rows, range(len(rows)))
    adjusted, projected = source_adjusted(features, validation, truth, domains)
    _, pooled = crop_scores(adjusted, truth, projected, weights, crops, concepts)
    scores = {"pooled_symptoms": pooled[crop][1]}
    if crop == "potato":
        use = crops[truth] == crop
        potato_truth = np.searchsorted(pooled[crop][0], truth[use])
        potato_weights = source_class_weights([row for row, selected in zip(rows, use) if selected], range(use.sum()))
        train, test = source_adjusted(features[use], validation, potato_truth, domains[use])
        healthy = list(np.asarray(all_labels)[pooled[crop][0]]).index("Potato___healthy")
        scores["separate_blight"] = conditional_blight(train, potato_truth, test, potato_weights, healthy)
    return scores


def run(args):
    check_manifest(args.manifest, development_only=True)
    baseline = read_manifest(args.manifest)
    all_labels = sorted(CATALOG)
    labels = [label for label in all_labels if CATALOG[label]["crop"] == args.crop]
    cache, feature_hash = load_features(args.manifest, args.features, True, len(baseline))
    test = json.loads(args.external.read_bytes())
    added = json.loads(args.addition.read_bytes()) if args.addition else []
    test_sources = {row["source"] for row in test}
    addition_sources = {row["source"] for row in added}
    if (len(test_sources) != 1 or len(addition_sources) > 1 or test_sources & addition_sources
            or (test_sources | addition_sources) & {row["source"] for row in baseline}):
        raise ValueError("Use distinct new test and optional training collections")
    references = baseline + [row for path in args.reference for row in read_manifest(path)]
    if (test_sources | addition_sources) & {row["source"] for row in references}:
        raise ValueError("A protected or previously inventoried collection cannot be a new input")
    reference_labels = {row["label"] for row in test}
    if not (reference_labels | {row["label"] for row in added}) <= set(labels):
        raise ValueError("Use exact labels for the supplied crop")
    if len(reference_labels) < 2 or (reference_labels != set(labels) and not args.allow_partial):
        raise ValueError("A partial test needs at least two classes and an explicit opt-in")
    with ThreadPoolExecutor(6) as pool:
        scanned = list(pool.map(scan, test + added))
    checked, exclusions = screen(references, scanned, labels)
    test = [row for row in checked if row["source"] in test_sources]
    added = [row for row in checked if row["source"] in addition_sources]
    if {row["label"] for row in test} != reference_labels or (args.addition and not added):
        raise ValueError("The screened inputs lack coverage for this comparison")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    encoded, encoder = encode(test + added, device)
    validation, extra = encoded[:len(test)], encoded[len(test):]
    fit = [i for i, row in enumerate(baseline) if row["split"] == "train"]
    training = [baseline[i] for i in fit]
    expected = np.asarray([labels.index(row["label"]) for row in test])
    with threadpool_limits(limits=4):
        results = fit_heads(training, cache[fit], validation, args.crop, all_labels)
        if added:
            with_addition = fit_heads(training + added, np.concatenate((cache[fit], extra)), validation,
                                      args.crop, all_labels)
            results["pooled_symptoms_with_addition"] = with_addition["pooled_symptoms"]
    correct_control = results["pooled_symptoms"].argmax(1) == expected
    arms = {}
    for name, scores in results.items():
        predicted = scores.argmax(1)
        matrix = confusion_matrix(expected, predicted, labels=range(len(labels)))
        arms[name] = {**crop_metrics(labels, matrix),
                      "paired_vs_pooled": paired_accuracy_change(correct_control, predicted == expected),
                      "predictions": [labels[i] for i in predicted]}
    inputs = [args.manifest, args.external, *args.reference] + ([args.addition] if args.addition else [])
    report = {
        "scope": "Publisher-labeled external development study. Image-group counts do not establish plant or site independence.",
        "encoder": encoder, "device": device, "cached_features_sha256": feature_hash,
        "runner_sha256": file_sha256(__file__),
        "input_sha256": {str(path): file_sha256(path) for path in inputs},
        "exclusions": exclusions, "training_groups_added": dict(Counter(row["label"] for row in added)),
        "test_groups": [{key: row[key] for key in ("group", "source", "label", "file_sha256")} for row in test],
        "arms": arms,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_json(report, args.output)
    print({name: (arm["correct"], arm["groups"], round(arm["macro_f1"], 3)) for name, arm in arms.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--crop", choices=("potato", "maize"), required=True)
    for name in ("manifest", "features", "external", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--addition", type=Path)
    parser.add_argument("--allow-partial", action="store_true")
    parser.add_argument("--reference", type=Path, nargs="+", required=True)
    torch.set_num_threads(2)
    run(parser.parse_args())
