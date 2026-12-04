"""Compare a potato-only healthy/blight head on existing held-out collections."""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import confusion_matrix
from threadpoolctl import threadpool_limits

from run_collection_transfer import logistic, source_adjusted
from run_transfer_refinement import balanced_marginal, load_features
from summarize_crop_results import crop_metrics
from vriksha.adaptation import save_json
from vriksha.catalog import CATALOG
from vriksha.data import check_manifest, manifest_digest, read_manifest
from vriksha.external import file_sha256, paired_accuracy_change
from vriksha.generalization import source_fold
from vriksha.representation import source_class_weights


def conditional_blight(train, truth, validation, weights, healthy):
    symptomatic = truth != healthy
    disease_probabilities = balanced_marginal(train, (~symptomatic).astype(int), validation, weights)
    conditional_weights = weights[symptomatic]
    blight = logistic(train[symptomatic], truth[symptomatic], validation,
                      conditional_weights / conditional_weights.mean())
    return np.column_stack((disease_probabilities[:, :1] * blight, disease_probabilities[:, 1]))


def run(args):
    check_manifest(args.manifest, development_only=True)
    rows = read_manifest(args.manifest)
    features, feature_hash = load_features(args.manifest, args.features, True, len(rows))
    reference = json.loads(args.reference.read_bytes())
    if (reference["protocol"]["manifest_sha256"] != manifest_digest(args.manifest)
            or reference["protocol"]["features_sha256"] != feature_hash):
        raise ValueError("The potato study does not match the saved crop benchmark")
    all_labels = sorted(CATALOG)
    labels = [label for label in all_labels if CATALOG[label]["crop"] == "potato"]
    healthy = labels.index("Potato___healthy")
    potato = np.asarray([row["label"] in labels for row in rows])
    if healthy != len(labels) - 1 or len(labels) != 3:
        raise ValueError("Expected three potato labels ending with healthy")
    keep = [reference["labels"].index(label) for label in labels]
    folds, combined, baseline_correct, new_correct = {}, {}, [], []
    for source, saved in reference["sources"].items():
        if not potato[saved["validation_rows"]].any():
            continue
        fit, held = source_fold(rows, all_labels, source, all_rows=True)
        if list(held) != saved["validation_rows"]:
            raise ValueError("The held-out collection no longer matches the benchmark")
        fit, held = fit[potato[fit]], held[potato[held]]
        truth = np.asarray([labels.index(rows[i]["label"]) for i in fit])
        expected = np.asarray([labels.index(rows[i]["label"]) for i in held])
        weights = source_class_weights(rows, fit)
        domains = np.asarray([rows[i]["source"] for i in fit])
        train, validation = features[fit], features[held]
        with threadpool_limits(limits=4):
            adjusted, adjusted_test = source_adjusted(train, validation, truth, domains)
            scores = {"direct": logistic(train, truth, validation, weights),
                      "conditional": conditional_blight(train, truth, validation, weights, healthy),
                      "conditional_and_source_adjusted": conditional_blight(adjusted, truth, adjusted_test, weights, healthy)}
        matrices = {name: confusion_matrix(expected, value.argmax(1), labels=range(len(labels)))
                    for name, value in scores.items()}
        old_matrix = np.asarray(saved["methods"]["within_crop"]["confusion_matrix"])[np.ix_(keep, keep)]
        if not np.array_equal(matrices["direct"], old_matrix):
            raise ValueError(f"Direct potato control failed to reproduce {source}")
        matrices["saved_pooled_symptoms"] = np.asarray(
            saved["methods"]["projection_with_pooled_symptoms"]["confusion_matrix"])[np.ix_(keep, keep)]
        baseline_correct.extend(scores["direct"].argmax(1) == expected)
        new_correct.extend(scores["conditional"].argmax(1) == expected)
        for method, matrix in matrices.items():
            combined[method] = combined.get(method, 0) + matrix
        folds[source] = {"validation_rows": held.tolist(),
                         "arms": {name: crop_metrics(labels, matrix) for name, matrix in matrices.items()}}
        print(source, {name: (int(matrix.trace()), int(matrix.sum())) for name, matrix in matrices.items()}, flush=True)
    report = {"scope": "Development only. Crop fixed to potato, source-held-out folds, frozen 224-pixel DINOv2-Base features.",
              "input_sha256": {str(path): file_sha256(path) for path in (args.manifest, args.features, args.reference)},
              "conditional_vs_direct": paired_accuracy_change(baseline_correct, new_correct), "folds": folds,
              "pooled": {name: crop_metrics(labels, matrix) for name, matrix in combined.items()}}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_json(report, args.output)
    print("pooled", {name: (arm["correct"], arm["groups"], round(arm["macro_f1"], 3))
                     for name, arm in report["pooled"].items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "features", "reference", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    run(parser.parse_args())
