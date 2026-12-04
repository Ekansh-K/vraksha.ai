"""Pool held-out confusion counts for each crop and its fixed classifier recipe."""

import argparse
import json
from pathlib import Path

import numpy as np

from vriksha.adaptation import save_json
from vriksha.catalog import CATALOG
from vriksha.external import file_sha256


def crop_metrics(labels, matrix):
    if matrix.shape != (len(labels), len(labels)) or np.any(matrix < 0):
        raise ValueError("The crop needs a valid confusion matrix")
    correct = matrix.diagonal()
    references = matrix.sum(axis=1)
    predictions = matrix.sum(axis=0)
    total = int(references.sum())
    if not total:
        raise ValueError("The crop needs reference labels")

    def ratio(bottom):
        return np.divide(correct, bottom, out=np.zeros(len(labels)), where=bottom > 0)

    precision = ratio(predictions)
    recall = ratio(references)
    f1 = 2 * ratio(references + predictions)
    observed = references > 0
    return {"correct": int(correct.sum()), "groups": total, "accuracy": float(correct.sum() / total),
            "classes": len(labels), "observed_classes": int(observed.sum()),
            "macro_precision": float(precision[observed].mean()), "macro_recall": float(recall[observed].mean()),
            "macro_f1": float(f1[observed].mean()), "label_order": labels, "confusion_matrix": matrix.tolist(),
            "per_class": {label: {"correct": int(correct[i]), "reference_groups": int(references[i]),
                                  "predicted_groups": int(predictions[i]), "precision": float(precision[i]),
                                  "recall": float(recall[i]), "f1": float(f1[i])} for i, label in enumerate(labels)}}


def group_ids(folds):
    ids = [group for fold in folds for group in fold]
    if len(ids) != len(set(ids)):
        raise ValueError("A held-out group appears in multiple pooled folds")
    return len(ids)


def tomato_result(report):
    folds = report["cohorts"]
    labels = report["labels"]
    matrix = sum(np.asarray(fold["arms"]["large_balanced"]["confusion"]) for fold in folds.values())
    distinct = group_ids([row["group"] for row in fold["groups"]] for fold in folds.values())
    if matrix.sum() != distinct:
        raise ValueError("Tomato confusion counts differ from the held-out manifest")
    return {"recipe": "DINOv2-Large at 336 pixels with separate token normalization",
            "source_groups": {name: len(fold["groups"]) for name, fold in folds.items()},
            **crop_metrics(labels, matrix)}


def routed_result(report, crop):
    all_labels = report["labels"]
    keep = [i for i, label in enumerate(all_labels) if CATALOG[label]["crop"] == crop]
    labels = [all_labels[i] for i in keep]
    folds = report["sources"]
    group_ids(fold["validation_rows"] for fold in folds.values())
    matrices = {}
    for name, fold in folds.items():
        whole = np.asarray(fold["methods"]["projection_with_pooled_symptoms"]["confusion_matrix"])
        selected = whole[np.ix_(keep, keep)]
        if selected.sum() != whole[keep, :].sum():
            raise ValueError(f"The crop-routed head predicted a label outside {crop}")
        if selected.sum():
            matrices[name] = selected
    return {"recipe": "DINOv2-Base with source projection and pooled symptom scores, routed by supplied crop",
            "source_groups": {name: int(value.sum()) for name, value in matrices.items()},
            **crop_metrics(labels, sum(matrices.values()))}


def rice_result(report):
    held = report["tests"]["iot_rice_v1"]
    matrix = np.asarray(held["with_training_addition"]["metrics"]["confusion_matrix"])
    if matrix.sum() != len(held["test_groups"]):
        raise ValueError("Rice supported-label counts differ from the held-out test")
    return {"recipe": "DINOv2-Base with RiceyLeafDisease and RiceLeafDiseaseBD training",
            "source_groups": {"iot_rice_v1": len(held["test_groups"])},
            "lookalike_groups_reported_separately": len(held["unsupported_test_groups"]),
            **crop_metrics(report["labels"], matrix)}


def main(args):
    reports = {name: json.loads(path.read_bytes()) for name, path in
               (("tomato", args.tomato), ("routed", args.routed), ("rice", args.rice))}
    results = {"tomato": tomato_result(reports["tomato"]), "potato": routed_result(reports["routed"], "potato"),
               "maize": routed_result(reports["routed"], "maize"), "rice": rice_result(reports["rice"])}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_json({"scope": "Development evidence. One fixed recipe per crop; folds can have separate fits and different source mixes.",
               "inputs": {str(path): file_sha256(path) for path in (args.tomato, args.routed, args.rice)},
               "crops": results}, args.output)
    for crop, metrics in results.items():
        print(f"{crop}: {metrics['correct']}/{metrics['groups']}; macro F1 {metrics['macro_f1']:.3f}; "
              f"{metrics['observed_classes']}/{metrics['classes']} classes represented")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("tomato", "routed", "rice", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    main(parser.parse_args())
