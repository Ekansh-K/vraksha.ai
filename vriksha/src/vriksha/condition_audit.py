"""Describe all supported conditions without fitting, selecting or opening images."""

import hashlib
import json

import numpy as np

from .catalog import CATALOG
from .training import partition, summarize


def support_inventory(rows, selected_train=()):
    """Count file records and duplicate components; never infer independent captures."""
    selected_train = set(map(int, selected_train))
    if any(
        i < 0 or i >= len(rows) or rows[i]["split"] != "train" for i in selected_train
    ):
        raise ValueError("Selected training rows must belong to this training manifest")
    result = {}
    for label in sorted(CATALOG):
        sources = {}
        for source in sorted({r["source"] for r in rows if r["label"] == label}):
            sources[source] = {}
            for role in ("train", "val"):
                indices = [
                    i
                    for i, r in enumerate(rows)
                    if r["label"] == label
                    and r["source"] == source
                    and r["split"] == role
                ]
                sources[source][role] = {
                    "photograph_records": len(indices),
                    "distinct_decoded_images": len(
                        {rows[i]["sha256"] for i in indices}
                    ),
                    "duplicate_groups": len({rows[i]["group"] for i in indices}),
                    "verified_capture_groups": None,
                    "selected_teacher_groups": len(
                        {rows[i]["group"] for i in indices if i in selected_train}
                    ),
                }
        result[label] = sources
    return result


def condition_metrics(rows, indices, probabilities, labels, threshold=1.01):
    """Evaluate a declared cohort, keeping absent-class recall undefined.

    Per-condition precision uses every prediction in the cohort, including
    cross-crop false positives. Binary disease status is a separate diagnostic.
    """
    indices = np.asarray(indices, dtype=int)
    if not len(indices) or len(set(indices.tolist())) != len(indices):
        raise ValueError("Use a nonempty cohort with unique representative indices")
    if np.any(indices < 0) or np.any(indices >= len(rows)):
        raise ValueError("Cohort index outside manifest")
    if len({rows[i]["group"] for i in indices}) != len(indices):
        raise ValueError("Use one representative per duplicate group")
    if set(labels) != set(CATALOG) or len(labels) != len(CATALOG):
        raise ValueError("Audit every supported condition in a declared label order")
    values = np.asarray(probabilities[indices])
    if values.shape != (len(indices), len(labels)) or not np.isfinite(values).all():
        raise ValueError("Missing or incompatible cohort predictions")
    if np.any(values < 0) or not np.allclose(values.sum(1), 1, atol=1e-5):
        raise ValueError("Expected normalized condition probabilities")
    truth = np.array([labels.index(rows[i]["label"]) for i in indices])
    predicted = values.argmax(1)
    raw = summarize(values, truth, labels, threshold)
    confusion = np.asarray(raw["confusion_matrix"])
    per_condition = {}
    for j, label in enumerate(labels):
        support = int(confusion[j].sum())
        predicted_count = int(confusion[:, j].sum())
        per_condition[label] = {
            "support": support,
            "correct": int(confusion[j, j]),
            "predicted_count": predicted_count,
            "recall": raw["per_class"][label]["recall"] if support else None,
            "precision": raw["per_class"][label]["precision"]
            if predicted_count
            else None,
            "f1": raw["per_class"][label]["f1-score"] if support else None,
            "major_confusions": [
                {"predicted": labels[k], "count": int(confusion[j, k])}
                for k in sorted(range(len(labels)), key=lambda k: (-confusion[j, k], k))
                if k != j and confusion[j, k] > 0
            ],
        }

    def subset(mask):
        positions = np.flatnonzero(mask)
        if not len(positions):
            return {"support": 0, "accuracy": None, "macro_f1": None}
        part = summarize(values[positions], truth[positions], labels, threshold)
        return {
            "support": len(positions),
            "accuracy": part["accuracy"],
            "macro_f1": part["macro_f1"],
            "accuracy_95_wilson": part["accuracy_95_wilson"],
        }

    actual_crops = np.array([CATALOG[labels[i]]["crop"] for i in truth])
    predicted_crops = np.array([CATALOG[labels[i]]["crop"] for i in predicted])
    healthy = np.array([labels[i].endswith("___healthy") for i in truth])
    predicted_healthy = np.array([labels[i].endswith("___healthy") for i in predicted])
    return {
        "cohort_sha256": hashlib.sha256(
            json.dumps(
                [
                    {
                        key: rows[i][key]
                        for key in ["sha256", "group", "label", "source"]
                    }
                    for i in indices
                ],
                sort_keys=True,
            ).encode()
        ).hexdigest(),
        "support": len(indices),
        "accuracy": raw["accuracy"],
        "macro_f1": raw["macro_f1"],
        "accuracy_95_wilson": raw["accuracy_95_wilson"],
        "accepted_coverage": raw["coverage"],
        "accepted_accuracy": raw["accepted_accuracy"],
        "per_condition": per_condition,
        "represented_conditions": int(np.count_nonzero(confusion.sum(1))),
        "macro_f1_definition": "Mean over reference conditions represented in this cohort; absent conditions are unmeasured, not solved",
        "crops": {
            crop: {
                **subset(actual_crops == crop),
                "healthy": subset((actual_crops == crop) & healthy),
                "diseased": subset((actual_crops == crop) & ~healthy),
            }
            for crop in sorted(set(actual_crops))
        },
        "healthy": subset(healthy),
        "diseased": subset(~healthy),
        "binary_health_status": {
            "accuracy": float(np.mean(healthy == predicted_healthy)),
            "diseased_predicted_healthy": int(np.sum(~healthy & predicted_healthy)),
            "healthy_predicted_diseased": int(np.sum(healthy & ~predicted_healthy)),
        },
        "wrong_crop": int(np.sum(actual_crops != predicted_crops)),
    }


def recall_changes(before, after):
    """List every observed recall regression, including those below historical gates."""
    if before["cohort_sha256"] != after["cohort_sha256"]:
        raise ValueError("Compare predictions on identical ordered cohort identities")
    changes = {}
    for label in sorted(CATALOG):
        b, a = (report["per_condition"][label] for report in (before, after))
        if a["support"] != b["support"]:
            raise ValueError("Compare identical condition supports")
        changes[label] = {
            "support": b["support"],
            "before_correct": b["correct"],
            "after_correct": a["correct"],
            "recall_change": a["recall"] - b["recall"] if b["support"] else None,
            "regression": a["correct"] < b["correct"],
        }
    return changes


def development_indices(rows):
    return partition(rows, "val", {r["source"] for r in rows})
