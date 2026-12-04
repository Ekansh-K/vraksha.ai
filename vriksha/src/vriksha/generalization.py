"""Measure collection transfer using frozen features and development partitions only."""

import json
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from .catalog import CATALOG
from .data import check_manifest, manifest_digest, read_manifest
from .external import file_sha256, paired_accuracy_change
from .models import DINO_REVISION, descriptor_features
from .representation import source_class_weights, training_groups
from .training import partition, summarize


def source_fold(rows, labels, source, max_per_class=500, *, all_rows=False):
    """Exclude entire cross-source duplicate groups when withholding a collection."""
    held = [r for r in rows if r["source"] == source]
    keys = ("group", "sha256", "file_sha256", "capture_guard")
    excluded = {key: {r[key] for r in held if r.get(key)} for key in keys}
    view = [
        dict(r, split="excluded")
        if any(r.get(key) in excluded[key] for key in keys)
        else r
        for r in rows
    ]
    train = (
        np.asarray([i for i, row in enumerate(view) if row["split"] == "train"], dtype=int)
        if all_rows else training_groups(view, labels, max_per_class)
    )
    validation = partition(rows, "val", {source})
    protected = {r["group"] for r in rows if r["split"] in {"test", "quarantine"}}
    validation = np.asarray(
        [i for i in validation if rows[i]["group"] not in protected], dtype=int
    )
    if not len(validation):
        raise ValueError(f"No development validation groups for {source}")
    if {rows[i]["label"] for i in train} != set(labels):
        raise ValueError("Withholding the source leaves unsupported training labels")
    return train, validation


def source_generalization(
    manifest, features, output, sources=None, max_per_class=500, *,
    development_only=False, training_addition=None,
):
    """Compare source-withheld heads with a matched source-inclusive control.

    The head regularization is fixed in advance, not tuned on the withheld source.
    Features must come from the original frozen encoder, not the adapted teacher.
    With a training addition, compare two source-withheld arms. The control also
    omits the specified training source and crop.
    """
    check_manifest(manifest, development_only=development_only)
    features, output = Path(features), Path(output)
    metadata = json.loads(features.with_suffix(".json").read_text())
    digest = manifest_digest(manifest)
    if (
        metadata.get("manifest") != digest
        or metadata.get("kind") != "dinov2"
        or metadata.get("revision") != DINO_REVISION
    ):
        raise ValueError("Use a matching, pinned frozen DINO feature cache")
    rows, labels = read_manifest(manifest), sorted(CATALOG)
    raw = np.load(features, mmap_mode="r")
    if raw.shape != (len(rows), 768):
        raise ValueError("Feature rows or dimensions do not match the manifest")
    sources = sorted(
        sources
        if sources is not None
        else {
            r["source"]
            for r in rows
            if r["source"] != "plantvillage" and r["split"] == "val"
        }
    )
    if not sources or "plantvillage" in sources:
        raise ValueError("Choose field collections with development validation data")
    y = np.asarray([labels.index(r["label"]) for r in rows])
    control_rows = rows
    if training_addition is not None:
        added_source, added_crop = training_addition
        if added_source in sources:
            raise ValueError("The training addition must differ from each held-out source")
        control_rows = [
            dict(row, split="excluded")
            if (row["split"], row["source"], row["crop"]) == ("train", added_source, added_crop)
            else row
            for row in rows
        ]
        if control_rows == rows:
            raise ValueError("No training rows match the requested addition")
        changed_labels = {
            row["label"] for row, control_row in zip(rows, control_rows)
            if row is not control_row
        }
    torch.set_num_threads(4)

    def values(indices):
        result = np.array(raw[indices])
        if not np.isfinite(result).all():
            raise ValueError("Missing development features")
        return descriptor_features(torch.from_numpy(result), "cls_patch").numpy()

    def fit(indices):
        head = LogisticRegression(
            C=10.0, solver="lbfgs", max_iter=1000, random_state=42
        )
        with threadpool_limits(limits=4):
            head.fit(
                values(indices),
                y[indices],
                sample_weight=source_class_weights(rows, indices),
            )
        return head

    if training_addition is None:
        control = fit(training_groups(rows, labels, max_per_class))
    report = {
        "labels": labels,
        "manifest": digest,
        "features_sha256": file_sha256(features),
        "preprocess": metadata["preprocess"],
        "encoder_revision": DINO_REVISION,
        "head": {"C": 10.0, "max_per_class": max_per_class, "seed": 42},
        "protocol": "Withhold each entire field collection and touching duplicate groups from head fitting; compare on the same source validation groups",
        "test_labels_used": False,
        "encoder_adaptation": False,
        "limitation": "A frozen-encoder development diagnostic; does not certify the adapted teacher or establish farm/session independence",
        "sources": {},
    }
    if training_addition is not None:
        report["training_addition"] = {"source": added_source, "crop": added_crop}
        report["protocol"] = (
            "Both arms withhold the evaluation collection. The control also omits the "
            "specified training source and crop. Score both on the same validation groups."
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    for source in sources:
        train, validation = source_fold(rows, labels, source, max_per_class)
        control_key, candidate_key = "source_inclusive_control", "source_withheld"
        if training_addition is not None:
            control_train, _ = source_fold(control_rows, labels, source, max_per_class)
            # Removing a source changes the sampler's random draw sequence.
            # Keep identical training groups for labels outside the addition.
            control_train = np.array([
                i for i in control_train if rows[i]["label"] in changed_labels
            ] + [
                i for i in train if rows[i]["label"] not in changed_labels
            ], dtype=int)
            added_groups = {
                rows[i]["group"] for i in train
                if (rows[i]["source"], rows[i]["crop"]) == (added_source, added_crop)
            }
            if not added_groups:
                raise ValueError("The held-out fold retains no groups from the training addition")
            control = fit(control_train)
            control_key, candidate_key = "without_addition", "with_addition"
        head = fit(train)
        with threadpool_limits(limits=4):
            x = values(validation)
            before, after = control.predict_proba(x), head.predict_proba(x)
        report["sources"][source] = {
            "training_groups": len(train),
            "fitted_sources": sorted({rows[i]["source"] for i in train}),
            control_key: summarize(before, y[validation], labels, 1.01),
            candidate_key: summarize(after, y[validation], labels, 1.01),
            "paired_change": paired_accuracy_change(
                before.argmax(1) == y[validation], after.argmax(1) == y[validation]
            ),
        }
        if training_addition is not None:
            report["sources"][source]["control_training_groups"] = len(control_train)
            report["sources"][source]["added_training_groups"] = len(added_groups)
        output.write_text(json.dumps(report, indent=2))
        print(
            json.dumps(
                {
                    "source": source,
                    "control_accuracy": report["sources"][source][control_key]["accuracy"],
                    ("source_withheld_accuracy" if training_addition is None else "candidate_accuracy"):
                        report["sources"][source][candidate_key]["accuracy"],
                }
            ),
            flush=True,
        )
    return report
