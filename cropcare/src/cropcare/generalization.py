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


def source_fold(rows, labels, source, max_per_class=500):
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
    train = training_groups(view, labels, max_per_class)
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
    manifest, features, output, sources=None, max_per_class=500, *, development_only=False
):
    """Compare source-withheld heads with a matched source-inclusive control.

    The head regularization is fixed in advance, not tuned on the withheld source.
    Features must come from the original frozen encoder, not the adapted teacher.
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
    control_train = training_groups(rows, labels, max_per_class)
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

    control = fit(control_train)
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
    output.parent.mkdir(parents=True, exist_ok=True)
    for source in sources:
        train, validation = source_fold(rows, labels, source, max_per_class)
        head = fit(train)
        with threadpool_limits(limits=4):
            x = values(validation)
            before, after = control.predict_proba(x), head.predict_proba(x)
        report["sources"][source] = {
            "training_groups": len(train),
            "fitted_sources": sorted({rows[i]["source"] for i in train}),
            "source_inclusive_control": summarize(before, y[validation], labels, 1.01),
            "source_withheld": summarize(after, y[validation], labels, 1.01),
            "paired_change": paired_accuracy_change(
                before.argmax(1) == y[validation], after.argmax(1) == y[validation]
            ),
        }
        output.write_text(json.dumps(report, indent=2))
        print(
            json.dumps(
                {
                    "source": source,
                    "control_accuracy": report["sources"][source][
                        "source_inclusive_control"
                    ]["accuracy"],
                    "source_withheld_accuracy": report["sources"][source][
                        "source_withheld"
                    ]["accuracy"],
                }
            ),
            flush=True,
        )
    return report
