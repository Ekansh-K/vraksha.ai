"""Isolate a conditional potato objective from the rejected full-head refit."""

import fcntl
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "cropcare/src"))
from audit_potato_cohort import write_csv
from cropcare.adaptation import infer, save_json
from cropcare.balancing import cohort_metrics, selection_checks
from cropcare.external import file_sha256
from cropcare.field_comparison import capture_balanced_weights, cluster_paired_change
from cropcare.models import Predictor, descriptor_features
from cropcare.potato_adapter import fit_residual, potato_indices, retained_probabilities
from cropcare.retention_audit import compare_predictions
from cropcare.training import summarize

from cropcare.data import read_manifest


def main():
    artifacts = ROOT / "cropcare/artifacts"
    prior_dir = artifacts / "potato-retained-comparison"
    frozen_dir = artifacts / "potato-frozen-comparison"
    output = artifacts / "potato-conditional-comparison"
    output.mkdir(exist_ok=True)
    lock = (output / "worker.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    prior = json.loads((prior_dir / "comparison.json").read_text())
    inputs = {
        **prior["protocol"]["inputs"],
        **{
            str(path): file_sha256(path)
            for path in [
                Path(__file__),
                prior_dir / "comparison.json",
                prior_dir / "verification.json",
            ]
        },
    }
    if not json.loads((prior_dir / "verification.json").read_text())["verified"]:
        raise ValueError("Verify the retained parent first")
    identity = {
        "recipe": "conditional-potato-retained-residual-v1",
        "inputs": inputs,
        "base": prior["protocol"]["base"],
        "added": prior["protocol"]["added"],
        "val": prior["protocol"]["val"],
        "alpha": 0.25,
        "residual_l2": 0.001,
        "objective": "Conditional three-potato softmax: old-potato training teacher KL, new-potato capture-balanced supervised CE, unchanged L2=0.001",
        "optimizer": "Deterministic full-batch L-BFGS-B, max500, ftol1e-12, gtol1e-7",
        "routing": prior["protocol"]["routing"],
        "diagnostic": "Use previously saved whole-head potato rows only, keeping original nonpotato logits and the same gate; no new fit or parameter selection",
        "selection": "One fixed conditional recipe, no validation sweep, unchanged gates, no automatic promotion",
        "hypothesis": "Concentrating the same retention objective on potato conditions recovers more of the new-source gain than full19-class KL",
        "census": "Whole-head refit failed old potato late blight and tomato mold. First retained residual passed safeguards but corrected only one net new-potato case.",
    }
    protocol = output / "protocol.json"
    if protocol.exists() and json.loads(protocol.read_text()) != identity:
        raise ValueError("Frozen study identity changed")
    save_json(identity, protocol)

    def unchanged():
        if any(file_sha256(path) != digest for path, digest in inputs.items()):
            raise ValueError("Pinned input changed")

    def progress(stage, **extra):
        save_json(
            {"stage": stage, "pid": os.getpid(), "updated_unix": time.time(), **extra},
            output / "progress.json",
        )

    unchanged()
    if (output / "comparison.json").exists():
        saved = json.loads((output / "comparison.json").read_text())
        if any(
            file_sha256(output / name) != digest
            for name, digest in saved["artifact_hashes"].items()
        ):
            raise ValueError("Completed outputs changed")
        progress("complete", reused=True)
        return
    rows = read_manifest(artifacts / "potato-admission/research-training.csv")
    parent = read_manifest(artifacts / "disease-training.csv")
    if rows[: len(parent)] != parent:
        raise ValueError("Parent rows differ")
    teacher_path = (
        artifacts / "adaptation-pilot/confirmation/adapt-dino-9c84e9d6d28c.pt"
    )
    teacher = torch.load(teacher_path, map_location="cpu", weights_only=True)
    labels = teacher["labels"]
    indices = potato_indices(labels)
    potato_labels = [labels[i] for i in indices]
    w, b = (
        teacher["state_dict"]["head.weight"].numpy(),
        teacher["state_dict"]["head.bias"].numpy(),
    )
    base, added, val = [np.array(identity[key]) for key in ["base", "added", "val"]]
    train = np.concatenate([base, added])
    if any(rows[i]["split"] != "train" for i in train) or any(
        rows[i]["split"] != "val" for i in val
    ):
        raise ValueError("Partition roles differ")
    capture = {
        int(row["manifest_index"]): row["capture_guard"]
        for row in read_manifest(artifacts / "potato-admission/admission-index.csv")
    }
    feature_path = next(
        Path(path)
        for path in inputs
        if "/potato-frozen-comparison/fixed-features-" in path and path.endswith(".npy")
    )
    raw = np.load(feature_path, mmap_mode="r")

    def descriptor(selected):
        return descriptor_features(
            torch.from_numpy(np.array(raw[selected])), teacher["descriptor"]
        ).numpy()

    x, xv = descriptor(train), descriptor(val)
    y = np.array([labels.index(rows[i]["label"]) for i in train])
    yv = np.array([labels.index(rows[i]["label"]) for i in val])
    potato_train = np.isin(y, indices)
    local_y = np.array(
        [potato_labels.index(rows[i]["label"]) for i in train[potato_train]]
    )
    old = np.arange(len(train)) < len(base)
    residuals, fits = {}, {}
    for name, alpha in [("old_only", 0.0), ("potato_added", 0.25)]:
        progress("fitting", arm=name)
        weights, audit = capture_balanced_weights(rows, base, added, capture, alpha)
        used = potato_train & (weights > 0)
        residual, fit = fit_residual(
            x[used],
            w[indices],
            b[indices],
            potato_labels,
            local_y[weights[potato_train] > 0],
            weights[used],
            old[used],
            identity["residual_l2"],
        )
        if name == "old_only" and np.any(residual):
            raise ValueError("Teacher-only control must stay zero")
        residuals[name], fits[name] = (
            residual,
            {
                **fit,
                "classes": audit,
                "training_groups_used": int(used.sum()),
                "new_training_groups": int((used & ~old).sum()),
            },
        )
    with np.load(frozen_dir / "potato_added.head.npz") as head:
        if head["labels"].tolist() != labels:
            raise ValueError("Previous head label order changed")
        residuals["previous_potato_rows"] = np.column_stack(
            [head["weight"][indices] - w[indices], head["bias"][indices] - b[indices]]
        )
    values, routing, all_full = {}, {}, {}
    values["teacher"], _ = retained_probabilities(
        xv, w, b, np.zeros((3, x.shape[1] + 1)), labels
    )
    for name, residual in residuals.items():
        np.savez(
            output / f"{name}.residual.npz",
            residual=residual,
            labels=np.asarray(labels),
            teacher_sha256=file_sha256(teacher_path),
            recipe=identity["recipe"],
        )
        with np.load(output / f"{name}.residual.npz") as head:
            values[name], routing[name] = retained_probabilities(
                xv, w, b, head["residual"], labels
            )
    progress("evaluating")
    for name, p in values.items():
        full = np.full((len(rows), len(labels)), np.nan, dtype="float32")
        full[val] = p
        np.save(output / f"{name}.probabilities.npy", full)
        all_full[name] = full
    cohorts = {
        name: cohort_metrics(rows, val, p, labels, len(parent))
        for name, p in values.items()
    }
    checks = {
        name: {
            "against_teacher": selection_checks(cohorts[name], cohorts["teacher"]),
            "against_old_only": selection_checks(cohorts[name], cohorts["old_only"]),
        }
        for name in residuals
    }
    old_field = np.array(
        [i < len(parent) and rows[i]["source"] != "plantvillage" for i in val]
    )
    new = val >= len(parent)
    healthy = np.array([rows[i]["label"].endswith("___healthy") for i in val])
    masks = {
        "old_field": old_field,
        "new_collection": new,
        "old_healthy": old_field & healthy,
        "old_diseased": old_field & ~healthy,
        "new_healthy": new & healthy,
        "new_diseased": new & ~healthy,
    }
    threshold = {
        name: {
            key: summarize(p[mask], yv[mask], labels, teacher["threshold"])
            for key, mask in masks.items()
        }
        for name, p in values.items()
    }
    baseline_names = {
        "teacher": all_full["teacher"],
        "previous_whole_head": np.load(
            frozen_dir / "potato_added.probabilities.npy", mmap_mode="r"
        ),
        "previous_retained": np.load(
            prior_dir / "potato_added.probabilities.npy", mmap_mode="r"
        ),
    }
    paired = {
        name: {
            baseline: {
                "old_field": compare_predictions(
                    rows, val[old_field], p, all_full[name], labels
                ),
                "new_capture_cluster": cluster_paired_change(
                    yv[new],
                    p[val[new]].argmax(1),
                    values[name][new].argmax(1),
                    [capture[int(i)] for i in val[new]],
                    len(labels),
                ),
            }
            for baseline, p in baseline_names.items()
        }
        for name in ["potato_added", "previous_potato_rows"]
    }
    write_csv(
        output / "old-condition-recalls.csv",
        [
            {
                "condition": label,
                **{
                    f"{name}_{key}": cohorts[name]["old_field"]["per_class"][label][key]
                    for name in values
                    for key in ["recall", "support"]
                },
            }
            for label in labels
        ],
    )
    changed = [
        {
            "manifest_index": int(i),
            "path": rows[i]["path"],
            "truth": rows[i]["label"],
            **{name: labels[p[j].argmax()] for name, p in values.items()},
        }
        for j, i in enumerate(val)
        if any(p[j].argmax() != values["teacher"][j].argmax() for p in values.values())
    ]
    if changed:
        write_csv(output / "changed-decisions.csv", changed)
    progress("real_image_verification")
    probes = [
        int(next(i for i in val[new] if rows[i]["label"] == label))
        for label in potato_labels
    ] + [int(val[old_field][j]) for j in [0, len(val[old_field]) // 2, -1]]
    probe = Predictor(teacher_path)
    fresh = infer(
        probe.model, rows, probes, teacher["preprocess"], 2, "cpu", features=True
    )
    fresh = descriptor_features(torch.from_numpy(fresh), teacher["descriptor"]).numpy()
    positions = [int(np.flatnonzero(val == i)[0]) for i in probes]
    parity = {}
    for name in residuals:
        with np.load(output / f"{name}.residual.npz") as head:
            actual, _ = retained_probabilities(fresh, w, b, head["residual"], labels)
        delta = float(np.abs(actual - values[name][positions]).max())
        if delta > 0.0001:
            raise ValueError("Real-image export parity failed")
        parity[name] = {
            "images": len(probes),
            "max_probability_difference": delta,
            "pass": True,
        }
    unchanged()
    names = (
        [f"{name}.probabilities.npy" for name in values]
        + [f"{name}.residual.npz" for name in residuals]
        + ["old-condition-recalls.csv"]
    )
    if changed:
        names.append("changed-decisions.csv")
    report = {
        "state": "complete",
        "protocol": identity,
        "cohorts": cohorts,
        "fixed_threshold_metrics": threshold,
        "fixed_teacher_threshold": teacher["threshold"],
        "checks": checks,
        "fits": fits,
        "routing": routing,
        "paired_against": paired,
        "real_image_export_parity": parity,
        "candidate_promoted": False,
        "protected_photographs_opened": 0,
        "development_candidate": all(c["pass"] for c in checks["potato_added"].values())
        and paired["potato_added"]["teacher"]["new_capture_cluster"]["macro_f1"][
            "paired_change_95_interval"
        ][0]
        > 0,
        "artifact_hashes": {name: file_sha256(output / name) for name in names},
    }
    save_json(report, output / "comparison.json")
    progress("complete", development_candidate=report["development_candidate"])
    print(
        json.dumps(
            {
                "metrics": {
                    name: {
                        key: {
                            metric: cohorts[name][key][metric]
                            for metric in ["accuracy", "macro_f1"]
                        }
                        for key in ["old_field", "new_collection"]
                    }
                    for name in values
                },
                "checks": checks,
                "fits": {
                    name: {k: v for k, v in fit.items() if k != "classes"}
                    for name, fit in fits.items()
                },
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
