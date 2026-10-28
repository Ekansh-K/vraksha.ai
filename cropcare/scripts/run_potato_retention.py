"""Fixed, deterministic potato-only residual comparison on admitted development data."""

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
from cropcare.balancing import cohort_metrics, fixed_groups, selection_checks
from cropcare.external import file_sha256
from cropcare.field_comparison import capture_balanced_weights, cluster_paired_change
from cropcare.models import Predictor, descriptor_features
from cropcare.potato_adapter import fit_residual, potato_indices, retained_probabilities
from cropcare.retention_audit import compare_predictions
from cropcare.training import summarize

from cropcare.data import read_manifest


def main():
    artifacts = ROOT / "cropcare/artifacts"
    output = artifacts / "potato-retained-comparison"
    output.mkdir(exist_ok=True)
    lock = (output / "worker.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)

    def progress(stage, **extra):
        save_json(
            {"stage": stage, "pid": os.getpid(), "updated_unix": time.time(), **extra},
            output / "progress.json",
        )

    progress("checking_identity")
    previous = artifacts / "potato-frozen-comparison"
    prior = json.loads((previous / "comparison.json").read_text())
    if not json.loads((previous / "verification.json").read_text())["verified"]:
        raise ValueError("Require verified previous comparison")
    frozen = prior["protocol"]
    feature_name = next(
        name
        for name in prior["artifact_hashes"]
        if name.startswith("fixed-features-") and name.endswith(".npy")
    )
    inputs = {
        **frozen["inputs"],
        **frozen["protected"],
        **{
            str(previous / name): digest
            for name, digest in prior["artifact_hashes"].items()
        },
        **{
            str(path): file_sha256(path)
            for path in [
                Path(__file__),
                ROOT / "cropcare/src/cropcare/potato_adapter.py",
                previous / "comparison.json",
                previous / "verification.json",
            ]
        },
    }
    identity = {
        "recipe": "retained-teacher-potato-residual-v1",
        "inputs": inputs,
        "alpha": 0.25,
        "residual_l2": 0.001,
        "old_objective": "Weighted KL from unchanged teacher on original training groups only",
        "new_objective": "Capture-balanced full-softmax potato supervised loss",
        "optimizer": "Deterministic full-batch L-BFGS-B, max500, ftol1e-12, gtol1e-7",
        "routing": "Apply only when teacher and proposal both choose potato; otherwise exact teacher row",
        "selection": "One fixed recipe, no validation parameter sweep, unchanged parent gates; no promotion",
        "hypothesis": "A zero-initialized potato-only residual retains new potato benefit while avoiding cross-crop regressions from whole-head refitting",
        "limitations": "Teacher crop mistakes cannot be repaired by this gate. Development data already inspected; not independent test evidence.",
        "base": frozen["base"],
        "added": frozen["added"],
        "val": frozen["val"],
    }
    protocol = output / "protocol.json"
    if protocol.exists() and json.loads(protocol.read_text()) != identity:
        raise ValueError("Study identity changed")
    save_json(identity, protocol)

    def unchanged():
        if any(file_sha256(path) != digest for path, digest in inputs.items()):
            raise ValueError("Pinned input changed")

    unchanged()
    if (output / "comparison.json").exists():
        report = json.loads((output / "comparison.json").read_text())
        if any(
            file_sha256(output / name) != digest
            for name, digest in report["artifact_hashes"].items()
        ):
            raise ValueError("Completed study output changed")
        progress("complete", reused=True)
        return
    parent = read_manifest(artifacts / "disease-training.csv")
    rows = read_manifest(artifacts / "potato-admission/research-training.csv")
    teacher_path = (
        artifacts / "adaptation-pilot/confirmation/adapt-dino-9c84e9d6d28c.pt"
    )
    checkpoint = torch.load(teacher_path, map_location="cpu", weights_only=True)
    labels = checkpoint["labels"]
    weight, bias = (
        checkpoint["state_dict"]["head.weight"].numpy(),
        checkpoint["state_dict"]["head.bias"].numpy(),
    )
    base, added, val = fixed_groups(parent, rows, labels, 500)
    if rows[: len(parent)] != parent or any(
        indices.tolist() != identity[key]
        for key, indices in [("base", base), ("added", added), ("val", val)]
    ):
        raise ValueError("Parent or selected groups changed")
    capture = {
        int(row["manifest_index"]): row["capture_guard"]
        for row in read_manifest(artifacts / "potato-admission/admission-index.csv")
    }
    raw = np.load(previous / feature_name, mmap_mode="r")
    train = np.concatenate([base, added])

    def descriptor(indices):
        return descriptor_features(
            torch.from_numpy(np.array(raw[indices])), checkpoint["descriptor"]
        ).numpy()

    x, xv = descriptor(train), descriptor(val)
    y = np.array([labels.index(rows[i]["label"]) for i in train])
    yv = np.array([labels.index(rows[i]["label"]) for i in val])
    reference, _ = retained_probabilities(
        xv, weight, bias, np.zeros((3, x.shape[1] + 1)), labels
    )
    parity = float(
        np.abs(
            reference
            - np.load(previous / "teacher.probabilities.npy", mmap_mode="r")[val]
        ).max()
    )
    if parity > 0.00001:
        raise ValueError("Teacher initialization parity failed")
    values, fits, residuals, routes = {"teacher": reference}, {}, {}, {}
    old = np.arange(len(train)) < len(base)
    for name, alpha in [("old_only", 0.0), ("potato_added", 0.25)]:
        progress("fitting", arm=name)
        weights, audit = capture_balanced_weights(rows, base, added, capture, alpha)
        use = weights > 0
        residual, fit = fit_residual(
            x[use],
            weight,
            bias,
            labels,
            y[use],
            weights[use],
            old[use],
            identity["residual_l2"],
        )
        if name == "old_only" and np.any(residual):
            raise ValueError(
                "Old-only teacher-KL control must retain exact zero residual"
            )
        np.savez(
            output / f"{name}.residual.npz",
            residual=residual,
            labels=np.asarray(labels),
            teacher_sha256=file_sha256(teacher_path),
            recipe=identity["recipe"],
        )
        with np.load(output / f"{name}.residual.npz") as saved:
            values[name], routes[name] = retained_probabilities(
                xv, weight, bias, saved["residual"], labels
            )
        residuals[name], fits[name] = residual, {**fit, "classes": audit}
        teacher_nonpotato = ~np.isin(reference.argmax(1), potato_indices(labels))
        if not np.array_equal(
            values[name][teacher_nonpotato], reference[teacher_nonpotato]
        ):
            raise ValueError("Nonpotato teacher rows changed")
    progress("evaluating")
    cohorts = {
        name: cohort_metrics(rows, val, p, labels, len(parent))
        for name, p in values.items()
    }
    healthy = np.array([rows[i]["label"].endswith("___healthy") for i in val])
    old_field = np.array(
        [i < len(parent) and rows[i]["source"] != "plantvillage" for i in val]
    )
    new_mask = val >= len(parent)
    masks = {
        "old_field": old_field,
        "new_collection": new_mask,
        "old_healthy": old_field & healthy,
        "old_diseased": old_field & ~healthy,
        "new_healthy": new_mask & healthy,
        "new_diseased": new_mask & ~healthy,
    }
    threshold_metrics = {
        name: {
            key: summarize(p[mask], yv[mask], labels, checkpoint["threshold"])
            for key, mask in masks.items()
        }
        for name, p in values.items()
    }
    checks = {
        name: {
            "against_teacher": selection_checks(cohorts[name], cohorts["teacher"]),
            "against_old_only": selection_checks(cohorts[name], cohorts["old_only"]),
        }
        for name in residuals
    }
    full = {}
    for name, p in values.items():
        array = np.full((len(rows), len(labels)), np.nan, dtype="float32")
        array[val] = p
        np.save(output / f"{name}.probabilities.npy", array)
        full[name] = array
    comparisons = {
        "teacher": full["teacher"],
        "old_only": full["old_only"],
        "previous_whole_head": np.load(
            previous / "potato_added.probabilities.npy", mmap_mode="r"
        ),
    }
    paired = {
        name: {
            "old_field": compare_predictions(
                rows, val[old_field], baseline, full["potato_added"], labels
            ),
            "new_capture_cluster": cluster_paired_change(
                yv[new_mask],
                baseline[val[new_mask]].argmax(1),
                values["potato_added"][new_mask].argmax(1),
                [capture[int(i)] for i in val[new_mask]],
                len(labels),
            ),
        }
        for name, baseline in comparisons.items()
    }
    progress("real_image_verification")
    probe_indices = [
        int(next(i for i in val[new_mask] if rows[i]["label"] == label))
        for label in sorted({rows[i]["label"] for i in val[new_mask]})
    ]
    probe_indices += [
        int(val[old_field][0]),
        int(val[old_field][len(val[old_field]) // 2]),
        int(val[old_field][-1]),
    ]
    probe = Predictor(teacher_path)
    fresh = infer(
        probe.model,
        rows,
        probe_indices,
        checkpoint["preprocess"],
        2,
        "cpu",
        features=True,
    )
    fresh = descriptor_features(
        torch.from_numpy(fresh), checkpoint["descriptor"]
    ).numpy()
    positions = [int(np.flatnonzero(val == i)[0]) for i in probe_indices]
    export_parity = {}
    for name, residual in residuals.items():
        with np.load(output / f"{name}.residual.npz") as saved:
            actual, _ = retained_probabilities(
                fresh, weight, bias, saved["residual"], labels
            )
        delta = float(np.abs(actual - values[name][positions]).max())
        if delta > 0.0001:
            raise ValueError("Real-image residual export parity failed")
        export_parity[name] = {
            "images": len(probe_indices),
            "max_probability_difference": delta,
            "pass": True,
        }
    changes = [
        {
            "manifest_index": int(i),
            "path": rows[i]["path"],
            "source": rows[i]["source"],
            "truth": rows[i]["label"],
            "teacher": labels[reference[j].argmax()],
            "potato_added": labels[values["potato_added"][j].argmax()],
        }
        for j, i in enumerate(val)
        if values["potato_added"][j].argmax() != reference[j].argmax()
    ]
    if changes:
        write_csv(output / "changed-decisions.csv", changes)
    recalls = [
        {
            "condition": label,
            **{
                f"{name}_{key}": cohorts[name]["old_field"]["per_class"][label][key]
                for name in values
                for key in ["recall", "support"]
            },
        }
        for label in labels
    ]
    write_csv(output / "old-condition-recalls.csv", recalls)
    unchanged()
    names = (
        [f"{name}.probabilities.npy" for name in values]
        + [f"{name}.residual.npz" for name in residuals]
        + ["old-condition-recalls.csv"]
    )
    if changes:
        names.append("changed-decisions.csv")
    report = {
        "state": "complete",
        "protocol": identity,
        "cohorts": cohorts,
        "fixed_threshold_metrics": threshold_metrics,
        "fixed_teacher_threshold": checkpoint["threshold"],
        "checks": checks,
        "fits": fits,
        "routing": routes,
        "paired_against": paired,
        "initial_teacher_parity": parity,
        "real_image_export_parity": export_parity,
        "artifact_hashes": {name: file_sha256(output / name) for name in names},
        "protected_photographs_opened": 0,
        "candidate_promoted": False,
        "development_candidate": all(c["pass"] for c in checks["potato_added"].values())
        and paired["teacher"]["new_capture_cluster"]["macro_f1"][
            "paired_change_95_interval"
        ][0]
        > 0,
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
                "checks": checks["potato_added"],
                "routing": routes,
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
