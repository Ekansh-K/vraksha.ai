"""Compare two deterministic frozen heads using a reviewed potato expansion."""

import fcntl
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "cropcare/src"))
from audit_potato_cohort import write_csv
from cropcare.adaptation import infer, save_json
from cropcare.balancing import (
    POLICY,
    cohort_metrics,
    fixed_groups,
    frozen_features,
    selection_checks,
)
from cropcare.encoder_probe import encoder_fingerprint
from cropcare.external import file_sha256
from cropcare.field_comparison import capture_balanced_weights, cluster_paired_change
from cropcare.models import Predictor, descriptor_features
from cropcare.retention_audit import compare_predictions
from cropcare.training import summarize

from cropcare.data import check_manifest, manifest_digest, read_manifest


def probabilities(features, weight, bias):
    logits = features @ weight.T + bias
    logits -= logits.max(axis=1, keepdims=True)
    values = np.exp(logits)
    return (values / values.sum(axis=1, keepdims=True)).astype("float32")


def main():
    output = ROOT / "cropcare/artifacts/potato-frozen-comparison"
    output.mkdir(exist_ok=True)
    lock = (output / "worker.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    save_json(
        {
            "pid": os.getpid(),
            "command": str(Path(__file__)),
            "started_unix": time.time(),
        },
        output / "worker.json",
    )

    def progress(stage, **values):
        save_json(
            {"pid": os.getpid(), "stage": stage, "updated_unix": time.time(), **values},
            output / "progress.json",
        )

    try:
        run(output, progress)
    except Exception as error:
        progress("failed", error=str(error))
        raise


def run(output, progress):
    artifacts = ROOT / "cropcare/artifacts"
    admission = artifacts / "potato-admission"
    manifest = admission / "research-training.csv"
    parent_path = artifacts / "disease-training.csv"
    teacher_path = (
        artifacts / "adaptation-pilot/confirmation/adapt-dino-9c84e9d6d28c.pt"
    )
    cache_path = artifacts / "balance-pilot/adapted/fixed-features-03546b691515a380.npy"
    cache_manifest = artifacts / "tomato-training.csv"
    parent, rows = read_manifest(parent_path), read_manifest(manifest)
    checkpoint = torch.load(teacher_path, map_location="cpu", weights_only=True)
    labels = checkpoint["labels"]
    check_manifest(manifest)
    admitted = json.loads((admission / "admission.json").read_text())
    if rows[: len(parent)] != parent or admitted["manifest_sha256"] != manifest_digest(
        manifest
    ):
        raise ValueError("Use the unchanged parent and reviewed manifest")
    if checkpoint["training_manifest"] != manifest_digest(parent_path):
        raise ValueError("Teacher was not trained only on the declared parent")
    cached_metadata = json.loads(cache_path.with_suffix(".json").read_text())
    if (
        read_manifest(cache_manifest)[: len(parent)] != parent
        or cached_metadata["manifest"] != manifest_digest(cache_manifest)
        or cached_metadata["bundle_sha256"] != file_sha256(teacher_path)
        or cached_metadata["preprocess"] != checkpoint["preprocess"]
    ):
        raise ValueError("Parent feature cache identity differs")
    base, added, val = fixed_groups(parent, rows, labels, 500)
    old_val, new_val = val[val < len(parent)], val[val >= len(parent)]
    selected = np.concatenate([base, added, val])
    capture = {
        int(row["manifest_index"]): row["capture_guard"]
        for row in read_manifest(admission / "admission-index.csv")
    }
    protected = [
        artifacts / name for name in ["plantwild-evaluation.csv", "cds-reserved.csv"]
    ]
    inputs = [
        manifest,
        parent_path,
        teacher_path,
        teacher_path.with_suffix(".probabilities.npy"),
        cache_manifest,
        cache_path,
        cache_path.with_suffix(".json"),
        admission / "admission.json",
        admission / "admission-index.csv",
        admission / "admission-protocol.json",
        admission / "visual-decisions.json",
        artifacts / "potato-capture-discovery/intake/candidates.csv",
        Path(__file__),
        artifacts / "fixed-replay-scaled/campaign-analysis.json",
        *[
            ROOT / "cropcare/src/cropcare" / name
            for name in [
                "admission.py",
                "field_comparison.py",
                "balancing.py",
                "models.py",
                "data.py",
                "representation.py",
                "training.py",
                "adaptation.py",
                "retention_audit.py",
                "encoder_probe.py",
            ]
        ],
    ]
    identity = {
        "recipe": "capture-balanced-potato-frozen-head-v1",
        "inputs": {str(p): file_sha256(p) for p in inputs},
        "protected": {str(p): manifest_digest(p) for p in protected},
        "base": base.tolist(),
        "added": added.tolist(),
        "val": val.tolist(),
        "C": 10.0,
        "alpha": 0.25,
        "seed": 42,
        "encoder_frozen": True,
        "policy": POLICY,
        "hypothesis": "Reviewed potato data with equal capture-day weight improves new-day development predictions without old-condition regressions.",
        "rejected_premise": "Repeated encoder fine-tuning of the old replay control could pass weak-disease safeguards. Historical census rejected all16 nonzero fixed-update controls.",
        "selection": "Fixed C and alpha before any new validation inference. Compare both heads and original teacher; no automatic promotion.",
    }
    protocol = output / "protocol.json"
    if protocol.exists() and json.loads(protocol.read_text()) != identity:
        raise ValueError("Study identity changed; preserve the original experiment")
    save_json(identity, protocol)

    def unchanged():
        if any(
            file_sha256(path) != digest for path, digest in identity["inputs"].items()
        ) or any(
            manifest_digest(path) != digest
            for path, digest in identity["protected"].items()
        ):
            raise ValueError("Frozen study input changed")
        candidates = {
            row["path"]: row["file_sha256"]
            for row in read_manifest(
                artifacts / "potato-capture-discovery/intake/candidates.csv"
            )
        }
        if any(
            file_sha256(rows[i]["path"]) != candidates[rows[i]["path"]]
            for i in np.concatenate([added, new_val])
        ):
            raise ValueError("New development photograph changed")

    unchanged()

    if (output / "comparison.json").exists():
        saved = json.loads((output / "comparison.json").read_text())
        if saved.get("state") == "complete":
            for path, digest in saved["artifact_hashes"].items():
                if file_sha256(output / path) != digest:
                    raise ValueError("Completed study output changed")
            progress("complete", reused_completed_study=True)
            return
    progress("preparing_frozen_features", new_groups=len(added) + len(new_val))
    feature_identity = {
        "manifest": manifest_digest(manifest),
        "bundle_sha256": file_sha256(teacher_path),
        "preprocess": checkpoint["preprocess"],
        "indices": selected.tolist(),
    }
    key = hashlib.sha256(
        json.dumps(feature_identity, sort_keys=True).encode()
    ).hexdigest()[:16]
    features = output / f"fixed-features-{key}.npy"
    if not features.exists():
        save_json(feature_identity, features.with_suffix(".json"))
        raw = np.lib.format.open_memmap(
            features, mode="w+", dtype="float32", shape=(len(rows), 768)
        )
        raw[:] = np.nan
        old = np.load(cache_path, mmap_mode="r")
        reused = np.concatenate([base, old_val])
        if not np.isfinite(old[reused]).all():
            raise ValueError("Missing parent features")
        raw[reused] = old[reused]
        raw.flush()
        del raw
    features = frozen_features(manifest, teacher_path, output, selected, batch_size=4)
    raw = np.load(features, mmap_mode="r")
    nonselected = np.setdiff1d(np.arange(len(rows)), selected)
    if not np.isnan(raw[nonselected]).all():
        raise ValueError("Nonselected or protected features must remain missing")
    descriptor = lambda indices: descriptor_features(
        torch.from_numpy(np.array(raw[indices])), checkpoint["descriptor"]
    ).numpy()
    train = np.concatenate([base, added])
    x, xv = descriptor(train), descriptor(val)
    truth = np.array([labels.index(rows[i]["label"]) for i in train])
    teacher_weight = checkpoint["state_dict"]["head.weight"].numpy()
    teacher_bias = checkpoint["state_dict"]["head.bias"].numpy()
    reference = probabilities(xv, teacher_weight, teacher_bias)
    expected = np.load(teacher_path.with_suffix(".probabilities.npy"), mmap_mode="r")[
        old_val
    ]
    parity = float(np.abs(reference[val < len(parent)] - expected).max())
    if parity > 0.0001:
        raise ValueError("Teacher cache initialization parity failed")
    values, models, weights_audit = {"teacher": reference}, {}, {}
    for name, alpha in [("old_only", 0.0), ("potato_added", 0.25)]:
        progress("fitting", arm=name)
        weights, audit = capture_balanced_weights(rows, base, added, capture, alpha)
        used = weights > 0
        with threadpool_limits(limits=4):
            head = LogisticRegression(C=10.0, max_iter=1000, random_state=42).fit(
                x[used], truth[used], sample_weight=weights[used]
            )
            prediction = head.predict_proba(xv).astype("float32")
        if np.max(head.n_iter_) >= head.max_iter or not np.array_equal(
            head.classes_, np.arange(len(labels))
        ):
            raise ValueError("Head failed to converge or lost a class")
        path = output / f"{name}.head.npz"
        np.savez(
            path, weight=head.coef_, bias=head.intercept_, labels=np.asarray(labels)
        )
        with np.load(path) as saved:
            restored = probabilities(xv, saved["weight"], saved["bias"])
        difference = float(np.abs(restored - prediction).max())
        if difference > 0.00001:
            raise ValueError("Saved-head reconstruction parity failed")
        models[name] = {"weight": head.coef_, "bias": head.intercept_}
        values[name] = prediction
        weights_audit[name] = {
            "classes": audit,
            "iterations": head.n_iter_.tolist(),
            "saved_head_parity": difference,
        }
    progress("evaluating")
    cohorts = {
        name: cohort_metrics(rows, val, p, labels, len(parent))
        for name, p in values.items()
    }
    healthy = np.array([rows[i]["label"].endswith("___healthy") for i in val])
    masks = {
        "old_field": np.array(
            [i < len(parent) and rows[i]["source"] != "plantvillage" for i in val]
        ),
        "new_collection": val >= len(parent),
        "new_healthy": (val >= len(parent)) & healthy,
        "new_diseased": (val >= len(parent)) & ~healthy,
        "old_healthy": (val < len(parent))
        & healthy
        & np.array([rows[i]["source"] != "plantvillage" for i in val]),
        "old_diseased": (val < len(parent))
        & ~healthy
        & np.array([rows[i]["source"] != "plantvillage" for i in val]),
    }
    yv = np.array([labels.index(rows[i]["label"]) for i in val])
    fixed_threshold_metrics = {
        name: {
            cohort: summarize(p[mask], yv[mask], labels, checkpoint["threshold"])
            for cohort, mask in masks.items()
        }
        for name, p in values.items()
    }
    checks = {
        name: {
            "against_teacher": selection_checks(cohorts[name], cohorts["teacher"]),
            "against_old_only": selection_checks(cohorts[name], cohorts["old_only"]),
        }
        for name in models
    }
    full = {}
    for name, p in values.items():
        array = np.full((len(rows), len(labels)), np.nan, dtype="float32")
        array[val] = p
        np.save(output / f"{name}.probabilities.npy", array)
        full[name] = array
    paired = {}
    for baseline in ["teacher", "old_only"]:
        paired[baseline] = {
            "old_field": compare_predictions(
                rows,
                val[masks["old_field"]],
                full[baseline],
                full["potato_added"],
                labels,
            ),
            "new_capture_cluster": cluster_paired_change(
                yv[masks["new_collection"]],
                values[baseline][masks["new_collection"]].argmax(1),
                values["potato_added"][masks["new_collection"]].argmax(1),
                [capture[int(i)] for i in new_val],
                len(labels),
            ),
        }
    progress("real_image_export_verification")
    probe = Predictor(teacher_path)
    fingerprint = encoder_fingerprint(probe.model.encoder)
    probe_indices = [
        int(next(i for i in new_val if rows[i]["label"] == label))
        for label in sorted({rows[i]["label"] for i in new_val})
    ]
    probe_indices += [
        int(old_val[0]),
        int(old_val[len(old_val) // 2]),
        int(old_val[-1]),
    ]
    fresh = infer(
        probe.model,
        rows,
        probe_indices,
        checkpoint["preprocess"],
        2,
        "cpu",
        features=True,
    )
    fresh_x = descriptor_features(
        torch.from_numpy(fresh), checkpoint["descriptor"]
    ).numpy()
    positions = {int(i): j for j, i in enumerate(val)}
    export_parity = {}
    for name, model in {
        "teacher": {"weight": teacher_weight, "bias": teacher_bias},
        **models,
    }.items():
        actual = probabilities(fresh_x, model["weight"], model["bias"])
        delta = float(
            np.abs(actual - values[name][[positions[i] for i in probe_indices]]).max()
        )
        if delta > 0.0001:
            raise ValueError("Real-image inference parity failed")
        export_parity[name] = {
            "real_images": len(probe_indices),
            "max_probability_difference": delta,
            "pass": True,
        }
    if encoder_fingerprint(probe.model.encoder) != fingerprint:
        raise ValueError("Frozen encoder changed")
    errors = [
        {
            "manifest_index": int(i),
            "truth": rows[i]["label"],
            "capture_guard": capture[int(i)],
            **{name: labels[p[j].argmax()] for name, p in values.items()},
        }
        for j, i in enumerate(val)
        if i >= len(parent) and any(p[j].argmax() != yv[j] for p in values.values())
    ]
    if errors:
        write_csv(output / "new-validation-errors.csv", errors)
    unchanged()
    names = [
        features.name,
        features.with_suffix(".json").name,
        *[f"{name}.probabilities.npy" for name in values],
        *[f"{name}.head.npz" for name in models],
    ]
    report = {
        "state": "complete",
        "protocol": identity,
        "training_groups": len(base),
        "new_training_groups": len(added),
        "new_validation_groups": len(new_val),
        "cohorts": cohorts,
        "fixed_teacher_threshold": checkpoint["threshold"],
        "fixed_threshold_metrics": fixed_threshold_metrics,
        "checks": checks,
        "paired_against": paired,
        "weights": weights_audit,
        "initial_teacher_parity": parity,
        "real_image_export_parity": export_parity,
        "frozen_encoder_fingerprint": fingerprint,
        "nonselected_features_and_nonvalidation_predictions_nan": True,
        "candidate_promoted": False,
        "protected_photographs_opened": 0,
        "development_candidate": all(
            check["pass"] for check in checks["potato_added"].values()
        )
        and paired["old_only"]["new_capture_cluster"]["macro_f1"][
            "paired_change_95_interval"
        ][0]
        > 0,
        "artifact_hashes": {name: file_sha256(output / name) for name in names},
        "limitations": "Publisher-labelled research development cohort with one AI QC pass, not independent pathology or northern India/farm validation. Deterministic convex fits do not need repeated identical seeds; stochastic fine-tuning would need three-seed matched controls. No protected regression evaluation or promotion.",
    }
    save_json(report, output / "comparison.json")
    progress("complete", development_candidate=report["development_candidate"])
    print(
        json.dumps(
            {
                name: {
                    "old_field_macro_f1": cohorts[name]["old_field"]["macro_f1"],
                    "new_accuracy": cohorts[name]["new_collection"]["accuracy"],
                    "new_macro_f1": cohorts[name]["new_collection"]["macro_f1"],
                }
                for name in values
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
