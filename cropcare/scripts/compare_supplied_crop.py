"""Freeze and run a matched supplied-crop diagnostic, without training or test access."""

import argparse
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
from cropcare.catalog import CATALOG
from cropcare.crop_conditioning import supplied_crop_probabilities
from cropcare.external import file_sha256
from cropcare.field_comparison import cluster_paired_change
from cropcare.models import Predictor, descriptor_features
from cropcare.potato_adapter import retained_probabilities
from cropcare.retention_audit import compare_predictions, verify_prediction_cache
from cropcare.training import summarize

from cropcare.data import read_manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    artifacts = ROOT / "cropcare/artifacts"
    prior_dir = artifacts / "potato-conditional-comparison"
    output = artifacts / "supplied-crop-diagnostic"
    output.mkdir(exist_ok=True)
    lock = (output / "worker.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    prior = json.loads((prior_dir / "comparison.json").read_text())
    if not json.loads((prior_dir / "verification.json").read_text())["verified"]:
        raise ValueError("Verify the retained parent comparison first")
    inputs = dict(prior["protocol"]["inputs"])
    paths = [
        Path(__file__),
        ROOT / "cropcare/src/cropcare/crop_conditioning.py",
        ROOT / "cropcare/src/cropcare/catalog.py",
        prior_dir / "comparison.json",
        prior_dir / "verification.json",
        prior_dir / "potato_added.residual.npz",
        prior_dir / "teacher.probabilities.npy",
        prior_dir / "potato_added.probabilities.npy",
    ]
    inputs.update({str(p): file_sha256(p) for p in paths})
    identity = {
        "recipe": "supplied-crop-diagnostic-v1",
        "inputs": inputs,
        "validation_indices": prior["protocol"]["val"],
        "arms": [
            "automatic_teacher",
            "automatic_retained",
            "supplied_teacher",
            "supplied_potato",
        ],
        "crop_input": "Oracle diagnostic: correct crop taken from development manifest metadata. No real farmer-supplied crop observations exist. This is not operational or independent field performance.",
        "question": "Separate the benefit of a supplied crop from the contribution of the existing conditional potato residual under the same supplied-crop input.",
        "weights": "Reuse verified teacher and fixed conditional residual; no fit, parameter sweep or checkpoint selection.",
        "mask": "Stable softmax over the supplied crop's conditions using original logits; potato residual only for explicit potato hints. None returns the exact joint teacher.",
        "comparisons": {
            "crop_information": ["automatic_teacher", "supplied_teacher"],
            "matched_potato_residual": ["supplied_teacher", "supplied_potato"],
            "combined_change": ["automatic_retained", "supplied_potato"],
        },
        "checks": "Keep existing parent checks against automatic and matching supplied-crop teacher. Report all failures. Non-potato supplied-crop rows must equal the matching supplied-crop teacher exactly.",
        "acceptance": "Unchanged teacher threshold 1.01; no calibration or threshold selection. Conditional scores are not diagnosis probabilities.",
        "uncertainty": "Paired development-group bootstrap on original field; whole-capture-component bootstrap on added potato validation. Repeatedly inspected data; no selection-adjusted or farm-level claim.",
        "promotion": "Never automatic. No new protected-cohort inference. Wrong supplied crops are not validated by this conditioning operation.",
    }
    protocol_path = output / "protocol.json"
    if protocol_path.exists() and json.loads(protocol_path.read_text()) != identity:
        raise ValueError("Frozen study identity changed")
    save_json(identity, protocol_path)

    def unchanged():
        for path, digest in inputs.items():
            if file_sha256(path) != digest:
                raise ValueError(f"Pinned input changed: {path}")

    unchanged()
    if args.prepare_only:
        print(
            json.dumps(
                {"protocol": str(protocol_path), "state": "frozen_before_inference"}
            )
        )
        return
    if (output / "comparison.json").exists():
        report = json.loads((output / "comparison.json").read_text())
        for name, digest in report["artifact_hashes"].items():
            if file_sha256(output / name) != digest:
                raise ValueError("Completed artifact changed")
        print(json.dumps({"state": "complete", "reused": True}))
        return

    def progress(stage):
        save_json(
            {"stage": stage, "pid": os.getpid(), "updated_unix": time.time()},
            output / "progress.json",
        )

    progress("reconstructing_validation")
    rows = read_manifest(artifacts / "potato-admission/research-training.csv")
    parent = read_manifest(artifacts / "disease-training.csv")
    if rows[: len(parent)] != parent:
        raise ValueError("Original rows changed")
    val = np.array(identity["validation_indices"], dtype=int)
    train = np.array(prior["protocol"]["base"] + prior["protocol"]["added"], dtype=int)
    if (
        any(rows[i]["split"] != "val" for i in val)
        or any(rows[i]["split"] != "train" for i in train)
        or {rows[i]["group"] for i in train} & {rows[i]["group"] for i in val}
    ):
        raise ValueError("Development roles or duplicate groups overlap")
    teacher_path = (
        artifacts / "adaptation-pilot/confirmation/adapt-dino-9c84e9d6d28c.pt"
    )
    teacher = torch.load(teacher_path, map_location="cpu", weights_only=True)
    if teacher["threshold"] != 1.01:
        raise ValueError("Saved acceptance policy changed")
    labels = teacher["labels"]
    crops = [rows[i]["crop"] for i in val]
    if any(CATALOG[rows[i]["label"]]["crop"] != crop for i, crop in zip(val, crops)):
        raise ValueError("Manifest crop disagrees with catalog")
    feature_path = next(
        Path(p)
        for p in inputs
        if "/potato-frozen-comparison/fixed-features-" in p and p.endswith(".npy")
    )
    raw = np.load(feature_path, mmap_mode="r")
    features = descriptor_features(
        torch.from_numpy(np.array(raw[val])), teacher["descriptor"]
    ).numpy()
    weight, bias = (
        teacher["state_dict"][name].numpy() for name in ["head.weight", "head.bias"]
    )
    with np.load(prior_dir / "potato_added.residual.npz") as bundle:
        if bundle["labels"].tolist() != labels or str(
            bundle["teacher_sha256"]
        ) != file_sha256(teacher_path):
            raise ValueError("Residual references a different teacher")
        residual = bundle["residual"]
    for name, correction in [
        ("supplied_teacher", np.zeros_like(residual)),
        ("supplied_potato", residual),
    ]:
        np.savez(
            output / f"{name}.head.npz",
            weight=weight,
            bias=bias,
            residual=correction,
            labels=np.asarray(labels),
            teacher_sha256=file_sha256(teacher_path),
            recipe=identity["recipe"],
        )
    probabilities, full = {}, {}
    for name in identity["arms"]:
        if name.startswith("automatic"):
            filename = "teacher" if name == "automatic_teacher" else "potato_added"
            probabilities[name] = np.array(
                verify_prediction_cache(
                    prior_dir / f"{filename}.probabilities.npy", rows, val, labels
                )[val]
            )
        else:
            with np.load(output / f"{name}.head.npz") as bundle:
                probabilities[name] = supplied_crop_probabilities(
                    features,
                    bundle["weight"],
                    bundle["bias"],
                    bundle["labels"].tolist(),
                    crops,
                    bundle["residual"],
                )
        full[name] = np.full((len(rows), len(labels)), np.nan, dtype="float32")
        full[name][val] = probabilities[name]
        np.save(output / f"{name}.probabilities.npy", full[name])
    missing = supplied_crop_probabilities(
        features, weight, bias, labels, [None] * len(val), residual
    )
    if not np.array_equal(missing, probabilities["automatic_teacher"]):
        raise ValueError("Missing crop must exactly retain teacher probabilities")
    nonpotato = np.array([crop != "potato" for crop in crops])
    if not np.array_equal(
        probabilities["supplied_potato"][nonpotato],
        probabilities["supplied_teacher"][nonpotato],
    ):
        raise ValueError("Potato correction changed another supplied crop")
    reconstructed, _ = retained_probabilities(features, weight, bias, residual, labels)
    if not np.array_equal(reconstructed, probabilities["automatic_retained"]):
        raise ValueError("Retained parent reconstruction differs")
    cohorts = {
        name: cohort_metrics(rows, val, p, labels, len(parent))
        for name, p in probabilities.items()
    }
    old_field = np.array(
        [i < len(parent) and rows[i]["source"] != "plantvillage" for i in val]
    )
    new = val >= len(parent)
    healthy = np.array([rows[i]["label"].endswith("___healthy") for i in val])
    masks = {
        "old_field": old_field,
        "old_healthy": old_field & healthy,
        "old_diseased": old_field & ~healthy,
        "new_collection": new,
        "new_healthy": new & healthy,
        "new_diseased": new & ~healthy,
        "old_potato": old_field & ~nonpotato,
    }
    truth = np.array([labels.index(rows[i]["label"]) for i in val])
    split_metrics = {
        name: {
            key: summarize(p[mask], truth[mask], labels, 1.01)
            for key, mask in masks.items()
        }
        for name, p in probabilities.items()
    }
    capture = {
        int(row["manifest_index"]): row["capture_guard"]
        for row in read_manifest(artifacts / "potato-admission/admission-index.csv")
    }
    pairs = {}
    for question, (before, after) in identity["comparisons"].items():
        pairs[question] = {
            "old_field": compare_predictions(
                rows, val[old_field], full[before], full[after], labels
            ),
            "new_capture_cluster": cluster_paired_change(
                truth[new],
                probabilities[before][new].argmax(1),
                probabilities[after][new].argmax(1),
                [capture[int(i)] for i in val[new]],
                len(labels),
            ),
        }
    checks = {
        name: {
            reference: selection_checks(cohorts[name], cohorts[reference])
            for reference in ["automatic_teacher", "supplied_teacher"]
        }
        for name in ["supplied_teacher", "supplied_potato"]
    }
    write_csv(
        output / "condition-recalls.csv",
        [
            {
                "cohort": cohort,
                "condition": label,
                **{
                    f"{name}_{key}": cohorts[name][cohort]["per_class"][label][key]
                    for name in probabilities
                    for key in ["recall", "support"]
                },
            }
            for cohort in ["old_field", "new_collection"]
            for label in labels
        ],
    )
    write_csv(
        output / "crop-inputs.csv",
        [
            {
                "manifest_index": int(i),
                "group": rows[i]["group"],
                "supplied_crop": crops[j],
                "input_origin": "manifest_oracle_development_diagnostic",
            }
            for j, i in enumerate(val)
        ],
    )
    write_csv(
        output / "changed-decisions.csv",
        [
            {
                "manifest_index": int(i),
                "source": rows[i]["source"],
                "truth": rows[i]["label"],
                "supplied_crop": crops[j],
                **{name: labels[p[j].argmax()] for name, p in probabilities.items()},
            }
            for j, i in enumerate(val)
            if len({p[j].argmax() for p in probabilities.values()}) > 1
        ],
    )
    progress("real_image_parity")
    probes = [
        int(next(i for i in val[new] if rows[i]["label"] == label))
        for label in labels
        if label.startswith("Potato___")
    ]
    for crop in ["tomato", "maize", "pepper"]:
        probes.append(int(next(i for i in val[old_field] if rows[i]["crop"] == crop)))
    predictor = Predictor(teacher_path)
    fresh_raw = infer(
        predictor.model, rows, probes, teacher["preprocess"], 2, "cpu", features=True
    )
    fresh = descriptor_features(
        torch.from_numpy(fresh_raw), teacher["descriptor"]
    ).numpy()
    positions = [int(np.flatnonzero(val == i)[0]) for i in probes]
    parity = {}
    for name in ["supplied_teacher", "supplied_potato"]:
        with np.load(output / f"{name}.head.npz") as bundle:
            actual = supplied_crop_probabilities(
                fresh,
                bundle["weight"],
                bundle["bias"],
                labels,
                [rows[i]["crop"] for i in probes],
                bundle["residual"],
            )
        delta = float(np.abs(actual - probabilities[name][positions]).max())
        if delta > 0.0001:
            raise ValueError("Fresh image export parity failed")
        parity[name] = {
            "images": len(probes),
            "max_probability_difference": delta,
            "pass": True,
        }
    unchanged()
    names = (
        [f"{name}.probabilities.npy" for name in probabilities]
        + [f"{name}.head.npz" for name in ["supplied_teacher", "supplied_potato"]]
        + ["condition-recalls.csv", "crop-inputs.csv", "changed-decisions.csv"]
    )
    report = {
        "state": "complete",
        "protocol": identity,
        "cohorts": cohorts,
        "healthy_diseased_and_potato": split_metrics,
        "paired_comparisons": pairs,
        "checks": checks,
        "real_image_export_parity": parity,
        "missing_crop_exact_teacher_parity": True,
        "nonpotato_supplied_rows_unchanged_by_residual": int(nonpotato.sum()),
        "fixed_threshold": 1.01,
        "acceptance_coverage": 0.0,
        "candidate_promoted": False,
        "new_fits": 0,
        "protected_photographs_opened": 0,
        "data_admitted": 0,
        "artifact_hashes": {name: file_sha256(output / name) for name in names},
        "interpretation": "Optimistic crop-information diagnostic on inspected development data. Model scores cannot validate crop input, unsupported diseases or acceptance. Compare the residual to its matching supplied-crop teacher; joint-input scores are contextual comparisons. No result establishes independent farm performance or justifies promotion.",
    }
    save_json(report, output / "comparison.json")
    progress("complete")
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
                    for name in probabilities
                },
                "checks": checks,
                "real_image_parity": parity,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
