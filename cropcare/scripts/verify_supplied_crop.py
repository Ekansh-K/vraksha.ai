"""Reconstruct supplied-crop predictions and paired checks from frozen real artifacts."""

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "cropcare/src"))
from cropcare.adaptation import infer, save_json
from cropcare.balancing import cohort_metrics, selection_checks
from cropcare.catalog import CATALOG
from cropcare.crop_conditioning import supplied_crop_probabilities
from cropcare.external import file_sha256
from cropcare.field_comparison import cluster_paired_change
from cropcare.models import Predictor, descriptor_features
from cropcare.retention_audit import compare_predictions, verify_prediction_cache
from cropcare.training import summarize

from cropcare.data import read_manifest


def main():
    artifacts = ROOT / "cropcare/artifacts"
    output = artifacts / "supplied-crop-diagnostic"
    report_path = output / "comparison.json"
    report = json.loads(report_path.read_text())
    protocol = json.loads((output / "protocol.json").read_text())
    if report["state"] != "complete" or report["protocol"] != protocol:
        raise ValueError("Require a complete matching study")
    for path, digest in protocol["inputs"].items():
        if file_sha256(path) != digest:
            raise ValueError(f"Frozen input changed: {path}")
    for name, digest in report["artifact_hashes"].items():
        if file_sha256(output / name) != digest:
            raise ValueError(f"Artifact changed: {name}")
    rows = read_manifest(artifacts / "potato-admission/research-training.csv")
    parent = read_manifest(artifacts / "disease-training.csv")
    if rows[: len(parent)] != parent:
        raise ValueError("Original parent changed")
    val = np.array(protocol["validation_indices"])
    crop_inputs = read_manifest(output / "crop-inputs.csv")
    if len(crop_inputs) != len(val) or any(
        int(entry["manifest_index"]) != i
        or entry["group"] != rows[i]["group"]
        or entry["supplied_crop"] != rows[i]["crop"]
        or entry["input_origin"] != "manifest_oracle_development_diagnostic"
        for entry, i in zip(crop_inputs, val)
    ):
        raise ValueError("Crop input origin differs")
    crops = [entry["supplied_crop"] for entry in crop_inputs]
    teacher_path = (
        artifacts / "adaptation-pilot/confirmation/adapt-dino-9c84e9d6d28c.pt"
    )
    teacher = torch.load(teacher_path, map_location="cpu", weights_only=True)
    labels = teacher["labels"]
    feature_path = next(
        Path(p)
        for p in protocol["inputs"]
        if "/potato-frozen-comparison/fixed-features-" in p and p.endswith(".npy")
    )
    raw = np.load(feature_path, mmap_mode="r")
    features = descriptor_features(
        torch.from_numpy(np.array(raw[val])), teacher["descriptor"]
    ).numpy()
    prior_dir = artifacts / "potato-conditional-comparison"
    full = {}
    parity = {}
    for name in protocol["arms"]:
        saved = verify_prediction_cache(
            output / f"{name}.probabilities.npy", rows, val, labels
        )
        if name.startswith("automatic"):
            previous = "teacher" if name == "automatic_teacher" else "potato_added"
            actual = np.load(
                prior_dir / f"{previous}.probabilities.npy", mmap_mode="r"
            )[val]
        else:
            with np.load(output / f"{name}.head.npz") as head:
                if (
                    head["labels"].tolist() != labels
                    or str(head["teacher_sha256"]) != file_sha256(teacher_path)
                    or str(head["recipe"]) != protocol["recipe"]
                    or not np.array_equal(
                        head["weight"], teacher["state_dict"]["head.weight"].numpy()
                    )
                    or not np.array_equal(
                        head["bias"], teacher["state_dict"]["head.bias"].numpy()
                    )
                ):
                    raise ValueError("Export teacher identity differs")
                if name == "supplied_teacher" and np.any(head["residual"]):
                    raise ValueError(
                        "Matching teacher control must have zero correction"
                    )
                actual = supplied_crop_probabilities(
                    features,
                    head["weight"],
                    head["bias"],
                    labels,
                    crops,
                    head["residual"],
                )
                missing = supplied_crop_probabilities(
                    features,
                    head["weight"],
                    head["bias"],
                    labels,
                    [None] * len(val),
                    head["residual"],
                )
            if not np.array_equal(missing, full["automatic_teacher"][val]):
                raise ValueError("Missing hints must retain the joint teacher")
            for j, crop in enumerate(crops):
                forbidden = [
                    k
                    for k, label in enumerate(labels)
                    if CATALOG[label]["crop"] != crop
                ]
                if np.any(actual[j, forbidden]):
                    raise ValueError(
                        "Conditional output includes another supplied crop"
                    )
        parity[name] = float(np.abs(actual - saved[val]).max())
        if parity[name] != 0 or not np.allclose(saved[val].sum(1), 1):
            raise ValueError("Saved inference reconstruction differs")
        full[name] = saved
    nonpotato = np.array([crop != "potato" for crop in crops])
    if not np.array_equal(
        full["supplied_potato"][val[nonpotato]],
        full["supplied_teacher"][val[nonpotato]],
    ):
        raise ValueError("Potato correction changed another supplied crop")
    cohorts = {
        name: cohort_metrics(rows, val, p[val], labels, len(parent))
        for name, p in full.items()
    }
    if cohorts != report["cohorts"]:
        raise ValueError("Reported metrics differ")
    checks = {
        name: {
            reference: selection_checks(cohorts[name], cohorts[reference])
            for reference in ["automatic_teacher", "supplied_teacher"]
        }
        for name in ["supplied_teacher", "supplied_potato"]
    }
    if checks != report["checks"]:
        raise ValueError("Reported gates differ")
    new = val >= len(parent)
    old_field = np.array(
        [i < len(parent) and rows[i]["source"] != "plantvillage" for i in val]
    )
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
    splits = {
        name: {
            key: summarize(p[val[mask]], truth[mask], labels, 1.01)
            for key, mask in masks.items()
        }
        for name, p in full.items()
    }
    if splits != report["healthy_diseased_and_potato"]:
        raise ValueError("Healthy/diseased report differs")
    capture = {
        int(row["manifest_index"]): row["capture_guard"]
        for row in read_manifest(artifacts / "potato-admission/admission-index.csv")
    }
    pairs = {}
    for question, (before, after) in protocol["comparisons"].items():
        pairs[question] = {
            "old_field": compare_predictions(
                rows, val[old_field], full[before], full[after], labels
            ),
            "new_capture_cluster": cluster_paired_change(
                truth[new],
                full[before][val[new]].argmax(1),
                full[after][val[new]].argmax(1),
                [capture[int(i)] for i in val[new]],
                len(labels),
            ),
        }
    if pairs != report["paired_comparisons"]:
        raise ValueError("Paired uncertainty reconstruction differs")
    probes = [
        int(next(i for i in val[new] if rows[i]["label"] == label))
        for label in labels
        if label.startswith("Potato___")
    ]
    probes += [
        int(next(i for i in val[old_field] if rows[i]["crop"] == crop))
        for crop in ["tomato", "maize", "pepper"]
    ]
    predictor = Predictor(teacher_path)
    fresh = descriptor_features(
        torch.from_numpy(
            infer(
                predictor.model,
                rows,
                probes,
                teacher["preprocess"],
                2,
                "cpu",
                features=True,
            )
        ),
        teacher["descriptor"],
    ).numpy()
    fresh_parity = {}
    for name in ["supplied_teacher", "supplied_potato"]:
        with np.load(output / f"{name}.head.npz") as head:
            actual = supplied_crop_probabilities(
                fresh,
                head["weight"],
                head["bias"],
                labels,
                [rows[i]["crop"] for i in probes],
                head["residual"],
            )
        fresh_parity[name] = float(np.abs(actual - full[name][probes]).max())
        if fresh_parity[name] > 0.0001:
            raise ValueError("Fresh CPU inference parity failed")
    if teacher["threshold"] != 1.01 or any(
        np.any(p[val].max(1) >= 1.01) for p in full.values()
    ):
        raise ValueError("Acceptance policy changed")
    result = {
        "verified": True,
        "comparison_sha256": file_sha256(report_path),
        "verifier_sha256": file_sha256(Path(__file__)),
        "all_validation_export_parity": parity,
        "fresh_cpu_image_parity": fresh_parity,
        "fresh_images": len(probes),
        "missing_crop_returns_exact_teacher": True,
        "nonpotato_rows_preserved_against_matching_control": int(nonpotato.sum()),
        "nonvalidation_predictions_nan": True,
        "metrics_gates_and_paired_intervals_reconstructed": True,
        "parent_teacher_protected_and_historical_code_hashes_unchanged": True,
        "protected_photographs_opened": 0,
        "candidate_promoted": False,
        "acceptance_coverage": 0.0,
        "input_is_metadata_oracle_not_farmer_observations": True,
    }
    save_json(result, output / "verification.json")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
