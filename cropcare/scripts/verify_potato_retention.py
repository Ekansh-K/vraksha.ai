"""Reconstruct the retained adapter and its gates from actual frozen artifacts."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "cropcare/src"))
from cropcare.adaptation import save_json
from cropcare.balancing import cohort_metrics, selection_checks
from cropcare.external import file_sha256
from cropcare.models import descriptor_features
from cropcare.potato_adapter import potato_indices, retained_probabilities

from cropcare.data import read_manifest


def main():
    artifacts = ROOT / "cropcare/artifacts"
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--study",
        choices=["potato-retained-comparison", "potato-conditional-comparison"],
        default="potato-retained-comparison",
    )
    output = artifacts / parser.parse_args().study
    report = json.loads((output / "comparison.json").read_text())
    protocol = json.loads((output / "protocol.json").read_text())
    if report["state"] != "complete" or report["protocol"] != protocol:
        raise ValueError("Require completed matching study")
    for path, digest in protocol["inputs"].items():
        if file_sha256(path) != digest:
            raise ValueError(f"Frozen input changed: {path}")
    for name, digest in report["artifact_hashes"].items():
        if file_sha256(output / name) != digest:
            raise ValueError(f"Output changed: {name}")
    parent = read_manifest(artifacts / "disease-training.csv")
    rows = read_manifest(artifacts / "potato-admission/research-training.csv")
    if rows[: len(parent)] != parent:
        raise ValueError("Original parent changed")
    source = read_manifest(artifacts / "potato-capture-discovery/intake/candidates.csv")
    if any(file_sha256(row["path"]) != row["file_sha256"] for row in source):
        raise ValueError("Reviewed source bytes changed")
    val = np.array(protocol["val"])
    if any(
        rows[i]["split"] != "train" for i in protocol["base"] + protocol["added"]
    ) or any(rows[i]["split"] != "val" for i in val):
        raise ValueError("Training/validation roles changed")
    teacher_path = (
        artifacts / "adaptation-pilot/confirmation/adapt-dino-9c84e9d6d28c.pt"
    )
    teacher = torch.load(teacher_path, map_location="cpu", weights_only=True)
    labels = teacher["labels"]
    feature_path = next(
        Path(path)
        for path in protocol["inputs"]
        if "/potato-frozen-comparison/fixed-features-" in path and path.endswith(".npy")
    )
    raw = np.load(feature_path, mmap_mode="r")
    selected = np.array(protocol["base"] + protocol["added"] + protocol["val"])
    if (
        not np.isfinite(raw[selected]).all()
        or not np.isnan(raw[np.setdiff1d(np.arange(len(rows)), selected)]).all()
    ):
        raise ValueError("Selected feature roles invalid")
    features = descriptor_features(
        torch.from_numpy(np.array(raw[val])), teacher["descriptor"]
    ).numpy()
    w, b = (
        teacher["state_dict"]["head.weight"].numpy(),
        teacher["state_dict"]["head.bias"].numpy(),
    )
    reference, _ = retained_probabilities(
        features, w, b, np.zeros((3, features.shape[1] + 1)), labels
    )
    nonpotato = ~np.isin(reference.argmax(1), potato_indices(labels))
    nonval = np.setdiff1d(np.arange(len(rows)), val)
    cohorts, parity, routes = {}, {}, {}
    model_names = ["teacher", *report["routing"]]
    for name in model_names:
        saved = np.load(output / f"{name}.probabilities.npy", mmap_mode="r")
        if not np.isfinite(saved[val]).all() or not np.isnan(saved[nonval]).all():
            raise ValueError("Predictions outside validation or incomplete validation")
        if name == "teacher":
            actual = reference
        else:
            with np.load(output / f"{name}.residual.npz") as head:
                if (
                    head["labels"].tolist() != labels
                    or str(head["teacher_sha256"]) != file_sha256(teacher_path)
                    or str(head["recipe"]) != protocol["recipe"]
                ):
                    raise ValueError("Adapter teacher/label/routing identity differs")
                if name == "old_only" and np.any(head["residual"]):
                    raise ValueError("Old-only residual should be exactly zero")
                actual, routes[name] = retained_probabilities(
                    features, w, b, head["residual"], labels
                )
        parity[name] = float(np.abs(actual - saved[val]).max())
        if (
            parity[name] != 0
            or not np.allclose(saved[val].sum(1), 1)
            or not np.array_equal(saved[val][nonpotato], reference[nonpotato])
        ):
            raise ValueError("Saved reconstruction or nonpotato invariance failed")
        changed = actual.argmax(1) != reference.argmax(1)
        if np.any(
            changed & (~np.isin(actual.argmax(1), potato_indices(labels)) | nonpotato)
        ):
            raise ValueError("A changed decision crossed crops")
        cohorts[name] = cohort_metrics(rows, val, actual, labels, len(parent))
    if cohorts != report["cohorts"] or routes != report["routing"]:
        raise ValueError("Reported metrics/routing differ from saved inference")
    for name in report["routing"]:
        checks = {
            "against_teacher": selection_checks(cohorts[name], cohorts["teacher"]),
            "against_old_only": selection_checks(cohorts[name], cohorts["old_only"]),
        }
        if checks != report["checks"][name]:
            raise ValueError("Saved rejection checks differ")
    result = {
        "verified": True,
        "all_validation_export_parity": parity,
        "nonpotato_teacher_rows_exactly_preserved": int(nonpotato.sum()),
        "zero_residual_control_equals_teacher": True,
        "parent_rows_unchanged": len(parent),
        "source_image_byte_hashes_verified": len(source),
        "nonvalidation_predictions_and_nonselected_features_nan": True,
        "teacher_and_protected_hashes_unchanged": True,
        "protected_photographs_opened": 0,
        "candidate_promoted": False,
        "actual_candidate_checks": report["checks"]["potato_added"],
        "comparison_sha256": file_sha256(output / "comparison.json"),
    }
    save_json(result, output / "verification.json")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
