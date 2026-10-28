"""Verify real saved data, heads, prediction arrays and rejection decisions."""

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "cropcare/src"))
from cropcare.adaptation import save_json
from cropcare.balancing import cohort_metrics, fixed_groups, selection_checks
from cropcare.external import file_sha256
from cropcare.models import descriptor_features
from run_potato_comparison import probabilities

from cropcare.data import check_manifest, manifest_digest, read_manifest


def main():
    artifacts = ROOT / "cropcare/artifacts"
    output = artifacts / "potato-frozen-comparison"
    report = json.loads((output / "comparison.json").read_text())
    identity = json.loads((output / "protocol.json").read_text())
    if report["state"] != "complete" or report["protocol"] != identity:
        raise ValueError("Use a completed matching comparison")
    for path, digest in identity["inputs"].items():
        if file_sha256(path) != digest:
            raise ValueError("Frozen comparison input changed")
    for path, digest in identity["protected"].items():
        if manifest_digest(path) != digest:
            raise ValueError("Protected manifest changed")
    for name, digest in report["artifact_hashes"].items():
        if file_sha256(output / name) != digest:
            raise ValueError("Saved comparison artifact changed")
    manifest = artifacts / "potato-admission/research-training.csv"
    rows, parent = (
        read_manifest(manifest),
        read_manifest(artifacts / "disease-training.csv"),
    )
    check_manifest(manifest)
    if rows[: len(parent)] != parent:
        raise ValueError("Original parent rows changed")
    teacher = torch.load(
        artifacts / "adaptation-pilot/confirmation/adapt-dino-9c84e9d6d28c.pt",
        map_location="cpu",
        weights_only=True,
    )
    labels = teacher["labels"]
    base, added, val = fixed_groups(parent, rows, labels, 500)
    if any(
        indices.tolist() != identity[key]
        for indices, key in [(base, "base"), (added, "added"), (val, "val")]
    ):
        raise ValueError("Selected groups changed")
    feature_name = next(
        name
        for name in report["artifact_hashes"]
        if name.startswith("fixed-features-") and name.endswith(".npy")
    )
    raw = np.load(output / feature_name, mmap_mode="r")
    selected = np.concatenate([base, added, val])
    if (
        not np.isfinite(raw[selected]).all()
        or not np.isnan(raw[np.setdiff1d(np.arange(len(rows)), selected)]).all()
    ):
        raise ValueError("Selected features missing or nonselected features populated")
    x = descriptor_features(
        torch.from_numpy(np.array(raw[val])), teacher["descriptor"]
    ).numpy()
    cohorts, prediction_parity = {}, {}
    for name in ["teacher", "old_only", "potato_added"]:
        saved = np.load(output / f"{name}.probabilities.npy", mmap_mode="r")
        nonval = np.setdiff1d(np.arange(len(rows)), val)
        if not np.isnan(saved[nonval]).all() or not np.isfinite(saved[val]).all():
            raise ValueError(
                "Protected/training predictions populated or validation incomplete"
            )
        if not np.allclose(saved[val].sum(1), 1, atol=0.00001) or saved[val].min() < 0:
            raise ValueError("Invalid probability rows")
        if name == "teacher":
            weight, bias = (
                teacher["state_dict"]["head.weight"].numpy(),
                teacher["state_dict"]["head.bias"].numpy(),
            )
        else:
            with np.load(output / f"{name}.head.npz") as head:
                if head["labels"].tolist() != labels:
                    raise ValueError("Exported head class order differs")
                weight, bias = head["weight"], head["bias"]
        reconstructed = probabilities(x, weight, bias)
        delta = float(np.abs(saved[val] - reconstructed).max())
        if delta > 0.00001:
            raise ValueError("Saved-head all-validation parity failed")
        prediction_parity[name] = delta
        cohorts[name] = cohort_metrics(rows, val, saved[val], labels, len(parent))
        if cohorts[name] != report["cohorts"][name]:
            raise ValueError("Saved metrics differ from actual prediction arrays")
    for name in ["old_only", "potato_added"]:
        checks = {
            "against_teacher": selection_checks(cohorts[name], cohorts["teacher"]),
            "against_old_only": selection_checks(cohorts[name], cohorts["old_only"]),
        }
        if checks != report["checks"][name]:
            raise ValueError("Model rejection decisions differ")
    photos = read_manifest(artifacts / "potato-capture-discovery/intake/candidates.csv")
    for row in photos:
        if file_sha256(row["path"]) != row["file_sha256"]:
            raise ValueError("Reviewed source photo changed")
    result = {
        "verified": True,
        "original_parent_rows_unchanged": len(parent),
        "source_image_bytes_checked": len(photos),
        "new_training_groups": len(added),
        "validation_groups": len(val),
        "new_validation_groups": int(sum(val >= len(parent))),
        "all_validation_head_parity": prediction_parity,
        "nonvalidation_predictions_and_nonselected_features_nan": True,
        "actual_parent_checks": report["checks"]["potato_added"],
        "candidate_promoted": False,
        "protected_photographs_opened": 0,
        "teacher_and_protected_hashes_unchanged": True,
        "source_report_sha256": file_sha256(output / "comparison.json"),
    }
    save_json(result, output / "verification.json")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
