"""Verify real replay and leaf-diagnostic artifacts without interrupting training."""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "vriksha/src"))

from vriksha.adaptation import save_json
from vriksha.data import manifest_digest, read_manifest
from vriksha.external import file_sha256
from vriksha.retention_audit import verify_prediction_cache


def main():
    artifacts = ROOT / "cropcare/artifacts"
    output = artifacts / "fixed-replay-scaled"
    campaign = json.loads((output / "campaign.json").read_text())
    identity = campaign["identity"]
    rows = read_manifest(artifacts / "tomato-training.csv")
    parent = read_manifest(artifacts / "disease-training.csv")
    assert rows[: len(parent)] == parent
    assert manifest_digest(artifacts / "tomato-training.csv") == identity["manifest"]
    assert manifest_digest(artifacts / "disease-training.csv") == identity["parent"]
    teacher = artifacts / "adaptation-pilot/confirmation/adapt-dino-9c84e9d6d28c.pt"
    assert file_sha256(teacher) == identity["teacher_sha256"]
    for name, digest in identity["protected"].items():
        assert manifest_digest(artifacts / name) == digest
    for name, digest in identity["code"].items():
        assert file_sha256(ROOT / "vriksha/src/vriksha" / name) == digest
    checked = {}
    for name, run in campaign["runs"].items():
        directory = output / name
        pool = json.loads((directory / "replay-pool.json").read_text())
        indices = pool["training_indices"]
        assert all(
            rows[i]["split"] == "train" and rows[i]["source"] != "plantwild_v2"
            for i in indices
        )
        assert len({rows[i]["group"] for i in indices}) == len(indices)
        weights = np.asarray(pool["weights"])
        assert abs(weights.mean() - 1) < 1e-12
        labels = sorted({r["label"] for r in rows})
        class_mass = [
            sum(weights[j] for j, i in enumerate(indices) if rows[i]["label"] == label)
            for label in labels
        ]
        np.testing.assert_allclose(class_mass, np.mean(class_mass), atol=1e-8)
        steps = []
        for path in sorted((directory / "checkpoints").glob("*.json")):
            metadata = json.loads(path.read_text())
            assert metadata["run"] == pool["run"]
            assert file_sha256(path.with_suffix(".pt")) == metadata["snapshot_sha256"]
            predictions = path.with_suffix(".probabilities.npy")
            assert file_sha256(predictions) == metadata["probabilities_sha256"]
            verify_prediction_cache(
                predictions, rows, np.asarray(metadata["validation_indices"]), labels
            )
            steps.append(metadata["optimizer_updates"])
        checked[name] = {
            "training_groups": len(indices),
            "verified_snapshot_updates": steps,
        }
        if run["state"] == "running":
            args = Path(f"/proc/{run['pid']}/cmdline").read_bytes().decode().split("\0")
            assert {"vriksha.cli", "cropcare.cli"}.intersection(args) and str(directory) in args
    leaf = artifacts / "leaf-diagnostic"
    plan = json.loads((leaf / "sample.json").read_text())
    result = json.loads((leaf / "results.json").read_text())
    provenance = json.loads(
        (leaf / "annotations-agent-visual.provenance.json").read_text()
    )
    annotation_path = leaf / "annotations-agent-visual.json"
    assert (
        file_sha256(annotation_path)
        == provenance["annotations_sha256"]
        == result["annotations_sha256"]
    )
    assert file_sha256(leaf / "sample.json") == provenance["sample_sha256"]
    assert provenance["decisions_frozen_before_diagnostic_inference"]
    assert result["annotation_reviewers"] == ["agent_visual_single_review_unverified"]
    assert len(plan["cases"]) == 64 and result["evaluated_cases"] == 44
    assert result["annotation_statuses"] == {"boxed": 44, "ambiguous": 20}
    annotations = json.loads(annotation_path.read_text())
    allowed = {
        case["index"]
        for case in plan["cases"]
        if next(r for r in annotations if r["case_id"] == case["case_id"])["status"]
        == "boxed"
    }
    for path in leaf.glob("*.probabilities.npy"):
        values = np.load(path)
        assert np.isfinite(values[sorted(allowed)]).all()
        assert np.isnan(values[[i for i in range(len(rows)) if i not in allowed]]).all()
    initial = np.load(
        output / "standard-reduced-old/checkpoints/update-000000.probabilities.npy",
        mmap_mode="r",
    )
    current = np.load(leaf / "current_full_leaf.probabilities.npy", mmap_mode="r")
    delta = float(np.abs(initial[sorted(allowed)] - current[sorted(allowed)]).max())
    assert delta < 1e-4
    assert not campaign["candidate_promoted"] and not campaign["external_evaluated"]
    verification = {
        "teacher_parent_protected_and_code_hashes_unchanged": True,
        "replay_training_only_and_mean_weight_one": True,
        "class_mass_equal": True,
        "snapshots": checked,
        "all_unselected_prediction_rows_missing": True,
        "leaf_annotation_statuses": result["annotation_statuses"],
        "leaf_baseline_teacher_parity_max_difference": delta,
        "leaf_annotations_provisional_single_ai_reviewer": True,
        "no_model_promoted_or_external_evaluation": True,
    }
    save_json(verification, output / "implementation-verification.json")
    print(json.dumps(verification, indent=2))


if __name__ == "__main__":
    main()
