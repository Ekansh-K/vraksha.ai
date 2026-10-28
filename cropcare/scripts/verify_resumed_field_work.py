"""Verify new source ancestry and scoring parity without scoring candidate cohorts."""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.special import softmax

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "cropcare/src"))
from cropcare.calibration_scoring import photo_logits, scoring_rows
from cropcare.external import file_sha256
from cropcare.models import Predictor

from cropcare.data import image_hashes, read_manifest


def main():
    a = ROOT / "cropcare/artifacts"
    source = a / "linked-potato-release-audit"
    protocol = json.loads((source / "protocol.json").read_text())
    assert all(file_sha256(p) == d for p, d in protocol["inputs"].items())
    audit = json.loads((source / "audit.json").read_text())
    assert audit["protocol_sha256"] == file_sha256(source / "protocol.json")
    assert audit["sample_images"] == 12 and audit["all_quarantined"]
    for comparison in audit["early_exact_byte_comparisons"]:
        assert comparison["exact_bytes_equal"]
        assert comparison["drive_sha256"] == comparison["irish_sha256"]
    candidate_path = source / "intake/candidates.csv"
    assert file_sha256(candidate_path) == audit["outputs"][str(candidate_path)]
    for row in read_manifest(candidate_path):
        assert row["split"] == "quarantine"
        sha, dhash = image_hashes(row["path"])
        assert sha == row["sha256"] and f"{dhash:016x}" == row["dhash"]
        assert file_sha256(row["path"]) == row["file_sha256"]
    teacher = a / "adaptation-pilot/confirmation/adapt-dino-9c84e9d6d28c.pt"
    assert file_sha256(teacher) == protocol["teacher_sha256"]
    diagnostic = a / "supplied-crop-diagnostic"
    frozen = json.loads((diagnostic / "protocol.json").read_text())
    assert all(file_sha256(p) == d for p, d in frozen["inputs"].items())
    manifest = a / "potato-admission/research-training.csv"
    rows = read_manifest(manifest)
    old = next(i for i in frozen["validation_indices"] if i < 31643)
    potato = next(i for i in frozen["validation_indices"] if i >= 31643)
    cached = np.load(diagnostic / "automatic_teacher.probabilities.npy", mmap_mode="r")
    predictor = Predictor(teacher)
    parity = []
    for index in [old, potato]:
        scores = softmax(photo_logits(predictor, rows[index]["path"]))
        delta = float(np.max(np.abs(scores - cached[index])))
        assert delta < 0.00001
        parity.append(
            {
                "existing_development_manifest_index": index,
                "max_probability_delta": delta,
            }
        )
    # Current real candidates must fail before any scorer image reads.
    cohort = a / "calibration-readiness/unassigned-candidates.csv"
    references = [
        r
        for p in [
            manifest,
            a / "tomato-training.csv",
            a / "plantwild-evaluation.csv",
            a / "cds-reserved.csv",
        ]
        for r in read_manifest(p)
    ]
    try:
        scoring_rows(
            read_manifest(cohort), references, "calibration", ["candidate_digigreen"]
        )
    except ValueError as error:
        assert "ineligible" in str(error)
    else:
        raise AssertionError("Unassigned current cohort must not be scored")
    inputs = [
        Path(__file__),
        source / "protocol.json",
        source / "audit.json",
        candidate_path,
        teacher,
        diagnostic / "protocol.json",
        diagnostic / "supplied_potato.head.npz",
        manifest,
        a / "plantwild-evaluation.csv",
        a / "cds-reserved.csv",
        ROOT / "cropcare/src/cropcare/calibration_scoring.py",
    ]
    report = {
        "verified": True,
        "inputs": {str(p): file_sha256(p) for p in inputs},
        "existing_development_photo_parity": parity,
        "candidate_rows_still_quarantined": 12,
        "current_calibration_cohort_rejected_before_scoring": True,
        "new_field_photographs_scored": 0,
        "protected_photographs_opened": 0,
        "model_promoted": False,
    }
    (source / "scoring-verification.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(json.dumps({"verified": True, "parity": parity, "new_candidate_scores": 0}))


if __name__ == "__main__":
    main()
