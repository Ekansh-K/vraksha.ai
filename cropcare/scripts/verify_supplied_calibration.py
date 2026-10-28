"""Freeze the existing research model and verify new logits on development photos."""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.special import softmax

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "cropcare/src"))
from cropcare.adaptation import save_json
from cropcare.calibration_model import RECIPE, head_arrays, resolve_model
from cropcare.calibration_scoring import photo_logits, scoring_rows
from cropcare.catalog import CATALOG
from cropcare.external import file_sha256
from cropcare.models import Predictor
from cropcare.supplied_crop_inference import predict_supplied_crop

from cropcare.data import read_manifest


def main():
    artifacts = ROOT / "cropcare/artifacts"
    output = artifacts / "supplied-crop-calibration"
    output.mkdir(exist_ok=True)
    diagnostic = artifacts / "supplied-crop-diagnostic"
    protocol = json.loads((diagnostic / "protocol.json").read_text())
    comparison = json.loads((diagnostic / "comparison.json").read_text())
    for path, digest in protocol["inputs"].items():
        if file_sha256(path) != digest:
            raise ValueError("Previous potato experiment input changed")
    for name, digest in comparison["artifact_hashes"].items():
        if file_sha256(diagnostic / name) != digest:
            raise ValueError("Previous experiment output changed")
    teacher = artifacts / "adaptation-pilot/confirmation/adapt-dino-9c84e9d6d28c.pt"
    head = diagnostic / "supplied_potato.head.npz"
    training = artifacts / "potato-admission/research-training.csv"
    artifacts_to_pin = [
        head,
        training,
        diagnostic / "comparison.json",
        diagnostic / "verification.json",
        diagnostic / "protocol.json",
    ]
    implementation = [
        ROOT / "cropcare/src/cropcare" / name
        for name in [
            "calibration_model.py",
            "models.py",
            "crop_conditioning.py",
            "catalog.py",
            "potato_adapter.py",
        ]
    ]
    spec = {
        "recipe": RECIPE,
        "teacher_sha256": file_sha256(teacher),
        "head": str(head.resolve()),
        "head_training_manifest": str(training.resolve()),
        "artifact_inputs": {str(p.resolve()): file_sha256(p) for p in artifacts_to_pin},
        "implementation_inputs": {
            str(p.resolve()): file_sha256(p) for p in implementation
        },
        "scope": "Research-only model identity. No new training, crop observations, calibration or promotion.",
    }
    spec_path = output / "model.json"
    if spec_path.exists() and json.loads(spec_path.read_text()) != spec:
        raise ValueError("Preserve previous frozen model specification")
    save_json(spec, spec_path)
    references = [
        training,
        artifacts / "disease-training.csv",
        artifacts / "tomato-training.csv",
        artifacts / "plantwild-evaluation.csv",
        artifacts / "cds-reserved.csv",
    ]
    model = resolve_model(teacher, references, spec_path)
    predictor = Predictor(teacher)
    residual = head_arrays(
        model,
        file_sha256(teacher),
        predictor.labels,
        predictor.model.head.weight.detach().numpy(),
        predictor.model.head.bias.detach().numpy(),
    )
    rows = read_manifest(training)
    potato = next(i for i in protocol["validation_indices"] if i >= 31643)
    other = next(
        i for i in protocol["validation_indices"] if rows[i]["crop"] != "potato"
    )
    parity = []
    for index in [potato, other]:
        path, crop = rows[index]["path"], rows[index]["crop"]
        for name, hint, cache in [
            ("correct_crop_diagnostic", crop, "supplied_potato"),
            ("missing_crop", None, "automatic_teacher"),
            ("wrong_crop", "pepper" if crop != "pepper" else "potato", None),
        ]:
            logits = photo_logits(predictor, path, residual, hint)
            p = softmax(logits)
            previous = predict_supplied_crop(teacher, head, path, hint)
            delta = max(
                abs(p[predictor.labels.index(r["label"])] - r["score"])
                for r in previous["research_supplied_crop_top3"]
            )
            if delta > 1e-5:
                raise ValueError(
                    "New logit route differs from verified photo inference"
                )
            saved_delta = None
            if cache:
                saved = np.load(
                    diagnostic / f"{cache}.probabilities.npy", mmap_mode="r"
                )[index]
                saved_delta = float(np.max(np.abs(p - saved)))
                if saved_delta > 1e-5:
                    raise ValueError("New logit route differs from saved experiment")
            if hint:
                excluded = [
                    CATALOG[label]["crop"] != hint for label in predictor.labels
                ]
                if not np.isneginf(logits[excluded]).all():
                    raise ValueError("Wrong-crop exclusion changed")
            parity.append(
                {
                    "existing_validation_index": index,
                    "case": name,
                    "photo_command_max_delta": float(delta),
                    "saved_experiment_max_delta": saved_delta,
                }
            )
    # Reject current candidates without creating observed crop inputs or scoring them.
    cohort = artifacts / "calibration-readiness/unassigned-candidates.csv"
    rejected = False
    try:
        scoring_rows(
            read_manifest(cohort),
            [r for p in references for r in read_manifest(p)],
            "calibration",
            ["candidate_digigreen"],
            "supplied_crop",
        )
    except ValueError as error:
        rejected = "ineligible" in str(error)
    if not rejected:
        raise ValueError("Current unresolved candidates must remain unscored")
    inputs = [
        Path(__file__),
        spec_path,
        teacher,
        *references,
        *artifacts_to_pin,
        *implementation,
        cohort,
        *[
            ROOT / "cropcare/src/cropcare" / f
            for f in [
                "calibration.py",
                "calibration_scoring.py",
                "calibration_evaluation.py",
            ]
        ],
    ]
    report = {
        "verified": True,
        "inputs": {str(p): file_sha256(p) for p in inputs},
        "model_sha256": model["model_sha256"],
        "teacher_sha256": file_sha256(teacher),
        "parity": parity,
        "current_candidate_cohort_rejected": rejected,
        "new_user_crop_observations": 0,
        "new_field_photographs_scored": 0,
        "real_data_calibration_fitted": False,
        "accepted_diagnosis_coverage": 0,
        "model_promoted": False,
        "protected_photographs_opened": 0,
        "coverage_preference": "No fixed percentage floor. Maximize selection coverage while retaining source-specific group and error checks.",
        "limitations": "These are controlled checks of existing development photographs, including known crop hints. They do not supply actual user-input observations or independent field evidence.",
    }
    save_json(report, output / "verification.json")
    print(
        json.dumps(
            {
                "verified": True,
                "cases": len(parity),
                "largest_saved_probability_delta": max(
                    p["saved_experiment_max_delta"] or 0 for p in parity
                ),
                "new_field_photographs_scored": 0,
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
