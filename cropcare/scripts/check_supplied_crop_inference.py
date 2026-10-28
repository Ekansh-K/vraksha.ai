"""Exercise real photo inference, wrong/missing crop inputs and teacher identity checks."""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "cropcare/src"))
from cropcare.adaptation import save_json
from cropcare.external import file_sha256
from cropcare.supplied_crop_inference import predict_supplied_crop

from cropcare.data import read_manifest


def main():
    artifacts = ROOT / "cropcare/artifacts"
    output = artifacts / "supplied-crop-diagnostic"
    rows = read_manifest(artifacts / "potato-admission/research-training.csv")
    protocol = json.loads((output / "protocol.json").read_text())
    index = next(i for i in protocol["validation_indices"] if i >= 31643)
    path = rows[index]["path"]
    teacher = artifacts / "adaptation-pilot/confirmation/adapt-dino-9c84e9d6d28c.pt"
    head = output / "supplied_potato.head.npz"
    with np.load(head) as bundle:
        labels = bundle["labels"].tolist()
    results = {}
    for name, crop in [
        ("correct_crop", "potato"),
        ("missing_crop", None),
        ("wrong_crop", "pepper"),
    ]:
        result = predict_supplied_crop(teacher, head, path, crop)
        if (
            result["status"] != "uncertain"
            or result["condition"] is not None
            or result["crop_input_verified"]
            or result["score_is_diagnosis_probability"]
            or result["threshold"] != 1.01
            or result["candidate_promoted"]
        ):
            raise ValueError(
                "Research inference changed diagnosis/acceptance semantics"
            )
        if name in {"correct_crop", "missing_crop"}:
            arm = "supplied_potato" if crop else "automatic_teacher"
            saved = np.load(output / f"{arm}.probabilities.npy", mmap_mode="r")[index]
            delta = max(
                abs(item["score"] - float(saved[labels.index(item["label"])]))
                for item in result["research_supplied_crop_top3"]
            )
            if delta > 0.0001:
                raise ValueError("Photo command differs from saved predictions")
            result["saved_probability_parity_max_delta"] = delta
        elif len(result["research_supplied_crop_top3"]) != 2 or any(
            not row["label"].startswith("Pepper,_bell___")
            for row in result["research_supplied_crop_top3"]
        ):
            raise ValueError(
                "Wrong hint was not explicitly scoped to its own conditions"
            )
        results[name] = result
    scratch = ROOT / "scratch/cropcare/source-clarification"
    corrupted = scratch / "test-mismatched-head.npz"
    with np.load(head) as bundle:
        values = {key: bundle[key] for key in bundle.files}
    values["teacher_sha256"] = np.asarray("wrong teacher")
    np.savez(corrupted, **values)
    rejected = False
    try:
        predict_supplied_crop(teacher, corrupted, path, "potato")
    except ValueError as error:
        rejected = "frozen teacher" in str(error)
    finally:
        corrupted.unlink()
    if not rejected:
        raise ValueError("Mismatched export was not rejected")
    report = {
        "verified": True,
        "manifest_index": index,
        "input_file_sha256": file_sha256(path),
        "inputs": {
            str(p): file_sha256(p)
            for p in [
                Path(__file__),
                ROOT / "cropcare/src/cropcare/supplied_crop_inference.py",
                head,
                teacher,
            ]
        },
        "cases": results,
        "mismatched_teacher_rejected": True,
        "protected_photographs_opened": 0,
        "candidate_promoted": False,
    }
    save_json(report, output / "photo-inference-verification.json")
    print(
        json.dumps(
            {
                "verified": True,
                "cases": list(results),
                "mismatched_teacher_rejected": rejected,
            }
        )
    )


if __name__ == "__main__":
    main()
