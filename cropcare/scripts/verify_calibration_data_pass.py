"""Verify audited image bytes, source holds and calibration artifacts without new inference."""

import json
import sys
import zlib
from itertools import combinations
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "cropcare/src"))
from cropcare.adaptation import save_json
from cropcare.cohort_audit import capture_metadata
from cropcare.external import file_sha256

from cropcare.data import image_hashes, read_manifest


def main():
    artifacts = ROOT / "cropcare/artifacts"
    cache = ROOT / "scratch/cropcare/research/next-field-evidence"
    output = artifacts / "next-field-evidence"
    wb = json.loads((output / "wb-audit.json").read_text())
    protocol = json.loads((output / "wb-protocol-v2.json").read_text())
    if file_sha256(output / "wb-protocol-v2.json") != wb["protocol_sha256"]:
        raise ValueError("West Bengal protocol changed")
    for path, digest in protocol["inputs"].items():
        if file_sha256(path) != digest:
            raise ValueError(f"Audit input changed: {path}")
    candidates = read_manifest(output / "wb-intake-v2/candidates.csv")
    dimensions = {}
    for row in candidates:
        if (
            file_sha256(row["path"]) != row["file_sha256"]
            or row["split"] != "quarantine"
        ):
            raise ValueError("Candidate bytes or roles changed")
        sha, dhash = image_hashes(row["path"])
        if sha != row["sha256"] or f"{dhash:016x}" != row["dhash"]:
            raise ValueError("Decoded fingerprints differ")
        meta = capture_metadata(row["path"])
        recorded = next(
            m
            for m in wb["capture_metadata"]
            if m["candidate_id"] == row["candidate_id"]
        )
        if meta != {k: v for k, v in recorded.items() if k != "candidate_id"}:
            raise ValueError("Capture metadata differs")
        size = f"{meta['width']}x{meta['height']}"
        dimensions[size] = dimensions.get(size, 0) + 1
    if len(candidates) != 12 or any(
        m["original_datetime"] or m["generic_datetime"] for m in wb["capture_metadata"]
    ):
        raise ValueError("Observed sample or timestamps differ")
    sampled = json.loads((cache / "pepper-original-samples.json").read_text())
    for path, digest in sampled["inputs"].items():
        if file_sha256(path) != digest:
            raise ValueError("Pepper sample input changed")
    arrays, fingerprints = [], []
    for sample in sampled["samples"]:
        path = Path(sample["path"])
        if (
            file_sha256(path) != sample["sha256"]
            or zlib.crc32(path.read_bytes()) != sample["crc"]
        ):
            raise ValueError("Pepper sample hash or archive CRC differs")
        with Image.open(path) as image:
            if list(image.size) != sample["size"]:
                raise ValueError("Pepper dimensions differ")
            arrays.append(np.asarray(image.convert("RGB"), dtype=float))
        fingerprints.append(image_hashes(path))
    similar = []
    for a, b in combinations(range(len(arrays)), 2):
        x, y = arrays[a].ravel(), arrays[b].ravel()
        valid = (x > 10) & (x < 240) & (y > 10) & (y < 240)
        slope, intercept = np.polyfit(x[valid], y[valid], 1)
        similar.append(
            {
                "sample_indices": [a, b],
                "dhash_distance": (fingerprints[a][1] ^ fingerprints[b][1]).bit_count(),
                "linear_brightness_r_squared": float(
                    np.corrcoef(x[valid], y[valid])[0, 1] ** 2
                ),
                "brightness_scale": float(slope),
                "brightness_offset": float(intercept),
                "mean_absolute_pixel_error_after_linear_fit": float(
                    np.abs(slope * x[valid] + intercept - y[valid]).mean()
                ),
            }
        )
    headers = json.loads((cache / "pepper-rar-header-audit.json").read_text())
    for path, digest in headers["inputs"].items():
        if file_sha256(path) != digest:
            raise ValueError("Pepper header audit input changed")
    if len(headers["members"]) != 128 or headers["complete_archive_inventory"]:
        raise ValueError("Expected bounded partial header audit")
    capacity_path = artifacts / "calibration-readiness/capacity.json"
    capacity = json.loads(capacity_path.read_text())
    for path, digest in capacity["inputs"].items():
        if file_sha256(path) != digest:
            raise ValueError("Capacity input changed")
    if (
        file_sha256(artifacts / "calibration-readiness/unassigned-candidates.csv")
        != capacity["audit_projection_csv_sha256"]
    ):
        raise ValueError("Unassigned eligibility metadata changed")
    role_audit_path = artifacts / "calibration-readiness/role-audit-current.json"
    audit = json.loads(role_audit_path.read_text())
    for path, digest in audit["inputs"].items():
        if file_sha256(path) != digest:
            raise ValueError("Calibration command input changed")
    if (
        capacity["eligible_sources"]
        or capacity["actual_data_calibration_fitted"]
        or audit["calibration_fitted"]
    ):
        raise ValueError("Current candidate data must not qualify for calibration")
    previous = json.loads(
        (artifacts / "supplied-crop-diagnostic/comparison.json").read_text()
    )
    for path, digest in previous["protocol"]["inputs"].items():
        if file_sha256(path) != digest:
            raise ValueError("Teacher, protected data or historical input changed")
    paths = [
        Path(__file__),
        output / "wb-audit.json",
        output / "wb-protocol-v2.json",
        cache / "pepper-rar-header-audit.json",
        cache / "pepper-original-samples.json",
        capacity_path,
        role_audit_path,
    ]
    report = {
        "verified": True,
        "inputs": {str(p): file_sha256(p) for p in paths},
        "wb_publisher_image_sha256_and_decoded_fingerprints_checked": len(candidates),
        "wb_actual_image_dimensions": dimensions,
        "wb_original_and_generic_capture_dates_missing": 12,
        "wb_visual_review": "One AI scene review of12 photographs: leaves amid foliage, soil and hands; blur, shadows and variable illumination. This does not independently verify crop, healthy status or acquisition groups.",
        "wb_disease_labels_unmapped": ["EARLY LEAF SPOT", "LATE LEAF SPOT"],
        "pepper_rar_member_headers_inspected": 128,
        "pepper_rar_complete_inventory": False,
        "pepper_sample_image_hashes_and_crcs_checked": len(sampled["samples"]),
        "pepper_sample_brightness_comparisons": similar,
        "pepper_visual_review": "One AI review: the three front-of-archive files appear to show the same detached serrated leaf against the same background, with brightness changes. Morphology is not authoritative crop/pathogen identification. Headers name Alternaria_Boltch, also documented in primary apple-dataset literature. No exact whole-archive identity claim is made.",
        "calibration_candidate_files_audited": capacity["candidate_files"],
        "calibration_roles_assigned": 0,
        "actual_data_calibration_fitted": False,
        "new_model_predictions": 0,
        "new_training_images_admitted": 0,
        "protected_test_photographs_opened": 0,
        "teacher_or_acceptance_threshold_modified": False,
        "note": "The older wb-audit image_dimensions field used an absent metadata key and is uninformative. Correct dimensions are reconstructed here from width/height and actual image files. Failedv1 intake and recoveredv2 protocol remain preserved; no sample identities changed.",
    }
    save_json(report, output / "verification.json")
    print(
        json.dumps(
            {
                k: report[k]
                for k in [
                    "verified",
                    "wb_publisher_image_sha256_and_decoded_fingerprints_checked",
                    "pepper_sample_image_hashes_and_crcs_checked",
                    "calibration_candidate_files_audited",
                    "new_model_predictions",
                ]
            }
        )
    )


if __name__ == "__main__":
    main()
