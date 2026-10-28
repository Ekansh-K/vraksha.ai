"""Verify source bytes and create an unassigned review queue, with no model calls."""

import csv
import json
import sys
import zlib
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "cropcare/src"))
from cropcare.calibration import audit_calibration_roles
from cropcare.external import file_sha256
from cropcare.intake_reference import candidate_references

from cropcare.data import image_hashes, read_manifest


def main():
    artifacts = ROOT / "cropcare/artifacts"
    output = artifacts / "original-potato-intake"
    cache = ROOT / "scratch/cropcare/research"
    paths = []
    for directory in [output / "complete", output / "sfld"]:
        protocol = json.loads((directory / "protocol.json").read_text())
        if not all(file_sha256(p) == d for p, d in protocol["inputs"].items()):
            raise ValueError("Source audit identity changed")
        report = json.loads((directory / "audit.json").read_text())
        if file_sha256(directory / "protocol.json") != report["protocol_sha256"]:
            raise ValueError("Audit does not match protocol")
        intake = json.loads((directory / "intake/audit.json").read_text())
        inventory = directory / "intake/candidates.csv"
        if file_sha256(inventory) != intake["candidate_inventory_sha256"]:
            raise ValueError("Candidate inventory changed")
        paths.append(inventory)
    rows = [r for p in paths for r in read_manifest(p)]
    if len({r["candidate_id"] for r in rows}) != len(rows):
        raise ValueError("Candidate identifiers repeat")
    for row in rows:
        if row["split"] != "quarantine":
            raise ValueError("Unresolved candidate was admitted")
        sha, dhash = image_hashes(row["path"])
        if (
            sha != row["sha256"]
            or f"{dhash:016x}" != row["dhash"]
            or file_sha256(row["path"]) != row["file_sha256"]
        ):
            raise ValueError("Actual candidate image differs")
    recovery = cache / "holeta-potato/libarchive-extraction-receipt.json"
    record = json.loads(recovery.read_text())
    if not all(file_sha256(p) == d for p, d in record["inputs"].items()):
        raise ValueError("RAR recovery evidence changed")
    members = {
        r["name"]: r
        for r in json.loads((cache / "holeta-potato/inventory.json").read_text())
        if not r["is_directory"]
    }
    if len(record["members"]) != len(members) or record["files_verified"] != 430:
        raise ValueError("Incomplete independent RAR decode")
    for member in record["members"]:
        path = cache / "holeta-potato/libarchive-extracted" / member["member"]
        expected = members[member["member"]]
        if (
            path.stat().st_size != expected["size"]
            or zlib.crc32(path.read_bytes()) != expected["crc32"]
            or file_sha256(path) != member["file_sha256"]
        ):
            raise ValueError("Actual extracted member fails length/CRC/hash checks")
    # This is an audit/review queue. It assigns no experimental photograph role.
    projected = candidate_references(rows)
    for row in projected:
        row.update(
            sample_id=row["candidate_id"],
            study_role="unassigned",
            capture_group="",
            capture_verified=False,
            label_verified=False,
            license_verified=True,
            crop_input_origin="not_used",
            supplied_crop="",
            collection_family="holeta_unresolved"
            if row["source"] == "candidate_holeta_potato"
            else "bari_sfld_unresolved",
            evidence_reference="Publisher CC BY 4.0 terms in pinned source metadata; capture and exact-condition review remain unresolved.",
        )
    queue = output / "unassigned-review.csv"
    existing = {}
    if queue.exists():
        existing = {r["sample_id"]: r for r in read_manifest(queue)}
    review_fields = [
        "reviewer",
        "review_status",
        "label_review_note",
        "capture_review_note",
    ]
    if existing and set(existing) != {r["sample_id"] for r in projected}:
        raise ValueError("Preserve edited review queue rows; use a new audit output")
    for row in projected:
        previous = existing.get(row["sample_id"])
        if previous and (
            set(previous) != set(row) | set(review_fields)
            or any(previous[k] != str(v) for k, v in row.items())
        ):
            raise ValueError(
                "Preserve edited role, crop-input or evidence fields in the review queue"
            )
    for row in projected:
        for field in review_fields:
            row[field] = existing.get(row["sample_id"], {}).get(
                field, "unreviewed" if field == "review_status" else ""
            )
    with queue.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(projected[0]))
        writer.writeheader()
        writer.writerows(projected)
    references = [
        artifacts / p
        for p in [
            "potato-admission/research-training.csv",
            "disease-training.csv",
            "tomato-training.csv",
            "plantwild-evaluation.csv",
            "cds-reserved.csv",
        ]
    ]
    role_audit = audit_calibration_roles(
        projected, [r for p in references for r in read_manifest(p)]
    )
    if role_audit["eligible_for_calibration_content_check"]:
        raise ValueError("Unassigned unverified candidates must not qualify")
    original_model_report = json.loads(
        (artifacts / "supplied-crop-calibration/verification.json").read_text()
    )
    for p, d in original_model_report["inputs"].items():
        if file_sha256(p) != d:
            raise ValueError("Original model, policy or data evidence changed")
    report = {
        "verified": True,
        "inputs": {
            str(p): file_sha256(p)
            for p in [Path(__file__), *paths, recovery, *references]
        },
        "candidate_files": len(rows),
        "distinct_decoded_images": len({r["sha256"] for r in rows}),
        "source_counts": dict(Counter(r["source"] for r in rows)),
        "conservative_collection_family_counts": dict(
            Counter(r["collection_family"] for r in projected)
        ),
        "review_queue_sha256": file_sha256(queue),
        "role_audit": role_audit,
        "original_rar_failures_resolved": True,
        "verified_independent_capture_groups": 0,
        "new_early_blight_files": 0,
        "reviewed_cohorts_created": 0,
        "training_admissions": 0,
        "actual_user_crop_observations": 0,
        "new_model_predictions": 0,
        "candidate_promoted": False,
        "teacher_parent_protected_inputs_unchanged": True,
        "next_stage_status": {
            "targeted_training": "not_started_data_not_qualified",
            "real_data_calibration": "not_started_roles_unresolved",
            "fresh_final_evaluation": "not_started_no_qualified_frozen_policy",
        },
        "questions_for_source_owner": [
            "Holeta: confirm the 430-file release versus the stated 426 photographs, distinguish capture originals/derivatives and detached-background examples, and provide anonymized plant/session groups.",
            "BARI: provide the complete 804 original capture files, derivative-to-original links, diagnosis verification method and anonymized capture groups; the ZIP has 2351 files, including 84 orig_-named files and 2267 aug_-named files.",
            "SFLD: clarify how the Original branch relates to the BARI release, why transformation PNGs coexist there, and whether white backgrounds indicate preprocessing; link originals to raw capture/session evidence.",
            "Previously requested: exact tomato annotation ID mapping and healthy bell-pepper provenance remain unresolved.",
        ],
        "note": "Review queue only. Publisher license terms are recorded, but review fields do not authenticate disease or capture identities. Two conservative collection families cannot be split across five experimental roles without verified finer group identities. No fixed coverage percentage is imposed.",
    }
    (output / "verification.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            {
                k: report[k]
                for k in [
                    "verified",
                    "candidate_files",
                    "distinct_decoded_images",
                    "source_counts",
                    "training_admissions",
                    "new_model_predictions",
                ]
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
