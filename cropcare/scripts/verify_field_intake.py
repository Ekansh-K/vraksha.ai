"""Verify candidate isolation and flag close potato views without training a model."""

import csv
import json
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "cropcare/src"))
from cropcare.adaptation import save_json
from cropcare.cohort_audit import capture_metadata
from cropcare.external import file_sha256

from cropcare.data import image_hashes, manifest_digest, read_manifest


def verify(directory):
    protocol = json.loads((directory / "protocol.json").read_text())
    report = json.loads((directory / "audit.json").read_text())
    rows = read_manifest(directory / "candidates.csv")
    assert (
        file_sha256(directory / "candidates.csv")
        == report["candidate_inventory_sha256"]
    )
    for path, digest in protocol["references"].items():
        assert manifest_digest(path) == digest
    for path, digest in protocol["source_evidence"].items():
        assert file_sha256(path) == digest
    for name, digest in protocol["code"].items():
        assert file_sha256(ROOT / "cropcare/src/cropcare" / name) == digest
    assert len(rows) == report["images_audited"]
    assert all(row["split"] == "quarantine" for row in rows)
    assert not report["images_admitted"] and not report["labels_changed"]
    for row in rows:
        assert file_sha256(row["path"]) == row["file_sha256"]
        sha, dhash = image_hashes(row["path"])
        assert sha == row["sha256"] and f"{dhash:016x}" == row["dhash"]
    return rows, {
        "images_verified": len(rows),
        "all_candidates_quarantined": True,
        "parent_protected_evidence_and_code_hashes_unchanged": True,
    }


def main():
    total = {}
    for name in ["field-intake", "field-intake-irish"]:
        rows, result = verify(ROOT / "cropcare/artifacts" / name)
        total[name] = result
        if name != "field-intake-irish":
            continue
        pairs = []
        for left, right in combinations(rows, 2):
            distance = (int(left["dhash"], 16) ^ int(right["dhash"], 16)).bit_count()
            if distance <= 10:
                pairs.append(
                    {
                        "left_id": left["candidate_id"],
                        "right_id": right["candidate_id"],
                        "left_path": left["path"],
                        "right_path": right["path"],
                        "dhash_distance": distance,
                        "same_publisher_label": left["proposed_label"]
                        == right["proposed_label"],
                        "same_audit_group": left["group"] == right["group"],
                        "review_status": "unreviewed",
                        "note": "Similarity flag only; does not prove same leaf, plant or capture session.",
                    }
                )
        pair_path = ROOT / "cropcare/artifacts/field-intake-irish/close-view-review.csv"
        old = {}
        if pair_path.exists():
            with pair_path.open() as stream:
                old = {
                    (row["left_id"], row["right_id"]): row
                    for row in csv.DictReader(stream)
                }
        for pair in pairs:
            prior = old.get((pair["left_id"], pair["right_id"]), {})
            for field in ["review_status", "note"]:
                pair[field] = prior.get(field, pair[field])
        if pairs:
            with pair_path.open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(pairs[0]))
                writer.writeheader()
                writer.writerows(pairs)
        metadata = Counter()
        hints = []
        for row in rows:
            capture = capture_metadata(row["path"])
            with Image.open(row["path"]) as image:
                exif = image.getexif()
                metadata["with_original_timestamp"] += (
                    capture["timestamp_kind"] == "exif_original"
                )
                metadata["with_GPS_tag"] += bool(exif.get(34853))
                gps = exif.get_ifd(34853) if exif.get(34853) else {}
                valid_gps = all(key in gps for key in [1, 2, 3, 4])
                metadata["with_latitude_longitude_fields"] += valid_gps
                metadata["with_generic_datetime"] += bool(exif.get(306))
                hints.append(
                    {
                        "candidate_id": row["candidate_id"],
                        "generic_datetime": str(exif.get(306, "")),
                        "original_datetime": capture["original_datetime"],
                        "original_timestamp_present": capture["timestamp_kind"]
                        == "exif_original",
                        "latitude_longitude_fields_present": valid_gps,
                        "device_model": str(exif.get(272, "")),
                        "session_identity_verified": False,
                    }
                )
        with (ROOT / "cropcare/artifacts/field-intake-irish/capture-hints.csv").open(
            "w", newline=""
        ) as stream:
            writer = csv.DictWriter(stream, fieldnames=list(hints[0]))
            writer.writeheader()
            writer.writerows(hints)
        result.update(
            {
                "close_view_pairs_distance_at_most_10": len(pairs),
                "near_pairs_separate_under_distance_2_rule": sum(
                    not p["same_audit_group"] for p in pairs
                ),
                "sample_exif_metadata": dict(metadata),
                "capture_independence_verified": False,
                "labels_independently_pathology_verified": False,
                "visual_review": {
                    "reviewer": "one AI visual reviewer",
                    "observation": "earlyblt15840 and earlyblt15922 look similar on the contact sheet. This is an unconfirmed same-leaf hypothesis; dHash distance <=10 did not flag a pair. No identity or label changed.",
                },
                "metadata_reader_correction": "The earlier reader checked DateTimeOriginal only at the EXIF root. This reader also checks the nested Exif IFD. The original 36 samples have original capture timestamps.",
                "metadata_limitations": "Generic EXIF DateTime may be modification time. Nested DateTimeOriginal is stronger capture evidence but does not establish plant or farm identity. Capture hints omit coordinates.",
            }
        )
    output = ROOT / "cropcare/artifacts/field-intake/verification.json"
    save_json(total, output)
    print(json.dumps(total, indent=2))


if __name__ == "__main__":
    main()
