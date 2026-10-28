"""Verify discovery images, original capture metadata and immutable inputs."""

import json
import sys
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "cropcare/src"))
from cropcare.adaptation import save_json
from cropcare.capture_support import audit_split_support
from cropcare.cohort_audit import capture_metadata, partition_guards
from cropcare.external import file_sha256

from cropcare.data import manifest_digest, read_manifest


def main():
    output = ROOT / "cropcare/artifacts/potato-capture-discovery"
    identity = json.loads((output / "protocol.json").read_text())
    progress = json.loads((output / "progress.json").read_text())
    if progress["stage"] != "complete":
        raise ValueError("Discovery is not complete; preserve the worker")
    for path, digest in identity["inputs"].items():
        if file_sha256(path) != digest:
            raise ValueError("Pinned discovery input changed")
    for path, digest in identity["references"].items():
        if manifest_digest(path) != digest:
            raise ValueError("Reference manifest changed")
    teacher = (
        ROOT
        / "cropcare/artifacts/adaptation-pilot/confirmation/adapt-dino-9c84e9d6d28c.pt"
    )
    if file_sha256(teacher) != identity["teacher_sha256"]:
        raise ValueError("Teacher changed")
    research = ROOT / "scratch/cropcare/research"
    package_path = research / "potato-capture-discovery/package.json"
    package = json.loads(package_path.read_text())
    intake = json.loads((output / "intake/protocol.json").read_text())
    if file_sha256(package_path) != intake["package_sha256"]:
        raise ValueError("Pinned package changed")
    expected = {row["candidate_id"]: row for row in package["images"]}
    rows = read_manifest(output / "intake/candidates.csv")
    if {row["candidate_id"] for row in rows} != set(expected) or len(rows) != len(
        expected
    ):
        raise ValueError("Cohort membership changed")
    for row in rows:
        if (
            row["split"] != "quarantine"
            or file_sha256(row["path"]) != expected[row["candidate_id"]]["file_sha256"]
        ):
            raise ValueError("Image changed or image admitted")
    inventory = {
        row["name"]: row
        for row in json.loads((research / "irish-early-zip-dates.json").read_text())
    }
    for selected in identity["selection"]:
        member = selected["name"]
        content = Path(expected["irish:" + member]["path"]).read_bytes()
        entry = inventory[member]
        if len(content) != entry["file_size"] or zlib.crc32(content) != entry["crc32"]:
            raise ValueError("Published member CRC differs")
    capture = [capture_metadata(row["path"]) for row in rows]
    actual_meta = read_manifest(output / "capture-metadata.csv")
    if len(actual_meta) != len(rows):
        raise ValueError("Capture row count differs")
    for row, meta, saved in zip(rows, capture, actual_meta):
        values = {"candidate_id": row["candidate_id"], **meta}
        if any(
            ("" if value is None else str(value)) != saved.get(key)
            for key, value in values.items()
        ):
            raise ValueError("Original image metadata differs")
        if not "2022-11-22" <= meta["observed_day"] <= "2023-04-08":
            row["intake_status"] = "held"
    guards, _ = partition_guards(rows, capture)
    saved_guards = read_manifest(output / "partition-guards.csv")
    if len(guards) != len(saved_guards) or any(
        any(str(value) != saved.get(key) for key, value in guard.items())
        for guard, saved in zip(guards, saved_guards)
    ):
        raise ValueError("Capture guards differ")
    support = audit_split_support(rows, guards)
    if support != json.loads((output / "support-audit.json").read_text()):
        raise ValueError("Split support differs")
    result = {
        "verified": True,
        "real_images_checked": len(rows),
        "new_member_crcs_checked": len(identity["selection"]),
        "input_hashes_unchanged": True,
        "teacher_unchanged": True,
        "training_images_admitted": 0,
        "protected_photographs_opened": 0,
        "farm_identity_verified": False,
        "artifact_hashes": {
            name: file_sha256(output / name)
            for name in [
                "discovery.json",
                "capture-metadata.csv",
                "partition-guards.csv",
                "support-audit.json",
                "intake/candidates.csv",
            ]
        },
    }
    save_json(result, output / "verification.json")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
