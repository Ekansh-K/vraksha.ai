"""Verify real downloaded files, capture groups and unchanged protected inputs."""

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "cropcare/src"))
from cropcare.adaptation import save_json
from cropcare.cohort_audit import capture_metadata, partition_guards
from cropcare.external import file_sha256

from cropcare.data import manifest_digest, read_manifest


def main():
    output = ROOT / "cropcare/artifacts/potato-cohort-200-capture"
    identity = json.loads((output / "protocol.json").read_text())
    progress = json.loads((output / "progress.json").read_text())
    for path, digest in identity["references"].items():
        if manifest_digest(path) != digest:
            raise ValueError("Reference/protected manifest changed")
    for path, digest in identity["code"].items():
        if file_sha256(path) != digest:
            raise ValueError("Pinned code changed")
    teacher = (
        ROOT
        / "cropcare/artifacts/adaptation-pilot/confirmation/adapt-dino-9c84e9d6d28c.pt"
    )
    if file_sha256(teacher) != identity["teacher_sha256"]:
        raise ValueError("Teacher changed")
    cache = ROOT / "scratch/cropcare/research/irish-potato-cohort-200"
    research = cache.parent
    for path, digest in [
        (research / "irish-zenodo.json", identity["metadata_sha256"]),
        (research / "irish-paper.xml", identity["paper_sha256"]),
        (
            research / "irish-potato-sample/package.json",
            identity["previous_package_sha256"],
        ),
    ]:
        if file_sha256(path) != digest:
            raise ValueError("Pinned source metadata changed")
    expected = {name for names in identity["selections"].values() for name in names}
    from PIL import Image

    existing = []
    for name in sorted(expected):
        path = cache / name
        if path.exists():
            with Image.open(path) as photo:
                photo.verify()
            existing.append(name)
    process = Path(f"/proc/{progress['pid']}")
    command = (
        (process / "cmdline").read_bytes().replace(b"\0", b" ").decode()
        if process.exists()
        else ""
    )
    result = {
        "state": progress["stage"],
        "worker_alive": "audit_potato_cohort.py" in command,
        "downloaded_verified_image_files": len(existing),
        "expected_images": len(expected),
        "input_and_code_hashes_unchanged": True,
        "training_images_admitted": 0,
    }
    if progress["stage"] == "complete":
        saved = json.loads((output / "capture-audit.json").read_text())
        package = json.loads((cache / "package.json").read_text())
        intake_protocol = json.loads((output / "intake/protocol.json").read_text())
        if file_sha256(cache / "package.json") != intake_protocol["package_sha256"]:
            raise ValueError("Pinned cohort package changed")
        for path, digest in intake_protocol["source_evidence"].items():
            if file_sha256(path) != digest:
                raise ValueError("Publisher evidence changed")
        files = {row["candidate_id"]: row for row in package["images"]}
        if len(existing) != len(expected) or len(files) != len(expected):
            raise ValueError("Incomplete cohort")
        rows = read_manifest(output / "intake/candidates.csv")
        intake = json.loads((output / "intake/audit.json").read_text())
        if (
            file_sha256(output / "intake/candidates.csv")
            != intake["candidate_inventory_sha256"]
        ):
            raise ValueError("Intake inventory changed")
        for row in rows:
            if (
                file_sha256(row["path"]) != files[row["candidate_id"]]["file_sha256"]
                or row["split"] != "quarantine"
            ):
                raise ValueError("Image changed or image was admitted")
        capture = [capture_metadata(row["path"]) for row in rows]
        saved_metadata = read_manifest(output / "capture-metadata.csv")
        if len(saved_metadata) != len(rows):
            raise ValueError("Capture metadata row count changed")
        for row, meta, saved_meta in zip(rows, capture, saved_metadata):
            expected_meta = {"candidate_id": row["candidate_id"], **meta}
            if any(
                ("" if value is None else str(value)) != saved_meta.get(key)
                for key, value in expected_meta.items()
            ):
                raise ValueError("Saved capture metadata differs from real images")
        for row, meta in zip(rows, capture):
            if (
                meta["observed_day"]
                and not "2022-11-22" <= meta["observed_day"] <= "2023-04-08"
            ):
                row["intake_status"] = "held"
        guards, guard_report = partition_guards(rows, capture)
        actual_guards = read_manifest(output / "partition-guards.csv")
        if len(actual_guards) != len(guards):
            raise ValueError("Capture guard row count changed")
        for before, after in zip(guards, actual_guards):
            if any(str(before[key]) != after[key] for key in before):
                raise ValueError("Capture guard output changed")
        proposal = {row["candidate_id"]: row["proposal_role"] for row in guards}
        _, checked = partition_guards(rows, capture, proposal)
        if checked["proposed_split_crossings"]:
            raise ValueError("Capture groups cross proposal splits")
        counts = dict(Counter(row["proposed_label"] for row in rows))
        if counts != saved["class_counts"] or any(
            value != 200 for value in counts.values()
        ):
            raise ValueError("Cohort class counts changed")
        result.update(
            {
                "class_counts": counts,
                "guard_groups": guard_report["guard_groups"],
                "guarded_proposal_crossings": 0,
                "farm_or_plant_identity_verified": False,
                "metadata_reader_nested_original_timestamps": sum(
                    meta["timestamp_kind"] == "exif_original" for meta in capture
                ),
                "teacher_unchanged": True,
                "protected_photographs_opened": 0,
            }
        )
        result["artifacts_sha256"] = {
            name: file_sha256(output / name)
            for name in [
                "capture-audit.json",
                "capture-metadata.csv",
                "partition-guards.csv",
                "intake/candidates.csv",
            ]
        }
    save_json(result, output / "verification.json")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
