"""Reread source samples and verify saved publisher evidence and protected hashes."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "cropcare/src"))
from cropcare.adaptation import save_json
from cropcare.cohort_audit import capture_metadata
from cropcare.external import file_sha256

from cropcare.data import image_hashes, manifest_digest, read_manifest


def main():
    artifacts = ROOT / "cropcare/artifacts"
    release = json.loads((artifacts / "source-release-audit/protocol.json").read_text())
    if (
        file_sha256(ROOT / "scratch/cropcare/audit_source_releases.py")
        != release["code_sha256"]
    ):
        raise ValueError("Publisher-tree audit code changed")
    for snapshot in release["snapshots"]:
        if file_sha256(snapshot["path"]) != snapshot["sha256"]:
            raise ValueError("Publisher metadata snapshot changed")
    checked = {}
    for folder, cache, meta_name in [
        ("pepper-source-audit", "pepper-w9-sample", "capture-metadata.json"),
        (
            "potato-2025-source-audit-recovered",
            "potato-2025-sample",
            "capture-metadata.json",
        ),
    ]:
        output = artifacts / folder
        intake = json.loads((output / "intake/protocol.json").read_text())
        package_path = ROOT / "scratch/cropcare/research" / cache / "package.json"
        if file_sha256(package_path) != intake["package_sha256"]:
            raise ValueError("Source package changed")
        for path, digest in intake["source_evidence"].items():
            if file_sha256(path) != digest:
                raise ValueError("Publisher evidence changed")
        for path, digest in intake["references"].items():
            if manifest_digest(path) != digest:
                raise ValueError("Source overlap reference changed")
        package = json.loads(package_path.read_text())
        saved = {
            row["candidate_id"]: row
            for row in read_manifest(output / "intake/candidates.csv")
        }
        metadata = {
            row["candidate_id"]: row
            for row in json.loads((output / meta_name).read_text())
        }
        if len(package["images"]) != len(saved) or len(saved) != len(metadata):
            raise ValueError("Source membership differs")
        for row in package["images"]:
            key = row["candidate_id"]
            if (
                file_sha256(row["path"]) != row["file_sha256"]
                or saved[key]["split"] != "quarantine"
            ):
                raise ValueError("Source bytes changed or image admitted")
            sha, dhash = image_hashes(row["path"])
            if saved[key]["sha256"] != sha or saved[key]["dhash"] != f"{dhash:016x}":
                raise ValueError("Saved source fingerprint differs")
            if metadata[key] != {"candidate_id": key, **capture_metadata(row["path"])}:
                raise ValueError("Saved source capture metadata differs")
        checked[folder] = len(saved)
    parent = json.loads(
        (artifacts / "potato-cohort-200-capture/protocol.json").read_text()
    )
    for path, digest in parent["references"].items():
        if manifest_digest(path) != digest:
            raise ValueError("Protected or training manifest changed")
    for path, digest in parent["code"].items():
        if file_sha256(path) != digest:
            raise ValueError("Historical parent code changed")
    teacher = artifacts / "adaptation-pilot/confirmation/adapt-dino-9c84e9d6d28c.pt"
    if file_sha256(teacher) != parent["teacher_sha256"]:
        raise ValueError("Teacher changed")
    report = {
        "verified": True,
        "real_source_images_checked": checked,
        "publisher_metadata_snapshots_checked": len(release["snapshots"]),
        "teacher_and_protected_hashes_unchanged": True,
        "protected_photographs_opened": 0,
        "training_images_admitted": 0,
        "new_accuracy_claim": False,
        "report_hashes": {
            name: file_sha256(artifacts / name)
            for name in [
                "pepper-source-audit/source-audit.json",
                "potato-2025-source-audit-recovered/source-audit.json",
                "source-release-audit/release-audit.json",
                "potato-capture-partition/partition-report.json",
            ]
        },
    }
    save_json(report, artifacts / "capture-expansion-verification.json")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
