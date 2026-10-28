"""Recover the completed new-source sample after the intake-schema interruption."""

import json
import sys
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "cropcare/src"))
from audit_potato_cohort import write_csv
from cropcare.adaptation import save_json
from cropcare.cohort_audit import capture_metadata
from cropcare.external import file_sha256
from cropcare.field_intake import audit_intake
from cropcare.intake_reference import candidate_references

from cropcare.data import read_manifest


def main():
    previous = ROOT / "cropcare/artifacts/potato-2025-source-audit"
    output = ROOT / "cropcare/artifacts/potato-2025-source-audit-recovered"
    package_path = ROOT / "scratch/cropcare/research/potato-2025-sample/package.json"
    package = json.loads(package_path.read_text())
    old = json.loads((previous / "intake/protocol.json").read_text())
    if file_sha256(package_path) != old["package_sha256"]:
        raise ValueError("Original downloaded package changed")
    output.mkdir(exist_ok=True)
    discovery = (
        ROOT / "cropcare/artifacts/potato-capture-discovery/intake/candidates.csv"
    )
    inputs = [
        Path(__file__),
        package_path,
        discovery,
        previous / "protocol.json",
        ROOT / "cropcare/src/cropcare/intake_reference.py",
        *sorted(previous.glob("*-inventory.json")),
    ]
    identity = {
        "recipe": "new-potato-intake-recovery-v1",
        "inputs": {str(p): file_sha256(p) for p in inputs},
        "new_downloads": 0,
        "reason": "Candidate CSV lacks the leaf/label/official_split columns required by the canonical overlap reader.",
    }
    protocol = output / "protocol.json"
    if protocol.exists() and json.loads(protocol.read_text()) != identity:
        raise ValueError("Recovery identity changed")
    save_json(identity, protocol)
    metadata = []
    for row in package["images"]:
        archive, name = row["candidate_id"].split(":", 2)[1:]
        inventory = json.loads((previous / (archive + "-inventory.json")).read_text())
        expected = next(item for item in inventory if item["name"] == name)
        content = Path(row["path"]).read_bytes()
        if (
            file_sha256(row["path"]) != row["file_sha256"]
            or len(content) != expected["size"]
            or zlib.crc32(content) != expected["crc32"]
        ):
            raise ValueError("Downloaded source member changed")
        metadata.append(
            {"candidate_id": row["candidate_id"], **capture_metadata(row["path"])}
        )
    normalized = output / "candidate-reference.csv"
    write_csv(normalized, candidate_references(read_manifest(discovery)))
    parent = ROOT / "cropcare/artifacts/potato-cohort-200-capture/protocol.json"
    references = list(json.loads(parent.read_text())["references"])
    report = audit_intake(
        package_path, references[0], [*references[1:], normalized], output / "intake"
    )
    save_json(metadata, output / "capture-metadata.json")
    result = {
        "images_sampled": len(package["images"]),
        "archives_sampled": 9,
        "new_downloads": 0,
        "intake": report,
        "original_timestamps": sum(
            row["timestamp_kind"] == "exif_original" for row in metadata
        ),
        "original_capture_days": sorted(
            {
                row["observed_day"]
                for row in metadata
                if row["timestamp_kind"] == "exif_original"
            }
        ),
        "generic_only_timestamps": sum(
            row["timestamp_kind"] == "generic_only" for row in metadata
        ),
        "training_images_admitted": 0,
        "farm_identity_verified": False,
        "decision": "Candidate only. Need original-capture protocol, plant-pathology validation and capture/plant grouping. Generic timestamps do not establish a capture day. This small newer sample is not independent-farm validation.",
    }
    save_json(result, output / "source-audit.json")
    if any(file_sha256(path) != digest for path, digest in identity["inputs"].items()):
        raise ValueError("Recovery inputs changed")
    save_json(
        {
            "verified": True,
            "real_member_crcs_checked": len(metadata),
            "package_sha256": file_sha256(package_path),
            "source_report_sha256": file_sha256(output / "source-audit.json"),
            "training_images_admitted": 0,
        },
        output / "verification.json",
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
