"""Audit named bacterial-spot/healthy TLID files without admitting resized derivatives."""

import json
import re
import sys
import zipfile
import zlib
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "cropcare/src"))
from cropcare.adaptation import save_json
from cropcare.cohort_audit import capture_metadata
from cropcare.external import file_sha256
from cropcare.field_intake import audit_intake

from cropcare.data import read_manifest


def main():
    research = ROOT / "scratch/cropcare/four-crop-rebalance"
    output = ROOT / "cropcare/artifacts/four-crop-source-audit/tomato-tlid"
    output.mkdir(parents=True, exist_ok=True)
    publisher = json.loads((research / "tlid-publisher.json").read_text())
    if publisher["version"] != "2" or publisher["license"]["text"] != "CC BY 4.0":
        raise ValueError("Source version/license changed")
    mapping = {
        "0-Healthy.zip": "Tomato___healthy",
        "2-BacterialSpot.zip": "Tomato___Bacterial_spot",
    }
    records = {
        r["filename"]: r
        for r in json.loads((research / "tlid-TLID-files.json").read_text())
    }
    evidence = {
        str(research / name): file_sha256(research / name)
        for name in ["tlid-publisher.json", "tlid-TLID-files.json", *mapping]
    }
    for name in mapping:
        if (
            evidence[str(research / name)]
            != records[name]["content_details"]["sha256_hash"]
        ):
            raise ValueError("Source archive checksum mismatch")
    identity = {
        "recipe": "tomato-greenhouse-tlid-intake-v1",
        "inputs": evidence,
        "code_sha256": file_sha256(__file__),
        "scope": "Only two explicitly named TLID leaf classes; exclude 32x32 PTLID patches, other diseases and compound conditions. All files quarantined, no source grouping or diagnosis independently certified.",
    }
    protocol = output / "protocol.json"
    if protocol.exists() and json.loads(protocol.read_text()) != identity:
        raise ValueError("Preserve existing source-audit identity")
    save_json(identity, protocol)
    images, captures, inventory = [], [], []
    filename_families = defaultdict(list)
    for archive_name, label in mapping.items():
        folder = archive_name.removesuffix(".zip")
        with zipfile.ZipFile(research / archive_name) as zipped:
            for info in zipped.infolist():
                if info.is_dir():
                    continue
                member = PurePosixPath(info.filename)
                if (
                    member.is_absolute()
                    or ".." in member.parts
                    or member.parts[0] != folder
                    or len(member.parts) != 2
                    or member.suffix.lower() != ".jpg"
                    or info.file_size > 4 * 1024 * 1024
                ):
                    raise ValueError("Unexpected source member; do not silently select")
                path = research / "tlid-extracted" / member
                content = path.read_bytes() if path.exists() else zipped.read(info)
                if len(content) != info.file_size or zlib.crc32(content) != info.CRC:
                    raise ValueError("Source member CRC/size differ")
                if not path.exists():
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(content)
                image_hash = file_sha256(path)
                capture = capture_metadata(path)
                captures.append({"member": str(member), "label": label, **capture})
                inventory.append(
                    {
                        "member": str(member),
                        "bytes": info.file_size,
                        "crc32": info.CRC,
                        "file_sha256": image_hash,
                    }
                )
                match = re.fullmatch(r"IMG_(\d+)_\d+(?:_\d+)?", member.stem)
                if not match:
                    raise ValueError(
                        "Unexpected source filename; inspect before interpreting"
                    )
                filename_families[(label, match.group(1))].append(str(member))
                images.append(
                    {
                        "candidate_id": "tlid-v2:" + str(member),
                        "path": str(path),
                        "source": "candidate_tomato_tlid_v2",
                        "source_label": folder,
                        "proposed_label": label,
                        "source_split": "",
                        "is_original": False,
                        "original_id": "",
                        "label_status": "publisher_named",
                        "capture_status": "resized_greenhouse_original_links_unverified",
                        "file_sha256": image_hash,
                    }
                )
    package = research / "tlid-package.json"
    contents = {
        "sources": {
            "candidate_tomato_tlid_v2": {
                "url": publisher["sameAs"],
                "license": "CC BY 4.0",
                "license_evidence": "Publisher v2 structured metadata and named TLID folder listing",
                "label_evidence": "Publisher explicitly names Healthy and Bacterial Spot leaves. Combined Bacterial Spot and Leaf Miner is a separate excluded class.",
                "capture_evidence": "Publisher greenhouse origin; 256x256 resized leaves. Original photographs, plant/session identity, diagnosis basis and derivative relationships not independently verified.",
                "evidence_files": evidence,
            }
        },
        "images": images,
    }
    if package.exists() and json.loads(package.read_text()) != contents:
        raise ValueError("Existing package identity differs")
    save_json(contents, package)
    a = ROOT / "cropcare/artifacts"
    references = [
        a / name
        for name in [
            "tomato-training.csv",
            "potato-admission/research-training.csv",
            "plantwild-evaluation.csv",
            "cds-reserved.csv",
        ]
    ]
    audit = audit_intake(package, references[0], references[1:], output / "intake")
    candidates = read_manifest(output / "intake/candidates.csv")
    stats = {}
    for label in mapping.values():
        selected = [r for r in candidates if r["proposed_label"] == label]
        stats[label] = {
            "photograph_records": len(selected),
            "distinct_decoded_images": len({r["sha256"] for r in selected}),
            "hash_duplicate_groups": len({r["group"] for r in selected}),
            "verified_original_photographs": None,
            "verified_capture_groups": None,
            "overlap_or_conflicting_label_records": sum(
                "overlap_or_conflicting_candidate_labels" in r["blockers"]
                for r in selected
            ),
        }
    families = [
        {"label": label, "numeric_filename_token": token, "members": members}
        for (label, token), members in filename_families.items()
        if len(members) > 1
    ]
    result = {
        "source": publisher["sameAs"],
        "source_version": 2,
        "counts": stats,
        "intake": audit,
        "capture_metadata_summary": {
            "dimensions": dict(
                Counter(f"{r['width']}x{r['height']}" for r in captures)
            ),
            "original_timestamps": sum(
                r["timestamp_kind"] == "exif_original" for r in captures
            ),
            "generic_only_timestamps": sum(
                r["timestamp_kind"] == "generic_only" for r in captures
            ),
        },
        "repeated_numeric_filename_families": len(families),
        "filename_limitation": "Repeated numeric tokens are review hints, not verified originals, plants or capture groups. Single tokens also do not prove independence.",
        "partition_policy": "Whole unresolved greenhouse collection remains quarantined/unassigned. No random split of resized files or patches.",
        "next_evidence": "Original-to-TLID links, greenhouse capture sessions/plants, diagnosis basis and original release inventory; retain mixed-label examples outside single-condition training. Compare named bacterial spot against Septoria using reviewed independent captures once roles qualify.",
        "new_predictions": 0,
        "training_images_admitted": 0,
        "protected_photographs_opened": 0,
    }
    save_json(inventory, output / "inventory.json")
    save_json(captures, output / "capture-metadata.json")
    save_json(families, output / "filename-review-hints.json")
    save_json(result, output / "audit.json")
    if file_sha256(__file__) != identity["code_sha256"] or any(
        file_sha256(p) != digest for p, digest in evidence.items()
    ):
        raise ValueError("Audit inputs changed while running")
    save_json(
        {
            "verified": True,
            "audit_sha256": file_sha256(output / "audit.json"),
            "archive_sha256_verified": True,
            "all_member_crcs_verified": True,
            "all_rows_quarantined": audit["all_candidate_rows_quarantined"],
            "reference_hashes": {str(p): file_sha256(p) for p in references},
        },
        output / "verification.json",
    )
    print(json.dumps({k: v for k, v in result.items() if k != "intake"}, indent=2))


if __name__ == "__main__":
    main()
