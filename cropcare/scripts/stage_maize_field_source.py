"""Audit publisher multi-label maize annotations and a fixed bounded image sample."""

import csv
import hashlib
import json
import sys
import zipfile
import zlib
from collections import Counter
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "cropcare/src"))
from cropcare.adaptation import save_json
from cropcare.cohort_audit import capture_metadata
from cropcare.external import file_sha256
from cropcare.field_intake import audit_intake
from cropcare.range_archive import RangeArchive

MAPPING = {
    "GLS": "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
    "NCLB": "Corn_(maize)___Northern_Leaf_Blight",
    "CR": "Corn_(maize)___Common_rust_",
}
FLAGS = [
    "GLS",
    "NCLB",
    "PLS",
    "CR",
    "SR",
    "NoFoliarSymptoms",
    "Other",
    "UnidentifiedDisease",
]


class SmallRanges(RangeArchive):
    """Keep each transfer small enough for this host's current connection."""

    def read(self, size=-1):
        remaining = min(self.size - self.position, self.size if size < 0 else size)
        parts = []
        while remaining > 0:
            length = min(512 * 1024, remaining)
            for attempt in range(3):
                try:
                    part = super().read(length)
                    break
                except (OSError, TimeoutError) as error:
                    if attempt == 2:
                        raise error
            parts.append(part)
            remaining -= len(part)
        return b"".join(parts)


def main():
    research = ROOT / "scratch/cropcare/four-crop-rebalance"
    output = ROOT / "cropcare/artifacts/four-crop-source-audit/maize-up"
    output.mkdir(parents=True, exist_ok=True)
    metadata = json.loads((research / "maize-up.json").read_text())
    if metadata["version"] != 1 or metadata["license"]["name"] != "CC BY 4.0":
        raise ValueError("Publisher version/license differ")
    files = {f["name"]: f for f in metadata["files"]}
    for name in ["Database.csv", "ReadMe.txt"]:
        if (
            hashlib.md5((research / name).read_bytes()).hexdigest()
            != files[name]["computed_md5"]
        ):
            raise ValueError("Publisher metadata bytes differ")
    with (research / "Database.csv").open() as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["imgID_id", "filePath", *FLAGS]:
            raise ValueError(
                "Annotation schema changed; do not guess numeric column order"
            )
        annotations = list(reader)
    if len(annotations) != 2355 or len({r["filePath"] for r in annotations}) != len(
        annotations
    ):
        raise ValueError("Annotation count or filename identities differ")
    if any(r[f] not in {"0", "1"} for r in annotations for f in FLAGS):
        raise ValueError("Expected binary disease flags")
    inventory = json.loads((research / "maize-up-inventory.json").read_text())
    members = {PurePosixPath(r["name"]).name: r for r in inventory}
    if len(members) != len(inventory) or set(members) != {
        r["filePath"] for r in annotations
    }:
        raise ValueError("Archive and annotation filenames differ")
    signatures = Counter(tuple(f for f in FLAGS if r[f] == "1") for r in annotations)
    # Mixed/unknown/other disease images never become a single supported label.
    pure = {
        flag: [
            r for r in annotations if tuple(f for f in FLAGS if r[f] == "1") == (flag,)
        ]
        for flag in [*MAPPING, "NoFoliarSymptoms"]
    }
    selected = {
        flag: sorted(
            items,
            key=lambda r: hashlib.sha256(
                ("maize-up-audit-v1:" + r["filePath"]).encode()
            ).hexdigest(),
        )[:3]
        for flag, items in pure.items()
    }
    protocol = {
        "recipe": "maize-up-field-source-audit-v1",
        "source": metadata["figshare_url"],
        "source_metadata_sha256": file_sha256(research / "maize-up.json"),
        "csv_sha256": file_sha256(research / "Database.csv"),
        "readme_sha256": file_sha256(research / "ReadMe.txt"),
        "inventory_sha256": file_sha256(research / "maize-up-inventory.json"),
        "selected_before_pixels_or_predictions": {
            f: [r["filePath"] for r in rs] for f, rs in selected.items()
        },
        "policy": "No training or inference; all rows quarantined. Whole source held together pending capture/original relationships. NoFoliarSymptoms is not asserted to be pathology-verified healthy.",
        "code_sha256": file_sha256(__file__),
    }
    protocol_path = output / "protocol.json"
    if protocol_path.exists() and json.loads(protocol_path.read_text()) != protocol:
        raise ValueError("Preserve source-audit identity")
    save_json(protocol, protocol_path)
    archive = files["leaf_images.zip"]
    images, captures, receipts = [], [], []
    with SmallRanges(
        archive["download_url"], archive["size"], max_bytes=96 * 1024 * 1024
    ) as remote:
        with zipfile.ZipFile(remote) as zipped:
            for flag, entries in selected.items():
                for entry in entries:
                    member = members[entry["filePath"]]
                    name = PurePosixPath(member["name"])
                    if (
                        name.is_absolute()
                        or ".." in name.parts
                        or name.parts[0] != "leaf_images"
                    ):
                        raise ValueError("Unsafe publisher ZIP member")
                    info = zipped.getinfo(str(name))
                    if (info.file_size, info.compress_size, info.CRC) != (
                        member["bytes"],
                        member["compressed_bytes"],
                        member["crc32"],
                    ) or info.file_size > 20 * 1024 * 1024:
                        raise ValueError("Archive member identity changed")
                    path = research / "maize-up-sample" / name.name
                    if path.exists():
                        content = path.read_bytes()
                    else:
                        content = zipped.read(info)
                        path.parent.mkdir(exist_ok=True)
                        path.write_bytes(content)
                    if (
                        len(content) != info.file_size
                        or zlib.crc32(content) != info.CRC
                    ):
                        raise ValueError("Selected image size/CRC differ")
                    capture = capture_metadata(path)
                    captures.append(
                        {"filename": name.name, "publisher_flag": flag, **capture}
                    )
                    images.append(
                        {
                            "candidate_id": "maize-up:" + name.name,
                            "path": str(path),
                            "source": "candidate_maize_up_v1",
                            "source_label": flag,
                            "proposed_label": MAPPING.get(flag, ""),
                            "source_split": "",
                            "is_original": True,
                            "original_id": entry["imgID_id"],
                            "label_status": "publisher_named"
                            if flag in MAPPING
                            else "no_foliar_symptoms_not_verified_healthy",
                            "capture_status": "publisher_field_claim_not_group_verified",
                            "file_sha256": file_sha256(path),
                        }
                    )
            receipts = remote.requests
    sources = {
        "candidate_maize_up_v1": {
            "url": metadata["figshare_url"],
            "license": "CC BY 4.0",
            "license_evidence": "Publisher university repository/API v1",
            "label_evidence": "Publisher ReadMe explicitly names GLS/NCLB/CR; actual CSV provides named binary columns. No numeric order inferred; only pure single-flag records selected.",
            "capture_evidence": "Publisher reports high-resolution originals from varied South African times/locations; per-photo capture/farm identity unverified.",
            "evidence_files": {
                str(research / name): file_sha256(research / name)
                for name in [
                    "maize-up.json",
                    "Database.csv",
                    "ReadMe.txt",
                    "maize-up-inventory.json",
                ]
            },
        }
    }
    package = research / "maize-up-package.json"
    contents = {"sources": sources, "images": images}
    if package.exists() and json.loads(package.read_text()) != contents:
        raise ValueError("Sample package changed")
    save_json(contents, package)
    references = [
        ROOT / "cropcare/artifacts" / name
        for name in [
            "tomato-training.csv",
            "potato-admission/research-training.csv",
            "plantwild-evaluation.csv",
            "cds-reserved.csv",
        ]
    ]
    audit = audit_intake(package, references[0], references[1:], output / "intake")
    result = {
        "publisher_records": len(annotations),
        "archive_image_members": len(inventory),
        "pure_supported_named_disease_records": {f: len(pure[f]) for f in MAPPING},
        "pure_no_foliar_symptom_records": len(pure["NoFoliarSymptoms"]),
        "multi_flag_records": sum(
            n for flags, n in signatures.items() if len(flags) > 1
        ),
        "annotation_combinations": [
            {"flags": list(flags), "records": n}
            for flags, n in signatures.most_common()
        ],
        "sample": captures,
        "sample_intake": audit,
        "range_requests": receipts,
        "range_bytes_this_run": sum(r["bytes"] for r in receipts),
        "full_archive_md5_verified": False,
        "sample_member_crc_verified": True,
        "readme_schema_discrepancy": "ReadMe describes Database2020.csv with repeated numeric-label rows and source subfolders; actual Database.csv uses one row/image, named binary flags, and a flattened image ZIP. Named columns and explicit names agree, but original subfolder/capture links are absent.",
        "verified_capture_groups": None,
        "independent_farms_verified": False,
        "next_evidence": "Original capture/plant/session keys, diagnosis basis, pure/mixed symptom policy, no-foliar-symptom semantics, complete overlap audit and role assignment before admission. Do not turn filename stems or image IDs into verified capture groups.",
        "new_predictions": 0,
        "training_images_admitted": 0,
        "protected_photographs_opened": 0,
    }
    save_json(result, output / "audit.json")
    save_json(
        {
            "verified": True,
            "protocol_sha256": file_sha256(protocol_path),
            "audit_sha256": file_sha256(output / "audit.json"),
            "sample_files": {r["path"]: file_sha256(r["path"]) for r in images},
            "sample_all_quarantined": audit["all_candidate_rows_quarantined"],
            "reference_hashes": {str(p): file_sha256(p) for p in references},
        },
        output / "verification.json",
    )
    print(
        json.dumps(
            {
                k: v
                for k, v in result.items()
                if k
                not in [
                    "sample",
                    "range_requests",
                    "annotation_combinations",
                    "sample_intake",
                ]
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
