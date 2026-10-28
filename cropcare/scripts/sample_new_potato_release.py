"""Inspect two photos per early-blight archive in a newer publisher release."""

import json
import sys
import zipfile
import zlib
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "cropcare/src"))
from cropcare.adaptation import save_json
from cropcare.cohort_audit import capture_metadata, decode_zip_member
from cropcare.external import file_sha256
from cropcare.field_intake import audit_intake
from cropcare.paced_requests import PacedSession, RequestPacer
from cropcare.range_archive import RangeArchive


def main():
    research = ROOT / "scratch/cropcare/research"
    metadata = research / "irish-2025-zenodo.json"
    published = json.loads(metadata.read_text())
    output = ROOT / "cropcare/artifacts/potato-2025-source-audit"
    cache = research / "potato-2025-sample"
    output.mkdir(exist_ok=True)
    cache.mkdir(exist_ok=True)
    files = sorted(
        [row for row in published["files"] if row["key"].startswith("EARLYBLT_")],
        key=lambda row: row["key"],
    )
    identity = {
        "recipe": "new-potato-source-sample-v1",
        "metadata_sha256": file_sha256(metadata),
        "code_sha256": file_sha256(__file__),
        "per_archive": 2,
        "archive_pins": {row["key"]: [row["size"], row["checksum"]] for row in files},
    }
    protocol = output / "protocol.json"
    if protocol.exists() and json.loads(protocol.read_text()) != identity:
        raise ValueError("New-source sample identity changed")
    save_json(identity, protocol)
    images, captures, receipts = [], [], []
    pacer = RequestPacer(2.0)
    for file in files:
        stream = RangeArchive(
            file["links"]["self"], file["size"], max_bytes=24 * 1024 * 1024
        )
        stream.session.close()
        stream.session = PacedSession(pacer)
        with stream, zipfile.ZipFile(stream) as archive:
            infos = sorted(archive.infolist(), key=lambda row: row.header_offset)
            ends = {
                row.header_offset: infos[i + 1].header_offset
                if i + 1 < len(infos)
                else archive.start_dir
                for i, row in enumerate(infos)
            }
            members = [
                row
                for row in infos
                if not row.is_dir()
                and PurePosixPath(row.filename).suffix.lower() in {".jpg", ".jpeg"}
                and "__MACOSX" not in PurePosixPath(row.filename).parts
            ]
            members.sort(key=lambda row: row.filename)
            if len(members) < 2:
                raise ValueError("Insufficient named early-blight photos")
            inventory = [
                {"name": row.filename, "size": row.file_size, "crc32": row.CRC}
                for row in members
            ]
            save_json(inventory, output / (file["key"] + "-inventory.json"))
            for index in [len(members) // 3, 2 * len(members) // 3]:
                member = members[index]
                span = ends[member.header_offset] - member.header_offset
                if (
                    member.file_size > 12 * 1024 * 1024
                    or span > 12 * 1024 * 1024 + 131100
                ):
                    raise ValueError("Oversized sampled member")
                target = cache / (file["key"] + "-" + str(index) + ".jpg")
                if target.exists():
                    content = target.read_bytes()
                else:
                    stream.seek(member.header_offset)
                    content = decode_zip_member(stream.read(span), member)
                if (
                    len(content) != member.file_size
                    or zlib.crc32(content) != member.CRC
                ):
                    raise ValueError("Publisher member CRC mismatch")
                if not target.exists():
                    target.write_bytes(content)
                key = "potato-2025:" + file["key"] + ":" + member.filename
                images.append(
                    {
                        "candidate_id": key,
                        "path": str(target),
                        "source": "candidate_potato_2025",
                        "source_label": "EARLYBLT",
                        "proposed_label": "Potato___Early_blight",
                        "source_split": "",
                        "is_original": False,
                        "original_id": "",
                        "label_status": "publisher_named",
                        "capture_status": "unverified",
                        "file_sha256": file_sha256(target),
                    }
                )
                captures.append({"candidate_id": key, **capture_metadata(target)})
            receipts.append(
                {
                    "archive": file["key"],
                    "advertised_md5": file["checksum"],
                    "full_archive_hash_verified": False,
                    "members_crc_verified": 2,
                    "bytes_this_invocation": stream.transferred,
                    "ranges": stream.requests,
                }
            )
            save_json(
                {
                    "completed_archives": len(receipts),
                    "total_archives": len(files),
                    "images": len(images),
                },
                output / "progress.json",
            )
    package = cache / "package.json"
    save_json(
        {
            "sources": {
                "candidate_potato_2025": {
                    "url": "https://zenodo.org/records/17553016",
                    "license": "CC BY 4.0",
                    "license_evidence": "Pinned original Zenodo record license cc-by-4.0",
                    "label_evidence": "Original publisher names early blight and EARLYBLT archives",
                    "capture_evidence": "",
                    "evidence_files": {str(metadata): file_sha256(metadata)},
                }
            },
            "images": images,
        },
        package,
    )
    parent = ROOT / "cropcare/artifacts/potato-cohort-200-capture"
    references = list(json.loads((parent / "protocol.json").read_text())["references"])
    report = audit_intake(
        package,
        references[0],
        [*references[1:], parent / "intake/candidates.csv"],
        output / "intake",
    )
    save_json(captures, output / "capture-metadata.json")
    save_json(receipts, output / "transfer-receipts.json")
    result = {
        "images_sampled": len(images),
        "archives_sampled": len(files),
        "intake": report,
        "original_capture_days": sorted(
            {
                row["observed_day"]
                for row in captures
                if row["timestamp_kind"] == "exif_original"
            }
        ),
        "original_timestamps": sum(
            row["timestamp_kind"] == "exif_original" for row in captures
        ),
        "training_images_admitted": 0,
        "limitation": "New release is not automatically independent or original. Need capture protocol, pathology and farm/plant evidence; EXIF days only give grouping hints. Is_original=False denotes unverified status.",
    }
    save_json(result, output / "source-audit.json")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
