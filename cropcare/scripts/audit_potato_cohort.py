"""Resume a 600-image potato intake and audit capture-day partition guards."""

import fcntl
import json
import shutil
import sys
import threading
import time
import zipfile
import zlib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath

import requests

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "cropcare/src"))
from cropcare.adaptation import save_json
from cropcare.cohort_audit import (
    capture_metadata,
    decode_zip_member,
    partition_guards,
    select_members,
)
from cropcare.external import file_sha256
from cropcare.field_intake import audit_intake
from cropcare.paced_requests import PacedSession, RequestPacer
from cropcare.range_archive import RangeArchive
from sample_irish_potato import PINS

from cropcare.data import manifest_digest, read_manifest

PER_CLASS = 200


def write_csv(path, rows):
    import csv

    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    research = ROOT / "scratch/cropcare/research"
    previous = research / "irish-potato-sample"
    cache = research / "irish-potato-cohort-200"
    cache.mkdir(exist_ok=True)
    output = ROOT / "cropcare/artifacts/potato-cohort-200-capture"
    output.mkdir(exist_ok=True)
    lock = (output / "worker.lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise ValueError("Preserve the active potato-cohort worker") from None
    metadata_path = research / "irish-zenodo.json"
    metadata = json.loads(metadata_path.read_text())
    previous_package = json.loads((previous / "package.json").read_text())
    references = [
        ROOT / "cropcare/artifacts" / name
        for name in [
            "tomato-training.csv",
            "plantwild-evaluation.csv",
            "cds-reserved.csv",
        ]
    ]
    teacher = (
        ROOT
        / "cropcare/artifacts/adaptation-pilot/confirmation/adapt-dino-9c84e9d6d28c.pt"
    )
    selections = {}
    for filename, pin in PINS.items():
        folder = pin[2]
        inventory = json.loads((previous / f"{folder}-inventory.json").read_text())
        included = [
            str(Path(row["path"]).relative_to(previous))
            for row in previous_package["images"]
            if row["source_label"] == folder
        ]
        selections[filename] = select_members(inventory, included, PER_CLASS)
    identity = {
        "recipe": "potato-capture-cohort-v3-padded-exif",
        "minimum_global_request_interval_seconds": 1.0,
        "per_class": PER_CLASS,
        "seed": 2026,
        "metadata_sha256": file_sha256(metadata_path),
        "previous_package_sha256": file_sha256(previous / "package.json"),
        "paper_sha256": file_sha256(research / "irish-paper.xml"),
        "selections": selections,
        "references": {str(p): manifest_digest(p) for p in references},
        "teacher_sha256": file_sha256(teacher),
        "code": {
            str(p): file_sha256(p)
            for p in [
                Path(__file__),
                ROOT / "cropcare/src/cropcare/cohort_audit.py",
                ROOT / "cropcare/src/cropcare/range_archive.py",
                ROOT / "cropcare/src/cropcare/field_intake.py",
                ROOT / "cropcare/src/cropcare/paced_requests.py",
                Path(__file__).with_name("sample_irish_potato.py"),
            ]
        },
    }
    protocol = output / "protocol.json"
    if protocol.exists() and json.loads(protocol.read_text()) != identity:
        raise ValueError("Cohort inputs or code changed; preserve old study")
    save_json(identity, protocol)
    state = {
        "pid": __import__("os").getpid(),
        "stage": "downloading",
        "started_unix": time.time(),
        "completed": {},
        "total": 3 * PER_CLASS,
    }
    mutex = threading.Lock()

    def progress(key, count, transferred):
        with mutex:
            state["completed"][key] = count
            state["updated_unix"] = time.time()
            state["elapsed_seconds"] = state["updated_unix"] - state["started_unix"]
            state["last_archive_bytes_this_invocation"] = transferred
            save_json(state, output / "progress.json")

    progress("earlyblt.zip", 0, 0)
    pacer = RequestPacer(interval=1.0)

    def archive_stream(url, size):
        stream = RangeArchive(url, size, max_bytes=96 * 1024 * 1024)
        stream.session.close()
        stream.session = PacedSession(pacer)
        return stream

    def record(target, folder, label, member):
        return {
            "candidate_id": "irish:" + member,
            "path": str(target),
            "source": "candidate_irish_potato",
            "source_label": folder,
            "proposed_label": label,
            "source_split": "",
            "is_original": True,
            "original_id": "",
            "label_status": "publisher_named",
            "capture_status": "natural_scene",
            "file_sha256": file_sha256(target),
        }

    def download(file):
        name = file["key"]
        size, checksum, folder, label, count = PINS[name]
        if (file["size"], file["checksum"]) != (size, checksum):
            raise ValueError("Published archive changed")
        images = []
        if all((cache / member).exists() for member in selections[name]):
            inventory = {
                item["name"]: item
                for item in json.loads(
                    (previous / f"{folder}-inventory.json").read_text()
                )
            }
            for member in selections[name]:
                target = cache / member
                content = target.read_bytes()
                expected = inventory[member]
                if (
                    len(content) != expected["bytes"]
                    or zlib.crc32(content) != expected["crc32"]
                ):
                    raise ValueError("Cached member CRC mismatch")
                images.append(record(target, folder, label, member))
            progress(name, len(images), 0)
            save_json(
                {
                    "archive": name,
                    "published_md5": checksum,
                    "full_archive_hash_verified": False,
                    "members_crc_verified": len(images),
                    "bytes_transferred_this_invocation": 0,
                    "reused_completed_cohort": True,
                },
                output / f"{folder}-receipt.json",
            )
            return images
        with (
            archive_stream(file["links"]["self"], size) as stream,
            zipfile.ZipFile(stream) as zipped,
        ):
            infos = sorted(zipped.infolist(), key=lambda item: item.header_offset)
            ends = {
                item.header_offset: infos[j + 1].header_offset
                if j + 1 < len(infos)
                else zipped.start_dir
                for j, item in enumerate(infos)
            }
            members = {
                item.filename: item
                for item in infos
                if not item.is_dir()
                and len(PurePosixPath(item.filename).parts) == 2
                and PurePosixPath(item.filename).parts[0] == folder
                and PurePosixPath(item.filename).suffix.lower()
                in {".jpg", ".jpeg", ".png"}
            }
            if len(members) != count:
                raise ValueError("Published image inventory changed")
            for j, member in enumerate(selections[name]):
                item = members[member]
                path = PurePosixPath(member)
                if (
                    path.is_absolute()
                    or ".." in path.parts
                    or item.file_size > 3 * 1024 * 1024
                ):
                    raise ValueError("Unsafe or oversized member")
                target = cache / member
                target.parent.mkdir(exist_ok=True)
                old = previous / member
                if not target.exists() and old.exists():
                    shutil.copyfile(old, target)
                if target.exists():
                    content = target.read_bytes()
                else:
                    start = item.header_offset
                    length = ends[start] - start
                    if length > 3 * 1024 * 1024 + 131100:
                        raise ValueError("Oversized local member span")
                    for attempt in range(3):
                        try:
                            stream.seek(start)
                            local = stream.read(length)
                            break
                        except requests.RequestException:
                            if attempt == 2:
                                raise
                    content = decode_zip_member(local, item)
                if len(content) != item.file_size or zlib.crc32(content) != item.CRC:
                    raise ValueError("Member CRC mismatch")
                if not target.exists():
                    temporary = target.with_suffix(".partial")
                    temporary.write_bytes(content)
                    temporary.replace(target)
                images.append(record(target, folder, label, member))
                if (j + 1) % 10 == 0 or j + 1 == PER_CLASS:
                    progress(name, j + 1, stream.transferred)
        save_json(
            {
                "archive": name,
                "published_md5": checksum,
                "full_archive_hash_verified": False,
                "members_crc_verified": len(images),
                "bytes_transferred_this_invocation": stream.transferred,
                "ranges": stream.requests,
            },
            output / f"{folder}-receipt.json",
        )
        return images

    try:
        with ThreadPoolExecutor(max_workers=3) as pool:
            batches = list(
                pool.map(
                    download, sorted(metadata["files"], key=lambda row: row["key"])
                )
            )
        images = [image for batch in batches for image in batch]
        source = dict(previous_package["sources"]["candidate_irish_potato"])
        source["evidence_files"] = {
            **source["evidence_files"],
            str(research / "irish-paper.xml"): file_sha256(
                research / "irish-paper.xml"
            ),
        }
        source["pathology_evidence"] = (
            "Original article DOI10.1016/j.dib.2025.111549 sections4.1/4.2 reports plant-pathologist validation; not independent local confirmation."
        )
        package = cache / "package.json"
        contents = {"sources": {"candidate_irish_potato": source}, "images": images}
        if package.exists() and json.loads(package.read_text()) != contents:
            raise ValueError("Cohort package changed")
        save_json(contents, package)
        state["stage"] = "overlap_and_capture_audit"
        save_json(state, output / "progress.json")
        intake = audit_intake(package, references[0], references[1:], output / "intake")
        rows = read_manifest(output / "intake/candidates.csv")
        capture = [capture_metadata(row["path"]) for row in rows]
        outside = [
            row["candidate_id"]
            for row, meta in zip(rows, capture)
            if meta["observed_day"]
            and not "2022-11-22" <= meta["observed_day"] <= "2023-04-08"
        ]
        for row in rows:
            if row["candidate_id"] in outside:
                row["intake_status"] = "held"
        # Contrast with a naive image-level split to measure the leakage risk.
        naive = {
            row["candidate_id"]: "val"
            if int(row["sha256"][:8], 16) / 2**32 >= 0.8
            else "train"
            for row in rows
        }
        guards, group_report = partition_guards(rows, capture, naive)
        write_csv(
            output / "capture-metadata.csv",
            [
                {"candidate_id": row["candidate_id"], **meta}
                for row, meta in zip(rows, capture)
            ],
        )
        write_csv(output / "partition-guards.csv", guards)
        safe = {row["candidate_id"]: row["proposal_role"] for row in guards}
        _, safe_report = partition_guards(rows, capture, safe)
        if safe_report["proposed_split_crossings"]:
            raise ValueError("Guarded proposal crosses related captures")
        if (
            any(
                manifest_digest(path) != digest
                for path, digest in identity["references"].items()
            )
            or file_sha256(teacher) != identity["teacher_sha256"]
        ):
            raise ValueError("Protected inputs or teacher changed")
        result = {
            "state": "complete",
            "images_audited": len(rows),
            "class_counts": dict(Counter(row["proposed_label"] for row in rows)),
            "previous_sample_retained": len(previous_package["images"]),
            "intake": intake,
            "capture_metadata_counts": dict(
                Counter(meta["timestamp_kind"] for meta in capture)
            ),
            "unique_original_days": len(
                {
                    meta["observed_day"]
                    for meta in capture
                    if meta["timestamp_kind"] == "exif_original"
                }
            ),
            "gps_latlon_images": sum(
                meta["gps_latlon_fields_present"] for meta in capture
            ),
            "generic_original_timestamp_disagreements": sum(
                meta["original_generic_delta_seconds"] not in {0, None}
                for meta in capture
            ),
            "outside_publisher_capture_interval": outside,
            "naive_split_group_audit": group_report,
            "guarded_proposal_crossings": 0,
            "proposed_counts": dict(
                Counter(
                    (row["proposal_role"] + ":" + original["proposed_label"])
                    for row, original in zip(guards, rows)
                )
            ),
            "training_images_admitted": 0,
            "farm_identity_verified": False,
            "paper_pathologist_validation_reported": True,
            "limitations": "Nested original timestamps are capture evidence, not independent farm/plant IDs. Whole-source-day guards can overmerge and still miss repeats across days. No model fitting, external scoring or automatic admission. Full archive hashes not verified; sampled-member CRC and file SHA256 checks only.",
        }
        save_json(result, output / "capture-audit.json")
        state["stage"] = "complete"
        state["updated_unix"] = time.time()
        save_json(state, output / "progress.json")
        print(json.dumps(result, indent=2), flush=True)
    except Exception as error:
        state["stage"] = "failed"
        state["error"] = str(error)
        state["updated_unix"] = time.time()
        save_json(state, output / "progress.json")
        raise


if __name__ == "__main__":
    main()
