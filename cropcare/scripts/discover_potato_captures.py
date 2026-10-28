"""Search a bounded early-blight cohort for additional original capture days."""

import fcntl
import json
import os
import sys
import time
import zipfile
import zlib
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "cropcare/src"))
from audit_potato_cohort import write_csv
from cropcare.adaptation import save_json
from cropcare.capture_discovery import select_archive_coverage
from cropcare.capture_support import audit_split_support
from cropcare.cohort_audit import capture_metadata, decode_zip_member, partition_guards
from cropcare.external import file_sha256
from cropcare.field_intake import audit_intake
from cropcare.paced_requests import PacedSession, RequestPacer
from cropcare.range_archive import RangeArchive

from cropcare.data import manifest_digest, read_manifest


def main():
    research = ROOT / "scratch/cropcare/research"
    parent = ROOT / "cropcare/artifacts/potato-cohort-200-capture"
    output = ROOT / "cropcare/artifacts/potato-capture-discovery"
    cache = research / "potato-capture-discovery"
    output.mkdir(exist_ok=True)
    cache.mkdir(exist_ok=True)
    lock = (output / "worker.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    package_path = research / "irish-potato-cohort-200/package.json"
    package = json.loads(package_path.read_text())
    parent_identity = json.loads((parent / "protocol.json").read_text())
    for path, digest in parent_identity["code"].items():
        if file_sha256(path) != digest:
            raise ValueError("Parent code changed")
    inventory_path = research / "irish-early-zip-dates.json"
    inventory = json.loads(inventory_path.read_text())
    members = {
        row["name"]: row for row in inventory if row["name"].startswith("earlyblt/")
    }
    old_inventory = json.loads(
        (research / "irish-potato-sample/earlyblt-inventory.json").read_text()
    )
    if len(members) != len(old_inventory):
        raise ValueError("Archive inventory changed")
    for old in old_inventory:
        new = members[old["name"]]
        if (old["crc32"], old["bytes"], old["compressed_bytes"]) != (
            new["crc32"],
            new["file_size"],
            new["compress_size"],
        ):
            raise ValueError("Archive member inventory changed")
    excluded = [row["candidate_id"].split(":", 1)[1] for row in package["images"]]
    selection = select_archive_coverage(inventory, excluded, per_bucket=32)
    teacher = (
        ROOT
        / "cropcare/artifacts/adaptation-pilot/confirmation/adapt-dino-9c84e9d6d28c.pt"
    )
    paths = [
        Path(__file__),
        inventory_path,
        package_path,
        parent / "protocol.json",
        parent / "capture-metadata.csv",
        parent / "intake/candidates.csv",
        research / "irish-potato-sample/earlyblt-inventory.json",
        research / "irish-zenodo.json",
        *[
            ROOT / "cropcare/src/cropcare" / name
            for name in [
                "capture_discovery.py",
                "capture_support.py",
                "cohort_audit.py",
                "field_intake.py",
                "range_archive.py",
                "paced_requests.py",
                "data.py",
                "external.py",
            ]
        ],
    ]
    identity = {
        "recipe": "early-capture-discovery-v1",
        "inputs": {str(p): file_sha256(p) for p in paths},
        "selection": selection,
        "references": parent_identity["references"],
        "teacher_sha256": parent_identity["teacher_sha256"],
        "sampling": "32 unseen numeric-rank-spaced images per ZIP processing-date stratum. ZIP dates never become capture guards; original EXIF is required. Purposive discovery sample, not representative prevalence or evaluation.",
    }
    protocol = output / "protocol.json"
    if protocol.exists() and json.loads(protocol.read_text()) != identity:
        raise ValueError("Discovery identity changed; preserve old run")
    save_json(identity, protocol)

    def check_inputs():
        if any(
            file_sha256(path) != digest for path, digest in identity["inputs"].items()
        ):
            raise ValueError("Discovery input changed")
        if any(
            manifest_digest(path) != digest
            for path, digest in identity["references"].items()
        ):
            raise ValueError("Reference manifest changed")
        if file_sha256(teacher) != identity["teacher_sha256"]:
            raise ValueError("Teacher changed")

    check_inputs()
    state = {
        "pid": os.getpid(),
        "stage": "downloading",
        "completed": 0,
        "total": len(selection),
        "started_unix": time.time(),
    }
    save_json(state, output / "progress.json")
    metadata = json.loads((research / "irish-zenodo.json").read_text())
    archive = next(row for row in metadata["files"] if row["key"] == "earlyblt.zip")
    stream = RangeArchive(
        archive["links"]["self"], archive["size"], max_bytes=96 * 1024 * 1024
    )
    stream.session.close()
    stream.session = PacedSession(RequestPacer(1.0))
    images = []
    try:
        with stream:
            for selected in selection:
                member = selected["name"]
                info = members[member]
                target = cache / Path(member).name
                if target.exists():
                    content = target.read_bytes()
                else:
                    start = info["header_offset"]
                    span = info["end_offset"] - start
                    if (
                        not 0 < span <= 3 * 1024 * 1024 + 131100
                        or info["file_size"] > 3 * 1024 * 1024
                    ):
                        raise ValueError("Oversized member")
                    stream.seek(start)
                    zipped = zipfile.ZipInfo(member)
                    zipped.compress_size, zipped.file_size = (
                        info["compress_size"],
                        info["file_size"],
                    )
                    zipped.compress_type, zipped.CRC = (
                        info["compress_type"],
                        info["crc32"],
                    )
                    content = decode_zip_member(stream.read(span), zipped)
                if (
                    len(content) != info["file_size"]
                    or zlib.crc32(content) != info["crc32"]
                ):
                    raise ValueError("Cached member CRC mismatch")
                if not target.exists():
                    temporary = target.with_suffix(".partial")
                    temporary.write_bytes(content)
                    temporary.replace(target)
                images.append(
                    {
                        "candidate_id": "irish:" + member,
                        "path": str(target),
                        "source": "candidate_irish_potato",
                        "source_label": "earlyblt",
                        "proposed_label": "Potato___Early_blight",
                        "source_split": "",
                        "is_original": True,
                        "original_id": "",
                        "label_status": "publisher_named",
                        "capture_status": "natural_scene",
                        "file_sha256": file_sha256(target),
                    }
                )
                state.update(
                    completed=len(images),
                    updated_unix=time.time(),
                    bytes_this_invocation=stream.transferred,
                )
                save_json(state, output / "progress.json")
        save_json(
            {
                "ranges": stream.requests,
                "bytes_this_invocation": stream.transferred,
                "member_crcs_verified": len(images),
                "full_archive_hash_verified": False,
            },
            output / "transfer-receipt.json",
        )
        combined = {"sources": package["sources"], "images": package["images"] + images}
        combined_path = cache / "package.json"
        if combined_path.exists() and json.loads(combined_path.read_text()) != combined:
            raise ValueError("Discovery package changed")
        save_json(combined, combined_path)
        state["stage"] = "capture_audit"
        save_json(state, output / "progress.json")
        references = list(identity["references"])
        intake = audit_intake(
            combined_path, references[0], references[1:], output / "intake"
        )
        rows = read_manifest(output / "intake/candidates.csv")
        capture = [capture_metadata(row["path"]) for row in rows]
        for row, meta in zip(rows, capture):
            if not "2022-11-22" <= meta["observed_day"] <= "2023-04-08":
                row["intake_status"] = "held"
        guards, group_report = partition_guards(rows, capture)
        write_csv(
            output / "capture-metadata.csv",
            [
                {"candidate_id": row["candidate_id"], **meta}
                for row, meta in zip(rows, capture)
            ],
        )
        write_csv(output / "partition-guards.csv", guards)
        support = audit_split_support(rows, guards)
        save_json(support, output / "support-audit.json")
        known = read_manifest(parent / "capture-metadata.csv")
        old_early = {
            row["observed_day"]
            for row in known
            if row["candidate_id"].startswith("irish:earlyblt/")
            and row["timestamp_kind"] == "exif_original"
        }
        new_ids = {row["candidate_id"] for row in images}
        observed = Counter(
            meta["observed_day"]
            for row, meta in zip(rows, capture)
            if row["candidate_id"] in new_ids
            and meta["timestamp_kind"] == "exif_original"
        )
        result = {
            "state": "complete",
            "new_images_audited": len(images),
            "combined_images": len(rows),
            "new_early_capture_days": sorted(set(observed) - old_early),
            "new_source_capture_days": sorted(
                set(observed) - {row["observed_day"] for row in known}
            ),
            "added_images_by_original_day": dict(observed),
            "capture_guard_groups": group_report["guard_groups"],
            "intake": intake,
            "split_screen": support["split_screen"],
            "early_blight_support": support["classes"]["Potato___Early_blight"],
            "training_images_admitted": 0,
            "farm_identity_verified": False,
            "limitation": "Purposive metadata-discovery sample. No independent pathology/visual review or farm verification, no fitting or new accuracy estimate. Processing dates are not capture dates.",
        }
        check_inputs()
        save_json(result, output / "discovery.json")
        state.update(stage="complete", updated_unix=time.time())
        save_json(state, output / "progress.json")
        print(json.dumps(result, indent=2), flush=True)
    except Exception as error:
        state.update(stage="failed", error=str(error), updated_unix=time.time())
        save_json(state, output / "progress.json")
        raise


if __name__ == "__main__":
    main()
