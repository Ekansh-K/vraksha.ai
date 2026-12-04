"""Screen TLID leaf archives and the raw CCMT Septoria folder."""

import argparse
import csv
import hashlib
import io
import json
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath

from PIL import Image, ImageOps, UnidentifiedImageError

from vriksha.cohort_audit import capture_metadata
from vriksha.data import image_hashes, manifest_digest, read_manifest
from vriksha.external import decontaminate, file_sha256
from vriksha.paced_requests import PacedSession, RequestPacer

API = "https://data.mendeley.com/public-api/datasets"
TLID = {"0-Healthy.zip": "Tomato___healthy", "2-BacterialSpot.zip": "Tomato___Bacterial_spot"}
CCMT_FOLDER = "558d9ee5-c2f2-4dd1-9240-12d45a0532d7"
CCMT_TOMATO_FOLDER = "2e093058-f09c-4e4e-be06-27baef6eb3b4"


def inventory(session, dataset, version, folder):
    records = []
    for offset in (0, 1000, 2000, 3000):
        response = session.get(
            f"{API}/{dataset}/files",
            params={"version": version, "folder_id": folder, "$start": offset, "$limit": 1000},
            timeout=(15, 40),
        )
        response.raise_for_status()
        page = response.json()
        records.extend(page)
        if len(page) < 1000:
            break
    else:
        raise ValueError("Publisher inventory exceeds four pages")
    if len({row["id"] for row in records}) != len(records):
        raise ValueError("Publisher inventory contains repeated file IDs")
    return records


def review_record(path, label, source, candidate_id, file_digest):
    with Image.open(path) as photo:
        size = ImageOps.exif_transpose(photo).size
    capture = capture_metadata(path)
    sha, dhash = image_hashes(path)
    return {
        "candidate_id": candidate_id,
        "path": str(path.resolve()),
        "label": label,
        "source": source,
        "official_split": "",
        "leaf": "",
        "sha256": sha,
        "dhash": f"{dhash:016x}",
        "file_sha256": file_digest,
        "dimensions": f"{size[0]}x{size[1]}",
        "timestamp_kind": capture["timestamp_kind"],
        "split": "quarantine",
    }


def tlid_rows(inputs, output):
    records = {r["filename"]: r for r in json.loads((inputs / "tlid-files.json").read_text())}
    rows = []
    for name, label in TLID.items():
        archive_path = inputs / name
        digest = file_sha256(archive_path)
        if digest != records[name]["content_details"]["sha256_hash"]:
            raise ValueError(f"Publisher hash mismatch for {name}")
        extracted = output / "images" / archive_path.stem
        extracted.mkdir(parents=True)
        with zipfile.ZipFile(archive_path) as archive:
            for member in archive.infolist():
                if member.is_dir():
                    continue
                key = PurePosixPath(member.filename)
                if (
                    key.parts != (archive_path.stem, key.name)
                    or key.suffix.lower() != ".jpg"
                    or "\\" in key.name
                    or ":" in key.name
                    or member.file_size > 4 * 1024**2
                ):
                    raise ValueError(f"Unexpected TLID member {member.filename}")
                data = archive.read(member)
                path = extracted / key.name
                with path.open("xb") as stream:
                    stream.write(data)
                rows.append(review_record(
                    path, label, "tlid_v2", str(key), hashlib.sha256(data).hexdigest()
                ))
    return rows


def ccmt_hash_screen(session, files, output):
    response = session.get(f"{API}/bwh3zbpkpv/folders/1", timeout=(15, 40))
    response.raise_for_status()
    folders = {folder["id"]: folder for folder in response.json()}
    siblings = [
        folder for folder in folders.values()
        if folder.get("parent_id") == CCMT_TOMATO_FOLDER and folder["id"] != CCMT_FOLDER
    ]
    if {folder["name"] for folder in siblings} != {
        "healthy", "leaf blight", "leaf curl", "verticulium wilt"
    }:
        raise ValueError("Unexpected CCMT raw tomato sibling folders")
    hashes = Counter(row["content_details"]["sha256_hash"] for row in files)
    conflicts = set()
    counts = {}
    for folder in siblings:
        other = inventory(session, "bwh3zbpkpv", 1, folder["id"])
        matches = hashes.keys() & {row["content_details"]["sha256_hash"] for row in other}
        counts[folder["name"]] = len(matches)
        conflicts.update(matches)
    excluded = [row["id"] for row in files if row["content_details"]["sha256_hash"] in conflicts]
    (output / "ccmt-cross-label-file-ids.json").write_text(json.dumps(excluded, indent=2))
    test_roots = [
        folder["id"] for folder in folders.values()
        if folder["name"] == "test_set"
        and folders.get(folder.get("parent_id"), {}).get("name") == "Tomato"
    ]
    if len(test_roots) != 1:
        raise ValueError("Require the publisher's augmented tomato test set")
    test_folders = [
        folder for folder in folders.values() if folder.get("parent_id") == test_roots[0]
    ]
    if {folder["name"] for folder in test_folders} != {
        "healthy", "leaf blight", "leaf curl", "verticulium wilt", "septoria leaf spot"
    }:
        raise ValueError("Unexpected CCMT augmented tomato test folders")
    publisher_test_hashes = set()
    for folder in test_folders:
        other = inventory(session, "bwh3zbpkpv", 1, folder["id"])
        publisher_test_hashes.update(row["content_details"]["sha256_hash"] for row in other)
    test_exclusions = [
        row["id"] for row in files if row["content_details"]["sha256_hash"] in publisher_test_hashes
    ]
    (output / "ccmt-publisher-test-file-ids.json").write_text(json.dumps(test_exclusions, indent=2))
    return {
        "distinct_publisher_file_hashes": len(hashes),
        "shared_hashes_by_sibling_folder": counts,
        "cross_label_publisher_records": len(excluded),
        "publisher_test_exact_distinct_hashes": len(hashes.keys() & publisher_test_hashes),
        "publisher_test_exact_records": len(test_exclusions),
    }


def review_ccmt_files(files, output, pacer, cache):
    label = "Tomato___Septoria_leaf_spot"
    rows, unreadable = [], []
    with PacedSession(pacer) as session:
        for record in files:
            if len(record["id"]) != 36 or any(
                ch not in "0123456789abcdef-" for ch in record["id"]
            ):
                raise ValueError("Unexpected CCMT file identifier")
            info = record["content_details"]
            if info["size"] > 4 * 1024**2 or not info["download_url"].startswith(
                "https://data.mendeley.com/public-files/datasets/bwh3zbpkpv/"
            ):
                raise ValueError("Unexpected CCMT image size or download URL")
            name = record["id"] + ".jpg"
            cached = cache / "images" / name if cache is not None else None
            if cached is not None and cached.is_file():
                path, data = cached, cached.read_bytes()
            else:
                path = output / "images" / name
                response = session.get(info["download_url"], timeout=(15, 40))
                response.raise_for_status()
                data = response.content
            digest = hashlib.sha256(data).hexdigest()
            if len(data) != info["size"] or digest != info["sha256_hash"]:
                raise ValueError(f"Publisher hash mismatch for {record['id']}")
            try:
                with Image.open(io.BytesIO(data)) as photo:
                    photo.verify()
                if path != cached:
                    with path.open("xb") as stream:
                        stream.write(data)
                rows.append(review_record(path, label, "ccmt_raw_v1", record["id"], digest))
            except (UnidentifiedImageError, OSError):
                unreadable.append(record["id"])
    return rows, unreadable


def ccmt_rows(output, full=False, cache=None):
    pacer = RequestPacer(0.35)
    with PacedSession(pacer) as session:
        files = inventory(session, "bwh3zbpkpv", 1, CCMT_FOLDER)
        (output / "ccmt-inventory.json").write_text(json.dumps(files, indent=2))
        details = ccmt_hash_screen(session, files, output)
    ordered = sorted(files, key=lambda r: hashlib.sha256(r["id"].encode()).hexdigest())
    if full:
        # Keep every publisher record in the inventory. Decode each distinct byte hash once.
        distinct = {}
        for record in ordered:
            distinct.setdefault(record["content_details"]["sha256_hash"], record)
        selected = list(distinct.values())
    else:
        selected = ordered[:24]
    print(f"Screening {len(selected)} raw CCMT image files.", flush=True)
    (output / "ccmt-sample-ids.json").write_text(json.dumps([r["id"] for r in selected]))
    (output / "images").mkdir()
    workers = 4 if full else 1
    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs = [
            pool.submit(review_ccmt_files, selected[offset::workers], output, pacer, cache)
            for offset in range(workers)
        ]
        results = [job.result() for job in jobs]
    rows = sorted((row for batch, _ in results for row in batch), key=lambda r: r["candidate_id"])
    unreadable = sorted(file_id for _, skipped in results for file_id in skipped)
    return rows, {
        **details,
        "publisher_records": len(files),
        "sample_size": len(selected),
        "coverage": "all_distinct_publisher_hashes" if full else "fixed_sample",
        "unreadable": unreadable,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", choices=("tlid", "ccmt"))
    parser.add_argument("--inputs", type=Path, help="TLID archive directory or an earlier CCMT run to reuse.")
    parser.add_argument("--full-ccmt", action="store_true", help="Screen every distinct raw Septoria file hash.")
    parser.add_argument("--reference", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.source == "tlid" and args.inputs is None:
        parser.error("--inputs is required for TLID")
    if args.source == "tlid" and args.full_ccmt:
        parser.error("--full-ccmt is available only for CCMT")
    args.output.mkdir(parents=True)
    details = {}
    if args.source == "tlid":
        rows = tlid_rows(args.inputs, args.output)
    else:
        rows, details = ccmt_rows(args.output, args.full_ccmt, args.inputs)
    ccmt_exclusions = set()
    publisher_test_exclusions = set()
    if args.source == "ccmt":
        ccmt_exclusions.update(json.loads(
            (args.output / "ccmt-cross-label-file-ids.json").read_text()
        ))
        publisher_test_exclusions.update(json.loads(
            (args.output / "ccmt-publisher-test-file-ids.json").read_text()
        ))
    reference = [r for path in args.reference for r in read_manifest(path)]
    audited, exclusions = decontaminate(reference, rows)
    labels_by_group = defaultdict(set)
    for row in audited:
        labels_by_group[row["group"]].add(row["label"])
    publisher_test_groups = {
        row["group"] for row in audited if row["candidate_id"] in publisher_test_exclusions
    }
    publisher_cross_label_groups = {
        row["group"] for row in audited if row["candidate_id"] in ccmt_exclusions
    }
    for row in audited:
        touches_test = row["group"] in publisher_test_groups
        row["hash_screen"] = "flagged" if row["split"] == "quarantine" or touches_test else "clear"
        if args.source == "ccmt":
            row["publisher_test_exact_match"] = row["candidate_id"] in publisher_test_exclusions
            row["publisher_test_group_excluded"] = touches_test
        row["cross_label_group"] = (
            len(labels_by_group[row["group"]]) > 1 or row["group"] in publisher_cross_label_groups
        )
        row["split"] = "quarantine"
        row["training_status"] = (
            "excluded_hash_flag" if row["hash_screen"] == "flagged" or row["cross_label_group"]
            else "held_for_source_review"
        )
    if audited:
        with (args.output / "reviews.csv").open("x", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(audited[0]))
            writer.writeheader()
            writer.writerows(audited)
    report = {
        **details,
        "references": {str(path): manifest_digest(path) for path in args.reference},
        "checked": len(rows),
        "labels": dict(Counter(r["label"] for r in audited)),
        "decoded_hashes": len({r["sha256"] for r in audited}),
        "duplicate_groups": len(labels_by_group),
        "hash_screen_exclusions": exclusions,
        "cross_label_groups": sum(len(labels) > 1 for labels in labels_by_group.values()),
        "cross_label_records": sum(r["cross_label_group"] for r in audited),
        "dimensions": dict(Counter(r["dimensions"] for r in audited)),
        "timestamp_kinds": dict(Counter(r["timestamp_kind"] for r in audited)),
        "admitted": 0,
    }
    if args.source == "ccmt":
        report["publisher_test_group_excluded_checked_images"] = sum(
            row["publisher_test_group_excluded"] for row in audited
        )
    (args.output / "review.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
