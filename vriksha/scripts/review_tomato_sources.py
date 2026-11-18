"""Review TLID leaf archives and a fixed sample from the raw CCMT Septoria folder."""

import argparse
import csv
import hashlib
import io
import json
import zipfile
from collections import Counter, defaultdict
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
    siblings = [
        folder for folder in response.json()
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
    return {
        "distinct_publisher_file_hashes": len(hashes),
        "shared_hashes_by_sibling_folder": counts,
        "cross_label_publisher_records": len(excluded),
    }


def ccmt_rows(output):
    label = "Tomato___Septoria_leaf_spot"
    rows, unreadable = [], []
    with PacedSession(RequestPacer(0.35)) as session:
        files = inventory(session, "bwh3zbpkpv", 1, CCMT_FOLDER)
        (output / "ccmt-inventory.json").write_text(json.dumps(files, indent=2))
        selected = sorted(files, key=lambda r: hashlib.sha256(r["id"].encode()).hexdigest())[:24]
        (output / "ccmt-sample-ids.json").write_text(json.dumps([r["id"] for r in selected]))
        extracted = output / "images"
        extracted.mkdir()
        for record in selected:
            if len(record["id"]) != 36 or any(
                ch not in "0123456789abcdef-" for ch in record["id"]
            ):
                raise ValueError("Unexpected CCMT file identifier")
            info = record["content_details"]
            if info["size"] > 4 * 1024**2 or not info["download_url"].startswith(
                "https://data.mendeley.com/public-files/datasets/bwh3zbpkpv/"
            ):
                raise ValueError("Unexpected CCMT image size or download URL")
            response = session.get(info["download_url"], timeout=(15, 40))
            response.raise_for_status()
            digest = hashlib.sha256(response.content).hexdigest()
            if len(response.content) != info["size"] or digest != info["sha256_hash"]:
                raise ValueError(f"Publisher hash mismatch for {record['id']}")
            try:
                with Image.open(io.BytesIO(response.content)) as photo:
                    photo.verify()
                path = extracted / (record["id"] + ".jpg")
                path.write_bytes(response.content)
                rows.append(review_record(path, label, "ccmt_raw_v1", record["id"], digest))
            except (UnidentifiedImageError, OSError):
                unreadable.append(record["id"])
        details = ccmt_hash_screen(session, files, output)
    return rows, {
        **details,
        "publisher_records": len(files),
        "sample_size": len(selected),
        "unreadable": unreadable,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", choices=("tlid", "ccmt"))
    parser.add_argument("--inputs", type=Path)
    parser.add_argument("--reference", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.source == "tlid" and args.inputs is None:
        parser.error("--inputs is required for TLID")
    args.output.mkdir(parents=True)
    details = {}
    if args.source == "tlid":
        rows = tlid_rows(args.inputs, args.output)
    else:
        rows, details = ccmt_rows(args.output)
    ccmt_exclusions = set()
    if args.source == "ccmt":
        ccmt_exclusions.update(json.loads(
            (args.output / "ccmt-cross-label-file-ids.json").read_text()
        ))
    reference = [r for path in args.reference for r in read_manifest(path)]
    audited, exclusions = decontaminate(reference, rows)
    labels_by_group = defaultdict(set)
    for row in audited:
        labels_by_group[row["group"]].add(row["label"])
    for row in audited:
        row["hash_screen"] = "flagged" if row["split"] == "quarantine" else "clear"
        row["cross_label_group"] = (
            len(labels_by_group[row["group"]]) > 1 or row["candidate_id"] in ccmt_exclusions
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
    (args.output / "review.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
