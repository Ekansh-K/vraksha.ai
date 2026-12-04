"""Inventory Pretoria maize v1 and screen a fixed sample for training review."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path, PurePosixPath
import zipfile
import zlib

import requests

from vriksha.cohort_audit import capture_metadata
from vriksha.data import image_hashes, manifest_digest, read_manifest
from vriksha.external import decontaminate, file_sha256
from stage_maize_field_source import FLAGS, MAPPING, SmallRanges

RELEASE = "https://api.figshare.com/v2/articles/20237613/versions/1"
SOURCE = "candidate_maize_up_v1"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development", type=Path, required=True)
    parser.add_argument("--protected", type=Path, nargs="+", default=[])
    parser.add_argument("--sample-cache", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    paths = {}
    release = requests.get(RELEASE, timeout=30)
    release.raise_for_status()
    metadata = release.json()
    if (metadata["id"], metadata["version"], metadata["license"]["name"]) != (
        20237613, 1, "CC BY 4.0"
    ):
        raise ValueError("Unexpected publisher release or license")
    paths["publisher.json"] = args.output / "publisher.json"
    paths["publisher.json"].write_bytes(release.content)
    files = {item["name"]: item for item in metadata["files"]}
    for name in ("Database.csv", "ReadMe.txt"):
        item = files[name]
        response = requests.get(item["download_url"], timeout=30)
        response.raise_for_status()
        data = response.content
        if len(data) != item["size"] or hashlib.md5(data).hexdigest() != item["computed_md5"]:
            raise ValueError(f"Publisher checksum mismatch for {name}")
        paths[name] = args.output / name
        paths[name].write_bytes(data)

    with paths["Database.csv"].open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["imgID_id", "filePath", *FLAGS]:
            raise ValueError("Unexpected publisher label columns")
        rows = list(reader)
    if len(rows) != 2355 or len({r["filePath"] for r in rows}) != len(rows):
        raise ValueError("Unexpected publisher record count or repeated filenames")
    if any(row[flag] not in {"0", "1"} for row in rows for flag in FLAGS):
        raise ValueError("Expected binary annotations")
    signatures = {
        row["filePath"]: tuple(flag for flag in FLAGS if row[flag] == "1")
        for row in rows
    }
    counts = Counter(signatures.values())
    sample = []
    for flag in (*MAPPING, "NoFoliarSymptoms"):
        eligible = [row for row in rows if signatures[row["filePath"]] == (flag,)]
        eligible.sort(key=lambda row: hashlib.sha256(
            ("maize-up-audit-v1:" + row["filePath"]).encode()
        ).hexdigest())
        sample.extend((flag, row) for row in eligible[:3])

    report = {
        "release": RELEASE,
        "license": metadata["license"]["name"],
        "publisher_annotations": len(rows),
        "single_flag_counts": {flag: counts[flag,] for flag in FLAGS},
        "multiple_flags": sum(n for flags, n in counts.items() if len(flags) > 1),
        "no_flags": counts[()],
        "sample": [row["filePath"] for _, row in sample],
        "training_images_admitted": 0,
        "full_archive_md5_verified": False,
        "verified_farm_or_capture_groups": None,
    }
    report_path = args.output / "review.json"
    report_path.write_text(json.dumps(report, indent=2))
    print(json.dumps(report), flush=True)

    data = files["leaf_images.zip"]
    images, captures = [], {}
    images_dir = args.output / "sample"
    images_dir.mkdir()
    with SmallRanges(data["download_url"], data["size"], max_bytes=96 * 1024**2) as remote:
        with zipfile.ZipFile(remote) as archive:
            members = {}
            for info in archive.infolist():
                if info.is_dir():
                    continue
                name = PurePosixPath(info.filename)
                if len(name.parts) != 2 or name.parts[0] != "leaf_images" or name.name in members:
                    raise ValueError("Unexpected or duplicate archive member path")
                members[name.name] = info
            if set(members) != set(signatures):
                raise ValueError("Archive inventory and publisher annotations differ")
            for flag, row in sample:
                name = row["filePath"]
                info = members[name]
                if info.file_size > 20 * 1024**2:
                    raise ValueError("Sample member exceeds the size limit")
                cached = args.sample_cache / name if args.sample_cache else None
                content = cached.read_bytes() if cached and cached.is_file() else archive.read(info)
                if len(content) != info.file_size or zlib.crc32(content) != info.CRC:
                    raise ValueError(f"ZIP member verification failed for {name}")
                path = images_dir / name
                path.write_bytes(content)
                capture = capture_metadata(path)
                sha, dhash = image_hashes(path)
                captures[name] = {
                    key: capture[key] for key in ("timestamp_kind", "observed_day", "width", "height")
                }
                images.append({
                    "candidate_id": f"{SOURCE}:{name}",
                    "path": str(path.resolve()),
                    "source": SOURCE,
                    "source_label": flag,
                    "label": MAPPING.get(flag, "unmapped:NoFoliarSymptoms"),
                    "leaf": "",
                    "official_split": "",
                    "split": "test",
                    "sha256": sha,
                    "dhash": f"{dhash:016x}",
                    "file_sha256": file_sha256(path),
                })
                print(f"Verified sample member {len(images)}/{len(sample)}", flush=True)
        report["archive_image_members"] = len(members)
        report["range_bytes"] = remote.transferred

    references = [args.development, *args.protected]
    audited, exclusions = decontaminate(
        [row for path in references for row in read_manifest(path)], images
    )
    for row in audited:
        row["overlap_screen"] = "flagged" if row["split"] == "quarantine" else "clear"
        row["split"] = "quarantine"
    with (args.output / "sample-review.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(audited[0]))
        writer.writeheader()
        writer.writerows(audited)
    report["sample_exclusions"] = exclusions
    report["reference_manifests"] = {str(p): manifest_digest(p) for p in references}
    report["source_evidence_sha256"] = {name: file_sha256(p) for name, p in paths.items()}
    report["sample_member_crc_verified"] = True
    report["sample_capture_metadata"] = captures
    report_path.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
