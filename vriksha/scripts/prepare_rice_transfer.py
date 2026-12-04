"""Stage deterministic publisher-original samples for rice source-transfer research."""

import argparse
import hashlib
import json
import threading
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath

from vriksha.adaptation import save_json
from vriksha.cohort_audit import decode_zip_member
from vriksha.range_archive import RangeArchive


SOURCES = {
    "riceleaf_v3": ("RiceLeafDiseaseBD.zip", ("RiceLeafDiseaseBD", "Original images"), {
        "Blast": "leaf_blast", "Brown spot": "brown_spot", "Healthy": "healthy",
    }),
    "ricey_v1": ("Original Images.zip", ("Original Images",), {
        "Leaf Blast": "leaf_blast", "Brown Spot": "brown_spot", "Healthy Rice Leaf": "healthy",
        "Bacterial Leaf Blight": "bacterial_leaf_blight",
    }),
    "rimi_v1": ("Original Images.zip", ("Original Images",), {
        "Brown Spot": "brown_spot", "Healthy Leaf": "healthy",
        "Bacterial Leaf Blight": "bacterial_leaf_blight",
    }),
}


def stage(args):
    filename, prefix, folders = SOURCES[args.source]
    item = next(row["content_details"] for row in json.loads(args.inventory.read_bytes()) if row["filename"] == filename)
    with RangeArchive(item["download_url"], item["size"]) as remote, zipfile.ZipFile(remote) as archive:
        by_label = {label: [] for label in folders.values()}
        for member in archive.infolist():
            member_path = PurePosixPath(member.filename)
            if (len(member_path.parts) == len(prefix) + 2 and member_path.parts[:len(prefix)] == prefix
                and member_path.parent.name in folders and member_path.suffix.lower() in {".jpg", ".jpeg", ".png"}):
                by_label[folders[member_path.parent.name]].append(member)

    def name_hash(member):
        return hashlib.sha256(("vriksha-rice-transfer-42/" + member.filename).encode()).hexdigest()

    selected = []
    for label, members in sorted(by_label.items()):
        if len(members) < args.per_class or len({member.filename for member in members}) != len(members):
            raise ValueError(f"Incomplete or repeated archive members for {label}")
        selected.extend((label, member) for member in sorted(members, key=name_hash)[:args.per_class])
    args.output.mkdir(parents=True, exist_ok=True)
    local = threading.local()

    def read(entry):
        label, member = entry
        suffix = PurePosixPath(member.filename).suffix.lower()
        path = args.output / (name_hash(member) + suffix)
        if member.file_size > 15 * 1024**2:
            raise ValueError("Unexpected oversized photo")
        if not hasattr(local, "remote"):
            local.remote = RangeArchive(item["download_url"], item["size"], max_bytes=240 * 1024**2)
        remote = local.remote
        if path.exists():
            content = path.read_bytes()
            if len(content) != member.file_size or zlib.crc32(content) != member.CRC:
                raise ValueError("Cached sample does not match the ZIP member")
        else:
            remote.seek(member.header_offset)
            block = remote.read(1024 + len(member.filename.encode()) + member.compress_size)
            content = decode_zip_member(block, member)
            path.write_bytes(content)
        return {
            "path": str(path.resolve()), "label": label, "source": args.source,
            "file_sha256": hashlib.sha256(content).hexdigest(), "archive_member": member.filename,
        }

    rows = []
    with ThreadPoolExecutor(5) as pool:
        for row in pool.map(read, selected):
            rows.append(row)
            if len(rows) % 30 == 0:
                print(f"Verified {len(rows)}/{len(selected)} original photos", flush=True)
    save_json(rows, args.output / "rows.json")
    save_json({
        "source": args.source, "archive_bytes": item["size"], "publisher_archive_sha256": item["sha256_hash"],
        "selection": "Fixed sha256 name order, publisher original folders only",
        "original_folder_counts": {label: len(rows) for label, rows in by_label.items()},
        "sampled_per_class": args.per_class,
    }, args.output / "protocol.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=sorted(SOURCES), required=True)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--per-class", type=int, default=48)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.per_class < 1:
        parser.error("--per-class must be positive")
    stage(args)
