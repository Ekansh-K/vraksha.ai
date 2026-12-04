"""Stage additional single-label Pretoria photos for a fixed maize comparison."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath
from time import sleep
from zipfile import ZipFile

import requests

from vriksha.adaptation import save_json
from vriksha.cohort_audit import capture_metadata, decode_zip_member
from vriksha.range_archive import RangeArchive


COUNTS = {"NCLB": 20, "GLS": 12, "CR": 12, "NoFoliarSymptoms": 12}
LABELS = {
    "NCLB": "Corn_(maize)___Northern_Leaf_Blight",
    "GLS": "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
    "CR": "Corn_(maize)___Common_rust_",
    "NoFoliarSymptoms": "Corn_(maize)___healthy",
}


def run(args):
    publisher = json.loads((args.release / "publisher.json").read_bytes())
    files = {item["name"]: item for item in publisher["files"]}
    annotations = args.release / "Database.csv"
    if hashlib.md5(annotations.read_bytes()).hexdigest() != files["Database.csv"]["supplied_md5"]:
        raise ValueError("Pretoria publisher annotations differ from the published checksum")
    earlier = json.loads(args.previous.read_bytes())
    inspected = {Path(row["path"]).name for row in earlier}
    with annotations.open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    flags = list(rows[0])[2:]
    chosen = {}
    for flag, count in COUNTS.items():
        eligible = [r["filePath"] for r in rows if r["filePath"] not in inspected
                    and [name for name in flags if r[name] == "1"] == [flag]]
        ordered = sorted(eligible, key=lambda name: hashlib.sha256(f"pretoria-followup:{name}".encode()).hexdigest())
        if len(ordered) < count:
            raise ValueError(f"Insufficient single-label candidates for {flag}")
        chosen.update({f"leaf_images/{name}": flag for name in ordered[:count]})
    archive = files["leaf_images.zip"]
    photos = args.output / "photos"
    photos.mkdir(parents=True, exist_ok=True)
    for attempt in range(3):
        try:
            with RangeArchive(archive["download_url"], archive["size"]) as remote, ZipFile(remote) as zipped:
                members = {name: zipped.getinfo(name) for name in chosen}
            break
        except (ValueError, requests.RequestException):
            if attempt == 2:
                raise
            sleep(attempt + 1)

    def stage(name):
        member = members[name]
        if not 0 < member.file_size <= 20 * 1024 * 1024:
            raise ValueError("Unexpected Pretoria member size")
        for attempt in range(3):
            try:
                with RangeArchive(archive["download_url"], archive["size"]) as remote:
                    remote.seek(member.header_offset)
                    image = decode_zip_member(remote.read(30 + len(name.encode()) + member.compress_size + 1024), member)
                break
            except (ValueError, requests.RequestException):
                if attempt == 2:
                    raise
                sleep(attempt + 1)
        path = photos / PurePosixPath(name).name
        path.write_bytes(image)
        metadata = capture_metadata(path)
        return {"path": str(path.resolve()), "source": "pretoria_maize_v1", "label": LABELS[chosen[name]],
                "flag": chosen[name], "file_sha256": hashlib.sha256(image).hexdigest(),
                "observed_day": metadata["observed_day"], "timestamp_kind": metadata["timestamp_kind"]}

    with ThreadPoolExecutor(6) as pool:
        added = list(pool.map(stage, chosen))
    save_json(added, args.output / "new.json")
    save_json(earlier + added, args.output / "combined.json")
    print(dict(Counter(row["flag"] for row in added)), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("release", "previous", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    run(parser.parse_args())
