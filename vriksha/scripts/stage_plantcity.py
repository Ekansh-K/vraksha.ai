"""Stage a preselected crop sample from the PlantCity v4 original-photo archive."""

import argparse
import hashlib
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

from stage_rice_lookalikes import archive_stream
from vriksha.adaptation import save_json
from vriksha.cohort_audit import capture_metadata, decode_zip_member


ARCHIVE_ID = "cc5d2e50-03cd-450c-a444-4c6f48683d45"
ARCHIVE_SHA256 = "db1bd5624f42aceebff4d8ff08f99257b0608ac712a8bf5bf7f1e676d68bfffa"
TOMATO = {
    "tomato_bacterial_spot": ("Tomato___Bacterial_spot", 30),
    "tomato_septoria_leaf": ("Tomato___Septoria_leaf_spot", 30),
    "tomato_healthy_leaf": ("Tomato___healthy", 30),
    "tomato_early_blight": ("Tomato___Early_blight", 10),
    "tomato_late_blight": ("Tomato___Late_blight", 10),
    "tomato_leaf_mold": ("Tomato___Leaf_Mold", 10),
}
MAIZE = {
    "Corn gray leaf spot": ("Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot", 30),
    "Corn Normal leaf": ("Corn_(maize)___healthy", 30),
}


def stage(args):
    classes = {"tomato": TOMATO, "maize": MAIZE}[args.crop]
    inventory = json.loads(args.publisher.read_bytes())
    archive_info, = (row for row in inventory if row["id"] == ARCHIVE_ID and row["filename"] == "test.zip")
    details = archive_info["content_details"]
    if details["sha256_hash"] != ARCHIVE_SHA256:
        raise ValueError("Use the pinned PlantCity v4 test archive")
    url, size = details["download_url"], archive_info["size"]
    with archive_stream(url, size) as stream, ZipFile(stream) as archive:
        members = sorted(archive.infolist(), key=lambda item: item.header_offset)
    ends = [member.header_offset for member in members[1:]] + [size]
    folders = {name: [] for name in classes}
    for member, end in zip(members, ends, strict=True):
        path = PurePosixPath(member.filename)
        if len(path.parts) == 3 and path.parts[0] == "test" and path.suffix.lower() in {".jpg", ".jpeg"}:
            if path.parts[1] in folders:
                folders[path.parts[1]].append((member, end))
    # The paper and v4 original-photo inventory both give this total.
    if sum(not member.is_dir() for member in members) != 10667:
        raise ValueError("PlantCity original-photo inventory changed")
    chosen = []
    for name, (label, count) in classes.items():
        if len(folders[name]) < count:
            raise ValueError(f"PlantCity lacks sampled class {name}")
        ordered = sorted(folders[name], key=lambda pair: hashlib.sha256(pair[0].filename.encode()).hexdigest())
        chosen.extend((label, member, end) for member, end in ordered[:count])
    photos = args.output / "photos"
    photos.mkdir(parents=True, exist_ok=True)

    def stage_member(item):
        label, member, end = item
        count = end - member.header_offset
        if not 0 < count <= 8 * 1024 * 1024:
            raise ValueError("Selected PlantCity file falls outside the transfer budget")
        with archive_stream(url, size) as stream:
            stream.seek(member.header_offset)
            contents = decode_zip_member(stream.read(count), member)
        name = hashlib.sha256(member.filename.encode()).hexdigest()
        path = photos / f"{name}.jpg"
        path.write_bytes(contents)
        meta = capture_metadata(path)
        return {"source": "plantcity_v4", "path": str(path.resolve()), "label": label, "crop": args.crop,
                "file_sha256": hashlib.sha256(contents).hexdigest(), "archive_member": member.filename,
                "observed_day": meta["observed_day"], "timestamp_kind": meta["timestamp_kind"]}

    with ThreadPoolExecutor(6) as pool:
        rows = list(pool.map(stage_member, chosen))
    save_json(rows, args.output / "test.json")
    save_json({"publisher_archive_sha256": ARCHIVE_SHA256, "full_archive_verified": False,
               "member_crc_checked": len(rows), "available": {name: len(group) for name, group in folders.items()},
               "sample_counts": dict(Counter(row["label"] for row in rows))}, args.output / "stage.json")
    print(dict(Counter(row["label"] for row in rows)), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--crop", choices=("tomato", "maize"), default="tomato")
    parser.add_argument("--publisher", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    stage(parser.parse_args())
