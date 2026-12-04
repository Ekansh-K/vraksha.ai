"""Stage fixed Jashore rice field examples using the publisher's class archives."""

import argparse
import hashlib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import requests

from stage_rice_lookalikes import archive_stream
from vriksha.adaptation import save_json
from vriksha.cohort_audit import capture_metadata, decode_zip_member


SOURCE = "jashore_riceleaf_06_v1"
URL = "https://data.mendeley.com/public-api/datasets/4sdw6gstgs/files"
BRANCHES = {
    "blb.zip": ("bacterial_leaf_blight", 18), "brown spot.zip": ("brown_spot", 14),
    "healthy.zip": ("healthy", 14), "tungro.zip": ("tungro", 14),
}


def stage(output):
    photos = output / "jashore-photos"
    photos.mkdir(parents=True, exist_ok=True)
    response = requests.get(URL, params={"folder_id": "9a4f83a3-f108-499a-be30-f79ebb59d6a1", "version": 1},
                            timeout=(10, 20))
    response.raise_for_status()
    archives = {entry["filename"]: entry for entry in response.json()}
    save_json([archives[name] for name in BRANCHES], output / "jashore-publisher.json")
    chosen = []
    for name, (label, count) in BRANCHES.items():
        item = archives[name]
        url = item["content_details"]["download_url"]
        size = item["size"]
        with archive_stream(url, size) as stream, ZipFile(stream) as archive:
            members = sorted(archive.infolist(), key=lambda member: member.header_offset)
        ends = [member.header_offset for member in members[1:]] + [size]
        images = [(member, end) for member, end in zip(members, ends, strict=True)
                  if PurePosixPath(member.filename).suffix.lower() in {".jpg", ".jpeg"}]
        if len(images) < count:
            raise ValueError(f"Too few JPEGs in the publisher archive {name}")
        selected = sorted(images, key=lambda pair: hashlib.sha256(pair[0].filename.encode()).hexdigest())[:count]
        chosen.extend((label, url, size, member, end) for member, end in selected)

    def download(record):
        label, url, size, member, end = record
        count = end - member.header_offset
        if not 0 < count <= 9 * 1024 * 1024:
            raise ValueError("The ZIP member falls outside the bounded transfer size")
        with archive_stream(url, size) as stream:
            stream.seek(member.header_offset)
            data = decode_zip_member(stream.read(count), member)
        path = photos / f"{hashlib.sha256((label + member.filename).encode()).hexdigest()}.jpg"
        path.write_bytes(data)
        capture = capture_metadata(path)
        return {"source": SOURCE, "label": label, "path": str(path.resolve()), "archive_member": member.filename,
                "file_sha256": hashlib.sha256(data).hexdigest(), "observed_day": capture["observed_day"],
                "timestamp_kind": capture["timestamp_kind"]}

    with ThreadPoolExecutor(6) as pool:
        rows = list(pool.map(download, chosen))
    save_json(rows, output / "jashore-rows.json")
    print(dict(Counter(row["label"] for row in rows)), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    stage(parser.parse_args().output)
