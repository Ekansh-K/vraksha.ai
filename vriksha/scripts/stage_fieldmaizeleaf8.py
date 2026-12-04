"""Stage a bounded northern leaf blight and healthy sample from FieldMaizeLeaf-8."""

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


CLASSES = {
    "Northern Leaf Blight": ("Corn_(maize)___Northern_Leaf_Blight", 535, 24),
    "Healthy Leaf": ("Corn_(maize)___healthy", 496, 16),
}


def main(args):
    release = json.loads(args.publisher.read_bytes())
    item, = release["files"]
    if (release["id"] != 22162541 or item["key"] != "FieldMaizeLeaf-8.zip"
            or item["checksum"] != "md5:24099baa14337926d9112f3cfed94b80"):
        raise ValueError("Use the pinned publisher release")
    url, size = item["links"]["self"], item["size"]
    with archive_stream(url, size) as remote, ZipFile(remote) as zipped:
        members = sorted(zipped.infolist(), key=lambda row: row.header_offset)
    ends = [member.header_offset for member in members[1:]] + [size]
    chosen = []
    for folder, (label, expected, count) in CLASSES.items():
        eligible = [(member, end) for member, end in zip(members, ends, strict=True)
                    if PurePosixPath(member.filename).parent.as_posix() == folder
                    and PurePosixPath(member.filename).suffix.lower() in {".jpg", ".jpeg"}]
        if len(eligible) != expected:
            raise ValueError(f"Unexpected image count in {folder}")
        ordered = sorted(eligible, key=lambda pair: hashlib.sha256(pair[0].filename.encode()).hexdigest())
        chosen.extend((label, member, end) for member, end in ordered[:count])
    photos = args.output / "photos"
    photos.mkdir(parents=True, exist_ok=True)

    def stage(job):
        label, member, end = job
        count = end - member.header_offset
        if not 0 < count <= 24 * 1024 * 1024:
            raise ValueError("A sampled member exceeds the transfer limit")
        with archive_stream(url, size) as remote:
            remote.seek(member.header_offset)
            data = decode_zip_member(remote.read(count), member)
        member_id = hashlib.sha256(member.filename.encode()).hexdigest()
        path = photos / f"{member_id}.jpg"
        path.write_bytes(data)
        metadata = capture_metadata(path)
        return {"path": str(path.resolve()), "label": label, "source": "fieldmaizeleaf8_v1",
                "file_sha256": hashlib.sha256(data).hexdigest(), "archive_member": member.filename,
                "observed_day": metadata["observed_day"], "timestamp_kind": metadata["timestamp_kind"]}

    with ThreadPoolExecutor(5) as pool:
        rows = list(pool.map(stage, chosen))
    save_json(rows, args.output / "test.json")
    print(dict(Counter(row["label"] for row in rows)), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--publisher", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    main(parser.parse_args())
