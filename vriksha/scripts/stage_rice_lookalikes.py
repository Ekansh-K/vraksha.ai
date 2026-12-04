"""Stage a fixed sample from the original Hasan v2 archive using verified ZIP ranges."""

import argparse
import hashlib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath
from time import sleep, time_ns
from zipfile import ZipFile

import requests

from vriksha.adaptation import save_json
from vriksha.cohort_audit import decode_zip_member
from vriksha.range_archive import RangeArchive


URL = ("https://data.mendeley.com/public-files/datasets/hx6f852hw4/files/"
       "bb4d2847-1cab-4e56-aa7a-4aa73f6dcdfc/file_downloaded")
ARCHIVE_SIZE = 1664385692
PUBLISHER_SHA256 = "eb1e804ae414250d7a333a1c3820c49a520c2f09e2e6a38f280e90f58a4f62fb"
SAMPLE_COUNT = 24
MAPPING = {"Bacterial Leaf Blight": "bacterial_leaf_blight", "Leaf scald": "leaf_scald",
           "Narrow Brown Leaf Spot": "narrow_brown_spot"}


class SegmentSession(requests.Session):
    def get(self, url, **kwargs):
        segment = kwargs["headers"]["Range"].removeprefix("bytes=")
        for attempt in range(4):
            try:
                params = {"segment": segment}
                if attempt:
                    params["request"] = time_ns()
                response = super().get(url, params=params, **kwargs)
                if (response.status_code == 206
                        and response.headers.get("Content-Range", "").startswith(f"bytes {segment}/")):
                    return response
                status = response.status_code
                response.close()
                raise ValueError(f"Invalid publisher ZIP range {segment}, HTTP {status}")
            except (requests.RequestException, ValueError):
                if attempt == 3:
                    raise
                sleep(0.4 * (attempt + 1))


def archive_stream(url=URL, size=ARCHIVE_SIZE):
    stream = RangeArchive(url, size)
    stream.session.close()
    stream.session = SegmentSession()
    return stream


def sample(output):
    photos = output / "hasan-images"
    photos.mkdir(parents=True, exist_ok=True)
    with archive_stream() as stream, ZipFile(stream) as archive:
        members = sorted(archive.infolist(), key=lambda item: item.header_offset)
    collected = {label: [] for label in MAPPING.values()}
    ends = [member.header_offset for member in members[1:]] + [ARCHIVE_SIZE]
    for info, end in zip(members, ends, strict=True):
        path = PurePosixPath(info.filename)
        if (len(path.parts) == 3 and path.parts[0] == "Original Images" and path.parts[1] in MAPPING
                and path.suffix.lower() in {".jpg", ".jpeg", ".png"}):
            collected[MAPPING[path.parts[1]]].append((info, end))
    selected = [(label, info, end) for label, records in collected.items() for info, end in
                sorted(records, key=lambda record: hashlib.sha256(record[0].filename.encode()).hexdigest())[:SAMPLE_COUNT]]
    if any(len(records) < SAMPLE_COUNT for records in collected.values()):
        raise ValueError("The release changed or is missing a requested class")

    def extract(item):
        label, info, end = item
        count = end - info.header_offset
        if not 0 < count <= 8 * 1024 * 1024:
            raise ValueError("Selected ZIP record outside the range budget")
        with archive_stream() as stream:
            stream.seek(info.header_offset)
            image = decode_zip_member(stream.read(count), info)
        member_hash = hashlib.sha256(info.filename.encode()).hexdigest()
        path = photos / (member_hash + PurePosixPath(info.filename).suffix.lower())
        path.write_bytes(image)
        return {"source": "hasan_rice_v2", "archive_member": info.filename, "path": str(path.resolve()),
                "label": label, "file_sha256": hashlib.sha256(image).hexdigest()}

    with ThreadPoolExecutor(max_workers=6) as pool:
        rows = list(pool.map(extract, selected))
    save_json(rows, output / "hasan-rows.json")
    save_json({"origin": URL, "publisher_zip_sha256": PUBLISHER_SHA256, "full_archive_verified": False,
               "member_checks": "ZIP directory length and member CRC",
               "available_by_label": {key: len(records) for key, records in collected.items()},
               "sampled_by_label": dict(Counter(row["label"] for row in rows))}, output / "hasan-stage.json")
    print(dict(Counter(row["label"] for row in rows)), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    sample(parser.parse_args().output)
