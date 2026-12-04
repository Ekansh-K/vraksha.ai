"""Fetch the selected original PlantDoc classes at a pinned Git revision."""

import hashlib
import json
import shutil
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen

from .catalog import PLANTDOC_LABELS

REPOSITORY = "pratikkayal/PlantDoc-Dataset"
REVISION = "5467f6012d78d1c446145d5f582da6096f852ae8"


def fetch(url):
    for attempt in range(3):
        try:
            with urlopen(
                Request(url, headers={"User-Agent": "vriksha.ai-research/0.1"}),
                timeout=60,
            ) as response:
                return response.read()
        except OSError:
            if attempt == 2:
                raise
            time.sleep(attempt + 1)


def download_plantdoc(destination):
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    revision = REVISION
    tree = json.loads(
        fetch(
            f"https://api.github.com/repos/{REPOSITORY}/git/trees/{revision}?recursive=1"
        )
    )
    if tree.get("truncated"):
        raise ValueError("GitHub returned an incomplete dataset inventory")
    paths = []
    unmapped = set()
    for item in tree["tree"]:
        parts = item["path"].split("/")
        if len(parts) == 3 and parts[0] in {"train", "test"} and item["type"] == "blob":
            if parts[1] in PLANTDOC_LABELS:
                paths.append(item["path"])
            else:
                unmapped.add(parts[1])
    archive_path = (
        Path(__file__).resolve().parents[3]
        / "scratch/cropcare"
        / f"plantdoc-{revision}.zip"
    )
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    if not archive_path.exists():
        partial = archive_path.with_suffix(".partial")
        url = f"https://codeload.github.com/{REPOSITORY}/zip/{revision}"
        print("Downloading the pinned PlantDoc archive", flush=True)
        with (
            urlopen(
                Request(url, headers={"User-Agent": "vriksha.ai-research/0.1"}),
                timeout=60,
            ) as response,
            partial.open("wb") as stream,
        ):
            shutil.copyfileobj(response, stream, length=1024 * 1024)
        partial.replace(archive_path)
    archive = zipfile.ZipFile(archive_path)
    prefix = f"PlantDoc-Dataset-{revision}/"

    def download(path):
        target = destination / path
        target.parent.mkdir(parents=True, exist_ok=True)
        # Compare Git's object hash so interrupted and stale files are replaced.
        expected = next(i["sha"] for i in tree["tree"] if i["path"] == path)
        content = target.read_bytes() if target.exists() else b""

        def git_hash(data):
            return hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()

        if git_hash(content) != expected:
            content = archive.read(prefix + path)
            if git_hash(content) != expected:
                raise ValueError(f"Checksum mismatch for {path}")
            target.write_bytes(content)
        return path

    with ThreadPoolExecutor(max_workers=8) as pool:
        for number, _ in enumerate(pool.map(download, paths), 1):
            if number % 100 == 0:
                print(f"PlantDoc {number}/{len(paths)}", flush=True)
    for name in ("LICENSE.txt", "README.md"):
        (destination / name).write_bytes(archive.read(prefix + name))
    archive.close()
    provenance = {
        "repository": REPOSITORY,
        "revision": revision,
        "images": len(paths),
        "label_mapping": PLANTDOC_LABELS,
        "excluded_source_labels": sorted(unmapped),
    }
    (destination / "provenance.json").write_text(json.dumps(provenance, indent=2))
    return provenance
