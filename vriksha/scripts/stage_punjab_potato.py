"""Stage a fixed sample from the author's public three-class potato test folder."""

import argparse
import hashlib
import html
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import sleep

import requests

from vriksha.adaptation import save_json


TEST_FOLDER = "1xRypv9ehSLBe5lLxziA3821xvcDGiFSI"
CLASSES = {
    "Early_Blight": ("Potato___Early_blight", 162), "Late_Blight": ("Potato___Late_blight", 141),
    "Healthy": ("Potato___healthy", 102),
}


def folder_items(folder_id):
    response = requests.get("https://drive.google.com/embeddedfolderview", params={"id": folder_id}, timeout=(10, 20))
    response.raise_for_status()
    items = re.findall(r'<div class="flip-entry".*?</a>', response.text, re.DOTALL)
    return {html.unescape(re.search(r'<div class="flip-entry-title">(.*?)</div>', item)[1]):
            re.search(r'id="entry-([A-Za-z0-9_-]+)"', item)[1] for item in items}


def run(output):
    folders = folder_items(TEST_FOLDER)
    if folders.keys() != CLASSES.keys():
        raise ValueError("The linked test folder has an unexpected class list")
    index = {label: folder_items(folder) for label, folder in folders.items()}
    work = []
    for label, (catalog, count) in CLASSES.items():
        if len(index[label]) != count or any(not name.lower().endswith((".jpg", ".jpeg")) for name in index[label]):
            raise ValueError(f"The publisher file listing changed for {label}")
        chosen = sorted(index[label], key=lambda name: hashlib.sha256(name.encode()).hexdigest())[:24]
        work.extend((catalog, name, index[label][name]) for name in chosen)
    photos = output / "photos"
    photos.mkdir(parents=True, exist_ok=True)
    save_json(index, output / "test-folder-index.json")

    def download(row):
        label, name, file_id = row
        for attempt in range(3):
            try:
                with requests.get("https://drive.usercontent.google.com/download",
                                  params={"id": file_id, "export": "download"}, stream=True,
                                  timeout=(10, 20)) as response:
                    response.raise_for_status()
                    data = response.raw.read(1024 * 1024 + 1)
                if len(data) > 1024 * 1024 or not data.startswith(b"\xff\xd8\xff"):
                    raise ValueError("The publisher response is not a bounded JPEG")
                break
            except (requests.RequestException, ValueError):
                if attempt == 2:
                    raise
                sleep(attempt + 1)
        path = photos / f"{file_id}.jpg"
        path.write_bytes(data)
        return {"source": "punjab_pld_published_test", "label": label, "path": str(path.resolve()),
                "publisher_filename": name, "file_sha256": hashlib.sha256(data).hexdigest()}

    with ThreadPoolExecutor(5) as pool:
        rows = list(pool.map(download, work))
    save_json(rows, output / "test.json")
    print(dict(Counter(row["label"] for row in rows)), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args().output)
