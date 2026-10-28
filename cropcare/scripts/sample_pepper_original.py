"""Decode three bounded original-archive samples for crop/provenance review only."""

import io
import json
import sys
from pathlib import Path

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "cropcare/src"), str(ROOT / "scratch/cropcare/tools")]
import rarfile
from cropcare.adaptation import save_json
from cropcare.external import file_sha256
from cropcare.range_archive import RangeArchive


def main():
    cache = ROOT / "scratch/cropcare/research/next-field-evidence"
    prefix = cache / "pepper-original-prefix.rar"
    root_path = ROOT / "scratch/cropcare/research/pepper-fresh/root.json"
    details = next(
        r["content_details"]
        for r in json.loads(root_path.read_text())
        if r["filename"] == "original.rar"
    )
    if not prefix.exists():
        with RangeArchive(
            details["download_url"], details["size"], max_bytes=128 * 1024
        ) as remote:
            prefix.write_bytes(remote.read(128 * 1024))
    samples = []
    with rarfile.RarFile(prefix, errors="stop") as archive:
        entries = [
            r
            for r in archive.infolist()
            if r.filename.lower().endswith(".jpg") and r.file_size < 1024 * 1024
        ][:3]
        for index, entry in enumerate(entries):
            path = cache / f"pepper-original-{index}.jpg"
            if not path.exists():
                path.write_bytes(archive.read(entry))
            with Image.open(io.BytesIO(path.read_bytes())) as image:
                image.load()
                size = list(image.size)
            samples.append(
                {
                    "archive_member": entry.filename,
                    "crc": entry.CRC,
                    "path": str(path),
                    "sha256": file_sha256(path),
                    "size": size,
                }
            )
    montage = Image.new("RGB", (3 * 280, 280), "white")
    for i, row in enumerate(samples):
        with Image.open(row["path"]) as image:
            image = ImageOps.exif_transpose(image).convert("RGB")
            image.thumbnail((275, 275))
            montage.paste(image, (i * 280, 0))
    montage.save(cache / "pepper-original-review.jpg")
    save_json(
        {
            "recipe": "pepper-original-three-provenance-samples-v1",
            "inputs": {
                str(Path(__file__)): file_sha256(Path(__file__)),
                str(prefix): file_sha256(prefix),
            },
            "samples": samples,
            "crc_checked_by_rarfile": True,
            "archive_complete": False,
            "training_images_admitted": 0,
            "disease_labels_verified": False,
            "model_predictions": 0,
            "protected_test_archive_opened": False,
        },
        cache / "pepper-original-samples.json",
    )
    print(
        json.dumps({"samples": len(samples), "archive_complete": False, "admitted": 0})
    )


if __name__ == "__main__":
    main()
