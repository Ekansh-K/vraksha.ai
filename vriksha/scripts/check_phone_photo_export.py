"""Verify an Android leaf-study ZIP and replay its photo-quality checks."""

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import BadZipFile, ZipFile

from vriksha.leaf_diagnostic import target_crop
from vriksha.models import decode_image
from vriksha.photo_api import MAX_UPLOAD, retake_reason


def inspect_export(path):
    with ZipFile(path) as archive:
        items = archive.infolist()
        names = {item.filename for item in items}
        required = {"selection.json", "original.jpg"}
        if len(items) != len(names) or not required <= names <= required | {"closeup.jpg"}:
            raise ValueError("The ZIP must contain selection.json, original.jpg and an optional closeup.jpg")
        if archive.getinfo("selection.json").file_size > 4096:
            raise ValueError("The selection record is too large")
        record = json.loads(archive.read("selection.json"))
        if not isinstance(record, dict):
            raise ValueError("The selection record must be a JSON object")

        images = {}
        for key in ("original", "closeup"):
            filename = f"{key}.jpg"
            if filename not in names:
                if key in record or f"{key}_sha256" in record:
                    raise ValueError(f"The ZIP is missing {filename}")
                continue
            if record.get(key) != filename or not 0 < archive.getinfo(filename).file_size <= MAX_UPLOAD:
                raise ValueError(f"Invalid filename or size for {filename}")
            data = archive.read(filename)
            if hashlib.sha256(data).hexdigest() != record.get(f"{key}_sha256"):
                raise ValueError(f"SHA-256 mismatch for {filename}")
            images[key] = decode_image(data)

    box = record.get("tap_box")
    if box is not None:
        images["zoomed_leaf"] = target_crop(images["original"], box, margin=0)
    check_sharpness = record.get("crop_hint") == "tomato"
    return {
        "export": path.name, "crop_hint": record.get("crop_hint"), "selection_present": box is not None,
        "views": {
            name: {"pixels": list(image.size), "photo_quality_issue": retake_reason(image, check_sharpness=check_sharpness)}
            for name, image in images.items()
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exports", nargs="+", type=Path)
    args = parser.parse_args()
    try:
        results = [inspect_export(path) for path in args.exports]
    except (BadZipFile, OSError, ValueError, TypeError) as error:
        parser.exit(2, f"Could not verify the photo export: {error}\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
