"""Audit the JAAS v11 COCO export without adding it to any split."""

import argparse
import hashlib
import io
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

from PIL import Image

from vriksha.adaptation import save_json
from vriksha.data import image_hashes, manifest_digest, read_manifest
from vriksha.external import decontaminate, file_sha256


COCO_PATH = "train/_annotations.coco.json"


def read_export(archive):
    members = [entry for entry in archive.infolist() if not entry.is_dir()]
    names = {entry.filename for entry in members}
    if len(names) != len(members) or any(entry.file_size > 8 * 1024**2 for entry in members):
        raise ValueError("Duplicate or oversized ZIP member")
    data = json.loads(archive.read(COCO_PATH))
    if str(data["info"]["version"]) != "11":
        raise ValueError("Expected the JAAS COCO v11 export")
    images = {image["id"]: image for image in data["images"]}
    classes = {row["id"]: row["name"] for row in data["categories"]}
    if len(images) != len(data["images"]) or len(classes) != len(data["categories"]):
        raise ValueError("Repeated COCO image or category ID")
    expected = {COCO_PATH, "README.dataset.txt", "README.roboflow.txt"}
    for image in images.values():
        path = PurePosixPath(image["file_name"])
        if path.parts != (path.name,) or not re.fullmatch(r"[\w.\-]+\.jpg", path.name, re.I):
            raise ValueError("Unexpected COCO image filename")
        expected.add(f"train/{path.name}")
    if len(expected) != len(images) + 3 or names != expected:
        raise ValueError("COCO image inventory does not match archive")
    boxes = defaultdict(list)
    seen_annotations = set()
    for annotation in data["annotations"]:
        if annotation["id"] in seen_annotations:
            raise ValueError("Repeated COCO annotation ID")
        seen_annotations.add(annotation["id"])
        image = images[annotation["image_id"]]
        label = classes[annotation["category_id"]]
        x, y, width, height = annotation["bbox"]
        valid = (
            all(map(math.isfinite, (x, y, width, height)))
            and x >= 0 and y >= 0 and width > 0 and height > 0
            and x + width <= image["width"] and y + height <= image["height"]
        )
        boxes[image["id"]].append((label, (x, y, width, height), valid))
    return data, images, boxes


def audit(archive_path, references):
    with ZipFile(archive_path) as archive:
        data, images, boxes = read_export(archive)
        if damaged := archive.testzip():
            raise ValueError(f"Corrupt ZIP entry: {damaged}")
        rows, photo_info, video_frames = [], [], defaultdict(set)
        reference_ids = set()
        for i, image in images.items():
            filename = image["file_name"]
            match = re.fullmatch(r"(.+)\.rf\.([0-9a-f]{32})\.jpg", filename)
            if match is None or match[2] in reference_ids:
                raise ValueError("Unexpected or repeated Roboflow image ID")
            reference_ids.add(match[2])
            if frame := re.fullmatch(r"(.+)_frame_(\d+)_jpg", match[1]):
                video_frames[frame[1]].add(i)
            content = archive.read(f"train/{filename}")
            with Image.open(io.BytesIO(content)) as preview:
                if preview.size != (image["width"], image["height"]):
                    raise ValueError("COCO image dimensions differ from the JPEG")
                exif = preview.getexif()
                original_time = bool(exif.get_ifd(34665).get(36867, exif.get(36867)))
            sha, dhash = image_hashes(io.BytesIO(content))
            rows.append({
                "source": "jaas_v11", "label": "unmapped:jaas_v11", "official_split": "train",
                "leaf": "", "sha256": sha, "dhash": f"{dhash:016x}",
                "file_sha256": hashlib.sha256(content).hexdigest(),
            })
            photo_info.append({"image_id": i, "parent_filename": match[1], "exif_capture_time": original_time})
    reference_details = {}
    combined_reference = []
    for reference in references:
        reference_rows = read_manifest(reference)
        byte_hashes = {row.get("file_sha256") for row in reference_rows}
        decoded_hashes = {row["sha256"] for row in reference_rows}
        comparison, _ = decontaminate(reference_rows, rows)
        reference_details[str(reference)] = {
            "rows": len(reference_rows),
            "manifest_sha256": manifest_digest(reference),
            "byte_matches": sum(row["file_sha256"] in byte_hashes for row in rows),
            "decoded_matches": sum(row["sha256"] in decoded_hashes for row in rows),
            "group_overlap": sum(row["split"] == "quarantine" for row in comparison),
        }
        combined_reference.extend(reference_rows)
    comparisons, _ = decontaminate(combined_reference, rows)
    photo_info = [
        dict(info, duplicate_group=row["group"], overlaps_reference=row["split"] == "quarantine")
        for info, row in zip(photo_info, comparisons)
    ]
    return {
        "archive_sha256": file_sha256(archive_path),
        "runner_sha256": file_sha256(__file__),
        "images": len(images),
        "image_count_by_category": dict(Counter(
            label for found in boxes.values() for label in {label for label, _, _ in found}
        )),
        "box_count_by_category": dict(Counter(label for found in boxes.values() for label, _, _ in found)),
        "invalid_box_count_by_category": dict(Counter(
            label for found in boxes.values() for label, _, valid in found if not valid
        )),
        "defined_categories": [entry["name"] for entry in data["categories"]],
        "same_image_healthy_and_unhealthy": sum(
            {"Healthy", "Unhealthy"} <= {label for label, _, valid in found if valid}
            for found in boxes.values()
        ),
        "archive_license": data["licenses"],
        "publisher_partition": "train only",
        "video_frame_count": sum(map(len, video_frames.values())),
        "video_filename_families": len(video_frames),
        "coco_date_captured_values": len({image.get("date_captured") for image in images.values()}),
        "jpeg_original_capture_timestamps": sum(item["exif_capture_time"] for item in photo_info),
        "distinct_byte_hashes": len({row["file_sha256"] for row in rows}),
        "distinct_decoded_hashes": len({row["sha256"] for row in rows}),
        "reference_checks": reference_details,
        "source_overlap_images": sum(item["overlaps_reference"] for item in photo_info),
        "distinct_screened_image_groups": len({item["duplicate_group"] for item in photo_info}),
        "excluded_from_disease_fitting_and_qualification": True,
        "photo_info": photo_info,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--reference", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.archive, args.reference)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_json(result, args.output)
    print(json.dumps({key: value for key, value in result.items() if key != "photo_info"}, indent=2))
