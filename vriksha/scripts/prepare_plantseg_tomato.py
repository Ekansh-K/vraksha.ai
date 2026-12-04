"""Screen PlantSeg v7 tomato records and prepare a bounded development review."""

import argparse
import csv
import hashlib
import io
import random
import zipfile
from collections import Counter
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from run_field_source_addition import screen
from vriksha.adaptation import save_json
from vriksha.catalog import PLANTWILD_LABELS
from vriksha.data import manifest_digest, read_manifest


ARCHIVE_MD5 = "9358a66dff88cdd15c4fe009763c40a3"
SPLITS = {"Training": "train", "Validation": "val", "Test": "test"}
LICENSES = {"CC-BY-NC", "CC0"}


def tomato_rows(archive):
    with archive.open("plantseg/Metadata.csv") as source:
        return [row for row in csv.DictReader(io.TextIOWrapper(source, encoding="utf-8-sig"))
                if row["Plant"] == "Tomato"]


def member_name(row, kind, field):
    return f"plantseg/{kind}/{SPLITS[row['Split']]}/{row[field]}"


def image_record(data, row, photo):
    small = np.asarray(photo.convert("L").resize((9, 8), Image.Resampling.LANCZOS))
    dhash = np.packbits(small[:, 1:] > small[:, :-1]).tobytes().hex()
    return {"name": row["Name"], "source": "plantseg_v7", "crop": "tomato",
            "label": PLANTWILD_LABELS[row["Disease"]], "leaf": "", "official_split": SPLITS[row["Split"]],
            "file_sha256": hashlib.sha256(data).hexdigest(),
            "sha256": hashlib.sha256(str(photo.size).encode() + photo.tobytes()).hexdigest(), "dhash": dhash}


def page_key(url):
    parsed = urlsplit(url)
    return parsed.hostname, parsed.path.rstrip("/"), parsed.query


def make_review(cards, photo_root):
    for start in range(0, len(cards), 20):
        batch = cards[start:start + 20]
        sheet = Image.new("RGB", (1000, ((len(batch) + 3) // 4) * 185), "white")
        draw = ImageDraw.Draw(sheet)
        for index, row in enumerate(batch):
            with Image.open(row["path"]) as raw, Image.open(row["mask_path"]) as mask:
                photo = raw.convert("RGB")
                mask = mask.convert("L").point(lambda value: 255 if value else 0)
                overlay = Image.composite(Image.blend(photo, Image.new("RGB", photo.size, "magenta"), .34), photo, mask)
            overlay.thumbnail((240, 157))
            x, y = index % 4 * 250, index // 4 * 185
            sheet.paste(overlay, (x + (250 - overlay.width) // 2, y))
            draw.text((x + 5, y + 160), f"{row['review_id']}  {row['label'].split('___')[1]}", fill="black")
        sheet.save(photo_root / f"review-{start // 20 + 1:02}.jpg", quality=94)


def prepare(args):
    args.output.mkdir(parents=True, exist_ok=True)
    images = args.output / "training"
    images.mkdir(exist_ok=True)
    with args.archive.open("rb") as stream:
        if hashlib.file_digest(stream, "md5").hexdigest() != ARCHIVE_MD5:
            raise ValueError("PlantSeg v7 archive differs from its published checksum")
    refs = [row for path in args.reference for row in read_manifest(path)]
    skipped, inventory, candidates, protected = Counter(), Counter(), [], []
    with zipfile.ZipFile(args.archive) as archive:
        catalog = tomato_rows(archive)
        if len(catalog) != 667 or len({row["Name"] for row in catalog}) != len(catalog):
            raise ValueError("Unexpected tomato metadata")
        reserved_pages = {page_key(row["URL"]) for row in catalog if row["Split"] != "Training"}
        for row in catalog:
            split = SPLITS[row["Split"]]
            inventory[split] += 1
            data = archive.read(member_name(row, "images", "Name"))
            with Image.open(io.BytesIO(data)) as raw:
                photo = ImageOps.exif_transpose(raw).convert("RGB")
                orientation = raw.getexif().get(274, 1)
            record = image_record(data, row, photo)
            if split != "train":
                protected.append(record)
                continue
            if row["License"] not in LICENSES or not page_key(row["URL"])[0]:
                skipped["missing_image_terms_or_source_url"] += 1
                continue
            if orientation != 1:
                skipped["mask_orientation_unverified"] += 1
                continue
            mask_data = archive.read(member_name(row, "annotations", "Label file"))
            with Image.open(io.BytesIO(mask_data)) as annotation:
                mask = np.asarray(annotation.convert("L"))
                valid = annotation.size == photo.size and np.any(mask) and not np.all(mask)
            if not valid:
                skipped["empty_or_misaligned_mask"] += 1
                continue
            if page_key(row["URL"]) in reserved_pages:
                skipped["source_url_shared_with_reserved_split"] += 1
                continue
            path, mask_path = images / row["Name"], images / row["Label file"]
            if path.parent != images or mask_path.parent != images or path == mask_path:
                raise ValueError("Invalid archive image or mask name")
            path.write_bytes(data)
            mask_path.write_bytes(mask_data)
            candidates.append({**record, "path": str(path.resolve()), "mask_path": str(mask_path.resolve()),
                               "mask_sha256": hashlib.sha256(mask_data).hexdigest(),
                               "original_url": row["URL"], "image_license": row["License"]})
    screened, excluded = screen(refs + protected, candidates, set(PLANTWILD_LABELS.values()))
    rng = random.Random(2026)
    selected = []
    for label in sorted({row["label"] for row in screened}):
        pool = sorted((row for row in screened if row["label"] == label), key=lambda row: row["name"])
        rng.shuffle(pool)
        selected.extend(pool[:args.per_class])
    for i, row in enumerate(selected, start=1):
        row["review_id"] = f"PS{i:03d}"
    save_json({"archive_md5": ARCHIVE_MD5, "inventory": dict(inventory), "preflight_exclusions": dict(skipped),
               "overlap_exclusions": excluded, "eligible_fingerprint_groups": len(screened),
               "reference_sha256": {str(path): manifest_digest(path) for path in args.reference},
               "protected_photo_fingerprints": protected, "review_cases": selected}, args.output / "intake.json")
    make_review(selected, args.output)
    print(f"{len(candidates)} candidates, {len(screened)} screened groups, {len(selected)} visual review cases", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--per-class", type=int, default=14)
    prepare(parser.parse_args())
