"""Manifest preparation, duplicate grouping, and deterministic grouped splits."""

import csv
import hashlib
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from .catalog import CATALOG, PLANTDOC_LABELS

FIELDS = [
    "path",
    "label",
    "crop",
    "source",
    "official_split",
    "sha256",
    "dhash",
    "leaf",
    "group",
    "split",
]


def read_manifest(path):
    with Path(path).open(newline="") as stream:
        return list(csv.DictReader(stream))


def manifest_digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def image_hashes(path):
    with Image.open(path) as original:
        image = ImageOps.exif_transpose(original).convert("RGB")
        digest = hashlib.sha256(str(image.size).encode() + image.tobytes()).hexdigest()
        small = np.asarray(image.convert("L").resize((9, 8), Image.Resampling.LANCZOS))
        bits = small[:, 1:] > small[:, :-1]
        dhash = int.from_bytes(np.packbits(bits).tobytes(), "big")
        return digest, dhash


class Groups:
    def __init__(self, size):
        self.parents = list(range(size))

    def find(self, i):
        while self.parents[i] != i:
            self.parents[i] = self.parents[self.parents[i]]
            i = self.parents[i]
        return i

    def join(self, i, j):
        self.parents[self.find(i)] = self.find(j)


def assign_splits(rows, seed=42):
    """Join leaf identity, decoded exact duplicates, and conservative dHash matches.

    dHash distance <=2 is a duplicate candidate heuristic, not a complete detector.
    Five disjoint bands ensure every pair at that distance shares a band.
    """
    groups = Groups(len(rows))
    exact, leaves, bands = {}, {}, defaultdict(list)
    for i, row in enumerate(rows):
        if row["sha256"] in exact:
            groups.join(i, exact[row["sha256"]])
        exact[row["sha256"]] = i
        if row["leaf"]:
            if row["leaf"] in leaves:
                groups.join(i, leaves[row["leaf"]])
            leaves[row["leaf"]] = i
        value = int(row["dhash"], 16)
        candidates = set()
        for band in range(5):
            key = (band, (value >> (band * 13)) & 8191)
            candidates.update(bands[key])
            bands[key].append(i)
        for j in candidates:
            if (value ^ int(rows[j]["dhash"], 16)).bit_count() <= 2:
                groups.join(i, j)
    members = defaultdict(list)
    for i in range(len(rows)):
        members[groups.find(i)].append(i)
    for indices in members.values():
        component = [rows[i] for i in indices]
        identity = min(r["sha256"] for r in component)
        # Conflicting labels are quarantined rather than silently resolved.
        if len({r["label"] for r in component}) != 1:
            split = "quarantine"
        elif any(r["official_split"] == "test" for r in component):
            split = "test"
        else:
            fraction = (
                int(hashlib.sha256(f"{seed}:{identity}".encode()).hexdigest()[:8], 16)
                / 2**32
            )
            is_field = any(r["source"] == "plantdoc" for r in component)
            split = (
                ("train" if fraction < 0.8 else "val")
                if is_field
                else (
                    "train" if fraction < 0.7 else "val" if fraction < 0.8 else "test"
                )
            )
        for row in component:
            row["group"] = identity
            row["split"] = split
    return rows


def prepare(village, output, plantdoc=None, seed=42):
    village, output = Path(village), Path(output)
    leaf_map = json.loads((village / "leaf-map.json").read_text())
    rows = []
    for label, info in sorted(CATALOG.items()):
        for path in sorted((village / "raw/color" / label).iterdir()):
            if path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            identifier = path.stem.split("___")[-1].split("copy")[0].lower().strip()
            matches = leaf_map.get(identifier, [])
            leaf = (
                matches[0]
                if len(matches) == 1
                else next((m for m in matches if label in m), "")
            )
            rows.append(
                {
                    "path": str(path.resolve()),
                    "label": label,
                    "crop": info["crop"],
                    "source": "plantvillage",
                    "official_split": "",
                    "leaf": leaf,
                }
            )
    if plantdoc:
        for split in ("train", "test"):
            for folder in sorted((Path(plantdoc) / split).iterdir()):
                label = PLANTDOC_LABELS.get(folder.name)
                if not label:
                    continue
                for path in sorted(folder.iterdir()):
                    if path.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                        rows.append(
                            {
                                "path": str(path.resolve()),
                                "label": label,
                                "crop": CATALOG[label]["crop"],
                                "source": "plantdoc",
                                "official_split": split,
                                "leaf": "",
                            }
                        )
    valid, failures = [], []

    def inspect(row):
        try:
            digest, value = image_hashes(row["path"])
            return dict(row, sha256=digest, dhash=f"{value:016x}")
        except (OSError, ValueError, Image.DecompressionBombError) as error:
            return {"path": row["path"], "error": str(error)}

    with ThreadPoolExecutor(max_workers=6) as pool:
        for row in pool.map(inspect, rows):
            (failures if "error" in row else valid).append(row)
    assign_splits(valid, seed)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(valid)
    counts = Counter((r["source"], r["label"], r["split"]) for r in valid)
    report = {
        "seed": seed,
        "manifest_sha256": manifest_digest(output),
        "images": len(valid),
        "groups": len({r["group"] for r in valid}),
        "decode_failures": failures,
        "near_duplicate_rule": "decoded RGB SHA256 or dHash distance <=2; transitive components",
        "counts": [
            {"source": s, "label": l, "split": p, "images": n}
            for (s, l, p), n in sorted(counts.items())
        ],
    }
    output.with_suffix(".summary.json").write_text(json.dumps(report, indent=2))
    check_manifest(output)
    return report


def check_manifest(path, *, development_only=False):
    rows = read_manifest(path)
    if development_only and any(r["split"] not in {"train", "val"} for r in rows):
        raise ValueError("Development manifest must contain only train and val rows")
    required_keys = ("group", "sha256")
    keys = required_keys + (("file_sha256", "capture_guard") if development_only else ())
    for key in keys:
        splits = defaultdict(set)
        for row in rows:
            if key in required_keys or row.get(key):
                splits[row[key]].add(row["split"])
        if any(len(s) > 1 for s in splits.values()):
            raise ValueError(f"{key} crosses data partitions")
    required_splits = ("train", "val") if development_only else ("train", "val", "test")
    for label in CATALOG:
        for split in required_splits:
            if not any(
                r["label"] == label
                and r["source"] == "plantvillage"
                and r["split"] == split
                for r in rows
            ):
                raise ValueError(f"No {split} examples for {label}")
    return {
        "images": len(rows),
        "groups": len({r["group"] for r in rows}),
        "overlap": 0,
    }
