"""Versioned field training sources, with protected evaluation data excluded."""

import csv
import hashlib
import json
import time
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

from .catalog import CATALOG
from .data import FIELDS, check_manifest, image_hashes, manifest_digest, read_manifest
from .external import decontaminate, file_sha256

SOURCES = {
    "rnbsw72zb5": {
        "source": "field_tomato_bd",
        "sha256": "5d3ca45803b0a3391e0cdaa3017db09cdd1119bac3725a8667356cdc090c9536",
    },
    "vy629dngm8": {
        "source": "field_maize_bd",
        "sha256": "575628df92e69c169fa82c8506253d7d5886a8931605bf765f0e2577022dc479",
    },
    "ptz377bwb8": {"source": "field_potato_id"},
}


def public_json(url):
    response = requests.get(
        url, headers={"User-Agent": "vriksha.ai academic research/0.1"}, timeout=60
    )
    response.raise_for_status()
    return response.json()


def download_file(url, target, sha256):
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and file_sha256(target) == sha256:
        return target
    temporary = target.with_suffix(".partial")
    for attempt in range(3):
        try:
            with (
                requests.get(url, stream=True, timeout=(30, 60)) as response,
                temporary.open("wb") as stream,
            ):
                response.raise_for_status()
                for chunk in response.iter_content(4 * 1024 * 1024):
                    stream.write(chunk)
            break
        except requests.RequestException:
            if attempt == 2:
                raise
            time.sleep(attempt + 1)
    if file_sha256(temporary) != sha256:
        raise ValueError(f"Source checksum mismatch for {target.name}")
    temporary.replace(target)
    return target


def import_field_sources(destination):
    """Import original labeled photos only. Broad disease families are excluded."""
    destination = Path(destination)
    scratch = Path(__file__).resolve().parents[3] / "scratch/cropcare"
    scratch.mkdir(parents=True, exist_ok=True)
    images, provenance = [], []
    for dataset_id, config in SOURCES.items():
        base = f"https://data.mendeley.com/public-api/datasets/{dataset_id}"
        folder = (
            "root"
            if dataset_id != "ptz377bwb8"
            else "90fa4a30-0306-491c-875b-29958782e9f8"
        )
        records = public_json(f"{base}/files?folder_id={folder}&version=1&$limit=1000")
        if not records:
            raise ValueError(f"No source files found for {dataset_id}")
        provenance.append(
            {
                "doi": f"10.17632/{dataset_id}.1",
                "version": 1,
                "source": config["source"],
                "license": "CC BY 4.0",
                "metadata": records,
            }
        )
        if dataset_id == "ptz377bwb8":

            def get_potato(record, dataset_id=dataset_id, config=config):
                details = record["content_details"]
                target = (
                    destination / dataset_id / "Healthy" / Path(record["filename"]).name
                )
                download_file(details["download_url"], target, details["sha256_hash"])
                return {
                    "path": str(target.resolve()),
                    "label": "Potato___healthy",
                    "source": config["source"],
                    "official_split": "",
                }

            with ThreadPoolExecutor(max_workers=6) as pool:
                images.extend(pool.map(get_potato, records))
            continue
        record = records[0]
        details = record["content_details"]
        if details["sha256_hash"] != config["sha256"]:
            raise ValueError("Published archive differs from the pinned source")
        archive = download_file(
            details["download_url"], scratch / f"{dataset_id}-v1.zip", config["sha256"]
        )
        with zipfile.ZipFile(archive) as compressed:
            for name in sorted(compressed.namelist()):
                relative = Path(name)
                if (
                    relative.suffix.lower() not in {".jpg", ".jpeg", ".png"}
                    or "__MACOSX" in relative.parts
                ):
                    continue
                lowered = [part.lower().replace("_", " ") for part in relative.parts]
                if any("augment" in part for part in lowered):
                    continue
                label = None
                if dataset_id == "rnbsw72zb5" and relative.stem.upper().startswith("H"):
                    label = "Tomato___healthy"
                elif dataset_id == "vy629dngm8":
                    for folder_name, condition in {
                        "healthy": "healthy",
                        "common rust": "Common_rust_",
                        "gray leaf spot": "Cercospora_leaf_spot Gray_leaf_spot",
                    }.items():
                        if folder_name in lowered:
                            label = "Corn_(maize)___" + condition
                if not label:
                    continue
                # Retain archive directory identity to avoid same-basename collisions.
                target = destination / dataset_id / relative
                if ".." in relative.parts or relative.is_absolute():
                    raise ValueError("Unsafe source archive path")
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(compressed.read(name))
                official = (
                    "val"
                    if any(part in {"val", "valid", "validation"} for part in lowered)
                    else ""
                )
                images.append(
                    {
                        "path": str(target.resolve()),
                        "label": label,
                        "source": config["source"],
                        "official_split": official,
                    }
                )
        print(f"Imported {config['source']}", flush=True)
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "sources.json").write_text(json.dumps(provenance, indent=2))
    return images, provenance


def expand_training(manifest, protected_manifest, destination, output):
    """Preserve all old rows and splits; give new, disjoint groups train/val roles."""
    additions, sources = import_field_sources(destination)
    return append_training(manifest, protected_manifest, additions, sources, output)


def append_training(
    manifest, protected_manifest, additions, sources, output, reserved=()
):
    """Audit a new source using the same split and provenance rules as prior imports."""
    if Path(output).resolve() in {
        Path(manifest).resolve(),
        Path(protected_manifest).resolve(),
    }:
        raise ValueError("Write expanded data to a separate output manifest")
    base, protected = read_manifest(manifest), read_manifest(protected_manifest)

    def inspect(row):
        sha, dhash = image_hashes(row["path"])
        return {
            **row,
            "crop": CATALOG[row["label"]]["crop"],
            "sha256": sha,
            "dhash": f"{dhash:016x}",
            "leaf": "",
            "group": "",
            "split": "train",
        }

    with ThreadPoolExecutor(max_workers=6) as pool:
        additions = list(pool.map(inspect, additions))
    audited, exclusions = decontaminate(base + protected + list(reserved), additions)
    sources_with_validation = {
        row["source"] for row in audited if row["official_split"] == "val"
    }
    val_groups = {row["group"] for row in audited if row["official_split"] == "val"}
    retained = []
    for row in audited:
        if row["split"] == "quarantine":
            continue
        fraction = (
            int(hashlib.sha256(f"42:{row['group']}".encode()).hexdigest()[:8], 16)
            / 2**32
        )
        row["split"] = (
            "val"
            if row["group"] in val_groups
            or (row["source"] not in sources_with_validation and fraction >= 0.8)
            else "train"
        )
        retained.append(row)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(base + retained)
    check_manifest(output)
    counts = Counter((r["source"], r["label"], r["split"]) for r in retained)
    report = {
        "parent_manifest": str(Path(manifest).resolve()),
        "parent_digest": manifest_digest(manifest),
        "protected_manifest": str(Path(protected_manifest).resolve()),
        "protected_digest": manifest_digest(protected_manifest),
        "additional_reserved_images": len(reserved),
        "manifest_digest": manifest_digest(output),
        "sources": sources,
        "exclusions": exclusions,
        "added_images": len(retained),
        "added_groups": len({r["group"] for r in retained}),
        "counts": [
            {"source": s, "label": label, "split": split, "images": n}
            for (s, label, split), n in sorted(counts.items())
        ],
        "remaining_field_gaps": [
            label
            for label in CATALOG
            if not any(
                r["label"] == label
                and r["source"] != "plantvillage"
                and r["split"] == "train"
                for r in base + retained
            )
        ],
        "limitations": "Grouping uses known leaf IDs, exact decoded hashes and conservative dHash. New sources lack plant/session IDs, so capture-session independence is not established.",
    }
    output.with_suffix(".provenance.json").write_text(json.dumps(report, indent=2))
    return report
