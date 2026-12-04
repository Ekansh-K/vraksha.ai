"""Build overlap references from the historical publishers' original files."""

import argparse
import csv
import hashlib
import io
import json
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath

from vriksha.catalog import PLANTDOC_LABELS, PLANTWILD_LABELS
from vriksha.data import image_hashes
from vriksha.disease_data import CDS_LABELS, cds_inventory
from vriksha.download import REPOSITORY as PLANTDOC_REPOSITORY, REVISION as PLANTDOC_REVISION, fetch
from vriksha.external import WILD_REVISION, WILD_SHA256, file_sha256
from vriksha.field import download_file


def fingerprint(image, label, source, split, byte_sha256):
    decoded, perceptual = image_hashes(image)
    return {
        "label": label, "source": source, "official_split": split, "leaf": "",
        "sha256": decoded, "dhash": f"{perceptual:016x}", "file_sha256": byte_sha256,
    }


def plantwild(archive_path):
    if file_sha256(archive_path) != WILD_SHA256:
        raise ValueError("PlantWild archive must match the historically pinned bytes")
    with zipfile.ZipFile(archive_path) as archive:
        photos = []
        for member in archive.infolist():
            key = PurePosixPath(member.filename)
            if (
                len(key.parts) == 3 and key.parts[0] == "plantwild_v2"
                and key.parts[1] in PLANTWILD_LABELS
                and key.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
                and not member.is_dir()
            ):
                photos.append(member)
        if len({member.filename for member in photos}) != len(photos):
            raise ValueError("Repeated PlantWild archive member names")

        def scan(member):
            data = archive.read(member)
            label = PLANTWILD_LABELS[PurePosixPath(member.filename).parts[1]]
            return fingerprint(
                io.BytesIO(data), label, "plantwild_v2", "", hashlib.sha256(data).hexdigest()
            )

        with ThreadPoolExecutor(max_workers=4) as pool:
            rows = list(pool.map(scan, sorted(photos, key=lambda item: item.filename)))
    return rows, {"revision": WILD_REVISION, "archive_sha256": WILD_SHA256}


def cds_folder(archive_path, records):
    with zipfile.ZipFile(archive_path) as archive:
        members = {
            PurePosixPath(member.filename).name: member
            for member in archive.infolist()
            if not member.is_dir()
        }
        if sum(not member.is_dir() for member in archive.infolist()) != len(members):
            raise ValueError("Repeated CD&S names in the publisher folder archive")
        if set(members) != {record["name"] for record in records}:
            raise ValueError("CD&S folder contents differ from the publisher inventory")
        rows = []
        for record in records:
            member = members[record["name"]]
            if member.file_size != record["bytes"]:
                raise ValueError("CD&S source size differs from the inventory")
            data = archive.read(member)
            digest = hashlib.sha256(data).hexdigest()
            if digest != record["sha256"]:
                raise ValueError("CD&S source SHA-256 differs from the inventory")
            rows.append(fingerprint(
                io.BytesIO(data), CDS_LABELS[record["condition"]], "field_cds_us", "test", digest
            ))
    return rows


def cds(output, folder_archives=None):
    inventory = cds_inventory(output)
    records = [record for record in inventory if record["split"] == "test"]
    if len({record["id"] for record in records}) != len(records):
        raise ValueError("Repeated original CD&S publisher test IDs")

    def scan(record):
        identity, version, digest = record["id"], record["version"], record["sha256"]
        if len(identity) != 24 or any(char not in "0123456789abcdef" for char in identity):
            raise ValueError("Unexpected OSF file ID")
        url = (
            f"https://files.osf.io/v1/resources/s6ru5/providers/osfstorage/{identity}"
            f"?action=download&version={int(version)}"
        )
        photo = download_file(url, output / "images" / (identity + ".jpg"), digest)
        if photo.stat().st_size != record["bytes"]:
            raise ValueError("CD&S source size differs from the inventory")
        return fingerprint(photo, CDS_LABELS[record["condition"]], "field_cds_us", "test", digest)

    rows, remaining = [], []
    for condition in CDS_LABELS:
        selected = [record for record in records if record["condition"] == condition]
        archive = folder_archives / f"{condition}-test.zip" if folder_archives else None
        if archive is not None and archive.is_file():
            rows.extend(cds_folder(archive, selected))
        else:
            remaining.extend(selected)
    with ThreadPoolExecutor(max_workers=8) as pool:
        rows.extend(pool.map(scan, remaining))
    return rows, {
        "publisher": "https://osf.io/s6ru5/",
        "inventory_sha256": file_sha256(output / "cds-original-inventory.json"),
        "publisher_split": "test",
    }


def plantdoc(archive_path):
    tree_url = (
        f"https://api.github.com/repos/{PLANTDOC_REPOSITORY}/git/trees/"
        f"{PLANTDOC_REVISION}?recursive=1"
    )
    tree = json.loads(fetch(tree_url))
    if tree["truncated"]:
        raise ValueError("Require the complete pinned PlantDoc Git tree")
    rows = []
    prefix = f"PlantDoc-Dataset-{PLANTDOC_REVISION}/"
    # Read ZIP members directly because some publisher names contain '?' on Windows.
    with zipfile.ZipFile(archive_path) as archive:
        for item in tree["tree"]:
            key = PurePosixPath(item["path"])
            if (
                item["type"] != "blob" or len(key.parts) != 3 or key.parts[0] != "test"
                or key.parts[1] not in PLANTDOC_LABELS
                or key.suffix.lower() not in {".jpg", ".jpeg", ".png"}
            ):
                continue
            data = archive.read(prefix + item["path"])
            git_blob = f"blob {len(data)}\0".encode() + data
            if hashlib.sha1(git_blob).hexdigest() != item["sha"]:
                raise ValueError("PlantDoc ZIP image differs from its pinned Git object")
            rows.append(fingerprint(
                io.BytesIO(data), PLANTDOC_LABELS[key.parts[1]], "plantdoc", "test",
                hashlib.sha256(data).hexdigest(),
            ))
    return rows, {
        "revision": PLANTDOC_REVISION, "git_tree_sha1": tree["sha"], "publisher_split": "test",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", choices=("plantwild", "cds", "plantdoc"))
    parser.add_argument("--plantwild-archive", type=Path)
    parser.add_argument("--plantdoc-archive", type=Path)
    parser.add_argument("--cds-folder-archives", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if (args.source == "plantwild") != (args.plantwild_archive is not None):
        parser.error("Supply the historically pinned archive for PlantWild only")
    if (args.source == "plantdoc") != (args.plantdoc_archive is not None):
        parser.error("Supply the pinned Git ZIP archive for PlantDoc only")
    if args.cds_folder_archives is not None and args.source != "cds":
        parser.error("CD&S folder archives apply only to CD&S")
    output = args.output_dir
    output.mkdir(exist_ok=True, parents=True)
    manifest = output / f"{args.source}-publisher-fingerprints.csv"
    provenance_path = manifest.with_suffix(".provenance.json")
    if manifest.exists() or provenance_path.exists():
        raise ValueError("Preserve the existing fingerprint export")
    if args.source == "plantwild":
        rows, provenance = plantwild(args.plantwild_archive)
    elif args.source == "cds":
        rows, provenance = cds(output, args.cds_folder_archives)
    else:
        rows, provenance = plantdoc(args.plantdoc_archive)
    if not rows:
        raise ValueError("The publisher source supplied no fingerprints")
    with manifest.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    report = {
        **provenance,
        "manifest_sha256": file_sha256(manifest),
        "rows": len(rows),
        "role": "Publisher fingerprint export for overlap screening",
        "historical_evaluation_manifest_recovered": False,
    }
    with provenance_path.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
