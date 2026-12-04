"""Verify a public vriksha.ai package and write a new machine-local manifest."""

import argparse
import csv
import hashlib
import json
import shutil
import zipfile
from collections import defaultdict
from pathlib import Path


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(4 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def safe_member(root, name):
    path = (root / name).resolve()
    if not path.is_relative_to(root) or "\\" in name or not name.startswith("images/"):
        raise ValueError("Unexpected archive member path")
    return path


def image_path(root, name):
    direct = safe_member(root, name)
    if direct.exists():
        return direct
    # Kaggle expands source-images.zip into source-images/images/source/....
    parts = Path(name).parts
    if len(parts) != 3:
        raise ValueError("Unexpected image path layout")
    wrapper = (root / (parts[1] + "-images")).resolve()
    if not wrapper.is_relative_to(root):
        raise ValueError("Expanded archive directory escapes the package")
    expanded = safe_member(wrapper, name)
    return expanded if expanded.exists() else direct


def restore(root, output, extract=True):
    root = root.resolve()
    if output.exists():
        raise ValueError("Choose a new output; preserve existing manifests")
    checksums = json.loads((root / "checksums.json").read_text())
    for name, item in checksums.items():
        path = root / name
        if Path(name).name != name:
            raise ValueError("Unexpected checksum path")
        if name.endswith("-images.zip") and not path.exists():
            continue  # Kaggle may have already expanded the uploaded archive.
        if not path.is_file() or path.stat().st_size != item["bytes"] or sha(path) != item["sha256"]:
            raise ValueError(f"Package file failed verification: {name}")
    with (root / "manifest.csv").open(newline="") as stream:
        reader = csv.DictReader(stream)
        fields, rows = reader.fieldnames, list(reader)
    expected = {r["path"]: r["file_sha256"] for r in rows}
    roles, guards = defaultdict(set), defaultdict(set)
    for row in rows:
        safe_member(root, row["path"])
        if row["split"] not in {"train", "val"}:
            raise ValueError("Public package contains a non-development role")
        roles[row["group"]].add(row["split"])
        if row.get("capture_guard"):
            guards[row["capture_guard"]].add(row["split"])
    if any(len(v) > 1 for v in [*roles.values(), *guards.values()]):
        raise ValueError("A duplicate or capture guard crosses partitions")
    if extract:
        for archive_path in sorted(root.glob("*-images.zip")):
            with zipfile.ZipFile(archive_path) as archive:
                names = archive.namelist()
                if len(names) != len(set(names)):
                    raise ValueError("Duplicate archive member")
                for name in names:
                    destination = image_path(root, name)
                    if name not in expected:
                        raise ValueError("Image is not in the package manifest")
                    if destination.exists():
                        if sha(destination) != expected[name]:
                            raise ValueError("Existing image differs; no file overwritten")
                        continue
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    with archive.open(name) as source, destination.open("xb") as target:
                        shutil.copyfileobj(source, target, length=1024 * 1024)
    for name, digest in expected.items():
        path = image_path(root, name)
        if not path.is_file() or sha(path) != digest:
            raise ValueError(f"Image failed verification: {name}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows({**r, "path": str(image_path(root, r["path"]))} for r in rows)
    return {"verified": True, "rows": len(rows), "image_files": len(expected), "local_manifest_sha256": sha(output), "new_machine_identity": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--no-extract", action="store_true")
    args = parser.parse_args()
    print(json.dumps(restore(args.package, args.output.resolve(), not args.no_extract), indent=2))


if __name__ == "__main__":
    main()
