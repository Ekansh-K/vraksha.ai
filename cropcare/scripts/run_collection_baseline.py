"""Audit the public manifests and run the Bangladesh maize holdout."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
import sys

from cropcare.catalog import CATALOG
from cropcare.data import check_manifest, read_manifest
from cropcare.generalization import source_fold, source_generalization
from cropcare.training import extract

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
from restore_public_data import restore, sha

SOURCE = "field_maize_bd"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plantvillage", type=Path, required=True)
    parser.add_argument("--field", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--inventory-only", action="store_true")
    parser.add_argument("--no-extract", action="store_true", help="Use expanded image packages")
    args = parser.parse_args()

    registry = json.loads((ROOT / "cropcare/public-assets.json").read_text())
    packages = {item["kind"]: item for item in registry["packages"]}
    paths = {}
    for kind in ("plantvillage", "field"):
        path = getattr(args, kind) / "manifest.csv"
        if sha(path) != packages[kind]["files"]["manifest.csv"]["sha256"]:
            raise ValueError(f"{kind} does not match the registered version 2 manifest")
        paths[kind] = path

    args.output.mkdir(parents=True)
    rows = []
    for kind, path in paths.items():
        if not args.inventory_only:
            local = args.output / f"{kind}-local.csv"
            restore(path.parent, local, extract=not args.no_extract)
            path = local
        rows.extend(read_manifest(path))

    manifest = args.output / "development.csv"
    with manifest.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    check_manifest(manifest, development_only=True)
    labels = sorted(CATALOG)
    train, validation = source_fold(rows, labels, SOURCE)
    counts = defaultdict(set)
    for row in rows:
        counts[row["source"], row["label"], row["split"]].add(row["group"])
    with (args.output / "source-condition-support.csv").open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("source", "condition", "split", "duplicate_groups"))
        writer.writerows((*key, len(groups)) for key, groups in sorted(counts.items()))
    audit = {
        "images_verified": not args.inventory_only,
        "source": SOURCE,
        "withheld_fit_groups": len(train),
        "validation_groups_by_label": {
            label: sum(rows[i]["label"] == label for i in validation)
            for label in labels
        },
    }
    (args.output / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    if not args.inventory_only:
        features = extract(manifest, args.output, kind="dinov2", development_only=True)
        source_generalization(
            manifest, features, args.output / "results.json", [SOURCE], development_only=True
        )


if __name__ == "__main__":
    main()
