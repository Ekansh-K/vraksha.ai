"""Prepare source-licensed public packages without changing frozen research inputs.

This command prepares files only. Publish with the account selector after review.
"""

import argparse
import csv
import hashlib
import json
import re
import shutil
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "cropcare/artifacts"
PARENT = ARTIFACTS / "potato-admission/research-training.csv"
OWNER = "ekanshkhullar"
SOURCES = {
    "plantvillage": {
        "url": "https://github.com/spMohanty/PlantVillage-Dataset",
        "license": "CC-BY-SA-3.0",
        "license_evidence": "https://huggingface.co/datasets/mohanty/PlantVillage/blob/main/README.md",
        "creators": "Sharada P. Mohanty, David P. Hughes and Marcel Salathe",
        "note": "Controlled images; only color photographs from the 19 supported conditions. Existing duplicate and leaf groups are retained.",
    },
    "plantdoc": {
        "url": "https://github.com/pratikkayal/PlantDoc-Dataset/tree/5467f6012d78d1c446145d5f582da6096f852ae8",
        "license": "CC-BY-4.0",
        "license_evidence": "https://github.com/pratikkayal/PlantDoc-Dataset/blob/5467f6012d78d1c446145d5f582da6096f852ae8/LICENSE.txt",
        "creators": "Davinder Singh, Naman Jain, Pranjali Jain, Pratik Kayal, Sudhakar Kumawat and Nipun Batra",
        "note": "Publisher CC BY 4.0 release of cropped web photographs; original photograph provenance remains incomplete. These are not verified independent field captures.",
    },
    "field_tomato_bd": {
        "url": "https://data.mendeley.com/datasets/rnbsw72zb5/1",
        "license": "CC-BY-4.0",
        "creators": "Mangsura Kabir Oni and Tabia Tanzin Prama",
        "note": "Only the explicitly admitted healthy-leaf subset. Binary diseased labels were not converted into specific pathogens.",
    },
    "field_maize_bd": {
        "url": "https://data.mendeley.com/datasets/vy629dngm8/1",
        "license": "CC-BY-4.0",
        "creators": "MD Hasan Ahmad",
        "note": "Mapped original maize photographs only. Duplicate groups do not establish separate farms or capture sessions.",
    },
    "field_potato_id": {
        "url": "https://data.mendeley.com/datasets/ptz377bwb8/1",
        "license": "CC-BY-4.0",
        "creators": "Nabila Husna Shabrina, Siwi Indarti, Rina Maharani, Dinar Ajeng Kristiyanti, Irmawati Irmawati, Niki Prastomo and Tika Adillah M",
        "note": "Only the admitted healthy subset; broad fungi and phytophthora labels were not converted into exact blights.",
    },
    "irish_potato": {
        "url": "https://zenodo.org/records/8286529",
        "license": "CC-BY-4.0",
        "creators": "Hudson Laizer, Neema Mduma, Dina Machuve, Tumaini Lyimo, Claire Babirye, Jenifa Swai and Adam Siwingwa",
        "note": "Bounded admitted research subset. Publisher reports pathologist labels; one AI quality review does not supply independent pathology. Capture guards are source/day components, not verified farms.",
    },
}
PACKAGES = {
    "plantvillage": ("cropcare-plantvillage-19-development", "vriksha.ai PlantVillage 19-condition Development", "CC-BY-SA-3.0", {"plantvillage"}),
    "field": ("cropcare-field-training-development", "vriksha.ai Field Training and Development", "CC-BY-4.0", set(SOURCES) - {"plantvillage"}),
    "models": ("cropcare-preserved-research-models", "vriksha.ai Preserved Research Models", "apache-2.0", set()),
}
PROTECTED = [
    ARTIFACTS / "plantwild-evaluation.csv",
    ARTIFACTS / "cds-reserved.csv",
    ARTIFACTS / "digigreen-potato-audit/intake/candidates.csv",
]
PRIVATE = re.compile(r"/home/|/tmp/|KGAT_|\bAKIA[A-Z0-9]{16}\b|\bghp_[A-Za-z0-9]+|-----BEGIN .*PRIVATE KEY|[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}")


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while block := stream.read(4 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def read_csv(path):
    with Path(path).open(newline="") as stream:
        return list(csv.DictReader(stream))


def write_json(path, value):
    content = json.dumps(value, indent=2, ensure_ascii=False) + "\n"
    if PRIVATE.search(content):
        raise ValueError("Public metadata contains private path or credential material")
    path.write_text(content)


def eligible_rows(parent, protected, sources):
    """Exclude entire parent groups touching any held-out fingerprint or path."""
    held = [r for r in parent if r["split"] not in {"train", "val"}] + protected
    digests = {r["sha256"] for r in held if r.get("sha256")}
    groups = {r["group"] for r in held if r.get("group")}
    paths = {r["path"] for r in held if r.get("path")}
    groups |= {r["group"] for r in parent if r["sha256"] in digests or r["path"] in paths}
    selected, excluded = [], Counter()
    for index, row in enumerate(parent):
        if row["source"] not in sources or row["split"] not in {"train", "val"}:
            continue
        if row["group"] in groups or row["sha256"] in digests or row["path"] in paths:
            excluded[row["source"]] += 1
        else:
            selected.append((index, row))
    role_groups = defaultdict(set)
    for _, row in selected:
        role_groups[row["group"]].add(row["split"])
    if any(len(roles) > 1 for roles in role_groups.values()):
        raise ValueError("A duplicate group crosses public training/development roles")
    return selected, dict(excluded)


def export_data(directory, selected_sources):
    expected_parent = json.loads((ARTIFACTS / "potato-admission/admission.json").read_text())["manifest_sha256"]
    if sha(PARENT) != expected_parent:
        raise ValueError("Admitted parent manifest changed")
    parent = read_csv(PARENT)
    protected = [row for path in PROTECTED for row in read_csv(path)]
    selected, excluded = eligible_rows(parent, protected, selected_sources)
    admission = {int(r["manifest_index"]): r for r in read_csv(ARTIFACTS / "potato-admission/admission-index.csv")}
    records = []
    for source in sorted(selected_sources):
        seen = set()
        source_rows = [(i, r) for i, r in selected if r["source"] == source]
        with zipfile.ZipFile(directory / f"{source}-images.zip", "w", compression=zipfile.ZIP_STORED, allowZip64=True) as archive:
            for index, row in source_rows:
                original = Path(row["path"])
                file_hash = sha(original)
                suffix = original.suffix.lower()
                if suffix not in {".jpg", ".jpeg", ".png", ".webp"}:
                    raise ValueError("Unexpected image format")
                relative = f"images/{source}/{file_hash}{suffix}"
                if relative not in seen:
                    # Only image bytes are copied, without local file names or archive ownership.
                    info = zipfile.ZipInfo(relative, date_time=(2026, 1, 1, 0, 0, 0))
                    info.external_attr = 0o100644 << 16
                    with original.open("rb") as reader, archive.open(info, "w", force_zip64=True) as writer:
                        shutil.copyfileobj(reader, writer, length=1024 * 1024)
                    seen.add(relative)
                item = {**row, "path": relative, "file_sha256": file_hash,
                        "capture_guard": "", "capture_group_status": "not_verified"}
                if source == "irish_potato":
                    record = admission[index]
                    if record["split"] != row["split"] or record["duplicate_group"] != row["group"]:
                        raise ValueError("Potato admission identity changed")
                    item.update(capture_guard=record["capture_guard"], capture_group_status="source_day_guard_not_verified_farm")
                records.append(item)
        print(f"Prepared {source}: {len(source_rows)} rows, {len(seen)} image files", flush=True)
    fields = list(parent[0]) + ["file_sha256", "capture_guard", "capture_group_status"]
    with (directory / "manifest.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    if PRIVATE.search((directory / "manifest.csv").read_text()):
        raise ValueError("Public manifest contains private metadata")
    expected_files = {r["path"]: r["file_sha256"] for r in records}
    verified = set()
    for archive_path in sorted(directory.glob("*-images.zip")):
        with zipfile.ZipFile(archive_path) as archive:
            for name in archive.namelist():
                if name in verified or name not in expected_files:
                    raise ValueError("Archive contains an unexpected or repeated file")
                digest = hashlib.sha256()
                with archive.open(name) as stream:
                    while block := stream.read(4 * 1024 * 1024):
                        digest.update(block)
                if digest.hexdigest() != expected_files[name]:
                    raise ValueError("Archived image differs from its original file")
                verified.add(name)
    if verified != set(expected_files) or sha(PARENT) != expected_parent:
        raise ValueError("Incomplete archive or changed parent")
    write_json(directory / "sources.json", {s: SOURCES[s] for s in sorted(selected_sources)})
    summary = {
        "recipe": "public-source-licensed-development-export-v1",
        "parent_manifest_sha256": sha(PARENT),
        "protected_manifest_sha256": [sha(p) for p in PROTECTED],
        "rows": len(records), "duplicate_groups": len({r["group"] for r in records}),
        "train_rows": sum(r["split"] == "train" for r in records),
        "development_rows": sum(r["split"] == "val" for r in records),
        "conditions": sorted({r["label"] for r in records}),
        "protected_overlap_rows_excluded": excluded,
        "capture_groups_independently_verified": 0,
        "omissions": ["All test and quarantine rows", "Protected PlantWild, reserved CD&S and prospective Digital Green", "All CD&S images, redistribution permission unresolved", "Mixed-provenance additional tomato source", "Unadmitted candidate collections"],
        "image_modifications": "None; byte-identical images with content-addressed filenames",
        "archived_images_sha256_verified": len(verified),
        "new_manifest_identity": True, "exact_teacher_training_reproduction": False,
        "original_frozen_manifests_changed": False,
    }
    write_json(directory / "summary.json", summary)
    text = "# vriksha.ai research data\n\n"
    text += f"This package contains {len(records)} training/development rows across {len(summary['conditions'])} conditions. "
    text += "It is a licensed-source subset of existing research inputs, with its own manifest identity. It does not exactly reproduce the teacher's training data.\n\n"
    text += "Extract each `*-images.zip` into this directory. Run `python restore_public_data.py . --output manifest-local.csv` to verify every file and create an absolute-path manifest for this machine. The script also supports archives already expanded by Kaggle. Original frozen manifests are not replaced.\n\n"
    text += "`sha256` is the original decoded-image fingerprint. `file_sha256` verifies the original file bytes. `group`, `leaf`, `official_split` and `split` retain the existing identities and roles. `val` means repeatedly inspected development data, not calibration or final evaluation. Derivatives and duplicate groups are not independent captures. A source/day capture guard is not a verified farm. No independent northern India field reliability is established.\n\n"
    text += "The current classifier has zero accepted-diagnosis coverage and no promoted deployment model. Data publication does not change this. Missing healthy bell-pepper field provenance and tomato target-spot verification remain unresolved.\n\n"
    text += "## Attribution and terms\n\nImages remain under their source licenses. Source titles, contributors, version links and limitations are recorded below and in `sources.json`. Photo bytes were not modified. Filenames and the manifest layout were changed for portability. No source author endorses vriksha.ai. The material is supplied without warranties under the applicable Creative Commons license.\n\n"
    for source in sorted(selected_sources):
        info = SOURCES[source]
        text += f"- {source}: {info['creators']}. [{info['url']}]({info['url']}). {info['license']}. {info['note']}\n"
    text += "\nProtected cohorts, publisher test rows, quarantined candidates, private records and sources with unresolved redistribution permission are excluded. See `summary.json` for omissions and overlap exclusions.\n"
    (directory / "README.md").write_text(text)
    shutil.copy2(ROOT / "tools/restore_public_data.py", directory / "restore_public_data.py")


def export_models(directory):
    import numpy as np
    import torch

    registry = json.loads((ROOT / "vriksha/models.json").read_text())
    names = {"teacher": "teacher.pt", "potato-correction": "potato-correction.npz", "supplied-crop-head": "supplied-crop-head.npz"}
    entries = []
    for model in registry["models"]:
        if model["name"] not in names:
            continue
        source = ROOT / model["path"]
        if sha(source) != model["sha256"]:
            raise ValueError("Frozen model changed")
        if source.suffix == ".pt":
            bundle = torch.load(source, map_location="cpu", weights_only=True)
            metadata = {k: v for k, v in bundle.items() if k != "state_dict"}
            if PRIVATE.search(json.dumps(metadata)) or bundle["threshold"] != 1.01:
                raise ValueError("Model metadata or acceptance policy requires review")
        else:
            with np.load(source, allow_pickle=False) as values:
                strings = [v.tolist() for v in (values[k] for k in values.files) if v.dtype.kind in "US"]
                if PRIVATE.search(json.dumps(strings)):
                    raise ValueError("Model head contains private metadata")
        destination = directory / names[model["name"]]
        shutil.copy2(source, destination)
        entries.append({"name": model["name"], "file": destination.name, "sha256": sha(destination), "role": model["role"], "promoted": False})
    write_json(directory / "models.json", {"models": entries, "accepted_coverage": 0, "candidate_promoted": False})
    (directory / "README.md").write_text(
        "# vriksha.ai preserved research models\n\n"
        "Byte-identical copies of the automatic 19-condition teacher, conditional potato correction and supplied-crop research head. Original SHA-256 identities are in `models.json`. No model is promoted. The teacher threshold remains 1.01 and accepted-diagnosis coverage remains zero. These are research rankings, not reliable disease diagnoses.\n\n"
        "The potato correction improved inspected potato development accuracy but regressed on late blight. Supplied-crop development results used known-crop diagnostic inputs, not recorded farmer choices. Neither establishes independent field performance across all four crops.\n\n"
        "Install the vriksha.ai source package with its foundation dependencies. Automatic rankings use `vriksha predict --bundle teacher.pt --image /path/to/photo.jpg`. The supplied-crop diagnostic uses `python -m vriksha.supplied_crop_inference --teacher teacher.pt --head supplied-crop-head.npz --image /path/to/photo.jpg --crop potato`. The residual NPZ is consumed by the existing conditional comparison code; it is not a standalone deployment model.\n\n"
        "The machine-bound calibration specification is omitted. Rejected checkpoints, optimizer states, feature caches, private records and protected photographs are omitted. This is a model handoff, not exact training reproduction; some original training sources cannot currently be rehosted.\n\n"
        "## License and attribution\n\n"
        "DINOv2-small by Meta AI, Oquab et al., Apache License 2.0. Source: https://github.com/facebookresearch/dinov2. Hugging Face checkpoint: https://huggingface.co/facebook/dinov2-small/tree/ed25f3a31f01632728cabb09d1542f84ab7b0056.\n\n"
        "vriksha.ai research modifications include supervised adaptation, the 19-condition classifier and potato correction heads. This public release is distributed under Apache License 2.0. No upstream endorsement is implied. See LICENSE.txt and NOTICE.txt.\n"
    )
    (directory / "NOTICE.txt").write_text("DINOv2\nCopyright (c) Meta Platforms, Inc. and affiliates.\nhttps://github.com/facebookresearch/dinov2\n\nvriksha.ai modifications: supervised research adaptation, 19-condition classifier and potato correction heads. No operational diagnosis approval.\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", choices=PACKAGES)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--license-file", type=Path, required=True)
    args = parser.parse_args()
    directory = args.output.resolve()
    if directory.exists():
        raise ValueError("Choose a new directory; do not overwrite reviewed packages")
    slug, title, license_name, sources = PACKAGES[args.package]
    directory.mkdir(parents=True)
    if args.package == "models":
        export_models(directory)
    else:
        export_data(directory, sources)
    shutil.copy2(args.license_file, directory / "LICENSE.txt")
    description = (directory / "README.md").read_text()
    write_json(directory / "dataset-metadata.json", {"id": f"{OWNER}/{slug}", "title": title, "licenses": [{"name": license_name}], "description": description})
    # Kaggle consumes the descriptor instead of including it in downloaded files.
    checksums = {p.name: {"sha256": sha(p), "bytes": p.stat().st_size} for p in sorted(directory.iterdir()) if p.is_file() and p.name != "dataset-metadata.json"}
    write_json(directory / "checksums.json", checksums)
    print(json.dumps({"prepared": True, "id": f"{OWNER}/{slug}", "files": len(checksums) + 1, "bytes": sum(v["bytes"] for v in checksums.values()), "uploaded": False}), flush=True)


if __name__ == "__main__":
    main()
