"""Extend pepper provenance checks and prepare exact tomato-export comparison."""

import argparse
import hashlib
import json
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "cropcare/src"))
from cropcare.adaptation import save_json
from cropcare.external import file_sha256
from cropcare.range_archive import RangeArchive
from cropcare.release_evidence import match_annotation_export, publisher_hash_overlap

from cropcare.data import read_manifest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--export-directory",
        type=Path,
        help="Optional original YOLOv8 export with data.yaml and all train/valid/test labels",
    )
    args = parser.parse_args()
    artifacts = ROOT / "cropcare/artifacts"
    research = ROOT / "scratch/cropcare/research"
    output = artifacts / "source-provenance-followup"
    output.mkdir(exist_ok=True)
    parent_path = artifacts / "disease-training.csv"
    frozen = [
        parent_path,
        artifacts / "plantwild-evaluation.csv",
        artifacts / "cds-reserved.csv",
        artifacts / "adaptation-pilot/confirmation/adapt-dino-9c84e9d6d28c.pt",
    ]
    snapshots = [
        artifacts / "source-release-audit/w9drvtxg9g-v1-files.json",
        artifacts / "field-intake/source-followup/annotation-inventory.json",
        research / "pepper-figshare-metadata.json",
        research / "pepper-figshare-zip-inventory.json",
        research / "agml-tomato-card.txt",
        research / "tomato-aiub.docx",
        research / "tomato-aiub.txt",
        research / "tomato-roboflow-v1-download.txt",
        research / "tomato-roboflow-v1-dataset.txt",
        ROOT / "cropcare/src/cropcare/release_evidence.py",
        Path(__file__),
    ]
    identity = {
        "recipe": "source-provenance-followup-v1",
        "frozen": {str(p): file_sha256(p) for p in frozen},
        "inputs": {str(p): file_sha256(p) for p in snapshots},
        "pepper_figshare_sample": "16 SHA256-name-ranked entries that already match original training basenames; compare real bytes and archive CRC; never open existing validation/test photos",
        "train_changes": False,
    }
    protocol = output / "protocol.json"
    if protocol.exists() and json.loads(protocol.read_text()) != identity:
        raise ValueError("Source audit identity changed")
    save_json(identity, protocol)
    parent = read_manifest(parent_path)
    training = [
        row
        for row in parent
        if row["split"] == "train" and row["label"] == "Pepper,_bell___healthy"
    ]
    training = [{**row, "file_sha256": file_sha256(row["path"])} for row in training]
    publisher = json.loads(
        (artifacts / "source-release-audit/w9drvtxg9g-v1-files.json").read_text()
    )
    overlap = publisher_hash_overlap(publisher, training)
    save_json(overlap, output / "pepper-publisher-hash-overlap.json")
    archive = json.loads((research / "pepper-figshare-zip-inventory.json").read_text())
    healthy = [
        row
        for row in archive["records"]
        if "/Pepper__bell___healthy/" in row["name"] and row["bytes"]
    ]
    old_names = {Path(row["path"]).name for row in parent}
    training_by_name = {Path(row["path"]).name: row for row in training}
    eligible = [row for row in healthy if Path(row["name"]).name in training_by_name]
    eligible.sort(key=lambda row: hashlib.sha256(row["name"].encode()).hexdigest())
    photo_dir = research / "pepper-figshare-training-matches"
    photo_dir.mkdir(exist_ok=True)
    meta = json.loads((research / "pepper-figshare-metadata.json").read_text())[
        "files"
    ][0]
    receipt = output / "figshare-byte-receipt.json"
    observations = []
    with RangeArchive(
        meta["download_url"], meta["size"], max_bytes=2 * 1024 * 1024
    ) as stream:
        with zipfile.ZipFile(stream) as z:
            for record in eligible[:16]:
                saved = photo_dir / Path(record["name"]).name
                if not saved.exists():
                    saved.write_bytes(z.read(record["name"]))
                # Reading an existing cache still verifies its ZIP CRC and bytes
                # against the original training file, without opening its pixels.
                content = saved.read_bytes()
                import zlib

                if (
                    zlib.crc32(content) != record["crc"]
                    or len(content) != record["bytes"]
                ):
                    raise ValueError("Sample member bytes/CRC changed")
                original = training_by_name[saved.name]
                observations.append(
                    {
                        "archive_member": record["name"],
                        "sample_path": str(saved),
                        "file_sha256": hashlib.sha256(content).hexdigest(),
                        "original_training_path": original["path"],
                        "exact_byte_match": hashlib.sha256(content).hexdigest()
                        == original["file_sha256"],
                    }
                )
        transfer = {
            "bytes_this_run": stream.transferred,
            "requests_this_run": stream.requests,
        }
    if not receipt.exists():
        save_json(
            {
                "archive_url": meta["download_url"],
                "published_size": meta["size"],
                "range_transfer": transfer,
                "archive_md5_checked": False,
                "members": observations,
            },
            receipt,
        )
    prior_receipt = json.loads(receipt.read_text())
    if prior_receipt["members"] != observations:
        raise ValueError("Previously sampled source bytes changed")
    save_json(
        {
            "publisher_source": "https://figshare.com/articles/dataset/Pepper_Leaf_DataSet/29298239",
            "healthy_archive_entries": len(healthy),
            "healthy_basenames_already_in_parent": sum(
                Path(row["name"]).name in old_names for row in healthy
            ),
            "healthy_basenames_in_original_training": len(eligible),
            "sampled_training_matches": len(observations),
            "sampled_exact_byte_matches": sum(
                row["exact_byte_match"] for row in observations
            ),
            "receipt_sha256": file_sha256(receipt),
            "archive_md5_checked": False,
            "protected_photographs_opened": 0,
            "decision": "No new healthy field evidence: all healthy filenames are checked against existing metadata; byte equality is claimed only for the fixed training-only sample. No images admitted.",
        },
        output / "pepper-figshare-overlap.json",
    )
    inventory = json.loads(
        (
            artifacts / "field-intake/source-followup/annotation-inventory.json"
        ).read_text()
    )
    if args.export_directory:
        import yaml

        export = args.export_directory.resolve()
        config_path = export / "data.yaml"
        config = yaml.safe_load(config_path.read_text())
        if not isinstance(config, dict):
            raise ValueError("Expected an export YAML mapping")
        files = {
            (split, path.name): path.read_bytes()
            for split in ["train", "valid", "test"]
            for path in (export / split / "labels").glob("*.txt")
        }
        result = match_annotation_export(inventory, files, config)
        result["config_sha256"] = file_sha256(config_path)
        save_json(result, output / "candidate-export-check.json")
    # Demonstrate that the cached publisher labels alone never supply a mapping.
    cached = {
        (row["publisher_split"], row["filename"]): (
            research
            / "targetspot-annotation-text"
            / row["publisher_split"]
            / row["filename"]
        ).read_bytes()
        for row in inventory
    }
    label_check = match_annotation_export(inventory, cached, {})
    save_json(label_check, output / "cached-tomato-label-check.json")
    for path, digest in {**identity["frozen"], **identity["inputs"]}.items():
        if file_sha256(path) != digest:
            raise ValueError("Pinned source or parent changed")
    report = {
        "pepper_w9_publisher_files": len(publisher),
        "pepper_w9_exact_training_byte_matches": overlap[
            "publisher_files_exactly_in_training"
        ],
        "pepper_figshare_healthy_entries": len(healthy),
        "pepper_figshare_existing_basenames": sum(
            Path(row["name"]).name in old_names for row in healthy
        ),
        "pepper_figshare_sample_byte_matches": sum(
            row["exact_byte_match"] for row in observations
        ),
        "tomato_cached_annotation_exact_match": label_check[
            "annotation_release_exact_match"
        ],
        "tomato_numeric_mapping_verified": False,
        "tomato_findings": {
            "author_institution_deposit": "Public DOCX contains abstract and publication metadata only, no numeric mapping or embedded export",
            "agml_mirror": "689 images,2278 boxes, with category names still literal 0..6. Do not merge its top-level train split; publisher roles remain in a separate split column",
            "roboflow_v1": "Counts match known release but authenticated export is required for the exact YAML; name/count similarity does not verify authorship or ID mapping",
        },
        "training_images_admitted": 0,
        "labels_changed": 0,
        "teacher_parent_protected_hashes_unchanged": True,
        "protected_photographs_opened": 0,
        "next_evidence": "Exact publisher export data.yaml plus matching 689 split/filename/byte hashes and acquisition provenance; verified original bell-pepper captures with healthy labels, usable image rights and capture-group identities",
    }
    save_json(report, output / "source-status.json")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
