"""Audit existing development coverage and candidate metadata without importing images."""

import csv
import json
import sys
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "cropcare/src"))

from cropcare.adaptation import save_json
from cropcare.catalog import PLANTWILD_LABELS
from cropcare.data import manifest_digest, read_manifest
from cropcare.evaluation import data_coverage
from cropcare.external import file_sha256


def main():
    artifacts = ROOT / "cropcare/artifacts"
    output = artifacts / "fixed-replay-scaled/data-audit"
    output.mkdir(parents=True, exist_ok=True)
    manifest, parent = (
        artifacts / "tomato-training.csv",
        artifacts / "disease-training.csv",
    )
    rows, original = read_manifest(manifest), read_manifest(parent)
    assert rows[: len(original)] == original
    protected = {
        name: manifest_digest(artifacts / name)
        for name in ["plantwild-evaluation.csv", "cds-reserved.csv"]
    }
    coverage = data_coverage(manifest, output / "coverage.json")
    sources = {}
    for source in sorted({r["source"] for r in rows} - {"plantvillage"}):
        training = [r for r in rows if r["source"] == source and r["split"] == "train"]
        sources[source] = {
            "training_groups": len({r["group"] for r in training}),
            "capture_metadata_known_groups": {
                key: len({r["group"] for r in training if r.get(key)})
                for key in ["plant_id", "farm_id", "capture_session", "capture_date"]
            },
            "regional_independence_verified": False,
        }
    teacher = artifacts / "adaptation-pilot/confirmation/adapt-dino-9c84e9d6d28c.pt"
    import torch

    checkpoint = torch.load(teacher, map_location="cpu", weights_only=True)
    assert checkpoint["training_manifest"] == manifest_digest(parent)
    probabilities = np.load(teacher.with_suffix(".probabilities.npy"), mmap_mode="r")
    requests = []
    for item in coverage["classes"]:
        label = item["label"]
        indices = [
            i
            for i, r in enumerate(original)
            if r["split"] == "val"
            and r["source"] != "plantvillage"
            and r["label"] == label
            and np.isfinite(probabilities[i]).all()
        ]
        recall = (
            float(
                (
                    probabilities[indices].argmax(1)
                    == checkpoint["labels"].index(label)
                ).mean()
            )
            if indices
            else None
        )
        counts = {
            source: detail["train"]
            for source, detail in item["sources"].items()
            if source != "plantvillage" and detail["train"]
        }
        priority = (
            "missing_training"
            if not item["field_train_groups"]
            else "scarce_training"
            if item["field_train_groups"] < 20
            else "weak_recall"
            if recall is not None and recall < 0.7
            else "coverage_monitor"
        )
        requests.append(
            {
                "label": label,
                "priority": priority,
                "nonlaboratory_train_groups": item["field_train_groups"],
                "development_validation_groups": item["field_validation_groups"],
                "teacher_original_validation_recall": recall,
                "teacher_validation_images": len(indices),
                "training_groups_by_source": json.dumps(counts, sort_keys=True),
                "required_evidence": "Verified label and original capture; distinct plants/sessions with metadata; no protected-cohort overlap",
            }
        )
    rank = {
        name: i
        for i, name in enumerate(
            ["missing_training", "scarce_training", "weak_recall", "coverage_monitor"]
        )
    }
    requests.sort(key=lambda r: (rank[r["priority"]], r["label"]))
    with (output / "data-priorities.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(requests[0]))
        writer.writeheader()
        writer.writerows(requests)
    archive = ROOT / "scratch/cropcare/plantwild-v2-527a72e.zip"
    with zipfile.ZipFile(archive) as zipped:
        names = [
            name
            for name in zipped.namelist()
            if len(Path(name).parts) == 3
            and Path(name).parts[1] in PLANTWILD_LABELS
            and Path(name).suffix.lower() in {".jpg", ".jpeg", ".png"}
        ]
    wild_rows = read_manifest(artifacts / "plantwild-evaluation.csv")
    known = {"/".join(Path(r["path"]).parts[-2:]) for r in wild_rows}
    remaining = [name for name in names if "/".join(Path(name).parts[-2:]) not in known]
    candidates = [
        {
            "name": "PlantWild v2",
            "role": "protected inspected regression benchmark",
            "mapped_archive_images": len(names),
            "already_reserved_or_quarantined": len(known),
            "remaining_mapped_images": len(remaining),
            "automatic_import_allowed": False,
            "finding": "All images in currently mapped classes are already assigned to the protected manifest, including quarantined rows; no unused mapped pool remains.",
        },
        {
            "name": "FieldPlant public v11",
            "url": "https://universe.roboflow.com/plant-disease-detection/fieldplant/dataset/11",
            "metadata_observed_date": "2026-10-25",
            "listed_license": "CC BY 4.0",
            "images": 5156,
            "project_class_names": 30,
            "publisher_train_fraction": 1.0,
            "publisher_validation_images": 0,
            "publisher_test_images": 0,
            "preprocessing": "Auto-orient; 26 classes remapped",
            "augmentation": "None listed",
            "tomato_class_names": [
                "Tomato_bacterial_wilt",
                "Tomato_Brown_Spots",
                "Tomato_healthy",
                "Tomato_Leaf_Curling",
                "Tomato_Mildiou",
                "Tomato_Mosaic",
            ],
            "automatic_import_allowed": False,
            "blockers": [
                "Public release has 5156 images and 30 names versus the paper's 5170 images and 27 classes; reconcile its remapping ledger",
                "Generic spots, mildew, curl and mosaic labels do not establish exact supported diagnoses",
                "Download contents, bounding-box labels, duplicates and capture groups not yet audited",
                "Define grouped splits; the published version has no validation or test split",
            ],
            "potential_use": "Leaf localization and verified healthy or exactly mapped disease examples after content audit; no northern India claim",
        },
        {
            "name": "PlantSeg",
            "url": "https://github.com/tqwei05/PlantSeg",
            "automatic_import_allowed": False,
            "blockers": [
                "Authors link its image collection to PlantWild; audit image and derivative overlap before training",
                "Lesion annotations do not automatically resolve healthy-leaf coverage or pathogen ambiguity",
            ],
            "potential_use": "Disease-region annotations on eligible development images after provenance and overlap audit",
        },
        {
            "name": "Existing target-spot candidate",
            "url": "https://data.mendeley.com/datasets/bpfd9cns5g/2",
            "automatic_import_allowed": False,
            "blockers": ["Numeric annotation-to-diagnosis mapping remains unverified"],
        },
        {
            "name": "Existing healthy-pepper candidate",
            "url": "https://data.mendeley.com/datasets/w9drvtxg9g/1",
            "automatic_import_allowed": False,
            "blockers": [
                "11 of 12 inspected samples overlapped existing data; remaining content not verified as independent field capture"
            ],
        },
    ]
    report = {
        "manifest": manifest_digest(manifest),
        "parent": manifest_digest(parent),
        "teacher_sha256": file_sha256(teacher),
        "protected": protected,
        "source_capture_metadata": sources,
        "data_priorities": requests,
        "candidate_intake": candidates,
        "training_review_queue": "../../retention-pilot/training-review.csv",
        "labels_changed": False,
        "images_imported": 0,
        "limitation": "Nonlaboratory source counts include web and mixed-provenance photographs. Duplicate groups are not verified plant or farm identities. Disagreement is not proof of label error.",
    }
    save_json(report, output / "field-data-audit.json")
    assert manifest_digest(manifest) == report["manifest"]
    for name, digest in protected.items():
        assert manifest_digest(artifacts / name) == digest
    print(
        json.dumps(
            {
                "priorities": dict(Counter(r["priority"] for r in requests)),
                "unused_mapped_plantwild_images": len(remaining),
                "images_imported": 0,
                "output": str(output),
            }
        )
    )


if __name__ == "__main__":
    main()
