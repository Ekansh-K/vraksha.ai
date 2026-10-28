"""Audit source mappings and sample training-only confusion cases for later review."""

import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "cropcare/src"))
from cropcare.adaptation import save_json
from cropcare.catalog import PLANTDOC_LABELS
from cropcare.external import file_sha256

from cropcare.data import image_hashes, manifest_digest, read_manifest


def main():
    directory = ROOT / "cropcare/artifacts/encoder-head-cv"
    report = json.loads((directory / "results.json").read_text())
    verification = json.loads((directory / "verification.json").read_text())
    protocol = json.loads((directory / "protocol.json").read_text())
    source_protocol = json.loads(
        (ROOT / "cropcare/artifacts/encoder-probe/protocol.json").read_text()
    )
    assert report["state"] == verification["state"] == "complete"
    assert (
        manifest_digest(ROOT / "cropcare/artifacts/tomato-training.csv")
        == source_protocol["manifest"]
    )
    rows = read_manifest(ROOT / "cropcare/artifacts/tomato-training.csv")
    labels = sorted({row["label"] for row in rows})
    train = protocol["training_indices"]
    selected = report["models"]["base"]["selected_C"]
    oof_path = directory / "base" / f"inner-C{selected:g}.npy"
    candidate = next(
        c
        for c in report["models"]["base"]["training_oof_candidates"]
        if c["C"] == selected
    )
    assert file_sha256(oof_path) == candidate["oof_sha256"]
    predictions = np.load(oof_path).argmax(1)
    pairs = {
        "Potato___Early_blight": "Potato___Late_blight",
        "Potato___Late_blight": "Potato___Early_blight",
        "Tomato___Bacterial_spot": "Tomato___Septoria_leaf_spot",
        "Tomato___Septoria_leaf_spot": "Tomato___Bacterial_spot",
    }
    evidence, cells = [], {}
    for label, other in pairs.items():
        positions = [
            j
            for j, i in enumerate(train)
            if rows[i]["label"] == label and rows[i]["source"] != "plantvillage"
        ]
        correct, confused = [], []
        counts = Counter()
        for j in positions:
            i, predicted = train[j], labels[predictions[j]]
            row = rows[i]
            assert row["split"] == "train" and row["source"] == "plantdoc"
            assert PLANTDOC_LABELS[Path(row["path"]).parent.name] == row["label"]
            # Manifest sha256 is the EXIF-oriented decoded RGB digest, not file bytes.
            assert image_hashes(row["path"])[0] == row["sha256"]
            counts[predicted] += 1
            entry = {
                "manifest_index": i,
                "group": row["group"],
                "path": row["path"],
                "source": row["source"],
                "source_folder": Path(row["path"]).parent.name,
                "declared_label": row["label"],
                "training_oof_prediction": predicted,
                "sha256": row["sha256"],
                "source_file_sha256": file_sha256(row["path"]),
            }
            if predicted == label:
                correct.append(entry)
            elif predicted == other:
                confused.append(entry)
        rng = np.random.default_rng(2026 + labels.index(label))
        for role, pool in [
            ("paired_confusion", confused),
            ("correct_control", correct),
        ]:
            for j in rng.permutation(len(pool))[:4]:
                evidence.append(
                    {
                        **pool[j],
                        "sampling_role": role,
                        "review_status": "unreviewed",
                        "review_note": "",
                    }
                )
        cells[label] = {
            "field_training_groups_audited": len(positions),
            "correct_oof": counts[label],
            "confused_with_paired_condition": counts[other],
            "prediction_counts": dict(counts),
        }
    assert len({entry["group"] for entry in evidence}) == len(evidence)
    output = directory / "targeted-data-audit"
    output.mkdir(exist_ok=True)
    identity = {
        "source_result_sha256": file_sha256(directory / "results.json"),
        "manifest": source_protocol["manifest"],
        "oof_sha256": file_sha256(oof_path),
        "seed": 2026,
        "cases_per_role_per_condition": 4,
        "script_sha256": file_sha256(__file__),
    }
    identity_path = output / "protocol.json"
    if identity_path.exists():
        assert json.loads(identity_path.read_text()) == identity
    save_json(identity, identity_path)
    previous = {}
    queue = output / "review-queue.csv"
    if queue.exists():
        with queue.open(newline="") as stream:
            previous = {row["group"]: row for row in csv.DictReader(stream)}
    for entry in evidence:
        for key in ["review_status", "review_note"]:
            entry[key] = previous.get(entry["group"], {}).get(key, entry[key])
    with queue.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(evidence[0]))
        writer.writeheader()
        writer.writerows(evidence)
    result = {
        "cells": cells,
        "verified_training_decoded_image_hashes": sum(
            c["field_training_groups_audited"] for c in cells.values()
        ),
        "all_source_folder_mappings_match": True,
        "review_cases": len(evidence),
        "review_roles": dict(Counter(row["sampling_role"] for row in evidence)),
        "labels_changed": 0,
        "new_data_imported": 0,
        "protected_photographs_opened": 0,
        "limitation": "Training-only model disagreement is not a diagnosis or confirmed label error. Queue metadata reveals declared labels and predictions; it is not a blinded annotation study. Correct controls help review sampling bias. Verify diseases and source provenance before changing any label. This read-only audit does not establish farm/session independence.",
    }
    save_json(result, output / "audit.json")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
