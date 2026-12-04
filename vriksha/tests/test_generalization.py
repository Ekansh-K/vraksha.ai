import json
from copy import deepcopy

import numpy as np
import pytest
import torch
from vriksha.catalog import CATALOG
from vriksha.disease_data import original_tomato_members, write_manifest
from vriksha.models import DINO_PREPROCESS, DINO_REVISION

from vriksha import data, evaluation, generalization


def test_tomato_intake_only_maps_originals_and_excludes_augmented_test_copies():
    raw = "Tomato Dataset/Dataset (raw)/Tomato_Early_blight_leaf/leaf.jpg"
    names = [
        raw,
        "Tomato Dataset/Augmented Dataset/test/Tomato_Early_Blight/leaf_aug_1.jpg",
        "Tomato Dataset/Augmented Dataset/train/Tomato_Early_Blight/leaf_aug_2.jpg",
        "../../Tomato Dataset/Dataset (raw)/Tomato_Early_blight_leaf/escape.jpg",
    ]
    assert original_tomato_members(names) == [(raw, "Tomato___Early_blight")]
    with pytest.raises(ValueError, match="Unmapped"):
        original_tomato_members(
            ["Tomato Dataset/Dataset (raw)/ambiguous_condition/leaf.jpg"]
        )


def test_withheld_collection_excludes_cross_source_duplicate_groups_and_tests():
    rows = [
        {
            "source": "plantvillage",
            "label": label,
            "split": "train",
            "group": f"lab-{label}",
        }
        for label in ("a", "b", "c")
    ] + [
        {"source": "field", "label": "a", "split": "train", "group": "shared",
         "capture_guard": "shared-guard", "file_sha256": "shared-file"},
        {"source": "other", "label": "a", "split": "train", "group": "shared"},
        {"source": "field", "label": "b", "split": "val", "group": "validation"},
        {"source": "field", "label": "c", "split": "test", "group": "official-test"},
        {"source": "other", "label": "a", "split": "train", "group": "related-guard",
         "capture_guard": "shared-guard"},
        {"source": "other", "label": "a", "split": "train", "group": "related-file",
         "file_sha256": "shared-file"},
    ]
    original = deepcopy(rows)
    train, val = generalization.source_fold(rows, ["a", "b", "c"], "field")
    assert set(train) == {0, 1, 2}
    assert val.tolist() == [5]
    assert rows == original


def test_uncapped_fold_retains_duplicate_rows_outside_withheld_collection():
    rows = [
        {"source": "plantvillage", "label": "a", "split": "train", "group": "lab"},
        {"source": "plantvillage", "label": "a", "split": "train", "group": "lab"},
        {"source": "field", "label": "a", "split": "train", "group": "field-fit"},
        {"source": "other", "label": "a", "split": "train", "group": "field-fit"},
        {"source": "field", "label": "a", "split": "val", "group": "field-val"},
    ]
    train, val = generalization.source_fold(rows, ["a"], "field", all_rows=True)
    assert train.tolist() == [0, 1]
    assert val.tolist() == [4]


def test_validation_data_priorities_distinguish_gaps_from_measured_errors(tmp_path):
    labels = sorted(CATALOG)[:3]
    rows = [
        {
            "path": "unused.jpg",
            "label": labels[target],
            "crop": "maize",
            "source": "field",
            "split": split,
            "group": str(i),
            "sha256": str(i),
        }
        for i, (target, split) in enumerate(
            [(0, "train"), (1, "train"), (0, "val"), (1, "val"), (2, "test")]
        )
    ]
    manifest, bundle = tmp_path / "data.csv", tmp_path / "model.pt"
    write_manifest(manifest, rows)
    torch.save(
        {
            "training_manifest": data.manifest_digest(manifest),
            "labels": labels,
            "version": "test",
            "training": {"method": "partial DINO"},
        },
        bundle,
    )
    probabilities = np.full((5, 3), np.nan)
    probabilities[2], probabilities[3] = [1, 0, 0], [1, 0, 0]
    np.save(bundle.with_suffix(".probabilities.npy"), probabilities)
    result = evaluation.validation_errors(manifest, bundle, tmp_path / "errors.json")
    priorities = result["data_priorities"]
    assert result["training_method"] == "partial DINO"
    assert priorities[0]["label"] == labels[2]
    assert priorities[0]["missing_training"] and priorities[0]["missing_validation"]
    assert priorities[1]["label"] == labels[1]
    assert priorities[1]["field_validation_recall"] == 0
    assert priorities[2]["field_validation_recall"] == 1
    probabilities[2] = np.nan
    np.save(bundle.with_suffix(".probabilities.npy"), probabilities)
    with pytest.raises(ValueError, match="finite predictions"):
        evaluation.validation_errors(manifest, bundle, tmp_path / "errors.json")


def test_actual_source_diagnostic_never_fits_test_features_or_adapted_encoders(
    tmp_path, monkeypatch
):
    labels = sorted(CATALOG)[:3]
    catalog = {label: CATALOG[label] for label in labels}
    monkeypatch.setattr(data, "CATALOG", catalog)
    monkeypatch.setattr(generalization, "CATALOG", catalog)
    rows, features = [], []
    for target, label in enumerate(labels):
        for source, split in [
            ("plantvillage", "train"),
            ("plantvillage", "val"),
            ("plantvillage", "test"),
            ("field-a", "train"),
            ("field-a", "val"),
            ("field-b", "train"),
            ("field-b", "val"),
        ]:
            i = len(rows)
            rows.append(
                {
                    "path": "must-never-be-opened.jpg",
                    "source": source,
                    "label": label,
                    "crop": CATALOG[label]["crop"],
                    "group": str(i),
                    "sha256": str(i),
                    "split": split,
                }
            )
            values = np.zeros(768, dtype="float32")
            values[target], values[384 + target] = 1, 1
            if split == "test":
                values[:] = np.nan
            features.append(values)
    manifest, cache, output = (
        tmp_path / "data.csv",
        tmp_path / "features.npy",
        tmp_path / "report.json",
    )
    write_manifest(manifest, rows)
    np.save(cache, features)
    metadata = {
        "manifest": data.manifest_digest(manifest),
        "kind": "dinov2",
        "revision": DINO_REVISION,
        "preprocess": DINO_PREPROCESS,
    }
    cache.with_suffix(".json").write_text(json.dumps(metadata))
    before = data.manifest_digest(manifest)
    report = generalization.source_generalization(
        manifest, cache, output, max_per_class=3
    )
    assert set(report["sources"]) == {"field-a", "field-b"}
    assert report["test_labels_used"] is False
    for source, result in report["sources"].items():
        assert source not in result["fitted_sources"]
        assert result["source_withheld"]["samples"] == 3
        assert result["source_withheld"]["accuracy"] == 1
        assert result["paired_change"]["groups"] == 3
    assert before == data.manifest_digest(manifest)
    added = generalization.source_generalization(
        manifest, cache, tmp_path / "addition.json", ["field-a"],
        max_per_class=3, training_addition=("field-b", "maize"),
    )["sources"]["field-a"]
    assert added["added_training_groups"] == 3
    assert added["without_addition"]["samples"] == added["with_addition"]["samples"] == 3
    assert "field-a" not in added["fitted_sources"]
    metadata["revision"] = "adapted-on-these-field-collections"
    cache.with_suffix(".json").write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="pinned frozen"):
        generalization.source_generalization(manifest, cache, output)
