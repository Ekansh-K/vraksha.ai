import json
from pathlib import Path

import numpy as np
import pytest
import torch
from cropcare.catalog import CATALOG
from cropcare.disease_data import write_manifest
from PIL import Image

from cropcare import data, models
from cropcare import encoder_probe as probe


def tiny_encoder(width, seed=42):
    from transformers import Dinov2Config, Dinov2Model

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return probe.FrozenDino(
            Dinov2Model(
                Dinov2Config(
                    hidden_size=width,
                    num_hidden_layers=1,
                    num_attention_heads=3,
                    image_size=28,
                    patch_size=14,
                )
            )
        )


def single_process(monkeypatch):
    loader = probe.DataLoader
    monkeypatch.setattr(
        probe, "DataLoader", lambda *a, **kw: loader(*a, **{**kw, "num_workers": 0})
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)


def test_descriptor_matches_existing_small_and_supports_larger_width():
    values = np.random.default_rng(42).normal(size=(7, 768)).astype("float32")
    np.testing.assert_allclose(
        probe.normalized_features(values),
        models.descriptor_features(torch.from_numpy(values), "cls_patch").numpy(),
        atol=1e-7,
    )
    large = probe.normalized_features(np.tile(values, (1, 2)))
    np.testing.assert_allclose(np.linalg.norm(large, axis=1), 1, atol=1e-6)
    with pytest.raises(ValueError, match="complete"):
        probe.normalized_features(np.full((1, 12), np.nan))


def test_feature_resume_keeps_completed_and_protected_photos_unread(
    tmp_path, monkeypatch
):
    single_process(monkeypatch)
    rows = []
    for i, split in enumerate(["train", "train", "val", "val", "test"]):
        path = tmp_path / f"{i}.png"
        if split != "test":
            Image.fromarray(
                np.random.default_rng(i).integers(0, 256, (35, 45, 3), dtype=np.uint8)
            ).save(path)
        rows.append({"path": str(path), "split": split, "source": "field"})
    config = {
        **models.image_config("dinov2", "full_leaf", 224),
        "crop": 28,
        "resize": 32,
    }
    model = tiny_encoder(24)
    before = probe.encoder_fingerprint(model)
    calls = []
    original = probe.encode_images

    def interrupted(*args):
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError("simulated feature interruption")
        return original(*args)

    monkeypatch.setattr(probe, "encode_images", interrupted)
    target = tmp_path / "features.npy"
    arguments = (
        rows,
        np.arange(4),
        model,
        24,
        config,
        target,
        {"seed": 42},
        1,
        lambda *a, **kw: None,
    )
    with pytest.raises(RuntimeError, match="interruption"):
        probe.feature_store(*arguments)
    assert np.isfinite(np.load(target)[0]).all()
    Path(rows[0]["path"]).unlink()
    monkeypatch.setattr(probe, "encode_images", original)
    values = probe.feature_store(*arguments)
    assert np.isfinite(values[:4]).all() and np.isnan(values[4]).all()
    assert probe.encoder_fingerprint(model) == before
    assert all(
        not parameter.requires_grad and parameter.grad is None
        for parameter in model.parameters()
    )
    with pytest.raises(ValueError, match="development"):
        probe.feature_store(
            rows,
            np.arange(5),
            model,
            24,
            config,
            tmp_path / "bad.npy",
            {},
            1,
            lambda *a, **kw: None,
        )


def test_matched_actual_encoders_heads_exports_and_missing_test_photos(
    tmp_path, monkeypatch
):
    single_process(monkeypatch)
    labels = sorted(CATALOG)[:3]
    monkeypatch.setattr(data, "CATALOG", {label: CATALOG[label] for label in labels})
    monkeypatch.setattr(
        probe,
        "SPECS",
        {
            "small": {"model": "test-small", "revision": "pinned", "width": 24},
            "base": {"model": "test-base", "revision": "pinned", "width": 36},
        },
    )
    monkeypatch.setattr(
        probe,
        "load_encoder",
        lambda name: tiny_encoder(
            probe.SPECS[name]["width"], 42 if name == "small" else 43
        ),
    )
    rows = []
    for source in ["plantvillage", "field", "new"]:
        for split in ["train", "val", "test"]:
            for j, label in enumerate(labels):
                for repeat in range(2):
                    index = len(rows)
                    path = tmp_path / f"{index}.png"
                    # Neither new training photos nor any test photos may be opened.
                    if split == "val" or split == "train" and source != "new":
                        image = np.random.default_rng(index).integers(
                            0, 90, (35, 45, 3), dtype=np.uint8
                        )
                        image[:, :, j] += 150
                        Image.fromarray(image).save(path)
                    rows.append(
                        {
                            "path": str(path),
                            "label": label,
                            "crop": CATALOG[label]["crop"],
                            "source": source,
                            "split": split,
                            "sha256": str(index),
                            "group": str(index),
                        }
                    )
    parent, manifest = tmp_path / "parent.csv", tmp_path / "expanded.csv"
    write_manifest(parent, rows[:36])
    write_manifest(manifest, rows)
    config = {
        **models.image_config("dinov2", "full_leaf", 224),
        "crop": 28,
        "resize": 32,
    }
    teacher = tmp_path / "teacher.pt"
    torch.save(
        {
            "labels": labels,
            "preprocess": config,
            "training_manifest": data.manifest_digest(parent),
        },
        teacher,
    )
    val = probe.fixed_groups(rows[:36], rows, labels)[2]
    before = np.full((len(rows), 3), np.nan, dtype="float32")
    before[val] = 0.01
    for index in val:
        before[index, labels.index(rows[index]["label"])] = 0.98
    predictions = tmp_path / "update-000000.probabilities.npy"
    np.save(predictions, before)
    metadata = {
        "optimizer_updates": 0,
        "run": {
            "initialization_sha256": probe.file_sha256(teacher),
            "manifest": data.manifest_digest(manifest),
        },
        "probabilities_sha256": probe.file_sha256(predictions),
        "validation_indices": val.tolist(),
    }
    (tmp_path / "update-000000.json").write_text(json.dumps(metadata))
    protected = tmp_path / "reserved.csv"
    write_manifest(protected, [rows[-1]])
    digest = probe.file_sha256(protected)
    output = tmp_path / "probe"
    result = probe.frozen_encoder_probe(
        manifest, parent, teacher, predictions, output, protected_manifests=[protected]
    )
    assert result["state"] == "complete" and not result["candidate_promoted"]
    assert result["protocol"]["additional_training_groups"] == 0
    train = result["protocol"]["train_indices"]
    assert all(index < 36 and rows[index]["split"] == "train" for index in train)
    for name, width in [("small", 48), ("base", 72)]:
        features = np.load(output / f"{name}.features.npy")
        assert features.shape == (len(rows), width)
        outside = [i for i in range(len(rows)) if i not in set(train + val.tolist())]
        assert np.isnan(features[outside]).all()
        values = np.load(output / f"{name}.probabilities.npy")
        assert np.isfinite(values[val]).all()
        assert np.isnan(
            values[[i for i, r in enumerate(rows) if r["split"] != "val"]]
        ).all()
        assert result["models"][name]["real_image_parity"]["pass"]
        assert result["models"][name]["head_export_max_difference"] < 1e-4
    assert (
        "against_frozen_small" in result["models"]["base"]["comparisons"]["old_field"]
    )
    assert probe.file_sha256(protected) == digest
    from cropcare import head_probe

    monkeypatch.setattr(head_probe, "SPECS", probe.SPECS)
    monkeypatch.setattr(head_probe, "load_encoder", probe.load_encoder)
    selected_directory = tmp_path / "selected-heads"
    selected = head_probe.head_selection(
        manifest, parent, teacher, predictions, output, selected_directory
    )
    assert selected["state"] == "complete"
    assert not selected["protocol"]["validation_used_for_head_selection"]
    assert not selected["candidate_promoted"]
    for name, record in selected["models"].items():
        assert record["selected_C"] in [1.0, 10.0, 100.0]
        assert record["real_image_parity"]["pass"]
        values = np.load(selected_directory / name / "probabilities.npy")
        assert np.isfinite(values[val]).all()
        assert np.isnan(values[[i for i in range(len(rows)) if i not in val]]).all()
    monkeypatch.setattr(
        head_probe, "load_encoder", lambda name: pytest.fail("Reuse completed heads")
    )
    assert (
        head_probe.head_selection(
            manifest, parent, teacher, predictions, output, selected_directory
        )
        == selected
    )
    selected_head = selected_directory / "base/head.npz"
    original_bytes = selected_head.read_bytes()
    selected_head.write_bytes(original_bytes + b"modified")
    with pytest.raises(ValueError, match="artifacts changed"):
        head_probe.head_selection(
            manifest, parent, teacher, predictions, output, selected_directory
        )
    selected_head.write_bytes(original_bytes)
    assert probe.file_sha256(protected) == digest
    monkeypatch.setattr(
        probe,
        "load_encoder",
        lambda name: pytest.fail("Completed probe must reuse outputs"),
    )
    assert (
        probe.frozen_encoder_probe(
            manifest,
            parent,
            teacher,
            predictions,
            output,
            protected_manifests=[protected],
        )
        == result
    )
    probe.SPECS["base"]["revision"] = "changed"
    with pytest.raises(ValueError, match="changed"):
        probe.frozen_encoder_probe(
            manifest,
            parent,
            teacher,
            predictions,
            output,
            protected_manifests=[protected],
        )


def test_legacy_cache_requires_matching_frozen_parent_identity(tmp_path):
    parent = tmp_path / "parent.csv"
    parent.write_text("path,label\nx,a\n")
    config = {"crop": 336}
    bundle = tmp_path / "frozen.pt"
    saved = {
        "preprocess": config,
        "training_manifest": data.manifest_digest(parent),
        "training": {"run": {"blocks": 0, "initialization_sha256": "pinned"}},
    }
    torch.save(saved, bundle)
    identity = {
        "manifest": data.manifest_digest(parent),
        "preprocess": config,
        "initialization_sha256": "pinned",
        "indices": [0],
    }
    cache = tmp_path / "cache.npz"
    np.savez(
        cache, identity=json.dumps(identity), features=np.ones((1, 48), dtype="float32")
    )
    indices, values = probe.legacy_small_features(cache, bundle, parent, config)
    assert indices.tolist() == [0] and values.shape == (1, 48)
    saved["training"]["run"]["blocks"] = 1
    torch.save(saved, bundle)
    with pytest.raises(ValueError, match="frozen-small"):
        probe.legacy_small_features(cache, bundle, parent, config)
