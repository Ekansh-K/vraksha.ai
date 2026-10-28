import csv
import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch
from cropcare.augmentation import PROFILES, augment_image
from cropcare.catalog import CATALOG
from cropcare.training import coverage_curve, wilson_interval
from PIL import Image, ImageDraw

from cropcare import (
    adaptation,
    data,
    disease_data,
    evaluation,
    external,
    field,
    models,
    representation,
)


def test_leaf_candidate_falls_back_and_full_view_preserves_context():
    image = Image.new("RGB", (600, 300), "gray")
    assert models.leaf_candidate(image).size == image.size
    draw = ImageDraw.Draw(image)
    draw.ellipse((180, 70, 340, 230), fill="green")
    draw.rectangle((170, 145, 190, 165), fill="brown")
    crop = models.leaf_candidate(image)
    assert 170 < crop.width < image.width
    config = models.image_config("dinov2", "full_leaf", 336)
    actual = models.transform(config)(image)
    assert actual.shape == (2, 3, 336, 336)
    torch.testing.assert_close(
        actual[0], models.transform(models.image_config("dinov2", "full", 336))(image)
    )
    with pytest.raises(ValueError):
        models.image_config(resolution=333)


def test_augmentation_profiles_and_training_boundary():
    image = Image.fromarray(
        np.random.default_rng(19).integers(0, 256, (240, 320, 3), dtype=np.uint8)
    )
    for profile in PROFILES:
        first = np.asarray(augment_image(image, 11, profile))
        np.testing.assert_array_equal(
            first, np.asarray(augment_image(image, 11, profile))
        )
        if profile != "augmix":
            assert first.shape == np.asarray(image).shape
    np.testing.assert_array_equal(
        np.asarray(augment_image(image, 11, "none")), np.asarray(image)
    )
    with pytest.raises(ValueError, match="Only training"):
        adaptation.TrainingImages(
            [{"split": "val"}], [], [], models.DINO_PREPROCESS, 42, 1, "none"
        )


def test_coverage_intervals_include_zero_acceptance():
    p = np.array([[0.99, 0.01], [0.1, 0.9], [0.8, 0.2]])
    curve = coverage_curve(p, np.array([0, 1, 1]))
    assert curve[0]["accepted_accuracy"] == pytest.approx(2 / 3)
    assert curve[-1]["accepted"] == 0
    assert curve[-1]["accepted_accuracy_95_wilson"] is None
    interval = wilson_interval(2, 3)
    assert interval[0] < 2 / 3 < interval[1]
    assert wilson_interval(0, 0) is None


def test_reserved_publisher_test_excludes_matching_training_images(
    tmp_path, monkeypatch
):
    rows = []
    rng = np.random.default_rng(39)
    for label in CATALOG:
        for split in ("train", "val", "test"):
            i = len(rows)
            rows.append(
                {
                    "path": f"base-{i}.jpg",
                    "label": label,
                    "crop": CATALOG[label]["crop"],
                    "source": "plantvillage",
                    "official_split": "",
                    "sha256": f"{i:064x}",
                    "dhash": f"{int(rng.integers(0, 2**63)):016x}",
                    "group": f"{i:064x}",
                    "leaf": "",
                    "split": split,
                }
            )
    base, protected = tmp_path / "base.csv", tmp_path / "protected.csv"
    disease_data.write_manifest(base, rows)
    disease_data.write_manifest(protected, [])
    inventory = [
        {
            "name": name + ".jpg",
            "split": role,
            "condition": "nlb",
            "id": name,
            "version": 1,
            "sha256": name,
        }
        for name, role in [
            ("train-copy", "train"),
            ("train-unique", "train"),
            ("reserved", "test"),
        ]
    ]
    hashes = {
        "train-copy": ("d" * 64, 0xFFFFFFFFFFFFFFFE),
        "reserved": ("e" * 64, 0xFFFFFFFFFFFFFFFF),
        "train-unique": ("c" * 64, 0x123456789ABCDEF0),
    }
    monkeypatch.setattr(disease_data, "cds_inventory", lambda scratch: inventory)
    monkeypatch.setattr(disease_data, "download_file", lambda *args: None)
    monkeypatch.setattr(disease_data, "image_hashes", lambda path: hashes[path.stem])
    monkeypatch.setattr(field, "image_hashes", lambda path: hashes[Path(path).stem])
    output, holdout = tmp_path / "expanded.csv", tmp_path / "holdout.csv"
    result = disease_data.expand_diseases(base, protected, tmp_path, output, holdout)
    assert result["added_images"] == 1
    assert data.read_manifest(output)[: len(rows)] == rows
    assert data.read_manifest(output)[-1]["path"].endswith("train-unique.jpg")
    assert data.read_manifest(holdout)[0]["split"] == "test"
    assert result["exclusions"]["overlap_with_existing_data"] == 1
    # A second import is stable and retains the reserved cohort identity.
    before = data.manifest_digest(holdout)
    disease_data.expand_diseases(base, protected, tmp_path, output, holdout)
    assert data.manifest_digest(holdout) == before


def test_partial_training_changes_only_unfrozen_blocks(monkeypatch):
    pytest.importorskip("transformers")
    monkeypatch.setattr(
        models,
        "DINO_CONFIG",
        {**models.DINO_CONFIG, "image_size": 28, "num_hidden_layers": 2},
    )
    torch.set_num_threads(2)
    network = models.FeatureClassifier("dinov2", 3, "cls_patch")
    adaptation.configure_trainable(network, 1)
    before = {k: p.detach().clone() for k, p in network.named_parameters()}
    optimizer = torch.optim.SGD(
        [p for p in network.parameters() if p.requires_grad], lr=0.1
    )
    loss = torch.nn.functional.cross_entropy(
        network(torch.randn(3, 3, 28, 28)), torch.tensor([0, 1, 2])
    )
    loss.backward()
    optimizer.step()
    changed = {
        name
        for name, p in network.named_parameters()
        if not torch.equal(before[name], p)
    }
    assert any(name.startswith("encoder.network.encoder.layer.1.") for name in changed)
    assert any(name.startswith("head.") for name in changed)
    assert not any(
        name.startswith("encoder.network.encoder.layer.0.") for name in changed
    )
    assert not any(name.startswith("encoder.network.embeddings.") for name in changed)


def test_study_confirms_seeds_before_opening_tests_and_reuses_completion(
    tmp_path, monkeypatch
):
    inputs = [
        tmp_path / name
        for name in ("train.csv", "initial.pt", "external.csv", "reserved.csv")
    ]
    for path in inputs:
        path.write_text(path.name)
    output = tmp_path / "study"
    events = []
    monkeypatch.setattr(
        adaptation,
        "adaptation_suite",
        lambda *a, **kw: {
            "models": [
                {
                    "blocks": 2,
                    "resolution": 336,
                    "views": "full",
                    "profile": "blur",
                    "mean_score": 0.8,
                }
            ]
        },
    )

    def train(*a, **kw):
        seed, blocks = kw.get("seed", 42), kw.get("blocks", 2)
        events.append(("train", seed, blocks))
        score = {42: 0.9, 43: 0.8, 44: 0.7}[seed] if blocks else 0.79
        path = tmp_path / f"{seed}-{blocks}.pt"
        torch.save({"training": {"selected": {"selection_score": score}}}, path)
        return path

    monkeypatch.setattr(adaptation, "adapt_dino", train)
    monkeypatch.setattr(
        evaluation,
        "verify_export",
        lambda *a: events.append(("verify",)) or {"pass": True},
    )
    monkeypatch.setattr(evaluation, "data_coverage", lambda *a: {})
    monkeypatch.setattr(
        external, "evaluate_external", lambda *a: events.append(("test", str(a[1])))
    )
    report = adaptation.field_study(inputs[0], inputs[1], output, inputs[2], inputs[3])
    assert report["status"] == "complete"
    assert report["confirmation_mean"] == pytest.approx(0.8)
    assert report["selected_bundle"].endswith("42-2.pt")
    assert events == [
        ("train", 42, 0),
        ("train", 42, 2),
        ("train", 43, 2),
        ("train", 44, 2),
        ("verify",),
        ("test", str(inputs[2])),
        ("test", str(inputs[3])),
    ]
    assert (
        adaptation.field_study(inputs[0], inputs[1], output, inputs[2], inputs[3])
        == report
    )
    assert len(events) == 7
    inputs[2].write_text("changed")
    with pytest.raises(ValueError, match="inputs changed"):
        adaptation.field_study(inputs[0], inputs[1], output, inputs[2], inputs[3])


def test_actual_training_export_resume_and_untouched_test(tmp_path, monkeypatch):
    pytest.importorskip("transformers")
    labels = sorted(CATALOG)[:3]
    catalog = {label: CATALOG[label] for label in labels}
    monkeypatch.setattr(data, "CATALOG", catalog)
    monkeypatch.setattr(adaptation, "CATALOG", catalog)
    monkeypatch.setattr(
        models,
        "DINO_CONFIG",
        {**models.DINO_CONFIG, "image_size": 28, "num_hidden_layers": 1},
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    torch.set_num_threads(2)
    loader = adaptation.DataLoader
    monkeypatch.setattr(
        adaptation,
        "DataLoader",
        lambda *args, **kwargs: loader(*args, **{**kwargs, "num_workers": 0}),
    )
    rows = []
    for label in labels:
        for source, split in [
            ("plantvillage", "train"),
            ("plantvillage", "val"),
            ("plantvillage", "test"),
            ("field", "train"),
            ("field", "val"),
        ]:
            i = len(rows)
            path = tmp_path / f"{i}.png"
            Image.fromarray(
                np.random.default_rng(i).integers(0, 256, (50, 80, 3), dtype=np.uint8)
            ).save(path)
            rows.append(
                {
                    "path": str(path)
                    if split != "test"
                    else "must-never-be-opened.jpg",
                    "source": source,
                    "split": split,
                    "label": label,
                    "crop": catalog[label]["crop"],
                    "group": str(i),
                    "sha256": str(i),
                }
            )
    manifest = tmp_path / "manifest.csv"
    rows.append(dict(rows[1]))
    with manifest.open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=data.FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    initialization = tmp_path / "initial.pt"
    model = models.FeatureClassifier("dinov2", len(labels), "cls_patch")
    torch.save(
        {
            "encoder": "dinov2",
            "labels": labels,
            "descriptor": "cls_patch",
            "state_dict": model.state_dict(),
        },
        initialization,
    )
    output = tmp_path / "adapt"
    args = {
        "blocks": 1,
        "epochs": 1,
        "batch_size": 2,
        "accumulation": 2,
        "max_per_class": 2,
    }
    bundle = adaptation.adapt_dino(manifest, initialization, output, **args)
    saved = torch.load(bundle, weights_only=True)
    assert len(saved["training"]["history"]) == 2
    assert saved["schema"] == 4
    progress = json.loads((output / "progress.json").read_text())
    assert progress["stage"] == "complete"
    assert progress["pid"] == os.getpid()
    assert progress["model"] == saved["version"]
    assert progress["best_epoch"] == saved["training"]["best_epoch"]
    probabilities = np.load(bundle.with_suffix(".probabilities.npy"))
    assert np.isnan(
        probabilities[[i for i, r in enumerate(rows) if r["split"] == "test"]]
    ).all()
    predictor = models.Predictor(bundle)
    assert evaluation.verify_export(manifest, bundle)["pass"]
    i = next(i for i, r in enumerate(rows) if r["split"] == "val")
    with Image.open(rows[i]["path"]) as image:
        np.testing.assert_allclose(
            predictor.probabilities(image), probabilities[i], atol=1e-5
        )
    expanded = tmp_path / "expanded.csv"
    added = {
        **rows[i],
        "source": "new-field",
        "group": "new-group",
        "sha256": "new-image",
    }
    disease_data.write_manifest(expanded, rows + [added])
    expanded.with_suffix(".provenance.json").write_text(
        json.dumps(
            {
                "parent_digest": data.manifest_digest(manifest),
                "parent_manifest": str(manifest),
            }
        )
    )
    reference = representation.frozen_reference_validation(expanded, bundle, tmp_path)
    assert reference["inferred_validation_groups"] == 1
    assert reference["reused_validation_groups"] == 6
    reference_values = np.load(
        tmp_path
        / f"reference-{saved['version']}-{data.manifest_digest(expanded)[:12]}.probabilities.npy"
    )
    np.testing.assert_allclose(reference_values[-1], probabilities[i], atol=1e-5)
    assert np.isnan(
        reference_values[[j for j, r in enumerate(rows) if r["split"] == "test"]]
    ).all()
    # Force the resume path after a completed epoch. No additional epoch may run.
    bundle.unlink()
    resumed = adaptation.adapt_dino(manifest, initialization, output, **args)
    np.testing.assert_allclose(
        np.load(resumed.with_suffix(".probabilities.npy")), probabilities
    )
    assert adaptation.adapt_dino(manifest, initialization, output, **args) == resumed
    assert json.loads((output / "progress.json").read_text())["stage"] == "reused"
    broken = probabilities.copy()
    broken[i] = np.nan
    np.save(bundle.with_suffix(".probabilities.npy"), broken)
    with pytest.raises(ValueError, match="finite cached"):
        evaluation.verify_export(manifest, bundle)
    np.save(bundle.with_suffix(".probabilities.npy"), probabilities)
    with pytest.raises(ValueError, match="Incompatible"):
        corrupted = torch.load(bundle, weights_only=True)
        corrupted["preprocess"]["resize"] += 1
        torch.save(corrupted, tmp_path / "bad.pt")
        models.Predictor(tmp_path / "bad.pt")
