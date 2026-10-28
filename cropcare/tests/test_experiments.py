import csv
import json

import numpy as np
import pytest
import torch
from cropcare.augmentation import AugmentedImages, corrupt_training_image
from cropcare.catalog import CATALOG
from PIL import Image

from cropcare import cli, field, models, representation, training
from cropcare.data import FIELDS, manifest_digest, read_manifest


def write_rows(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def test_full_view_preserves_a_symptom_at_the_image_edge():
    pixels = np.zeros((200, 800, 3), dtype=np.uint8)
    pixels[:, :100, 0] = 255
    image = Image.fromarray(pixels)
    center = models.transform(models.DINO_PREPROCESS)(image)
    full = models.transform({**models.DINO_PREPROCESS, "views": "full"})(image)
    red = lambda tensor: (
        tensor[0] * models.PREPROCESS["std"][0] + models.PREPROCESS["mean"][0]
    )
    assert red(center).max() < 0.01
    assert red(full)[112, 10] > 0.95
    dual = models.transform({**models.DINO_PREPROCESS, "views": "dual"})(image)
    torch.testing.assert_close(dual[0], center)
    torch.testing.assert_close(dual[1], full)


def test_dual_view_pooling_matches_cached_raw_feature_average():
    encoder = torch.nn.Sequential(torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten())
    images = torch.randn(2, 2, 3, 12, 12)
    expected = (encoder(images[:, 0]) + encoder(images[:, 1])) / 2
    torch.testing.assert_close(models.encode_images(encoder, images), expected)


def test_field_selection_includes_healthy_examples_missing_from_plantdoc(tmp_path):
    labels = ["healthy", "disease"]
    sources = ["plantvillage"] * 2 + ["plantdoc"] * 2 + ["new_field"] * 3
    truth = np.array([0, 1, 1, 1, 0, 0, 0])
    rows = [{"source": source, "label": labels[y]} for source, y in zip(sources, truth)]
    old = np.eye(2)[[0, 1, 1, 1, 1, 1, 1]]
    balanced = np.eye(2)[[0, 1, 1, 0, 0, 0, 0]]
    previous = representation.validation_summary(rows, range(7), old, truth, labels)
    improved = representation.validation_summary(
        rows, range(7), balanced, truth, labels
    )
    assert previous["plantdoc"]["accuracy"] > improved["plantdoc"]["accuracy"]
    assert improved["field_all"]["macro_f1"] > previous["field_all"]["macro_f1"]
    assert improved["field_all"]["samples"] == 5
    assert set(improved["field_all"]["represented_labels"]) == set(labels)
    path = tmp_path / "validation.pt"
    torch.save({"validation": improved}, path)
    assert torch.load(path, weights_only=True)["validation"] == improved


def test_augmentation_is_repeatable_without_changing_global_random_state():
    image = Image.fromarray(
        np.random.default_rng(7).integers(0, 256, (250, 350, 3), dtype=np.uint8)
    )
    state = torch.random.get_rng_state().clone()
    first = np.asarray(corrupt_training_image(image, 19))
    assert torch.equal(torch.random.get_rng_state(), state)
    np.testing.assert_array_equal(first, np.asarray(corrupt_training_image(image, 19)))
    assert not np.array_equal(first, np.asarray(corrupt_training_image(image, 20)))
    with pytest.raises(ValueError, match="only use training"):
        AugmentedImages([{"split": "test"}], models.DINO_PREPROCESS)


def test_field_expansion_preserves_old_splits_and_excludes_protected_photos(
    tmp_path, monkeypatch
):
    rng = np.random.default_rng(91)
    rows = []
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
                    "leaf": "",
                    "sha256": f"{i:064x}",
                    "dhash": f"{int(rng.integers(0, 2**63)):016x}",
                    "group": f"{i:064x}",
                    "split": split,
                }
            )
    reference, protected, output = (
        tmp_path / "base.csv",
        tmp_path / "protected.csv",
        tmp_path / "expanded.csv",
    )
    write_rows(reference, rows)
    holdout = {
        **rows[0],
        "path": "holdout.jpg",
        "source": "plantwild_v2",
        "sha256": "f" * 64,
        "dhash": f"{int(rng.integers(0, 2**63)):016x}",
        "group": "f" * 64,
    }
    write_rows(protected, [holdout])
    additions = [
        {
            "path": "copy.jpg",
            "label": rows[0]["label"],
            "source": "field",
            "official_split": "",
        },
        {
            "path": "copy-holdout.jpg",
            "label": holdout["label"],
            "source": "field",
            "official_split": "",
        },
        {
            "path": "new.jpg",
            "label": "Potato___healthy",
            "source": "field",
            "official_split": "",
        },
    ]
    hashes = {
        "copy.jpg": (rows[0]["sha256"], int(rows[0]["dhash"], 16)),
        "copy-holdout.jpg": (holdout["sha256"], int(holdout["dhash"], 16)),
        "new.jpg": ("c" * 64, int(rng.integers(0, 2**63))),
    }
    monkeypatch.setattr(field, "import_field_sources", lambda path: (additions, []))
    monkeypatch.setattr(field, "image_hashes", lambda path: hashes[path])
    original_digest = manifest_digest(reference)
    result = field.expand_training(reference, protected, tmp_path, output)
    expanded = read_manifest(output)
    assert expanded[: len(rows)] == read_manifest(reference)
    assert manifest_digest(reference) == original_digest
    assert result["added_images"] == 1
    assert expanded[-1]["path"] == "new.jpg"
    assert result["exclusions"]["overlap_with_existing_data"] == 2


def test_new_field_source_does_not_remove_lab_training_coverage():
    rows = [
        {"label": "a", "source": source, "group": f"{source}{i}", "split": "train"}
        for source in ("plantvillage", "field")
        for i in range(12)
    ]
    selected = representation.training_groups(rows, ["a"], max_per_class=6)
    assert sum(rows[i]["source"] == "field" for i in selected) == 3
    assert sum(rows[i]["source"] == "plantvillage" for i in selected) == 3


def test_cli_routes_view_and_augmentation_options_only_to_representation(
    monkeypatch, tmp_path
):
    captured = []
    monkeypatch.setattr(
        representation, "train_representation", lambda *args: captured.append(args)
    )
    monkeypatch.setattr(
        "sys.argv",
        [
            "cropcare",
            "train-representation",
            "--encoder",
            "fusion",
            "--views",
            "full",
            "--augment",
        ],
    )
    cli.main()
    assert captured[0][2] == "fusion"
    assert captured[0][-2:] == ("full", True)
    captured.clear()
    monkeypatch.setattr(training, "fine_tune", lambda *args: captured.append(args))
    monkeypatch.setattr(
        "sys.argv", ["cropcare", "fine-tune", "--bundle", str(tmp_path / "compact.pt")]
    )
    cli.main()
    assert len(captured[0]) == 6


@pytest.mark.parametrize("kind", ["dinov2", "fusion"])
@pytest.mark.parametrize("views", ["full", "dual"])
def test_new_view_and_fusion_bundles_preserve_real_inference(
    tmp_path, monkeypatch, kind, views
):
    pytest.importorskip("transformers")
    monkeypatch.setattr(
        models,
        "DINO_CONFIG",
        {**models.DINO_CONFIG, "image_size": 28, "num_hidden_layers": 1},
    )
    original = models.backbone

    def tiny_backbone(name, pretrained=True):
        if name == "resnet":
            return torch.nn.Sequential(
                torch.nn.AdaptiveAvgPool2d(1),
                torch.nn.Flatten(),
                torch.nn.Linear(3, 2048),
            ), 2048
        return original(name, pretrained)

    monkeypatch.setattr(models, "backbone", tiny_backbone)
    torch.set_num_threads(2)
    descriptor = "fusion" if kind == "fusion" else "cls_patch"
    network = models.FeatureClassifier(kind, 3, descriptor).eval()
    config = {**models.DINO_PREPROCESS, "views": views}
    image = Image.fromarray(
        np.random.default_rng(13).integers(0, 256, (180, 420, 3), dtype=np.uint8)
    )
    with torch.inference_mode():
        expected = (
            network(models.transform(config)(image).unsqueeze(0)).softmax(1)[0].numpy()
        )
    checkpoint = {
        "schema": 3,
        "version": "roundtrip",
        "labels": ["a", "b", "c"],
        "encoder": kind,
        "descriptor": descriptor,
        "preprocess": config,
        "state_dict": network.state_dict(),
        "training_manifest": "fixture",
        "training_sources": ["plantvillage", "plantdoc"],
        "threshold": 1.01,
        "threshold_selection": {"method": "test"},
    }
    path = tmp_path / "bundle.pt"
    torch.save(checkpoint, path)
    np.testing.assert_allclose(
        models.Predictor(path).probabilities(image), expected, atol=1e-6
    )


def test_expanded_feature_extraction_reuses_verified_parent_rows(tmp_path, monkeypatch):
    image = tmp_path / "new.png"
    Image.new("RGB", (224, 224), "green").save(image)
    old = {
        "path": str(tmp_path / "intentionally-missing.png"),
        "label": next(iter(CATALOG)),
        "source": "plantvillage",
        "split": "train",
        "group": "old",
    }
    new = {**old, "path": str(image), "group": "new"}
    parent, expanded = tmp_path / "base.csv", tmp_path / "expanded.csv"
    write_rows(parent, [old])
    write_rows(expanded, [old, new])
    parent_cache = tmp_path / f"resnet-{manifest_digest(parent)[:12]}.npy"
    np.save(parent_cache, np.array([[7, 8, 9]], dtype="float32"))
    parent_cache.with_suffix(".json").write_text(
        json.dumps(
            {"manifest": manifest_digest(parent), "preprocess": models.PREPROCESS}
        )
    )
    expanded.with_suffix(".provenance.json").write_text(
        json.dumps(
            {"parent_manifest": str(parent), "parent_digest": manifest_digest(parent)}
        )
    )
    monkeypatch.setattr(training, "check_manifest", lambda path: None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(
        training,
        "backbone",
        lambda name: (
            torch.nn.Sequential(torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten()),
            3,
        ),
    )
    loader = training.DataLoader
    monkeypatch.setattr(
        training,
        "DataLoader",
        lambda dataset, **kwargs: loader(dataset, batch_size=2, num_workers=0),
    )
    actual = np.load(training.extract(expanded, tmp_path, "resnet", batch_size=2))
    np.testing.assert_array_equal(actual[0], [7, 8, 9])
    assert actual.shape == (2, 3) and np.isfinite(actual).all()
