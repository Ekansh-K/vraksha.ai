import numpy as np
import pytest
import torch
from cropcare.models import (
    DINO_PREPROCESS,
    FeatureClassifier,
    Predictor,
    descriptor_features,
)
from cropcare.representation import source_class_weights, training_groups
from PIL import Image

from cropcare import models


def test_source_weights_balance_available_domains_inside_each_class():
    rows = [
        {"label": "a", "source": "lab"},
        {"label": "a", "source": "lab"},
        {"label": "a", "source": "field"},
        {"label": "b", "source": "lab"},
    ]
    weights = source_class_weights(rows, range(4))
    assert weights[:2].sum() == pytest.approx(weights[2])
    assert weights[:3].sum() == pytest.approx(weights[3])
    assert weights.mean() == pytest.approx(1)


def test_capped_training_keeps_scarce_field_groups_and_excludes_evaluation():
    rows = [
        {"label": "a", "source": "plantvillage", "group": f"v{i}", "split": "train"}
        for i in range(10)
    ] + [
        {"label": "a", "source": "plantdoc", "group": "f", "split": "train"},
        {"label": "a", "source": "plantdoc", "group": "f", "split": "train"},
        {"label": "a", "source": "plantdoc", "group": "t", "split": "test"},
        {"label": "a", "source": "plantdoc", "group": "q", "split": "quarantine"},
    ]
    indices = training_groups(rows, ["a"], 3)
    assert len(indices) == 3
    assert 10 in indices
    assert set(indices).isdisjoint({11, 12, 13})
    np.testing.assert_array_equal(indices, training_groups(rows, ["a"], 3))


def test_cls_patch_normalization_preserves_both_blocks():
    features = torch.cat([torch.ones(2, 384), torch.ones(2, 384) * 100], dim=1)
    normalized = descriptor_features(features, "cls_patch")
    torch.testing.assert_close(normalized.norm(dim=1), torch.ones(2))
    torch.testing.assert_close(
        normalized[:, :384].norm(dim=1), normalized[:, 384:].norm(dim=1)
    )
    with pytest.raises(ValueError):
        descriptor_features(features, "typo")


def test_preprocessing_matches_published_dinov2_processor():
    pytest.importorskip("transformers")
    from transformers import BitImageProcessor

    processor = BitImageProcessor(
        size={"shortest_edge": 256},
        crop_size={"height": 224, "width": 224},
        resample=3,
        image_mean=DINO_PREPROCESS["mean"],
        image_std=DINO_PREPROCESS["std"],
    )
    for size in ((256, 256), (319, 701), (703, 319)):
        image = Image.fromarray(
            np.random.default_rng(17).integers(0, 256, (*size, 3), dtype=np.uint8)
        )
        expected = processor(images=image, return_tensors="pt").pixel_values[0]
        actual = models.transform(DINO_PREPROCESS)(image)
        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("descriptor", ["cls", "cls_patch"])
def test_foundation_bundle_roundtrip_is_offline(tmp_path, monkeypatch, descriptor):
    pytest.importorskip("transformers")
    # One real transformer layer keeps this test small. No pretrained download.
    monkeypatch.setattr(
        models,
        "DINO_CONFIG",
        {**models.DINO_CONFIG, "image_size": 28, "num_hidden_layers": 1},
    )
    torch.manual_seed(12)
    torch.set_num_threads(2)
    network = FeatureClassifier("dinov2", 3, descriptor).eval()
    image = Image.fromarray(
        np.random.default_rng(42).integers(0, 256, (256, 256, 3), dtype=np.uint8)
    )
    with torch.inference_mode():
        expected = (
            network(models.transform(DINO_PREPROCESS)(image).unsqueeze(0))
            .softmax(1)[0]
            .numpy()
        )
    checkpoint = {
        "schema": 2,
        "encoder": "dinov2",
        "descriptor": descriptor,
        "version": "test",
        "labels": ["a", "b", "c"],
        "preprocess": DINO_PREPROCESS,
        "threshold": 1.01,
        "threshold_selection": {"method": "test"},
        "training_manifest": "abc",
        "training_sources": ["plantvillage", "plantdoc"],
        "state_dict": network.state_dict(),
    }
    bundle = tmp_path / "model.pt"
    torch.save(checkpoint, bundle)
    # Model loading must instantiate from saved weights rather than call the hub.
    from transformers import Dinov2Model

    def unexpected_download(*args, **kwargs):
        raise AssertionError("Inference attempted a model download")

    monkeypatch.setattr(Dinov2Model, "from_pretrained", unexpected_download)
    actual = Predictor(bundle).probabilities(image)
    np.testing.assert_allclose(actual, expected, atol=1e-6)
    with pytest.raises(ValueError):
        FeatureClassifier("resnet", 3, "cls_patch")
