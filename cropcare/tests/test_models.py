import io

import numpy as np
import pytest
import torch
from cropcare.models import (
    PREPROCESS,
    CompactClassifier,
    Predictor,
    decode_image,
    quality_issue,
    transform,
)
from cropcare.training import choose_threshold, summarize
from PIL import Image


def test_invalid_and_oversized_images():
    for data in [b"not-an-image", b"a" * (3 * 1024 * 1024 + 1)]:
        with pytest.raises(ValueError):
            decode_image(data)
    buffer = io.BytesIO()
    Image.new("RGB", (40, 40)).save(buffer, format="PNG")
    with pytest.raises(ValueError, match="small"):
        decode_image(buffer.getvalue())


def test_blank_image_requests_retake():
    assert quality_issue(Image.new("RGB", (224, 224), "white"))


def test_no_threshold_is_claimed_when_validation_fails():
    probabilities = np.array([[0.9, 0.1], [0.9, 0.1]])
    threshold, info = choose_threshold(probabilities, np.array([1, 1]))
    assert threshold > 1.0
    assert info["unknown_input_validation"] is False


def test_pooled_success_cannot_hide_failure_on_field_source():
    # Overall accuracy exceeds 90%, while every field-image prediction is wrong.
    probabilities = np.tile([0.98, 0.02], (110, 1)).astype("float32")
    truth = np.array([0] * 100 + [1] * 10)
    domains = ["controlled"] * 100 + ["field"] * 10
    assert choose_threshold(probabilities, truth)[0] <= 1
    threshold, info = choose_threshold(probabilities, truth, domains=domains)
    assert threshold > 1
    assert info["source_samples"]["field"] == 10
    assert not (probabilities.max(1) >= threshold).any()


def test_abstention_also_rejects_rounded_score_of_one():
    probabilities = np.array([[1.0, 0.0]], dtype="float32")
    threshold, _ = choose_threshold(probabilities, np.array([1]))
    assert not (probabilities.max(1) >= threshold).any()


def test_each_source_must_meet_acceptance_target():
    probabilities = np.tile([0.95, 0.05], (70, 1))
    threshold, info = choose_threshold(
        probabilities, np.zeros(70, dtype=int), domains=["a"] * 35 + ["b"] * 35
    )
    assert threshold == 0.5
    assert set(info["by_source"]) == {"a", "b"}


def test_crop_macro_f1_uses_only_labels_with_test_support():
    report = summarize(
        np.array([[0.9, 0.1, 0], [0.1, 0.9, 0]]), np.array([0, 1]), ["a", "b", "c"], 0.8
    )
    assert report["macro_f1"] == 1.0
    assert report["coverage"] == 1.0


def test_model_roundtrip_keeps_predictions_and_metadata(tmp_path):
    torch.manual_seed(12)
    torch.set_num_threads(2)
    model = CompactClassifier(2).eval()
    image = Image.fromarray(
        np.random.default_rng(42).integers(0, 256, (256, 256, 3), dtype=np.uint8)
    )
    with torch.inference_mode():
        before = model(transform()(image).unsqueeze(0)).softmax(1).numpy()[0]
    checkpoint = {
        "schema": 1,
        "version": "test",
        "labels": ["a", "b"],
        "preprocess": PREPROCESS,
        "threshold": 0.7,
        "threshold_selection": {"method": "test"},
        "training_manifest": "abc",
        "training_sources": ["plantvillage"],
        "state_dict": model.state_dict(),
    }
    path = tmp_path / "model.pt"
    torch.save(checkpoint, path)
    loaded = Predictor(path)
    np.testing.assert_allclose(before, loaded.probabilities(image), atol=1e-7)
    checkpoint["preprocess"] = {}
    torch.save(checkpoint, path)
    with pytest.raises(ValueError, match="preprocessing"):
        Predictor(path)


def test_folding_training_scaler_preserves_linear_predictions():
    from sklearn.preprocessing import StandardScaler

    rng = np.random.default_rng(4)
    # Test rows have deliberately different statistics from the training rows.
    train = rng.normal(2, 3, size=(40, 12)).astype("float32")
    test = rng.normal(9, 7, size=(6, 12)).astype("float32")
    scaler = StandardScaler().fit(train)
    head = torch.nn.Linear(12, 3)
    raw = torch.nn.Linear(12, 3)
    with torch.no_grad():
        raw.weight.copy_(head.weight / torch.tensor(scaler.scale_, dtype=torch.float32))
        raw.bias.copy_(
            head.bias
            - torch.sum(
                raw.weight * torch.tensor(scaler.mean_, dtype=torch.float32), dim=1
            )
        )
        expected = head(torch.tensor(scaler.transform(test))).numpy()
        actual = raw(torch.tensor(test)).numpy()
    np.testing.assert_allclose(actual, expected, atol=1e-6)
