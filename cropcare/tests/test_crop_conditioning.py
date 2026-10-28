import numpy as np
import pytest
from cropcare.crop_conditioning import supplied_crop_probabilities
from cropcare.potato_adapter import retained_probabilities
from scipy.special import softmax

LABELS = [
    "Tomato___healthy",
    "Potato___Early_blight",
    "Potato___Late_blight",
    "Potato___healthy",
]


def test_explicit_crop_recovers_teacher_crop_mistakes_without_applying_to_missing_hints():
    features = np.eye(3)
    weight = np.array([[8, 1, 8], [3, 0, 1], [2, 4, 3], [1, 0, 0]])
    bias = np.zeros(4)
    residual = np.zeros((3, 4))
    residual[1, 0] = 4
    hints = ["potato", "tomato", None]
    actual = supplied_crop_probabilities(
        features, weight, bias, LABELS, hints, residual
    )
    teacher, _ = retained_probabilities(
        features, weight, bias, np.zeros((3, 4)), LABELS
    )
    assert teacher[0].argmax() == 0
    assert actual[0].argmax() == 2
    assert actual[0, 0] == 0
    assert actual[1].argmax() == 0
    assert actual[1, 0] == 1
    assert np.array_equal(actual[2], teacher[2])
    assert np.allclose(actual.sum(1), 1)
    no_hints = supplied_crop_probabilities(
        features, weight, bias, LABELS, [None] * 3, residual
    )
    assert np.array_equal(no_hints, teacher)


def test_conditioning_is_stable_logit_softmax_and_wrong_crop_is_not_verified():
    features = np.array([[1.0]])
    weight = np.array([[10000], [-10000], [-9999], [-9998]])
    probability = supplied_crop_probabilities(
        features, weight, np.zeros(4), LABELS, ["potato"]
    )
    assert np.allclose(probability[0, 1:], softmax([-10000, -9999, -9998]))
    assert np.isfinite(probability).all()
    assert probability[0, 0] == 0  # Wrong crop hint can exclude the true label.
    assert probability.max() < 1.01  # This function does not lower acceptance policy.


def test_reject_incompatible_hints_labels_features_and_residual():
    x, w, b = np.ones((2, 1)), np.ones((4, 1)), np.zeros(4)
    for hints in [["potato"], ["chilli", "potato"], ["maize", None]]:
        with pytest.raises(ValueError):
            supplied_crop_probabilities(x, w, b, LABELS, hints)
    with pytest.raises(ValueError, match="finite matching"):
        supplied_crop_probabilities(x * np.nan, w, b, LABELS, [None, None])
    with pytest.raises(ValueError, match="residual"):
        supplied_crop_probabilities(x, w, b, LABELS, [None, None], np.zeros((2, 2)))
    with pytest.raises(ValueError, match="catalog"):
        supplied_crop_probabilities(x, w, b, ["unknown", *LABELS[1:]], [None, None])
