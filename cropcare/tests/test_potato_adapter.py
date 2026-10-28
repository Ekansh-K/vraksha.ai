import numpy as np
import pytest
from cropcare.potato_adapter import (
    fit_residual,
    residual_objective,
    retained_probabilities,
)
from scipy.optimize import check_grad

LABELS = [
    "Tomato___healthy",
    "Potato___Early_blight",
    "Potato___Late_blight",
    "Potato___healthy",
]


def test_objective_gradient_and_zero_old_only_optimum():
    rng = np.random.default_rng(4)
    x, w = rng.normal(size=(8, 2)), rng.normal(size=(4, 2))
    y, old = np.array([0, 1, 2, 3, 0, 1, 2, 3]), np.array([True] * 5 + [False] * 3)
    design = np.column_stack([x, np.ones(8)])
    args = (design, x @ w.T, y, np.ones(8), old, np.array([1, 2, 3]), 0.001)
    point = rng.normal(size=9)
    error = check_grad(
        lambda z: residual_objective(z, *args)[0],
        lambda z: residual_objective(z, *args)[1],
        point,
    )
    assert error < 1e-6
    residual, audit = fit_residual(
        x[:5], w, np.zeros(4), LABELS, y[:5], np.ones(5), old[:5]
    )
    assert np.array_equal(residual, np.zeros((3, 3)))
    assert audit["training_objective"] == 0
    residual, audit = fit_residual(x, w, np.zeros(4), LABELS, y, np.ones(8), old)
    assert np.any(residual != 0)
    assert audit["max_absolute_gradient"] < 1e-6


def test_crop_gate_locks_nonpotato_and_falls_back_on_escape():
    x, w, b = (
        np.eye(3),
        np.array([[4, 0, 0], [0, 4, 4], [0, 1, 1], [0, 0, 0]]),
        np.zeros(4),
    )
    zero = np.zeros((3, 4))
    teacher, _ = retained_probabilities(x, w, b, zero, LABELS)
    residual = zero.copy()
    residual[1, :] = [30, 10, -20, 0]
    residual[0, 2] = -20
    residual[2, 2] = -20
    proposed, audit = retained_probabilities(x, w, b, residual, LABELS)
    assert np.array_equal(proposed[0], teacher[0])
    assert proposed[1].argmax() == 2
    assert np.array_equal(proposed[2], teacher[2])
    assert audit["escape_fallbacks"] == 1
    assert audit["nonpotato_teacher_decisions_unchanged"]
    assert np.allclose(proposed.sum(1), 1)
    with pytest.raises(ValueError, match="potato-only"):
        fit_residual(
            x, w, b, LABELS, np.array([0, 1, 2]), np.ones(3), np.zeros(3, dtype=bool)
        )
