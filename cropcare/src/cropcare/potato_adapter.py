"""Research-only residual on potato logits, retaining the original crop decision."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import log_softmax, softmax
from threadpoolctl import threadpool_limits


def potato_indices(labels):
    indices = np.array(
        [i for i, name in enumerate(labels) if name.startswith("Potato___")]
    )
    if len(indices) != 3 or len(set(labels)) != len(labels):
        raise ValueError("Require the three unique potato conditions")
    return indices


def retained_probabilities(features, weight, bias, residual, labels):
    """Apply a correction only if teacher and proposed decisions are both potato.

    Non-potato teacher decisions retain the entire teacher probability row exactly.
    A proposed escape from potato also falls back to that original probability row.
    This is an explicit research routing policy, not a calibrated crop detector.
    """
    indices = potato_indices(labels)
    features = np.asarray(features, dtype=np.float64)
    residual = np.asarray(residual, dtype=np.float64)
    if residual.shape != (3, features.shape[1] + 1) or not np.isfinite(residual).all():
        raise ValueError("Invalid potato residual")
    logits = features @ np.asarray(weight, dtype=np.float64).T + bias
    reference = softmax(logits, axis=1)
    proposed = logits.copy()
    proposed[:, indices] += features @ residual[:, :-1].T + residual[:, -1]
    proposed = softmax(proposed, axis=1)
    routed = np.isin(reference.argmax(1), indices)
    apply = routed & np.isin(proposed.argmax(1), indices)
    result = reference.copy()
    result[apply] = proposed[apply]
    return result.astype("float32"), {
        "teacher_potato": int(routed.sum()),
        "applied": int(apply.sum()),
        "escape_fallbacks": int((routed & ~apply).sum()),
        "nonpotato_teacher_decisions_unchanged": bool(
            np.array_equal(result[~routed], reference[~routed])
        ),
    }


def residual_objective(flat, design, logits, targets, weights, old, indices, l2):
    """Convex teacher-KL on old rows plus supervised loss on new rows and L2."""
    residual = flat.reshape(len(indices), design.shape[1])
    updated = logits.copy()
    updated[:, indices] += design @ residual.T
    logp = log_softmax(updated, axis=1)
    gradient = np.exp(logp)
    teacher_logp = log_softmax(logits[old], axis=1)
    teacher = np.exp(teacher_logp)
    losses = -logp[np.arange(len(targets)), targets]
    losses[old] = np.sum(teacher * (teacher_logp - logp[old]), axis=1)
    gradient[old] -= teacher
    new = np.flatnonzero(~old)
    gradient[new, targets[new]] -= 1
    mass = weights / weights.sum()
    value = mass @ losses + l2 * np.sum(residual**2) / 2
    derivative = (gradient[:, indices] * mass[:, None]).T @ design + l2 * residual
    return float(value), derivative.ravel()


def fit_residual(features, weight, bias, labels, targets, weights, old, l2=0.001):
    """Fit one deterministic, strongly convex residual; validation is never read."""
    indices = potato_indices(labels)
    x = np.asarray(features, dtype=np.float64)
    targets, weights, old = np.asarray(targets), np.asarray(weights), np.asarray(old)
    if (
        not np.isfinite(x).all()
        or targets.shape != (len(x),)
        or weights.shape != targets.shape
        or old.shape != targets.shape
        or old.dtype != bool
        or not np.isfinite(weights).all()
        or np.any(weights < 0)
        or weights.sum() <= 0
        or not np.isfinite(l2)
        or l2 <= 0
        or not np.isin(targets[~old], indices).all()
    ):
        raise ValueError(
            "Use finite training inputs, potato-only additions and positive L2"
        )
    design = np.column_stack([x, np.ones(len(x))])
    logits = x @ np.asarray(weight, dtype=np.float64).T + bias
    initial = np.zeros((len(indices), design.shape[1]))
    with threadpool_limits(limits=4):
        result = minimize(
            residual_objective,
            initial.ravel(),
            args=(design, logits, targets, weights, old, indices, l2),
            method="L-BFGS-B",
            jac=True,
            options={"maxiter": 500, "ftol": 1e-12, "gtol": 1e-7},
        )
    if not result.success or not np.isfinite(result.fun):
        raise ValueError(f"Residual fit failed: {result.message}")
    return result.x.reshape(initial.shape), {
        "iterations": int(result.nit),
        "training_objective": float(result.fun),
        "max_absolute_gradient": float(np.abs(result.jac).max()),
        "convergence": str(result.message),
        "l2": l2,
    }
