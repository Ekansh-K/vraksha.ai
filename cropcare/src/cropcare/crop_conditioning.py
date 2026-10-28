"""Research inference with an explicitly supplied crop, without fitting or acceptance."""

import numpy as np
from scipy.special import softmax

from .catalog import CATALOG, CROPS
from .potato_adapter import potato_indices


def supplied_crop_probabilities(features, weight, bias, labels, crops, residual=None):
    """Condition disease rankings on supplied crops; None retains the joint teacher.

    Crop inputs must come from the caller. This function does not infer a crop from
    a filename, target label, or predicted class. A wrong supported crop excludes
    the true condition, so the outputs cannot validate the supplied crop or decide
    acceptance. Scores are conditional rankings, not calibrated probabilities.
    A potato residual is used only where the caller explicitly supplies potato.
    """
    x, w, b = (np.asarray(a, dtype=np.float64) for a in [features, weight, bias])
    if (
        x.ndim != 2
        or w.shape != (len(labels), x.shape[1])
        or b.shape != (len(labels),)
        or len(set(labels)) != len(labels)
        or any(label not in CATALOG for label in labels)
        or not all(np.isfinite(a).all() for a in [x, w, b])
    ):
        raise ValueError(
            "Require finite matching features, classifier and catalog labels"
        )
    hints = list(crops)
    if len(hints) != len(x) or any(
        crop is not None and crop not in CROPS for crop in hints
    ):
        raise ValueError("Supply one supported crop or None for each image")
    indices = {
        crop: np.array(
            [j for j, label in enumerate(labels) if CATALOG[label]["crop"] == crop]
        )
        for crop in set(hints) - {None}
    }
    if any(not len(value) for value in indices.values()):
        raise ValueError("Supplied crop has no classifier conditions")
    logits = x @ w.T + b
    result = softmax(logits, axis=1)
    delta = None
    if residual is not None:
        delta = np.asarray(residual, dtype=np.float64)
        if delta.shape != (3, x.shape[1] + 1) or not np.isfinite(delta).all():
            raise ValueError(
                "Require a finite matching three-condition potato residual"
            )
        potato_indices(labels)
    for crop, columns in indices.items():
        positions = np.array([i for i, hint in enumerate(hints) if hint == crop])
        local = logits[np.ix_(positions, columns)].copy()
        if crop == "potato" and delta is not None:
            local += x[positions] @ delta[:, :-1].T + delta[:, -1]
        result[positions] = 0
        result[np.ix_(positions, columns)] = softmax(local, axis=1)
    return result.astype("float32")
