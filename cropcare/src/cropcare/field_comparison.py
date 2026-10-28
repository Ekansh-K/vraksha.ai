"""Capture-balanced research weights and uncertainty for a fixed data comparison."""

from collections import Counter

import numpy as np

from .representation import source_class_weights


def capture_balanced_weights(rows, base, added, capture_guards, alpha=0.25):
    """Share each original class mass with new capture days, without changing totals."""
    if alpha < 0 or not np.isfinite(alpha):
        raise ValueError("Use finite nonnegative added-data weight")
    if any(rows[i]["split"] != "train" for i in [*base, *added]):
        raise ValueError("Weights require training rows only")
    old = source_class_weights(rows, base)
    mass = Counter()
    for i, weight in zip(base, old):
        mass[rows[i]["label"]] += float(weight)
    cells = Counter((rows[i]["label"], capture_guards[int(i)]) for i in added)
    days = Counter(label for label, day in cells)
    extra = np.array(
        [
            alpha
            * mass[rows[i]["label"]]
            / (
                (1 + alpha)
                * days[rows[i]["label"]]
                * cells[rows[i]["label"], capture_guards[int(i)]]
            )
            for i in added
        ]
    )
    old = old / np.array([1 + alpha if rows[i]["label"] in days else 1 for i in base])
    weights = np.concatenate([old, extra])
    audit = {
        label: {
            "original_mass": float(total),
            "combined_mass": float(
                sum(
                    weight
                    for i, weight in zip([*base, *added], weights)
                    if rows[i]["label"] == label
                )
            ),
            "new_capture_groups": days[label],
        }
        for label, total in sorted(mass.items())
    }
    if not all(
        np.isclose(row["original_mass"], row["combined_mass"]) for row in audit.values()
    ):
        raise ValueError("Class mass changed")
    return weights, audit


def cluster_paired_change(truth, before, after, groups, classes, resamples=1000):
    """Resample complete capture components instead of treating views as independent."""
    truth, before, after, groups = map(np.asarray, (truth, before, after, groups))
    if (
        not len(truth)
        or any(x.shape != truth.shape for x in [before, after, groups])
        or truth.ndim != 1
    ):
        raise ValueError(
            "Use matching nonempty truth, predictions and capture components"
        )
    if (
        min(truth.min(), before.min(), after.min()) < 0
        or max(truth.max(), before.max(), after.max()) >= classes
    ):
        raise ValueError("Prediction label index out of range")
    represented = np.unique(truth)

    def scores(y, pred):
        matrix = np.bincount(y * classes + pred, minlength=classes**2).reshape(
            classes, classes
        )
        denom = matrix.sum(0) + matrix.sum(1)
        f1 = np.divide(
            2 * np.diag(matrix), denom, out=np.zeros(classes), where=denom > 0
        )
        return np.array([np.mean(y == pred), f1[represented].mean()])

    names = sorted(set(groups))
    members = [np.flatnonzero(groups == group) for group in names]
    rng = np.random.default_rng(2026)
    draws = []
    for _ in range(resamples):
        chosen = np.concatenate(
            [members[i] for i in rng.integers(len(members), size=len(members))]
        )
        draws.append(
            [
                scores(truth[chosen], before[chosen]),
                scores(truth[chosen], after[chosen]),
            ]
        )
    draws = np.asarray(draws)
    point_before, point_after = scores(truth, before), scores(truth, after)
    return {
        "capture_components": len(names),
        "images": len(truth),
        "resamples": resamples,
        **{
            name: {
                "before": float(point_before[j]),
                "after": float(point_after[j]),
                "change": float(point_after[j] - point_before[j]),
                "before_95_interval": np.quantile(
                    draws[:, 0, j], [0.025, 0.975]
                ).tolist(),
                "after_95_interval": np.quantile(
                    draws[:, 1, j], [0.025, 0.975]
                ).tolist(),
                "paired_change_95_interval": np.quantile(
                    draws[:, 1, j] - draws[:, 0, j], [0.025, 0.975]
                ).tolist(),
            }
            for j, name in enumerate(["accuracy", "macro_f1"])
        },
        "note": "Whole capture-component paired bootstrap, fixed represented label set, seed2026. Conditional development uncertainty; dates are not independent farm IDs. Few capture components limit precision.",
    }
