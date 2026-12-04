"""Propose intact capture partitions using support counts alone, never predictions."""

import numpy as np

from .capture_support import audit_split_support


def propose_capture_split(
    rows,
    guards,
    seed=2026,
    trials=10000,
    validation_fraction=0.2,
    minimum_unique=30,
    minimum_groups=2,
):
    if trials < 1 or not 0 < validation_fraction < 1:
        raise ValueError(
            "Use a positive search budget and a proper validation fraction"
        )
    support = audit_split_support(rows, guards, minimum_unique, minimum_groups)
    if support["split_screen"] == "infeasible":
        return {"status": "infeasible_per_class", "support": support}, []
    groups = [row for row in support["groups"] if row["eligible_for_support_screen"]]
    labels = sorted(support["classes"])
    counts = np.array(
        [
            [row["class_unique_decoded"].get(label, 0) for label in labels]
            for row in groups
        ],
        dtype=np.int64,
    )
    present = (counts > 0).astype(np.int64)
    # Exhaust small fixtures. Large cohorts use a fixed, bounded metadata-only search.
    exhaustive = 2 ** len(groups) <= trials
    if exhaustive:
        candidates = (
            (np.arange(2 ** len(groups))[:, None] >> np.arange(len(groups))) & 1
        ).astype(np.int64)
    else:
        candidates = (
            np.random.default_rng(seed).random((trials, len(groups)))
            < validation_fraction
        ).astype(np.int64)
    val_counts = candidates @ counts
    val_groups = candidates @ present
    total_counts, total_groups = counts.sum(axis=0), present.sum(axis=0)
    valid = np.all(
        (val_counts >= minimum_unique)
        & (total_counts - val_counts >= minimum_unique)
        & (val_groups >= minimum_groups)
        & (total_groups - val_groups >= minimum_groups),
        axis=1,
    )
    indices = np.flatnonzero(valid)
    report = {
        "status": "no_valid_assignment_found",
        "seed": seed,
        "assignments_checked": len(candidates),
        "search_exhaustive": exhaustive,
        "validation_fraction_target": validation_fraction,
        "minimum_unique_per_class_per_side": minimum_unique,
        "minimum_guards_per_class_per_side": minimum_groups,
        "valid_assignments_found": len(indices),
        "training_images_admitted": 0,
        "selection_uses_only_labels_and_capture_support": True,
        "limitation": "Development proposal only. No pixel, model prediction or protected cohort is used to select a split. Support is not statistical power or verified farm independence. Capture guards are separate from duplicate-group IDs.",
    }
    if not len(indices):
        return report, []
    scores = ((val_counts[indices] / total_counts - validation_fraction) ** 2).sum(
        axis=1
    )
    best = indices[int(np.argmin(scores))]
    chosen = {
        row["partition_guard"]: "val" if candidates[best, i] else "train"
        for i, row in enumerate(groups)
    }
    result = [
        {
            "candidate_id": row["candidate_id"],
            "partition_guard": row["partition_guard"],
            "proposal_role": chosen.get(row["partition_guard"], "quarantine"),
        }
        for row in guards
    ]
    report.update(
        status="proposal_only",
        class_support={
            label: {
                "train_unique": int(total_counts[j] - val_counts[best, j]),
                "val_unique": int(val_counts[best, j]),
                "train_capture_guards": int(total_groups[j] - val_groups[best, j]),
                "val_capture_guards": int(val_groups[best, j]),
            }
            for j, label in enumerate(labels)
        },
    )
    return report, sorted(result, key=lambda row: row["candidate_id"])
