"""Measure whether intact capture guards can support both sides of a split."""

from collections import Counter, defaultdict


def audit_split_support(rows, guards, minimum_unique=30, minimum_groups=2):
    """Compute exact per-class bounds, not a joint split or statistical power test."""
    if minimum_unique < 1 or minimum_groups < 1:
        raise ValueError("Support requirements must be positive")
    by_id = {row["candidate_id"]: row for row in rows}
    if (
        not rows
        or len(by_id) != len(rows)
        or len(guards) != len(rows)
        or {guard["candidate_id"] for guard in guards} != set(by_id)
    ):
        raise ValueError("Use matching, unique, nonempty cohort and guard rows")
    groups = defaultdict(list)
    for guard in guards:
        groups[guard["partition_guard"]].append(guard)
    eligible = {}
    held_images = 0
    fingerprints = {}
    census = []
    for group_id, members in sorted(groups.items()):
        group_rows = [by_id[guard["candidate_id"]] for guard in members]
        counts = Counter(row["proposed_label"] for row in group_rows)
        usable = all(guard["proposal_role"] in {"train", "val"} for guard in members)
        if not usable:
            held_images += len(members)
        unique = defaultdict(set)
        for row in group_rows:
            digest = row["sha256"]
            if digest in fingerprints and fingerprints[digest] != group_id:
                raise ValueError("Decoded duplicates cross capture guards")
            fingerprints[digest] = group_id
            unique[row["proposed_label"]].add(digest)
        if usable:
            eligible[group_id] = {
                label: len(values) for label, values in unique.items()
            }
        census.append(
            {
                "partition_guard": group_id,
                "days": sorted({guard["observed_day"] for guard in members}),
                "class_images": dict(sorted(counts.items())),
                "class_unique_decoded": {k: len(v) for k, v in sorted(unique.items())},
                "eligible_for_support_screen": usable,
            }
        )
    results = {}
    for label in sorted({row["proposed_label"] for row in rows}):
        weights = [
            (key, values[label]) for key, values in eligible.items() if label in values
        ]
        total = sum(weight for _, weight in weights)
        # Exact subset-sum over counts and number of intact guards for this class.
        states = {(0, 0)}
        for _, weight in weights:
            states |= {(count + weight, size + 1) for count, size in states}
        allowed = [
            (count, size)
            for count, size in states
            if min(size, len(weights) - size) >= minimum_groups
        ]
        best = max((min(count, total - count) for count, _ in allowed), default=0)
        all_class_groups = [item for item in census if label in item["class_images"]]
        image_total = sum(item["class_images"][label] for item in all_class_groups)
        largest = max(item["class_images"][label] for item in all_class_groups)
        results[label] = {
            "images": image_total,
            "eligible_unique_decoded": total,
            "eligible_capture_guards": len(weights),
            "largest_guard_images": largest,
            "largest_guard_image_share": largest / image_total,
            "maximum_smaller_partition_unique": best,
            "per_class_support_requirement_possible": best >= minimum_unique,
        }
    impossible = [
        k for k, v in results.items() if not v["per_class_support_requirement_possible"]
    ]
    return {
        "images": len(rows),
        "unique_decoded": len(fingerprints),
        "held_images": held_images,
        "capture_guards": len(groups),
        "single_class_guards": sum(len(item["class_images"]) == 1 for item in census),
        "requirements": {
            "unique_images_per_class_per_partition": minimum_unique,
            "capture_guards_per_class_per_partition": minimum_groups,
            "purpose": "Configurable screening floor, not a statistical power guarantee.",
        },
        "classes": results,
        "impossible_classes": impossible,
        "split_screen": "infeasible" if impossible else "joint_assignment_not_checked",
        "groups": census,
        "training_images_admitted": 0,
        "limitation": (
            "Exact per-class subset bounds are necessary, not sufficient, for a joint "
            "assignment across classes. Guards remain intact and held groups are excluded. "
            "Capture dates do not verify independent farms or plants. No split is selected."
        ),
    }
