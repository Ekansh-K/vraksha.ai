import pytest
from cropcare.capture_support import audit_split_support


def cohort(sizes, held=()):
    rows, guards = [], []
    for group, size in enumerate(sizes):
        for i in range(size):
            key = f"{group}:{i}"
            rows.append({"candidate_id": key, "proposed_label": "a", "sha256": key})
            guards.append(
                {
                    "candidate_id": key,
                    "partition_guard": str(group),
                    "observed_day": str(group),
                    "proposal_role": "quarantine" if group in held else "train",
                }
            )
    return rows, guards


def test_dominant_capture_cannot_be_split_to_meet_support():
    report = audit_split_support(*cohort([173, 17, 1, 9]))
    assert report["split_screen"] == "infeasible"
    assert report["classes"]["a"]["maximum_smaller_partition_unique"] == 26
    assert report["classes"]["a"]["largest_guard_image_share"] == 0.865
    less_strict = audit_split_support(*cohort([173, 17, 1, 9]), minimum_groups=1)
    assert less_strict["classes"]["a"]["maximum_smaller_partition_unique"] == 27


def test_duplicates_do_not_inflate_unique_support_and_holds_stay_out():
    rows, guards = cohort([2, 2, 2, 9], held=(3,))
    rows[1]["sha256"] = rows[0]["sha256"]
    report = audit_split_support(rows, guards, minimum_unique=2, minimum_groups=1)
    assert report["classes"]["a"]["eligible_unique_decoded"] == 5
    assert report["held_images"] == 9
    assert report["split_screen"] == "joint_assignment_not_checked"
    guards[2]["partition_guard"] = guards[0]["partition_guard"]
    rows[3]["sha256"] = rows[0]["sha256"]
    with pytest.raises(ValueError, match="duplicates"):
        audit_split_support(rows, guards)


def test_independent_class_bounds_do_not_claim_joint_feasibility():
    rows, guards = cohort([2, 2, 2, 2])
    # Each guard contains both classes, so their allocations cannot be chosen separately.
    for row in rows:
        row["proposed_label"] = "b" if row["candidate_id"].endswith(":1") else "a"
    report = audit_split_support(rows, guards, minimum_unique=2)
    assert report["single_class_guards"] == 0
    assert report["split_screen"] == "joint_assignment_not_checked"
    assert report["training_images_admitted"] == 0
    with pytest.raises(ValueError, match="matching"):
        audit_split_support(rows, guards[:-1])
