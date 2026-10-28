from cropcare.capture_partition import propose_capture_split


def fixture(groups):
    rows, guards = [], []
    for i, labels in enumerate(groups):
        for j, label in enumerate(labels):
            key = f"{i}:{j}"
            rows.append({"candidate_id": key, "proposed_label": label, "sha256": key})
            guards.append(
                {
                    "candidate_id": key,
                    "partition_guard": str(i),
                    "observed_day": str(i),
                    "proposal_role": "train",
                }
            )
    return rows, guards


def test_joint_assignment_keeps_cross_label_guards_and_held_groups():
    rows, guards = fixture([["a", "b"]] * 5)
    guards[-1]["proposal_role"] = "quarantine"
    report, proposal = propose_capture_split(rows, guards, minimum_unique=2)
    assert report["status"] == "proposal_only"
    assert report["class_support"]["a"]["val_unique"] == 2
    assert report["class_support"]["b"]["train_unique"] == 2
    grouped = {}
    for row in proposal:
        grouped.setdefault(row["partition_guard"], set()).add(row["proposal_role"])
    assert all(len(roles) == 1 for roles in grouped.values())
    assert grouped["4"] == {"quarantine"}
    assert (report, proposal) == propose_capture_split(
        rows[::-1], guards[::-1], minimum_unique=2
    )


def test_individual_bounds_do_not_override_impossible_joint_split():
    rows, guards = fixture([["a", "b"], ["b", "c"], ["c", "a"]])
    report, proposal = propose_capture_split(
        rows, guards, minimum_unique=1, minimum_groups=1
    )
    assert report["status"] == "no_valid_assignment_found"
    assert report["search_exhaustive"]
    assert not proposal
