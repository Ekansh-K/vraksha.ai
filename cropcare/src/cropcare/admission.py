"""Freeze reviewed publisher-labelled candidates into a research-only manifest."""

from collections import defaultdict

from .catalog import CATALOG


def research_admission(parent, candidates, proposed, decisions):
    """Preserve the parent and duplicate groups; never treat visual QC as pathology."""
    roles = {row["candidate_id"]: row for row in proposed}
    if len(roles) != len(proposed) or set(roles) != {
        row["candidate_id"] for row in candidates
    }:
        raise ValueError("A unique frozen proposal must cover exactly the candidates")
    if set(decisions) != {row["sha256"] for row in candidates} or any(
        row["decision"] not in {"include", "exclude"} or not row.get("reason")
        for row in decisions.values()
    ):
        raise ValueError("Every distinct image needs a documented review decision")
    held, group_roles, group_labels = (
        defaultdict(set),
        defaultdict(set),
        defaultdict(set),
    )
    for row in candidates:
        group = row["group"]
        decision = decisions[row["sha256"]]
        group_roles[group].add(roles[row["candidate_id"]]["proposal_role"])
        group_labels[group].add(row["proposed_label"])
        if decision["decision"] == "exclude":
            held[group].add(decision["reason"])
        if row["intake_status"] != "ready_for_review" or row["blockers"]:
            held[group].add("intake_blocker")
        if (
            row["label_status"] != "publisher_named"
            or row["capture_status"] != "natural_scene"
        ):
            held[group].add("publisher_label_or_capture_evidence_missing")
        if roles[row["candidate_id"]]["proposal_role"] not in {"train", "val"}:
            held[group].add("held_capture_component")
    if any(len(values) != 1 for values in group_roles.values()):
        raise ValueError("Duplicate components cross the frozen proposal")
    for group, labels in group_labels.items():
        if len(labels) != 1:
            held[group].add("conflicting_labels")
    result, index = list(parent), []
    for row in candidates:
        label = row["proposed_label"]
        if label not in CATALOG:
            raise ValueError("Unsupported publisher label")
        role = roles[row["candidate_id"]]
        split = "quarantine" if held[row["group"]] else role["proposal_role"]
        result.append(
            {
                "path": row["path"],
                "label": label,
                "crop": CATALOG[label]["crop"],
                "source": "irish_potato",
                "official_split": "",
                "sha256": row["sha256"],
                "dhash": row["dhash"],
                "leaf": "",
                "group": row["group"],
                "split": split,
            }
        )
        index.append(
            {
                "manifest_index": len(result) - 1,
                "candidate_id": row["candidate_id"],
                "capture_guard": role["partition_guard"],
                "duplicate_group": row["group"],
                "split": split,
                "hold_reasons": ";".join(sorted(held[row["group"]])),
                "label_basis": "publisher reports pathologist validation; single-AI visual QC is not independent pathology",
                "independent_farm_identity_verified": False,
            }
        )
    capture_roles = defaultdict(set)
    for row in index:
        if row["split"] != "quarantine":
            capture_roles[row["capture_guard"]].add(row["split"])
    if any(len(values) != 1 for values in capture_roles.values()):
        raise ValueError("Capture components cross admitted partitions")
    old_hashes, old_groups = {r["sha256"] for r in parent}, {r["group"] for r in parent}
    if any(
        r["sha256"] in old_hashes or r["group"] in old_groups
        for r in result[len(parent) :]
    ):
        raise ValueError("Candidate fingerprints overlap the parent")
    return result, index
