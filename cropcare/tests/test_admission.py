import pytest
from cropcare.admission import research_admission


def fixture():
    rows = [
        {
            "candidate_id": str(i),
            "path": str(i),
            "proposed_label": "Potato___healthy",
            "source_split": "",
            "sha256": str(i),
            "dhash": "0",
            "group": "g" if i < 2 else "h",
            "intake_status": "ready_for_review",
            "blockers": "",
            "label_status": "publisher_named",
            "capture_status": "natural_scene",
        }
        for i in range(3)
    ]
    proposal = [
        {"candidate_id": str(i), "partition_guard": "day", "proposal_role": "train"}
        for i in range(3)
    ]
    decisions = {
        str(i): {"decision": "include", "reason": "visual QC; publisher label retained"}
        for i in range(3)
    }
    return rows, proposal, decisions


def test_exclusion_propagates_to_duplicate_component_but_preserves_other_photos():
    rows, proposal, decisions = fixture()
    decisions["0"] = {"decision": "exclude", "reason": "uncertain cross-day relative"}
    parent = [{"sha256": "old", "group": "old", "split": "test"}]
    expanded, index = research_admission(parent, rows, proposal, decisions)
    assert expanded[:1] == parent
    assert [r["split"] for r in expanded[1:]] == ["quarantine", "quarantine", "train"]
    assert expanded[-1]["group"] == "h"
    assert index[-1]["capture_guard"] == "day"
    assert "leaf" not in rows[0]


def test_unreviewed_crossing_and_parent_overlap_cannot_be_admitted():
    rows, proposal, decisions = fixture()
    with pytest.raises(ValueError, match="Every"):
        research_admission([], rows, proposal, {})
    proposal[1]["proposal_role"] = "val"
    with pytest.raises(ValueError, match="Duplicate"):
        research_admission([], rows, proposal, decisions)
    proposal[1]["proposal_role"] = "train"
    with pytest.raises(ValueError, match="overlap"):
        research_admission([{"sha256": "0", "group": "old"}], rows, proposal, decisions)
