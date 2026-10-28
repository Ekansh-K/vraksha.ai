import numpy as np
import pytest
from cropcare.replay import (
    FixedUpdateBatches,
    eligible_updates,
    replay_coverage,
    replay_keys,
)


def test_replay_covers_each_group_and_resume_preserves_the_stream():
    stream = list(replay_keys(19, 42, 0, 70))
    assert len({i for _, i in stream[:19]}) == 19
    assert len({i for _, i in stream[19:38]}) == 19
    assert stream[28:] == list(replay_keys(19, 42, 28, 42))
    assert stream != list(replay_keys(19, 43, 0, 70))
    batches = list(FixedUpdateBatches(19, 42, 4, 2, 0, 5))
    assert len(batches) == 10
    assert all(len(batch) == 4 for batch in batches)
    assert batches[6:] == list(FixedUpdateBatches(19, 42, 4, 2, 3, 5))
    with pytest.raises(ValueError):
        list(replay_keys(0, 42, 0, 1))


def test_coverage_counts_actual_exposures_without_reading_photographs():
    rows = [
        {"label": str(i % 2), "source": str(i % 3), "group": str(i)} for i in range(19)
    ]
    report = replay_coverage(rows, np.arange(19), 42, 5, 8)
    assert report["seen_groups"] == 19
    assert report["complete_cycles"] == 2
    assert report["exposures"] == sum(report["group_exposures"].values()) == 40
    assert sum(c["seen_groups"] for c in report["by_class_source"]) == 19
    assert set(report["group_exposures"].values()) == {2, 3}


def test_fallback_is_not_a_stable_update():
    history = [
        {"optimizer_updates": 0, "parent_checks": {"pass": True}},
        {"optimizer_updates": 60, "parent_checks": {"pass": False}},
        {"optimizer_updates": 120, "parent_checks": {"pass": True}},
    ]
    assert eligible_updates(history) == [120]
