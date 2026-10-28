import numpy as np
import pytest
from cropcare.field_comparison import capture_balanced_weights, cluster_paired_change


def test_class_mass_and_capture_mass_are_preserved():
    rows = [
        {"label": label, "source": "old", "split": "train"}
        for label in ["a", "b", "a", "a", "a"]
    ]
    weights, audit = capture_balanced_weights(
        rows, [0, 1], [2, 3, 4], {2: "day1", 3: "day1", 4: "day2"}
    )
    assert np.isclose(weights[2] + weights[3], weights[4])
    assert np.isclose(weights[0] + weights[2:].sum(), 1)
    assert weights[1] == 1
    assert audit["a"]["new_capture_groups"] == 2
    rows[4]["split"] = "val"
    with pytest.raises(ValueError, match="training"):
        capture_balanced_weights(rows, [0, 1], [2, 3, 4], {2: "a", 3: "a", 4: "b"})


def test_cluster_bootstrap_keeps_correlated_cases_together():
    result = cluster_paired_change([0] * 4, [1] * 4, [0] * 4, ["one"] * 4, 2, 100)
    assert result["capture_components"] == 1
    assert result["accuracy"]["paired_change_95_interval"] == [1, 1]
    assert result["macro_f1"]["change"] == 1
    with pytest.raises(ValueError, match="matching"):
        cluster_paired_change([0], [0, 0], [0], ["one"], 2)
