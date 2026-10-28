import numpy as np
import pytest
from cropcare.catalog import CATALOG
from cropcare.condition_audit import (
    condition_metrics,
    recall_changes,
    support_inventory,
)

LABELS = sorted(CATALOG)
TOMATO = "Tomato___Bacterial_spot"
POTATO = "Potato___Early_blight"
HEALTHY = "Tomato___healthy"


def row(label, group, source="plantdoc", split="val", sha=None):
    return {
        "label": label,
        "crop": CATALOG[label]["crop"],
        "source": source,
        "split": split,
        "group": group,
        "sha256": sha or group,
    }


def probabilities(*predicted):
    return np.eye(len(LABELS))[list(map(LABELS.index, predicted))]


def test_cross_crop_false_positive_affects_precision():
    rows = [row(TOMATO, "a"), row(POTATO, "b"), row(HEALTHY, "c")]
    result = condition_metrics(
        rows, [0, 1, 2], probabilities(TOMATO, TOMATO, HEALTHY), LABELS
    )
    assert result["per_condition"][TOMATO]["precision"] == 0.5
    assert result["per_condition"][TOMATO]["recall"] == 1
    assert result["per_condition"][POTATO]["recall"] == 0
    assert result["wrong_crop"] == 1
    assert result["healthy"]["support"] == 1
    assert result["diseased"]["accuracy"] == 0.5
    assert result["crops"]["tomato"]["healthy"]["accuracy"] == 1
    assert result["crops"]["potato"]["healthy"]["support"] == 0
    assert result["crops"]["potato"]["diseased"]["accuracy"] == 0
    assert result["binary_health_status"]["accuracy"] == 1
    assert result["accepted_coverage"] == 0


def test_absent_condition_has_no_recall_even_when_predicted():
    result = condition_metrics([row(TOMATO, "a")], [0], probabilities(POTATO), LABELS)
    absent = result["per_condition"][POTATO]
    assert absent["support"] == 0 and absent["recall"] is None and absent["f1"] is None
    assert absent["predicted_count"] == 1 and absent["precision"] == 0
    assert len(result["per_condition"]) == 19


def test_file_counts_never_become_verified_captures():
    rows = [
        row(TOMATO, "a", split="train", sha="same"),
        row(TOMATO, "a", split="train", sha="same"),
    ]
    report = support_inventory(rows, [0])[TOMATO]["plantdoc"]["train"]
    assert report == {
        "photograph_records": 2,
        "distinct_decoded_images": 1,
        "duplicate_groups": 1,
        "verified_capture_groups": None,
        "selected_teacher_groups": 1,
    }


@pytest.mark.parametrize("indices", [[0, 0], [0, 1], [-1], [2], []])
def test_invalid_or_duplicate_cohorts_rejected(indices):
    rows = [row(TOMATO, "same"), row(POTATO, "same")]
    with pytest.raises(ValueError):
        condition_metrics(rows, indices, probabilities(TOMATO, POTATO), LABELS)


@pytest.mark.parametrize("value", [np.nan, -0.5, 2.0])
def test_invalid_probability_cache_rejected(value):
    values = probabilities(TOMATO)
    values[0, LABELS.index(TOMATO)] = value
    with pytest.raises(ValueError):
        condition_metrics([row(TOMATO, "a")], [0], values, LABELS)


def test_every_recall_regression_is_listed():
    rows = [row(TOMATO, "a"), row(POTATO, "b")]
    before = condition_metrics(rows, [0, 1], probabilities(TOMATO, POTATO), LABELS)
    after = condition_metrics(rows, [0, 1], probabilities(TOMATO, TOMATO), LABELS)
    changes = recall_changes(before, after)
    assert changes[POTATO]["regression"] and changes[POTATO]["recall_change"] == -1
    assert not changes[TOMATO]["regression"]
    after["per_condition"][POTATO]["support"] += 1
    with pytest.raises(ValueError):
        recall_changes(before, after)


def test_equal_class_counts_do_not_make_different_photos_matched():
    before = condition_metrics(
        [row(TOMATO, "first")], [0], probabilities(TOMATO), LABELS
    )
    after = condition_metrics(
        [row(TOMATO, "other")], [0], probabilities(TOMATO), LABELS
    )
    with pytest.raises(ValueError, match="cohort identities"):
        recall_changes(before, after)
