import pytest
from cropcare.capture_source import capture_window_status, sample_member_strata


def test_source_sample_covers_processing_branches_not_just_largest_pool():
    records = [
        {"name": f"EB/image{i}{extension}", "size": i + 1}
        for extension in [".jpg", ".JPG", ".jpeg"]
        for i in range(10)
    ]
    selected = sample_member_strata(records, 2)
    assert len(selected) == 6
    assert {row["sampling_stratum"] for row in selected} == {".jpg", ".JPG", ".jpeg"}
    assert {row["size"] for row in selected} == {3, 8}
    assert sample_member_strata(list(reversed(records)), 2) == selected
    with pytest.raises(ValueError, match="Unsafe"):
        sample_member_strata([{"name": "../escape.jpg", "size": 1}])
    with pytest.raises(ValueError, match="Duplicate"):
        sample_member_strata([records[0], records[0]])


def test_generic_or_impossible_capture_dates_never_establish_season_identity():
    start, end = "2025-10-01", "2026-03-31"
    original = {"timestamp_kind": "exif_original", "observed_day": "2026-03-31"}
    assert capture_window_status(original, start, end) == "inside_publisher_interval"
    original["observed_day"] = "2099-03-09"
    assert capture_window_status(original, start, end) == "outside_publisher_interval"
    original["timestamp_kind"] = "generic_only"
    original["observed_day"] = "2026-01-01"
    assert (
        capture_window_status(original, start, end)
        == "original_capture_time_unverified"
    )
    original["timestamp_kind"], original["observed_day"] = "exif_original", "invalid"
    assert (
        capture_window_status(original, start, end) == "original_capture_time_invalid"
    )
