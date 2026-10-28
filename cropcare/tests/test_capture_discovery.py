import pytest
from cropcare.capture_discovery import select_archive_coverage


def test_coverage_preserves_strata_exclusions_and_order_independence():
    inventory = [
        {"name": f"earlyblt/earlyblt{i}.jpg", "date_time": [2023, 5 + i // 10, 25]}
        for i in range(20)
    ]
    inventory.append({"name": "__MACOSX/earlyblt/._earlyblt0.jpg"})
    result = select_archive_coverage(inventory, {"earlyblt/earlyblt4.jpg"}, 3)
    assert result == select_archive_coverage(
        inventory[::-1], {"earlyblt/earlyblt4.jpg"}, 3
    )
    assert len(result) == 6
    assert len({tuple(row["archive_processing_day"]) for row in result}) == 2
    assert "earlyblt/earlyblt4.jpg" not in {row["name"] for row in result}
    assert all("observed_day" not in row for row in result)


def test_small_strata_and_invalid_inventory():
    one = [{"name": "earlyblt/earlyblt1.jpg", "date_time": [2023, 5, 25]}]
    assert len(select_archive_coverage(one, (), 32)) == 1
    with pytest.raises(ValueError, match="Duplicate"):
        select_archive_coverage(one * 2, ())
    with pytest.raises(ValueError, match="positive"):
        select_archive_coverage(one, (), 0)
