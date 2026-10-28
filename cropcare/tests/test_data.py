from copy import deepcopy

from cropcare.catalog import CATALOG, PLANTDOC_LABELS
from cropcare.training import partition

from cropcare.data import assign_splits


def row(
    sha,
    dhash,
    leaf="",
    label="Tomato___Early_blight",
    source="plantvillage",
    official_split="",
):
    return {
        "sha256": sha,
        "dhash": f"{dhash:016x}",
        "leaf": leaf,
        "label": label,
        "source": source,
        "official_split": official_split,
    }


def test_related_leaf_and_cross_source_duplicates_stay_together():
    rows = [
        row("a", 0, "leaf1"),
        row("b", 2**64 - 1, "leaf1"),
        row("b", 2**64 - 1, source="plantdoc", official_split="test"),
    ]
    result = assign_splits(rows)
    assert len({r["group"] for r in result}) == 1
    assert {r["split"] for r in result} == {"test"}


def test_near_duplicate_with_different_label_is_quarantined():
    result = assign_splits([row("a", 0), row("b", 3, label="Potato___Early_blight")])
    assert {r["split"] for r in result} == {"quarantine"}


def test_splits_are_repeatable():
    rows = [row(str(i), i * 0x10842108421, leaf=str(i)) for i in range(20)]
    assert assign_splits(deepcopy(rows)) == assign_splits(deepcopy(rows))


def test_partition_never_selects_test_or_duplicate_group():
    rows = [
        {"split": "train", "source": "plantvillage", "group": "a"},
        {"split": "train", "source": "plantvillage", "group": "a"},
        {"split": "test", "source": "plantdoc", "group": "b"},
        {"split": "quarantine", "source": "plantvillage", "group": "c"},
    ]
    assert partition(rows, "train", ["plantvillage", "plantdoc"]).tolist() == [0]


def test_catalog_and_explicit_mappings():
    assert len(CATALOG) == 19
    assert set(PLANTDOC_LABELS.values()) <= set(CATALOG)
    assert "Corn leaf blight" not in PLANTDOC_LABELS
    assert "Tomato leaf" not in PLANTDOC_LABELS
