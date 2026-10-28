import json

import numpy as np
import pytest
from cropcare.leaf_diagnostic import (
    checked_box,
    read_annotations,
    select_cases,
    target_crop,
)
from PIL import Image


def test_sample_is_deterministic_and_never_selects_protected_or_lab_rows():
    rows = [
        {
            "split": split,
            "source": source,
            "label": label,
            "group": f"{split}:{source}:{label}:{j}",
        }
        for split in ["train", "val", "test", "quarantine"]
        for source in ["plantvillage", "plantwild_v2", "field-a", "field-b"]
        for label in ["a", "b"]
        for j in range(4)
    ]
    indices = select_cases(rows, ["a", "b"], 4, 2026)
    assert indices == select_cases(rows, ["a", "b"], 4, 2026)
    assert len(indices) == 8
    assert all(
        rows[i]["split"] == "val" and rows[i]["source"].startswith("field-")
        for i in indices
    )
    assert {rows[i]["source"] for i in indices} == {"field-a", "field-b"}


def test_annotations_require_all_cases_and_bounded_nonempty_boxes(tmp_path):
    cases = [{"case_id": "x"}, {"case_id": "y"}]
    path = tmp_path / "annotations.json"
    records = [
        {"case_id": "x", "status": "boxed", "box": [0.2, 0.2, 0.8, 0.8]},
        {"case_id": "y", "status": "pending", "box": None},
    ]
    path.write_text(json.dumps(records))
    with pytest.raises(ValueError, match="Finish every case"):
        read_annotations(cases, path)
    records[1]["status"] = "ambiguous"
    path.write_text(json.dumps(records))
    assert read_annotations(cases, path)["y"]["box"] is None
    for box in [[0, 0, 0, 1], [-0.1, 0, 1, 1], [0, 0, np.nan, 1], [False, 0, 1, 1]]:
        with pytest.raises(ValueError):
            checked_box(box)
    image = Image.new("RGB", (100, 80), "brown")
    assert target_crop(image, [0.25, 0.25, 0.75, 0.75], 0).size == (50, 40)
    assert target_crop(image, [0, 0, 1, 1]).size == image.size
