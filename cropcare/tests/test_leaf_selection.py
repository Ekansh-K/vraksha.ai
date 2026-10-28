import json

import numpy as np
import pytest
from PIL import Image

from cropcare import leaf_diagnostic as diagnostic
from cropcare.external import file_sha256
from cropcare.leaf_selection import masked_crop, selection_workflow


def test_mask_preserves_brown_and_yellow_tissue_and_uses_same_crop_geometry():
    pixels = np.full((100, 100, 3), [30, 130, 30], dtype="uint8")
    pixels[20:45, 20:45] = [140, 60, 20]
    pixels[45:70, 45:70] = [190, 180, 40]
    image = Image.fromarray(pixels)
    mask = np.zeros((100, 100), dtype=bool)
    mask[20:70, 20:70] = True
    result = masked_crop(image, [0.2, 0.2, 0.7, 0.7], mask, (124, 116, 104), margin=0)
    assert result.size == (50, 50)
    np.testing.assert_array_equal(np.asarray(result), pixels[20:70, 20:70])
    result = np.asarray(masked_crop(image, [0, 0, 1, 1], mask, (124, 116, 104)))
    np.testing.assert_array_equal(result[mask], pixels[mask])
    np.testing.assert_array_equal(result[~mask], np.tile([124, 116, 104], ((~mask).sum(), 1)))
    with pytest.raises(ValueError, match="empty"):
        masked_crop(image, [0, 0, 1, 1], np.zeros_like(mask), (0, 0, 0))
    for invalid in [mask.astype("uint8"), mask[:50]]:
        with pytest.raises(ValueError, match="boolean mask"):
            masked_crop(image, [0, 0, 1, 1], invalid, (0, 0, 0))


def test_workflow_counts_ambiguity_and_empty_masks_even_when_fallback_is_correct():
    rows = [{"label": "a"}] * 3
    cases = [
        {"index": 0, "target_status": "boxed", "mask_status": "generated"},
        {"index": 1, "target_status": "ambiguous", "mask_status": "not_attempted"},
        {"index": 2, "target_status": "boxed", "mask_status": "empty"},
    ]
    scores = np.array([[0.9, 0.1]] * 3)
    probabilities = {name: scores for name in ["whole_image", "selected_mask", "selected_crop"]}
    masked = selection_workflow(rows, cases, probabilities, ["a", "b"], "selected_mask")
    assert masked["research_correct_over_all_cases"] == 1
    assert masked["abstained_targets"] == 2
    assert masked["diagnoses_accepted"] == 0
    cropped = selection_workflow(rows, cases, probabilities, ["a", "b"], "selected_crop")
    assert cropped["research_correct_over_all_cases"] == 2


def test_study_verifies_excluded_photos_and_refuses_protected_rows(tmp_path, monkeypatch):
    (tmp_path / "images").mkdir()
    source = tmp_path / "source.jpg"
    source.write_bytes(b"frozen source")
    cases, rows = [], []
    for i in range(2):
        case_id = f"case-{i}"
        display = tmp_path / "images" / f"{case_id}.jpg"
        display.write_bytes(b"frozen display")
        cases.append({"case_id": case_id, "index": i, "group": str(i),
                      "original_file_sha256": file_sha256(source), "display_sha256": file_sha256(display)})
        rows.append({"path": str(source), "source": "field", "split": "val", "group": str(i)})
    plan = {"identity": {"manifest": "manifest", "bundle_sha256": "bundle"}, "cases": cases}
    (tmp_path / "sample.json").write_text(json.dumps(plan))
    annotations = tmp_path / "annotations.json"
    annotations.write_text(json.dumps([
        {"case_id": "case-0", "status": "boxed", "box": [0, 0, 1, 1]},
        {"case_id": "case-1", "status": "ambiguous", "box": None},
    ]))
    monkeypatch.setattr(diagnostic, "manifest_digest", lambda path: "manifest")
    monkeypatch.setattr(diagnostic, "read_manifest", lambda path: rows)
    real_hash = diagnostic.file_sha256
    monkeypatch.setattr(diagnostic, "file_sha256", lambda path: "bundle" if path == "bundle" else real_hash(path))
    assert diagnostic.load_leaf_study("manifest", "bundle", tmp_path, annotations)[3] == [0]
    rows[1]["split"] = "test"
    with pytest.raises(ValueError, match="frozen field validation"):
        diagnostic.load_leaf_study("manifest", "bundle", tmp_path, annotations)
    rows[1]["split"] = "val"
    (tmp_path / "images/case-1.jpg").write_bytes(b"changed excluded photograph")
    with pytest.raises(ValueError, match="display photograph changed"):
        diagnostic.load_leaf_study("manifest", "bundle", tmp_path, annotations)


@pytest.mark.parametrize("margin", [-0.1, np.inf, np.nan])
def test_crop_refuses_invalid_margin(margin):
    with pytest.raises(ValueError, match="crop margin"):
        diagnostic.target_crop(Image.new("RGB", (100, 100)), [0, 0, 1, 1], margin)
