import csv

import numpy as np
import pytest
from PIL import Image

from cropcare.matched_leaf_training import (
    annotation_candidates,
    anchor_coverage,
    choose_cases,
    fill_leaf_holes,
    git_blob,
    render,
)
from cropcare.models import image_config, transform


def test_filling_restores_enclosed_tissue_but_does_not_claim_to_fix_missing_edges():
    mask = np.zeros((12, 12), dtype=bool)
    mask[2:10, 2:10] = True
    mask[4:6, 4:6] = False
    mask[2:6, 8:10] = False
    filled = fill_leaf_holes(mask)
    assert filled[4:6, 4:6].all()
    assert not filled[2:6, 8:10].any()
    assert filled[mask].all()
    with pytest.raises(ValueError, match="boolean mask"):
        fill_leaf_holes(mask.astype("uint8"))


def test_positive_point_spur_does_not_qualify_an_inverted_leaf_mask():
    mask = np.ones((100, 100), dtype=bool)
    mask[20:80, 20:80] = False
    mask[50, 50] = True
    assert anchor_coverage(mask, [0, 0, 1, 1]) < .8
    mask[20:80, 20:80] = True
    assert anchor_coverage(mask, [0, 0, 1, 1]) == 1.


def test_publisher_boxes_require_exact_pixels_dimensions_and_exact_label(tmp_path):
    image = tmp_path / "leaf.png"
    Image.new("RGB", (100, 80), "brown").save(image)
    tree = {"tree": [{"type": "blob", "path": "TRAIN/leaf.png", "sha": git_blob(image.read_bytes())}]}
    row = {"path": str(image), "source": "plantdoc", "split": "train", "label": "Potato___Early_blight"}
    path = tmp_path / "boxes.csv"
    fields = ["filename", "width", "height", "class", "xmin", "ymin", "xmax", "ymax"]
    records = [["leaf.png", 100, 80, "Potato leaf early blight", 20, 10, 80, 70],
               ["leaf.png", 100, 80, "Tomato leaf late blight", 0, 0, 100, 80],
               ["leaf.png", 50, 80, "Potato leaf early blight", 0, 0, 40, 70]]
    with path.open("w") as stream:
        writer = csv.writer(stream)
        writer.writerow(fields)
        writer.writerows(records)
    candidates, rejected = annotation_candidates([row], path, tree)
    assert len(candidates) == 1 and len(candidates[0]["boxes"]) == 1
    assert candidates[0]["boxes"][0] == [.2, .125, .8, .875]
    assert rejected["different_coordinate_dimensions"] == 1
    row["split"] = "test"
    assert annotation_candidates([row], path, tree)[0] == []
    row["split"] = "train"
    Image.new("RGB", (100, 80), "green").save(image)
    assert annotation_candidates([row], path, tree)[0] == []


def test_sampling_keeps_one_target_per_group_and_excludes_previous_validation():
    rows = [{"label": "a", "source": source, "split": split, "group": f"{split}-{source}-{i}"}
            for split in ["train", "val", "test", "quarantine"]
            for source in ["plantdoc", "plantvillage"] for i in range(5)]
    rows.append(dict(rows[0]))
    candidates = [{"index": i, "boxes": [[0, 0, 1, 1], [.2, .2, .4, .4]]}
                  for i, row in enumerate(rows) if row["source"] == "plantdoc"]
    kwargs = dict(field_train=2, lab_train=2, field_val=2, lab_val=2)
    result = choose_cases(rows, candidates, ["a"], {"val-plantdoc-0"}, **kwargs)
    assert result == choose_cases(rows, candidates, ["a"], {"val-plantdoc-0"}, **kwargs)
    assert len(result) == 8
    assert len({rows[c["index"]]["group"] for c in result}) == len(result)
    assert all(rows[c["index"]]["split"] in {"train", "val"} for c in result)
    assert all(rows[c["index"]]["group"] != "val-plantdoc-0" for c in result)
    assert all(c["box"] == [.2, .2, .4, .4] for c in result if c["box_origin"] == "publisher_detection_annotation")


def test_materialized_rgb_uses_exact_existing_full_image_preprocessing():
    rng = np.random.default_rng(42)
    image = Image.fromarray(rng.integers(0, 256, (190, 310, 3), dtype="uint8"))
    config = image_config("dinov2", "full", 224)
    expected = transform(config)(image).numpy()
    actual = transform(config)(render(image, config)).numpy()
    np.testing.assert_array_equal(actual, expected)
