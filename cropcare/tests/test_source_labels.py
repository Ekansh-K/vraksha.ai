import pytest
from cropcare.source_labels import inspect_yolo


def test_multiclass_detection_does_not_become_whole_image_training_or_infer_names():
    result = inspect_yolo("5 0.5 0.5 0.4 0.4\n2 0.4 0.6 0.2 0.1\n5 0.7 0.7 0.1 0.1")
    assert result["boxes"] == 3 and result["class_ids"] == [2, 5]
    assert result["multiple_class_image"] and result["boxes_by_id"] == {5: 2, 2: 1}
    assert (
        not result["numeric_to_disease_mapping_verified"]
        and not result["whole_image_label_eligible"]
    )
    empty = inspect_yolo(" \n")
    assert empty["empty_annotation"] and not empty["whole_image_label_eligible"]


@pytest.mark.parametrize(
    "text",
    [
        "0 0.5 0.5 0 0.1",
        "-1 0.5 0.5 0.2 0.2",
        "0.5 0.5 0.5 0.2 0.2",
        "0 nan 0.5 0.2 0.2",
        "0 0.01 0.5 0.2 0.2",
        "0 0.5 0.5 0.2",
        "0 0.5 0.5 2 0.2",
    ],
)
def test_malformed_annotation_fails_closed(text):
    with pytest.raises(ValueError):
        inspect_yolo(text)
