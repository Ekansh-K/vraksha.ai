import pytest
from cropcare.expert_labels import consolidate_potato_reviews


def review(image="images/00001.jpg", diagnosis="Early Blight", crop="Potato"):
    return {
        "image_file": image,
        "crop": crop,
        "diagnosis": diagnosis,
        "state": "Bihar",
        "country": "India",
    }


def test_multiple_reviews_cannot_become_independent_images_or_majority_labels():
    rows = [review(), review(), review(diagnosis="Aphids")]
    result = consolidate_potato_reviews(rows)
    assert len(result) == 1
    assert result[0]["reviews"] == 3
    assert result[0]["proposed_label"] == ""
    assert "reviewer_diagnosis_disagreement" in result[0]["hold_reasons"]
    result = consolidate_potato_reviews([review(), review(crop="Tomato")])
    assert "reviewer_crop_disagreement" in result[0]["hold_reasons"]


def test_exact_conditions_only_and_details_holds_do_not_relabel():
    rows = [
        review(),
        review("images/00002.jpg", "Late Blight; Aphids"),
        review("images/00003.jpg", "Healthy"),
    ]
    result = consolidate_potato_reviews(
        rows, {"images/00001.jpg": "Details describe powdery mildew"}
    )
    assert result[0]["proposed_label"] == ""
    assert result[1]["proposed_label"] == ""
    assert result[2]["proposed_label"] == "Potato___healthy"
    assert not result[2]["farm_or_capture_identity_verified"]
    with pytest.raises(ValueError, match="current public"):
        consolidate_potato_reviews([review("../secret.jpg")])
