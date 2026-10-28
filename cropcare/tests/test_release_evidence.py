import hashlib

import pytest
from cropcare.release_evidence import match_annotation_export, publisher_hash_overlap


def test_export_requires_exact_bytes_partitions_and_named_classes():
    text = b"0 0.5 0.5 0.1 0.1\n"
    reference = [
        {
            "publisher_split": "test",
            "filename": "one.txt",
            "file_sha256": hashlib.sha256(text).hexdigest(),
        }
    ]
    config = {
        "nc": 7,
        "names": list("abcdefg"),
        "roboflow": {
            "workspace": "ahmed-imtiaz-htzgn",
            "project": "tomato-leaf-multi-disease",
            "version": 1,
        },
    }
    files = {("test", "one.txt"): text}
    result = match_annotation_export(reference, files, config)
    assert result["ready_for_provenance_review"]
    assert not result["numeric_to_disease_mapping_verified"]
    assert result["training_images_admitted"] == 0
    files[("test", "one.txt")] = text + b"\n"
    assert not match_annotation_export(reference, files, config)[
        "annotation_release_exact_match"
    ]
    files = {("train", "one.txt"): text}
    assert not match_annotation_export(reference, files, config)[
        "annotation_release_exact_match"
    ]
    config["names"] = {str(i): str(i) for i in range(7)}
    assert not match_annotation_export(reference, {("test", "one.txt"): text}, config)[
        "seven_named_classes_present"
    ]
    config["names"] = {str(i): name for i, name in enumerate("abcdefg")}
    config["roboflow"]["version"] = 4
    assert not match_annotation_export(reference, {("test", "one.txt"): text}, config)[
        "ready_for_provenance_review"
    ]


def test_publisher_byte_matches_are_not_new_field_data():
    reference = [
        {"id": "x", "filename": "one.jpg", "content_details": {"sha256_hash": "exact"}}
    ]
    training = [{"path": "old.jpg", "split": "train", "file_sha256": "exact"}]
    result = publisher_hash_overlap(reference, training)
    assert result["publisher_files_exactly_in_training"] == 1
    assert result["unmatched_records_are_not_verified_originals"]
    training[0]["split"] = "test"
    with pytest.raises(ValueError, match="training photographs"):
        publisher_hash_overlap(reference, training)
