from cropcare.export_families import audit_export_families


def test_export_relatives_preserve_publisher_holdouts_and_never_certify_originals():
    records = [
        {
            "filename": f"IMG_001_JPG.rf.{value * 32}.txt",
            "publisher_split": split,
            "file_sha256": value,
        }
        for value, split in [("a", "train"), ("b", "test")]
    ]
    report = audit_export_families(records, "publisher-v2")
    assert report["publisher_split_crossing_families"] == 1
    assert report["families"][0]["touches_publisher_holdout"]
    assert not report["families"][0]["training_eligible"]
    assert not report["families"][0]["verified_original_capture"]


def test_unrecognized_names_remain_unresolved():
    report = audit_export_families(
        [{"filename": "healthy.txt", "publisher_split": "train"}], "source"
    )
    assert len(report["unknown_identity_files"]) == 1
    assert report["recognized_filename_families"] == 0
    assert not report["mapping_verified"]
