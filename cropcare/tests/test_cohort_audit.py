import io
import zipfile

import numpy as np
import pytest
from cropcare.cohort_audit import (
    capture_metadata,
    decode_zip_member,
    partition_guards,
    select_members,
)
from PIL import Image


def test_fixed_larger_selection_keeps_previous_samples_and_ignores_inventory_order():
    inventory = [{"name": f"a/{i}.jpg"} for i in range(100)]
    previous = ["a/7.jpg", "a/42.jpg"]
    actual = select_members(inventory, previous, 20)
    assert len(actual) == len(set(actual)) == 20
    assert set(previous) <= set(actual)
    assert actual == select_members(inventory[::-1], previous[::-1], 20)
    with pytest.raises(ValueError):
        select_members(inventory, previous, 1)
    with pytest.raises(ValueError):
        select_members(inventory, ["missing"], 20)


@pytest.mark.parametrize("compression", [zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED])
def test_single_local_record_matches_real_zip_and_rejects_modified_bytes(compression):
    buffer = io.BytesIO()
    data = np.random.default_rng(42).integers(0, 256, 1200, dtype="uint8").tobytes()
    with zipfile.ZipFile(buffer, "w", compression) as z:
        z.writestr("class/a.jpg", data)
        z.writestr("class/b.jpg", b"other")
    with zipfile.ZipFile(buffer) as z:
        info = z.infolist()[0]
        end = z.infolist()[1].header_offset
        local = buffer.getvalue()[info.header_offset : end]
        assert decode_zip_member(local, info) == z.read(info)
        with pytest.raises(ValueError):
            decode_zip_member(local[:-1], info)
        changed = bytearray(local)
        changed[14] ^= 1
        with pytest.raises(ValueError, match="checksums differ"):
            decode_zip_member(changed, info)
        changed = bytearray(local)
        changed[30] = ord("Z")
        with pytest.raises(ValueError, match="identity"):
            decode_zip_member(changed, info)


def test_nested_original_timestamp_is_read_instead_of_generic_modification(tmp_path):
    path = tmp_path / "leaf.jpg"
    exif = Image.Exif()
    exif[306] = "2023:03:11 04:24:12"
    exif[272] = "camera"
    exif[34665] = {
        36867: "2023:02:15 08:28:23",
        36868: "2023:02:15 08:28:23",
        42016: "image-id\x00\x00\x00",
    }
    Image.new("RGB", (120, 100), "green").save(path, exif=exif)
    result = capture_metadata(path)
    assert result["timestamp_kind"] == "exif_original"
    assert result["observed_day"] == "2023-02-15"
    assert result["original_generic_delta_seconds"] > 0
    assert result["image_unique_id"] == "image-id"
    assert result["metadata_is_not_verified_farm_identity"]
    plain = tmp_path / "plain.jpg"
    Image.new("RGB", (100, 100)).save(plain)
    assert capture_metadata(plain)["timestamp_kind"] == "missing_or_invalid"
    exif = Image.Exif()
    exif[306] = "2023:02:30 00:00:00"
    Image.new("RGB", (100, 100)).save(plain, exif=exif)
    assert capture_metadata(plain)["timestamp_kind"] == "missing_or_invalid"


def test_source_days_and_cross_day_duplicate_links_are_indivisible_across_labels():
    rows = [
        {
            "candidate_id": str(i),
            "source": "field",
            "sha256": str(i),
            "group": str(i),
            "source_split": "train",
            "intake_status": "ready_for_review",
        }
        for i in range(5)
    ]
    metadata = [
        {"observed_day": day, "timestamp_kind": "exif_original", "image_unique_id": ""}
        for day in ["2023-01-01", "2023-01-01", "2023-01-02", "2023-01-03", ""]
    ]
    metadata[-1]["timestamp_kind"] = "missing_or_invalid"
    rows[2]["group"] = rows[1]["group"]
    proposed = {str(i): "train" if i % 2 else "val" for i in range(5)}
    guards, report = partition_guards(rows, metadata, proposed)
    assert (
        guards[0]["partition_guard"]
        == guards[1]["partition_guard"]
        == guards[2]["partition_guard"]
    )
    assert guards[3]["partition_guard"] != guards[2]["partition_guard"]
    assert guards[4]["proposal_role"] == "quarantine"
    assert len(report["proposed_split_crossings"]) == 1
    assert not report["farm_or_plant_identity_verified"]
    held = [{**r} for r in rows]
    held[0]["source_split"] = "test"
    guards, _ = partition_guards(held, metadata)
    assert all(row["proposal_role"] == "quarantine" for row in guards[:3])
    for meta in metadata[:2]:
        meta["observed_day"] = ""
    metadata[0]["timestamp_kind"] = "generic_only"
    guards, _ = partition_guards(rows, metadata)
    assert guards[0]["partition_guard"] == guards[4]["partition_guard"]
    with pytest.raises(ValueError, match="exactly"):
        partition_guards(rows, metadata, {"0": "train"})
