"""Check publication boundaries and the teammate's download/restore path."""

import csv
import json
import zipfile
from pathlib import Path

import pytest

from tools.prepare_kaggle_package import eligible_rows
from tools.restore_public_data import restore, safe_member, sha


def row(path="a", digest="one", group="g1", split="train"):
    return {"path": path, "sha256": digest, "group": group, "split": split, "source": "plantdoc"}


def test_protected_image_excludes_its_whole_group():
    parent = [row(), row("b", "two"), row("c", "three", "g2")]
    selected, excluded = eligible_rows(parent, [row("other-path", "one", "other-group")], {"plantdoc"})
    assert [r["path"] for _, r in selected] == ["c"]
    assert excluded == {"plantdoc": 2}


def test_held_out_relative_cannot_be_exported_as_training():
    selected, excluded = eligible_rows([row(), row("b", "two", split="test")], [], {"plantdoc"})
    assert selected == []
    assert excluded == {"plantdoc": 1}


def test_cross_partition_group_fails():
    with pytest.raises(ValueError, match="crosses"):
        eligible_rows([row(), row("b", "two", split="val")], [], {"plantdoc"})


@pytest.mark.parametrize("name", ["images/../../outside", "/absolute", "images/..\\outside"])
def test_archive_paths_cannot_escape(tmp_path, name):
    with pytest.raises(ValueError):
        safe_member(tmp_path, name)


def package(tmp_path):
    root = tmp_path / "package"
    root.mkdir()
    image = root / "original.bin"
    image.write_bytes(b"synthetic test photograph bytes")
    digest = sha(image)
    image.unlink()
    path = f"images/plantdoc/{digest}.jpg"
    with zipfile.ZipFile(root / "plantdoc-images.zip", "w") as archive:
        archive.writestr(path, b"synthetic test photograph bytes")
    with (root / "manifest.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["path", "file_sha256", "group", "split", "capture_guard"])
        writer.writeheader()
        writer.writerow({"path": path, "file_sha256": digest, "group": "g", "split": "train", "capture_guard": ""})
    checksums = {p.name: {"sha256": sha(p), "bytes": p.stat().st_size} for p in root.iterdir()}
    (root / "checksums.json").write_text(json.dumps(checksums))
    return root, path


def test_teammate_roundtrip_preserves_manifest_and_bytes(tmp_path):
    root, name = package(tmp_path)
    original_manifest = (root / "manifest.csv").read_bytes()
    output = tmp_path / "manifest-local.csv"
    report = restore(root, output)
    assert report["verified"] and report["image_files"] == 1
    assert (root / "manifest.csv").read_bytes() == original_manifest
    assert str(root / name) in output.read_text()
    with pytest.raises(ValueError, match="preserve"):
        restore(root, output)


def test_corrupted_download_is_rejected_before_manifest_creation(tmp_path):
    root, _ = package(tmp_path)
    with (root / "plantdoc-images.zip").open("ab") as stream:
        stream.write(b"corrupt")
    output = tmp_path / "manifest-local.csv"
    with pytest.raises(ValueError, match="failed verification"):
        restore(root, output)
    assert not output.exists()


def test_existing_image_is_not_silently_overwritten(tmp_path):
    root, name = package(tmp_path)
    image = root / name
    image.parent.mkdir(parents=True)
    image.write_bytes(b"user file")
    with pytest.raises(ValueError, match="no file overwritten"):
        restore(root, tmp_path / "manifest-local.csv")
    assert image.read_bytes() == b"user file"


def test_kaggle_expanded_archive_layout(tmp_path):
    root, name = package(tmp_path)
    archive_path = root / "plantdoc-images.zip"
    with zipfile.ZipFile(archive_path) as archive:
        archive.extractall(root / "plantdoc-images")
    archive_path.unlink()
    output = tmp_path / "local.csv"
    report = restore(root, output)
    assert report["verified"] and report["image_files"] == 1
    assert str(root / "plantdoc-images" / name) in output.read_text()
