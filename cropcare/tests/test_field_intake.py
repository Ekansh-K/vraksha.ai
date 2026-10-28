import csv
import json
from pathlib import Path

import numpy as np
import pytest
from cropcare.disease_data import write_manifest
from cropcare.external import file_sha256
from PIL import Image

from cropcare import field_intake as intake
from cropcare.data import image_hashes, read_manifest

LABEL = "Tomato___Bacterial_spot"


def image(path, seed):
    Image.fromarray(
        np.random.default_rng(seed).integers(0, 256, (100, 120, 3), dtype=np.uint8)
    ).save(path)
    return path


def manifest_row(path, split, label=LABEL):
    sha, dhash = image_hashes(path)
    return {
        "path": str(path),
        "label": label,
        "crop": "tomato",
        "source": "old",
        "official_split": "",
        "sha256": sha,
        "dhash": f"{dhash:016x}",
        "leaf": "",
        "group": sha,
        "split": split,
    }


def setup_package(tmp_path):
    source = tmp_path / "source.txt"
    source.write_text(
        "Publisher names bacterial spot, natural capture, original photos and CC BY 4.0."
    )
    reference, protected = tmp_path / "reference.csv", tmp_path / "protected.csv"
    write_manifest(reference, [manifest_row(image(tmp_path / "old.png", 1), "train")])
    write_manifest(
        protected, [manifest_row(image(tmp_path / "protected.png", 2), "test")]
    )
    records = []
    for i in range(4):
        path = image(tmp_path / f"new{i}.png", i + 10)
        records.append(
            {
                "candidate_id": str(i),
                "path": str(path),
                "source": "candidate",
                "source_label": "Bacterial spot",
                "proposed_label": LABEL,
                "source_split": "train",
                "is_original": True,
                "original_id": str(i),
                "label_status": "publisher_named",
                "capture_status": "natural_scene",
                "file_sha256": file_sha256(path),
            }
        )
    spec = {
        "sources": {
            "candidate": {
                "license": "CC BY 4.0",
                "license_evidence": "source.txt",
                "label_evidence": "source.txt",
                "capture_evidence": "source.txt",
                "evidence_files": {str(source): file_sha256(source)},
            }
        },
        "images": records,
    }
    package = tmp_path / "package.json"
    return spec, package, reference, protected


def test_original_branch_has_exact_mappings_and_preserves_publisher_test():
    assert intake.taiwan_member(
        "taiwan/Preprocessed data/Test/Bacterial spot/bs1.jpg"
    ) == {
        "source_label": "Bacterial spot",
        "proposed_label": LABEL,
        "source_split": "test",
    }
    assert (
        intake.taiwan_member("taiwan/data augmentation/Train/Bacterial spot/bs1.jpg")
        is None
    )
    assert (
        intake.taiwan_member("taiwan/Preprocessed data/Train/Black mold/b1.jpg")[
            "proposed_label"
        ]
        == ""
    )
    assert (
        intake.taiwan_member("taiwan/Preprocessed data/Train/Gray spot/g1.jpg")[
            "proposed_label"
        ]
        == ""
    )
    with pytest.raises(ValueError, match="Unsafe"):
        intake.taiwan_member("../../taiwan/Preprocessed data/Train/health/a.jpg")
    with pytest.raises(ValueError, match="Unknown"):
        intake.taiwan_member("taiwan/Preprocessed data/validation/health/a.jpg")


def test_intake_excludes_protected_overlap_and_holdout_relatives_preserving_notes(
    tmp_path,
):
    spec, package, reference, protected = setup_package(tmp_path)
    records = spec["images"]
    records[0]["path"] = str(tmp_path / "protected.png")
    records[0]["file_sha256"] = file_sha256(records[0]["path"])
    records[1]["source_split"] = "test"
    records[2]["original_id"] = records[1]["original_id"]
    package.write_text(json.dumps(spec))
    inputs = {p: p.read_bytes() for p in [reference, protected]}
    output = tmp_path / "audit"
    result = intake.audit_intake(package, reference, [protected], output)
    assert result["images_admitted"] == 0 and result["all_candidate_rows_quarantined"]
    assert result["overlap_exclusions"]["overlap_with_existing_data"] == 1
    assert result["sources"]["candidate"]["technically_ready"] == 1
    rows = read_manifest(output / "candidates.csv")
    assert "publisher_holdout" in rows[1]["blockers"]
    assert "shares_publisher_holdout_group" in rows[2]["blockers"]
    assert rows[3]["intake_status"] == "ready_for_review"
    assert all(row["split"] == "quarantine" for row in rows)
    rows[3]["review_status"], rows[3]["review_note"] = (
        "reviewed",
        "Keep my note; no automatic admission.",
    )
    with (output / "candidates.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    intake.audit_intake(package, reference, [protected], output)
    assert (
        read_manifest(output / "candidates.csv")[3]["review_note"]
        == rows[3]["review_note"]
    )
    assert all(p.read_bytes() == before for p, before in inputs.items())
    Path(records[3]["path"]).write_bytes(b"changed image")
    with pytest.raises(ValueError, match="image bytes changed"):
        intake.audit_intake(package, reference, [protected], output)


def test_intake_keeps_ambiguous_labels_mixed_capture_and_augmentations_held(tmp_path):
    spec, package, reference, protected = setup_package(tmp_path)
    spec["images"][0].update(proposed_label="", label_status="numeric_mapping_missing")
    spec["images"][1]["capture_status"] = "controlled_background"
    spec["images"][2]["is_original"] = False
    spec["images"][3]["label_status"] = "folder_does_not_establish_healthy"
    package.write_text(json.dumps(spec))
    result = intake.audit_intake(package, reference, [protected], tmp_path / "audit")
    assert result["sources"]["candidate"]["technically_ready"] == 0
    assert result["blocker_counts"]["unsupported_or_unverified_disease_mapping"] == 1
    assert result["blocker_counts"]["natural_scene_capture_unverified"] == 1
    assert result["blocker_counts"]["exact_label_evidence_missing"] == 2
    assert result["blocker_counts"]["augmented_or_original_identity_unverified"] == 1


def test_intake_requires_pins_and_refuses_changed_identity_or_evidence(tmp_path):
    spec, package, reference, protected = setup_package(tmp_path)
    package.write_text(json.dumps(spec))
    with pytest.raises(ValueError, match="protected"):
        intake.audit_intake(package, reference, [], tmp_path / "audit")
    intake.audit_intake(package, reference, [protected], tmp_path / "audit")
    spec["images"][0]["capture_status"] = "unverified"
    package.write_text(json.dumps(spec))
    with pytest.raises(ValueError, match="identity changed"):
        intake.audit_intake(package, reference, [protected], tmp_path / "audit")
    (tmp_path / "source.txt").write_text("Evidence changed")
    with pytest.raises(ValueError, match="evidence file changed"):
        intake.audit_intake(package, reference, [protected], tmp_path / "other-audit")
