import csv
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from cropcare.external import file_sha256
from PIL import Image

from cropcare import calibration_scoring as scoring
from cropcare.data import image_hashes

LABELS = ["Potato___Early_blight", "Potato___Late_blight"]


def fixture(tmp_path, monkeypatch):
    reference = tmp_path / "reference.csv"
    reference.write_text("path,label,sha256,dhash,group,split,leaf,official_split\n")
    bundle = tmp_path / "bundle.pt"
    bundle.write_bytes(b"SYNTHETIC MODEL IDENTITY ONLY")
    rng = np.random.default_rng(34)
    rows = []
    for i, role in enumerate(
        ["calibration_fit", "policy_selection", "final_evaluation"]
    ):
        p = tmp_path / f"photo-{i}.png"
        Image.fromarray(rng.integers(0, 256, (128, 128, 3), dtype=np.uint8)).save(p)
        sha, dhash = image_hashes(p)
        rows.append(
            {
                "sample_id": f"sample-{i}",
                "path": str(p),
                "label": LABELS[i % 2],
                "sha256": sha,
                "dhash": f"{dhash:016x}",
                "file_sha256": file_sha256(p),
                "source": "SYNTHETIC-TEST",
                "group": f"g-{i}",
                "capture_group": f"c-{i}",
                "study_role": role,
                "capture_verified": True,
                "label_verified": True,
                "license_verified": True,
                "crop_input_origin": "not_used",
                "evidence_reference": "SYNTHETIC TEST ONLY",
                "leaf": "",
                "official_split": "",
            }
        )
    cohort = tmp_path / "cohort.csv"

    def write():
        with cohort.open("w") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    write()
    calls = []

    class TinyModel(torch.nn.Module):
        def forward(self, x):
            means = x.mean((1, 2, 3))
            return torch.stack([means, -means], dim=1)

    def predictor(path):
        calls.append(str(path))
        return SimpleNamespace(
            labels=LABELS,
            model=TinyModel(),
            preprocess=lambda image: (
                torch.from_numpy(np.asarray(image).copy().transpose(2, 0, 1)).float()
                / 255
            ),
            metadata={"training_manifest": file_sha256(reference)},
        )

    monkeypatch.setattr(scoring, "Predictor", predictor)
    return rows, cohort, reference, bundle, calls, write


def test_calibration_scores_real_fixture_pixels_but_never_opens_final(
    tmp_path, monkeypatch
):
    rows, cohort, reference, bundle, calls, _ = fixture(tmp_path, monkeypatch)
    # Missing final bytes prove that the scorer does not inspect final photographs.
    from pathlib import Path

    Path(rows[2]["path"]).unlink()
    output = tmp_path / "scores.npz"
    report = scoring.score_cohort(bundle, cohort, [reference], output, "calibration")
    assert report["scored_rows"] == 2
    assert report["final_images_opened"] == 0
    assert len(calls) == 1
    with np.load(output, allow_pickle=False) as saved:
        assert saved["sample_ids"].tolist() == [r["sample_id"] for r in rows]
        assert saved["labels"].tolist() == LABELS
        assert str(saved["model_sha256"]) == file_sha256(bundle)
        assert np.isnan(saved["logits"][2]).all()
        photo = np.asarray(Image.open(rows[0]["path"])).astype("float32") / 255
        assert saved["logits"][0] == pytest.approx([photo.mean(), -photo.mean()])
    with pytest.raises(ValueError, match="already exists"):
        scoring.score_cohort(bundle, cohort, [reference], output, "calibration")
    assert len(calls) == 1


@pytest.mark.parametrize("reason", ["held", "unreviewed", "observed_crop", "tampered"])
def test_invalid_evidence_rejected_before_model_or_output(
    tmp_path, monkeypatch, reason
):
    rows, cohort, reference, bundle, calls, write = fixture(tmp_path, monkeypatch)
    held = []
    if reason == "held":
        held = ["SYNTHETIC-TEST"]
    elif reason == "unreviewed":
        rows[0]["capture_verified"] = False
    elif reason == "observed_crop":
        rows[0]["crop_input_origin"] = "observed_user"
    else:
        rows[0]["sha256"] = "wrong reviewed fingerprint"
    write()
    output = tmp_path / "scores.npz"
    with pytest.raises(ValueError):
        scoring.score_cohort(bundle, cohort, [reference], output, "calibration", held)
    assert calls == []
    assert not output.exists()


def test_final_scoring_requires_qualified_frozen_identity_and_opens_only_final(
    tmp_path, monkeypatch
):
    rows, cohort, reference, bundle, calls, _ = fixture(tmp_path, monkeypatch)
    policy = tmp_path / "policy.json"
    frozen = {
        "calibration_fitted": False,
        "inputs": {
            str(p.resolve()): file_sha256(p) for p in [cohort, bundle, reference]
        },
        "protected_whole_sources": [],
        "research_calibration": {
            "policy_selection": {"policy_qualified_on_selection_cohort": True}
        },
    }
    policy.write_text(json.dumps(frozen))
    output = tmp_path / "final.npz"
    with pytest.raises(ValueError, match="selection policy qualifies"):
        scoring.score_cohort(
            bundle, cohort, [reference], output, "final", calibration_report=policy
        )
    assert not calls
    frozen["calibration_fitted"] = True
    policy.write_text(json.dumps(frozen))
    reference.write_text(reference.read_text() + "\n")
    with pytest.raises(ValueError, match="inputs differ"):
        scoring.score_cohort(
            bundle, cohort, [reference], output, "final", calibration_report=policy
        )
    assert not calls
    reference.write_text(reference.read_text().rstrip() + "\n")
    from pathlib import Path

    for row in rows[:2]:
        Path(row["path"]).unlink()
    report = scoring.score_cohort(
        bundle, cohort, [reference], output, "final", calibration_report=policy
    )
    assert report["final_images_opened"] == 1
    assert report["scored_rows"] == 1
    with np.load(output) as scores:
        assert np.isnan(scores["logits"][:2]).all()
        assert np.isfinite(scores["logits"][2]).all()
