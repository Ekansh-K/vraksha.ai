import csv
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from cropcare.calibration import fit_temperature
from cropcare.calibration import main as fit_main
from cropcare.calibration_evaluation import main as final_main
from cropcare.crop_conditioning import supplied_crop_probabilities
from cropcare.external import file_sha256
from scipy.special import softmax

from cropcare import calibration_model as identity

LABELS = [
    "Potato___Early_blight",
    "Potato___Late_blight",
    "Potato___healthy",
    "Pepper,_bell___Bacterial_spot",
    "Pepper,_bell___healthy",
]


def model_fixture(tmp_path):
    reference = tmp_path / "reference.csv"
    reference.write_text("label,sha256,dhash,leaf,source,split\n")
    added = tmp_path / "added.csv"
    added.write_text(reference.read_text() + "\n")
    bundle = tmp_path / "teacher.pt"
    w = np.arange(15).reshape(5, 3).astype("float32") / 10
    b = np.zeros(5, dtype="float32")
    torch.save(
        {
            "training_manifest": file_sha256(reference),
            "labels": LABELS,
            "state_dict": {
                "head.weight": torch.tensor(w),
                "head.bias": torch.tensor(b),
            },
        },
        bundle,
    )
    head = tmp_path / "head.npz"
    delta = np.arange(12).reshape(3, 4) / 20
    np.savez(
        head,
        weight=w,
        bias=b,
        residual=delta,
        labels=np.array(LABELS),
        teacher_sha256=file_sha256(bundle),
        recipe="supplied-crop-diagnostic-v1",
    )
    implementation = [
        Path(identity.__file__),
        *[
            Path(identity.__file__).with_name(name)
            for name in [
                "models.py",
                "crop_conditioning.py",
                "catalog.py",
                "potato_adapter.py",
            ]
        ],
    ]
    spec = tmp_path / "model.json"
    spec.write_text(
        json.dumps(
            {
                "recipe": identity.RECIPE,
                "teacher_sha256": file_sha256(bundle),
                "head": str(head.resolve()),
                "head_training_manifest": str(added.resolve()),
                "artifact_inputs": {
                    str(p.resolve()): file_sha256(p) for p in [head, added]
                },
                "implementation_inputs": {
                    str(p.resolve()): file_sha256(p) for p in implementation
                },
            }
        )
    )
    return bundle, head, spec, [reference, added], w, b, delta


def test_composite_identity_binds_head_training_and_code(tmp_path):
    bundle, head, spec, refs, w, b, delta = model_fixture(tmp_path)
    model = identity.resolve_model(bundle, refs, spec)
    assert model["model_sha256"] == file_sha256(spec)
    assert model["model_sha256"] != file_sha256(bundle)
    assert identity.head_arrays(
        model, file_sha256(bundle), LABELS, w, b
    ) == pytest.approx(delta)
    with pytest.raises(ValueError, match="training manifest"):
        identity.resolve_model(bundle, refs[:1], spec)
    head.write_bytes(head.read_bytes() + b"changed head")
    with pytest.raises(ValueError, match="artifact or implementation changed"):
        identity.resolve_model(bundle, refs, spec)


def test_logits_match_existing_supplied_crop_and_preserve_wrong_hints(tmp_path):
    _, _, _, _, w, b, delta = model_fixture(tmp_path)
    x = np.array([[0.3, 0.5, 0.2], [0.2, 0.1, 0.3], [0.1, 0.2, 0.3]])
    crops = [None, "potato", "pepper"]
    actual = identity.supplied_logits(x, w, b, delta, LABELS, crops)
    expected = supplied_crop_probabilities(x, w, b, LABELS, crops, delta)
    assert softmax(actual, axis=1) == pytest.approx(expected, abs=1e-7)
    assert np.isfinite(actual[0]).all()
    assert np.isneginf(actual[1, 3:]).all()
    assert np.isneginf(actual[2, :3]).all()
    # A wrong pepper hint on a potato image cannot become a valid fit by rescaling.
    with pytest.raises(ValueError, match="wrong crop"):
        fit_temperature(actual[[2]], np.array([0]))
    assert identity.observed_crops(
        [
            {
                "crop_input_origin": "observed_user",
                "supplied_crop": "pepper",
                "crop": "potato",
            },
            {"crop_input_origin": "not_used", "supplied_crop": "", "crop": "potato"},
        ],
        "supplied_crop",
    ) == ["pepper", None]
    for row in [
        {"crop_input_origin": "oracle", "supplied_crop": "potato"},
        {"crop_input_origin": "observed_user", "supplied_crop": ""},
        {"crop_input_origin": "not_used", "supplied_crop": "potato"},
    ]:
        with pytest.raises(ValueError, match="recorded observed_user"):
            identity.observed_crops([row], "supplied_crop")


def test_fitting_and_final_evaluation_bind_composite_model(tmp_path, monkeypatch):
    bundle, head, spec, refs, _, _, _ = model_fixture(tmp_path)
    rows, scores = [], []
    rng = np.random.default_rng(441)
    for role, n in [
        ("calibration_fit", 100),
        ("policy_selection", 100),
        ("final_evaluation", 30),
    ]:
        for j in range(n):
            i = len(rows)
            rows.append(
                {
                    "sample_id": str(i),
                    "label": LABELS[0],
                    "study_role": role,
                    "capture_group": f"capture-{i}",
                    "group": f"duplicate-{i}",
                    "source": "SYNTHETIC",
                    "capture_verified": True,
                    "label_verified": True,
                    "license_verified": True,
                    "crop_input_origin": "observed_user",
                    "supplied_crop": "potato",
                    "evidence_reference": "SYNTHETIC ONLY",
                    "sha256": f"test-{i}",
                    "dhash": f"{rng.integers(0, 2**63):016x}",
                    "leaf": "",
                    "official_split": "",
                }
            )
            # Constant-score synthetic fixture, not agricultural performance.
            scores.append(
                [5, -5, -5, -np.inf, -np.inf]
                if role != "final_evaluation"
                else [np.nan] * 5
            )
    cohort = tmp_path / "cohort.csv"
    with cohort.open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    values = np.array(scores)
    common = {
        "labels": np.array(LABELS),
        "sample_ids": np.array([r["sample_id"] for r in rows]),
        "model_sha256": file_sha256(spec),
    }
    score_path = tmp_path / "fit.npz"
    np.savez(score_path, logits=values, **common)
    fitted = tmp_path / "fitted.json"
    fit_args = [
        "fit",
        "--cohort",
        str(cohort),
        "--reference-manifests",
        *map(str, refs),
        "--bundle",
        str(bundle),
        "--model-spec",
        str(spec),
        "--scores",
        str(score_path),
        "--output",
        str(fitted),
    ]
    monkeypatch.setattr("sys.argv", fit_args)
    fit_main()
    fit = json.loads(fitted.read_text())
    assert fit["scoring_model_sha256"] == file_sha256(spec)
    assert fit["research_calibration"]["policy_selection"][
        "policy_qualified_on_selection_cohort"
    ]
    final = np.full_like(values, np.nan)
    final[-30:] = [5, -5, -5, -np.inf, -np.inf]
    final_scores = tmp_path / "final.npz"
    np.savez(final_scores, logits=final, **common)
    report = tmp_path / "final.json"
    args = [
        "final",
        "--calibration-report",
        str(fitted),
        "--scores",
        str(final_scores),
        "--cohort",
        str(cohort),
        "--bundle",
        str(bundle),
        "--reference-manifests",
        *map(str, refs),
        "--model-spec",
        str(spec),
        "--output",
        str(report),
    ]
    monkeypatch.setattr("sys.argv", args)
    final_main()
    result = json.loads(report.read_text())
    assert result["scoring_mode"] == "supplied_crop"
    assert result["final_evaluation"]["evaluated_final_rows"] == 30
    assert not result["final_evaluation"]["candidate_promoted"]
    no_spec = args[:-4] + ["--output", str(tmp_path / "wrong-model.json")]
    monkeypatch.setattr("sys.argv", no_spec)
    with pytest.raises(ValueError, match="model differs"):
        final_main()
    assert not (tmp_path / "wrong-model.json").exists()
    monkeypatch.setattr("sys.argv", args)
    head.write_bytes(head.read_bytes() + b"changed after fitting")
    with pytest.raises(ValueError, match="artifact or implementation changed"):
        final_main()
    assert json.loads(report.read_text()) == result


def test_composite_photo_scoring_masks_roles_and_uses_only_recorded_hints(
    tmp_path, monkeypatch
):
    from types import SimpleNamespace

    from PIL import Image

    from cropcare import calibration_scoring as scoring
    from cropcare.data import image_hashes

    bundle, _, spec, refs, w, b, _ = model_fixture(tmp_path)
    rows = []
    rng = np.random.default_rng(309)
    for i, role in enumerate(
        ["calibration_fit", "policy_selection", "final_evaluation"]
    ):
        photo = tmp_path / f"photo-{i}.png"
        Image.fromarray(rng.integers(0, 256, (128, 128, 3), dtype=np.uint8)).save(photo)
        sha, dhash = image_hashes(photo)
        rows.append(
            {
                "sample_id": str(i),
                "path": str(photo),
                "label": LABELS[0],
                "source": "SYNTHETIC",
                "group": f"group-{i}",
                "capture_group": f"cap-{i}",
                "study_role": role,
                "capture_verified": True,
                "label_verified": True,
                "license_verified": True,
                "crop_input_origin": "observed_user",
                "supplied_crop": "pepper" if i == 1 else "potato",
                "sha256": sha,
                "dhash": f"{dhash:016x}",
                "evidence_reference": "SYNTHETIC ONLY",
                "leaf": "",
                "official_split": "",
            }
        )
    cohort = tmp_path / "cohort.csv"
    with cohort.open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    # No final image can be opened during this calibration scoring run.
    Path(rows[2]["path"]).unlink()
    head = torch.nn.Linear(3, 5)
    head.weight.data.copy_(torch.tensor(w))
    head.bias.data.copy_(torch.tensor(b))
    encoder = torch.nn.AdaptiveAvgPool2d(1)

    class Encoder(torch.nn.Module):
        def forward(self, x):
            return encoder(x).flatten(1)

    predictor = SimpleNamespace(
        labels=LABELS,
        model=SimpleNamespace(encoder=Encoder(), descriptor="global", head=head),
        preprocess=lambda im: (
            torch.from_numpy(np.asarray(im).copy().transpose(2, 0, 1)).float() / 255
        ),
        metadata={"training_manifest": file_sha256(refs[0])},
    )
    monkeypatch.setattr(scoring, "Predictor", lambda p: predictor)
    output = tmp_path / "scores.npz"
    report = scoring.score_cohort(
        bundle, cohort, refs, output, "calibration", model_spec=spec
    )
    assert report["scoring_model_sha256"] == file_sha256(spec)
    assert report["final_images_opened"] == 0
    with np.load(output) as saved:
        assert np.isfinite(saved["logits"][0, :3]).all()
        assert np.isneginf(saved["logits"][0, 3:]).all()
        # Do not replace the wrong recorded pepper hint with the true potato label.
        assert np.isneginf(saved["logits"][1, :3]).all()
        assert np.isfinite(saved["logits"][1, 3:]).all()
        assert np.isnan(saved["logits"][2]).all()
