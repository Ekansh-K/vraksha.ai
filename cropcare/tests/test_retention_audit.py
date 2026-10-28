import json

import numpy as np
import pytest
import torch
from cropcare.balancing import cohort_metrics
from cropcare.catalog import CATALOG
from cropcare.disease_data import write_manifest
from cropcare.external import file_sha256
from PIL import Image
from sklearn.metrics import f1_score

from cropcare import retention_audit
from cropcare.data import manifest_digest, read_manifest


def test_paired_macro_f1_matches_metric_and_identity_has_zero_interval():
    truth = np.array([0, 0, 1, 1, 2, 2])
    before = np.array([0, 1, 1, 1, 2, 0])
    after = truth.copy()
    result = retention_audit.paired_macro_f1(truth, before, after, 3)
    assert result["change"] == pytest.approx(
        f1_score(truth, after, average="macro")
        - f1_score(truth, before, average="macro")
    )
    identity = retention_audit.paired_macro_f1(truth, before, before, 3)
    assert identity["change"] == 0
    assert identity["paired_bootstrap_95_interval"] == [0, 0]
    with pytest.raises(ValueError):
        retention_audit.paired_macro_f1(truth, before[:-1], after, 3)
    with pytest.raises(ValueError):
        retention_audit.paired_macro_f1(truth, before, after, 2)


def test_audit_prediction_cache_rejects_any_training_or_test_predictions(tmp_path):
    rows = [{"split": split} for split in ["train", "val", "test", "quarantine"]]
    p = np.full((4, 2), np.nan)
    p[1] = [0.6, 0.4]
    path = tmp_path / "cache.npy"
    np.save(path, p)
    np.testing.assert_equal(
        retention_audit.verify_prediction_cache(path, rows, np.array([1]), ["a", "b"]),
        p,
    )
    for i in [0, 2, 3]:
        broken = p.copy()
        broken[i] = [0.2, 0.8]
        np.save(path, broken)
        with pytest.raises(ValueError, match="remain missing"):
            retention_audit.verify_prediction_cache(
                path, rows, np.array([1]), ["a", "b"]
            )


def test_audit_refuses_an_active_campaign_before_reading_models(tmp_path):
    campaign = tmp_path / "campaign.json"
    campaign.write_text(json.dumps({"state": "running"}))
    with pytest.raises(ValueError, match="Preserve active"):
        retention_audit.audit_retention(
            tmp_path / "missing.csv", campaign, tmp_path / "output"
        )
    assert not (tmp_path / "output").exists()


def test_completed_audit_loads_rejected_snapshot_and_reuses_its_cache(
    tmp_path, monkeypatch
):
    labels = sorted(CATALOG)[:4]
    rows = []
    for source, splits in [
        ("plantvillage", ["train", "val", "test"]),
        ("field", ["train", "val"]),
        ("new", ["train", "val"]),
    ]:
        for label in labels:
            for split in splits:
                index = len(rows)
                path = tmp_path / f"{index}.jpg"
                if split != "test":
                    Image.new("RGB", (16, 16), "green").save(path)
                rows.append(
                    {
                        "path": str(path),
                        "label": label,
                        "crop": CATALOG[label]["crop"],
                        "group": str(index),
                        "source": source,
                        "sha256": str(index),
                        "split": split,
                    }
                )
    parent_count = 20
    manifest, parent = tmp_path / "expanded.csv", tmp_path / "parent.csv"
    write_manifest(manifest, rows)
    write_manifest(parent, rows[:parent_count])
    rows = read_manifest(manifest)
    val = retention_audit.partition(rows, "val", {r["source"] for r in rows})
    baseline = np.full((len(rows), 4), np.nan, dtype="float32")
    for i in val:
        baseline[i] = 0.01
        baseline[i, labels.index(rows[i]["label"])] = 0.97
    old_teacher = tmp_path / "teacher.pt"
    torch.save(
        {
            "labels": labels,
            "version": "teacher",
            "state_dict": {"weight": torch.tensor([1.0])},
        },
        old_teacher,
    )
    features = tmp_path / "features.npy"
    raw = np.ones((len(rows), 768), dtype="float32")
    raw[[i for i, r in enumerate(rows) if r["split"] == "test"]] = np.nan
    np.save(features, raw)
    protected = tmp_path / "protected.csv"
    write_manifest(protected, [])
    campaign = {
        "state": "complete",
        "identity": {
            "manifest": manifest_digest(manifest),
            "parent": manifest_digest(parent),
            "teacher_sha256": file_sha256(old_teacher),
            "features_sha256": file_sha256(features),
            "protected": {protected.name: manifest_digest(protected)},
        },
        "runs": {},
    }
    history = [
        {
            "epoch": 0,
            "cohorts": cohort_metrics(rows, val, baseline[val], labels, parent_count),
        }
    ]
    for name in ["block1-ce", "block1-kd", "block1-old-only"]:
        directory = tmp_path / name
        directory.mkdir()
        bundle = directory / "selected.pt"
        run = {
            "initialization_sha256": file_sha256(old_teacher),
            "max_per_class": 100,
            "new_data_weight": 0 if name.endswith("old-only") else 0.25,
            "epochs": 2,
            "batch_size": 4,
            "accumulation": 8,
        }
        torch.save(
            {
                "training_manifest": manifest_digest(manifest),
                "state_dict": {"weight": torch.tensor([1.0])},
                "preprocess": {},
                "training": {
                    "run": run,
                    "best_epoch": 0,
                    "initial_prediction_parity": {"pass": True},
                    "history": history,
                },
            },
            bundle,
        )
        torch.save(
            {"state_dict": {"weight": torch.tensor([2.0])}, "run": run, "epoch": 2},
            bundle.with_suffix(".resume.pt"),
        )
        np.save(bundle.with_suffix(".probabilities.npy"), baseline)
        export = {"pass": True}
        (directory / "export-verification.json").write_text(json.dumps(export))
        campaign["runs"][name] = {
            "state": "complete",
            "bundle": str(bundle),
            "export": export,
            "command": [
                "--initialization",
                str(old_teacher),
                "--parent-manifest",
                str(parent),
                "--features",
                str(features),
            ],
        }
    campaign_path = tmp_path / "campaign.json"
    campaign_path.write_text(json.dumps(campaign))

    def reference(manifest_path, teacher, output):
        np.save(
            output
            / f"reference-teacher-{manifest_digest(manifest_path)[:12]}.probabilities.npy",
            baseline,
        )

    class Model:
        def load_state_dict(self, state):
            assert state["weight"].item() == 2

        def to(self, device):
            return self

        def eval(self):
            return self

    class Predictor:
        def __init__(self, path):
            self.model = Model()

    calls = []

    def infer(model, actual_rows, indices, config, batch_size, device):
        assert all(actual_rows[i]["split"] == "val" for i in indices)
        calls.append(len(indices))
        result = baseline[indices].copy()
        result[0] = [0.01, 0.97, 0.01, 0.01]
        return result

    monkeypatch.setattr(retention_audit, "frozen_reference_validation", reference)
    monkeypatch.setattr(retention_audit, "Predictor", Predictor)
    monkeypatch.setattr(retention_audit, "infer", infer)
    output = tmp_path / "audit"
    report = retention_audit.audit_retention(manifest, campaign_path, output)
    assert calls == [12, 12, 12]
    assert report["verified_unchanged_inputs"]
    assert all(r["selected_is_original_teacher"] for r in report["runs"].values())
    assert (
        report["runs"]["block1-ce"]["latest_vs_teacher"]["old_field"]["accuracy"][
            "accuracy_change"
        ]
        == 0
    )
    protected_indices = [i for i, r in enumerate(rows) if r["split"] != "val"]
    assert np.isnan(
        np.load(output / "block1-ce-latest.probabilities.npy")[protected_indices]
    ).all()
    assert all(
        not (tmp_path / f"{i}.jpg").exists()
        for i, r in enumerate(rows)
        if r["split"] == "test"
    )
    retention_audit.audit_retention(manifest, campaign_path, output)
    assert calls == [12, 12, 12]
    protected.write_text("changed")
    with pytest.raises(ValueError, match="Protected"):
        retention_audit.audit_retention(manifest, campaign_path, output)
