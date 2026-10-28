import json
from pathlib import Path

import numpy as np
import pytest
import torch
from cropcare.catalog import CATALOG
from cropcare.disease_data import write_manifest
from PIL import Image

from cropcare import adaptation, balancing, data, evaluation, models


def test_agreement_only_changes_old_rows_and_never_teacher_gradients():
    logits = torch.tensor([[2.0, 0.0, -1.0], [0.0, 1.0, 2.0]], requires_grad=True)
    teacher = torch.tensor([[0.0, 3.0, 1.0], [5.0, -1.0, 0.0]], requires_grad=True)
    targets = torch.tensor([0, 2])
    plain = torch.nn.functional.cross_entropy(logits, targets, reduction="none")
    actual = adaptation.retention_losses(
        logits, targets, teacher, torch.tensor([True, False]), 0.5, 2.0
    )
    assert actual[0] > plain[0]
    torch.testing.assert_close(actual[1], plain[1])
    actual.sum().backward()
    assert teacher.grad is None
    assert logits.grad is not None
    torch.testing.assert_close(
        adaptation.retention_losses(logits, targets, None, None, 0, 2), plain
    )


@pytest.mark.parametrize("blocks,fixed", [(0, False), (1, False), (0, True), (1, True)])
def test_retained_training_parity_resume_and_protected_images(
    tmp_path, monkeypatch, blocks, fixed
):
    pytest.importorskip("transformers")
    labels = sorted(CATALOG)[:3]
    catalog = {label: CATALOG[label] for label in labels}
    monkeypatch.setattr(data, "CATALOG", catalog)
    monkeypatch.setattr(adaptation, "CATALOG", catalog)
    monkeypatch.setattr(
        models,
        "DINO_CONFIG",
        {**models.DINO_CONFIG, "image_size": 28, "num_hidden_layers": 1},
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    for module in [adaptation, balancing]:
        loader = module.DataLoader
        monkeypatch.setattr(
            module,
            "DataLoader",
            lambda *a, _loader=loader, **kw: _loader(*a, **{**kw, "num_workers": 0}),
        )
    torch.set_num_threads(2)
    rows = []
    for source, splits in [
        ("plantvillage", ["train", "val", "test"]),
        ("field", ["train", "val"]),
        ("new", ["train", "val"]),
    ]:
        for label in labels:
            for split in splits:
                index = len(rows)
                path = tmp_path / f"{index}.png"
                if split != "test":
                    Image.fromarray(
                        np.random.default_rng(index).integers(
                            0, 256, (45, 70, 3), dtype=np.uint8
                        )
                    ).save(path)
                rows.append(
                    {
                        "path": str(path),
                        "label": label,
                        "crop": catalog[label]["crop"],
                        "source": source,
                        "split": split,
                        "group": str(index),
                        "sha256": str(index),
                    }
                )
    parent_count = 15
    parent, manifest = tmp_path / "parent.csv", tmp_path / "expanded.csv"
    write_manifest(parent, rows[:parent_count])
    write_manifest(manifest, rows)
    config = models.image_config("dinov2", "full", 224)
    model = models.FeatureClassifier("dinov2", 3, "cls_patch").eval()
    initialization = tmp_path / "parent.pt"
    initial = {
        "schema": 4,
        "encoder": "dinov2",
        "labels": labels,
        "descriptor": "cls_patch",
        "preprocess": config,
        "state_dict": model.state_dict(),
        "training_manifest": data.manifest_digest(parent),
        "training_sources": ["plantvillage", "field"],
        "version": "parent",
        "threshold": 1.01,
        "threshold_selection": {"method": "research"},
    }
    torch.save(initial, initialization)
    parent_val = adaptation.partition(
        rows[:parent_count], "val", ["plantvillage", "field"]
    )
    probabilities = np.full((parent_count, 3), np.nan, dtype="float32")
    probabilities[parent_val] = adaptation.infer(
        model, rows, parent_val, config, 3, "cpu"
    )
    np.save(initialization.with_suffix(".probabilities.npy"), probabilities)
    base, extra, val = balancing.fixed_groups(
        data.read_manifest(parent), data.read_manifest(manifest), labels, 2
    )
    cache = balancing.frozen_features(
        manifest,
        initialization,
        tmp_path / "cache",
        np.concatenate([base, extra, val]),
        3,
    )
    arguments = {
        "blocks": blocks,
        "epochs": 1,
        "batch_size": 3,
        "accumulation": 2,
        "max_per_class": 2,
        "head_initialization": "retain",
        "parent_manifest": parent,
        "feature_cache": cache,
        "teacher_penalty": 0.5,
    }
    output = tmp_path / "retained"
    updates = []
    if fixed:
        arguments.update(max_updates=3, eval_every=2)
        original_step = torch.optim.AdamW.step

        def step(self, *args, **kwargs):
            updates.append(1)
            return original_step(self, *args, **kwargs)

        monkeypatch.setattr(torch.optim.AdamW, "step", step)
        original_save = adaptation.atomic_save

        def interrupt(value, path):
            original_save(value, path)
            if str(path).endswith(".resume.pt") and value["epoch"] == 1:
                raise RuntimeError("simulated checkpoint-boundary interruption")

        monkeypatch.setattr(adaptation, "atomic_save", interrupt)
        with pytest.raises(RuntimeError, match="checkpoint-boundary"):
            adaptation.adapt_dino(manifest, initialization, output, **arguments)
        assert len(updates) == 2
        monkeypatch.setattr(adaptation, "atomic_save", original_save)
    bundle = adaptation.adapt_dino(manifest, initialization, output, **arguments)
    saved = torch.load(bundle, weights_only=True)
    assert saved["training"]["initial_prediction_parity"]["pass"]
    assert saved["training"]["initial_prediction_parity"]["groups"] == 6
    assert saved["training"]["teacher_agreement_rows"] == 6
    assert saved["training"]["additional_training_groups"] == 3
    assert len(saved["training"]["history"]) == (3 if fixed else 2)
    if fixed:
        assert len(updates) == 3
        assert [item["optimizer_updates"] for item in saved["training"]["history"]] == [
            0,
            2,
            3,
        ]
        assert saved["training"]["optimizer_updates"] == 3
        pool = json.loads((output / "replay-pool.json").read_text())
        assert np.mean(pool["weights"]) == pytest.approx(1)
        coverage = json.loads((output / "replay-coverage.json").read_text())
        assert coverage["seen_groups"] == 9
        assert coverage["exposures"] == 18
        for path in (output / "checkpoints").glob("*.probabilities.npy"):
            p = np.load(path)
            allowed = {int(i) for i in val}
            assert np.isfinite(p[val]).all()
            assert np.isnan(p[[i for i in range(len(rows)) if i not in allowed]]).all()
        from cropcare.replay import replay_report

        report = replay_report(manifest, parent, bundle, output / "report.json")
        assert report["latest_real_image_parity"]["pass"]
        assert len(report["checkpoints"]) == 3
        uninterrupted = adaptation.adapt_dino(
            manifest, initialization, tmp_path / "uninterrupted", **arguments
        )
        final = torch.load(output / f"{saved['version']}.resume.pt", weights_only=True)
        expected = torch.load(
            uninterrupted.parent / f"{saved['version']}.resume.pt", weights_only=True
        )
        for key, value in final["state_dict"].items():
            torch.testing.assert_close(
                value, expected["state_dict"][key], rtol=0, atol=0
            )
    latest = torch.load(output / f"{saved['version']}.resume.pt", weights_only=True)
    changed = {
        key
        for key, value in latest["state_dict"].items()
        if not torch.equal(value, initial["state_dict"][key])
    }
    assert any(key.startswith("head.") for key in changed)
    assert any(key.startswith("encoder.") for key in changed) == bool(blocks)
    assert evaluation.verify_export(manifest, bundle)["pass"]
    exported = np.load(bundle.with_suffix(".probabilities.npy"))
    assert np.isnan(
        exported[[i for i, r in enumerate(rows) if r["split"] == "test"]]
    ).all()
    bundle.unlink()
    resumed = adaptation.adapt_dino(manifest, initialization, output, **arguments)
    np.testing.assert_allclose(
        exported, np.load(resumed.with_suffix(".probabilities.npy")), atol=1e-6
    )
    assert all(not Path(r["path"]).exists() for r in rows if r["split"] == "test")
    assert json.loads((output / "progress.json").read_text())["stage"] == "complete"
    if fixed and not blocks:
        from cropcare.leaf_diagnostic import (
            evaluate_leaf_diagnostic,
            prepare_leaf_diagnostic,
        )

        leaf_dir = tmp_path / "leaf-study"
        plan = prepare_leaf_diagnostic(manifest, initialization, leaf_dir, per_class=1)
        assert len(plan["cases"]) == 3
        page = (leaf_dir / "annotate.html").read_text()
        assert all(label not in page for label in labels)
        marked = [
            {
                "case_id": c["case_id"],
                "status": "boxed",
                "box": [0.1, 0.1, 0.9, 0.9],
                "notes": "Synthetic box for test only",
            }
            for c in plan["cases"]
        ]
        annotations = leaf_dir / "annotations.json"
        annotations.write_text(json.dumps(marked))
        result = evaluate_leaf_diagnostic(
            manifest, initialization, leaf_dir, annotations
        )
        assert result["evaluated_cases"] == 3
        assert len(result["modes"]) == 5
        assert (
            prepare_leaf_diagnostic(manifest, initialization, leaf_dir, per_class=1)
            == plan
        )
        assert annotations.exists()
        selected_indices = {c["index"] for c in plan["cases"]}
        for path in leaf_dir.glob("*.probabilities.npy"):
            assert np.isnan(
                np.load(path)[
                    [i for i in range(len(rows)) if i not in selected_indices]
                ]
            ).all()
        control = adaptation.adapt_dino(
            manifest,
            initialization,
            tmp_path / "old-control",
            **{**arguments, "new_data_weight": 0},
        )
        paired = replay_report(
            manifest, parent, bundle, output / "paired-report.json", control.parent
        )
        assert (
            "against_matching_old_only"
            in paired["checkpoints"][-1]["comparisons"]["new_collection"]
        )
        control_metadata = control.parent / "checkpoints/update-000002.json"
        altered = json.loads(control_metadata.read_text())
        altered["run"]["encoder_lr"] *= 0.1
        control_metadata.write_text(json.dumps(altered))
        with pytest.raises(ValueError, match="does not match"):
            replay_report(
                manifest, parent, bundle, output / "invalid-report.json", control.parent
            )
