import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
import torch
from cropcare.catalog import CATALOG
from cropcare.disease_data import write_manifest

from cropcare import balancing, data


def test_additive_weights_preserve_parent_mass_and_zero_control():
    rows = [
        {"label": label, "source": source}
        for label, source in [
            ("a", "lab"),
            ("a", "field"),
            ("b", "lab"),
            ("a", "new"),
            ("a", "new"),
            ("b", "new"),
        ]
    ]
    base, extra = np.arange(3), np.arange(3, 6)
    before = balancing.source_class_weights(rows, base)
    after = balancing.additive_weights(rows, base, extra, 0.25)
    np.testing.assert_array_equal(before, after[:3])
    assert after[3:5].sum() == pytest.approx(before[:2].sum() * 0.25)
    assert after[5] == pytest.approx(before[2] * 0.25)
    assert not balancing.additive_weights(rows, base, extra, 0)[3:].any()
    with pytest.raises(ValueError):
        balancing.additive_weights(rows, base, extra, float("nan"))


def test_regression_checks_reject_disease_drop_despite_new_source_gain():
    metric = {"macro_f1": 0.8, "per_class": {"disease": {"support": 20, "recall": 0.7}}}
    reference = {
        s: deepcopy(metric)
        for s in [
            "old_field",
            "old_diseased",
            "new_collection",
            "plantvillage",
            "source/field",
        ]
    }
    candidate = deepcopy(reference)
    candidate["new_collection"]["macro_f1"] = 0.99
    candidate["old_field"]["per_class"]["disease"]["recall"] = 0.6
    assert balancing.selection_checks(candidate, reference)["failures"] == [
        "disease: recall regression"
    ]
    candidate = deepcopy(reference)
    candidate["source/field"]["macro_f1"] -= 0.031
    assert not balancing.selection_checks(candidate, reference)["pass"]
    assert balancing.selection_checks(reference, reference)["pass"]


def test_fixed_groups_do_not_replace_parent_or_include_tests():
    parent = [
        {"source": "plantvillage", "label": label, "split": "train", "group": label}
        for label in ["a", "b", "c"]
    ]
    rows = parent + [
        {"source": "new", "label": "a", "split": split, "group": split}
        for split in ["train", "val", "test", "quarantine"]
    ]
    base, extra, val = balancing.fixed_groups(parent, rows, ["a", "b", "c"])
    assert set(base) == {0, 1, 2}
    assert extra.tolist() == [3]
    assert val.tolist() == [4]
    with pytest.raises(ValueError, match="preserve"):
        balancing.fixed_groups(parent, rows[1:], ["a", "b", "c"])


def test_feature_extraction_rejects_tests_before_loading_model(tmp_path):
    manifest = tmp_path / "manifest.csv"
    write_manifest(manifest, [{"split": "test"}])
    with pytest.raises(ValueError, match="development"):
        balancing.frozen_features(manifest, tmp_path / "missing.pt", tmp_path, [0])


def test_actual_linear_ablation_keeps_test_predictions_missing(tmp_path, monkeypatch):
    labels = sorted(CATALOG)[:3]
    monkeypatch.setattr(data, "CATALOG", {k: CATALOG[k] for k in labels})
    rows = []
    rng = np.random.default_rng(1)
    features = []
    for source in ["plantvillage", "plantdoc", "new"]:
        for split in ["train", "val", "test"]:
            for target, label in enumerate(labels):
                for repeat in range(2):
                    i = len(rows)
                    rows.append(
                        {
                            "path": str(i),
                            "label": label,
                            "crop": CATALOG[label]["crop"],
                            "source": source,
                            "official_split": "",
                            "sha256": str(i),
                            "dhash": str(rng.integers(0, 2**63)),
                            "leaf": "",
                            "group": str(i),
                            "split": split,
                        }
                    )
                    x = rng.normal(0, 0.001, 768).astype("float32")
                    x[target] = x[384 + target] = 1
                    features.append(x)
    count = 36
    parent, manifest = tmp_path / "parent.csv", tmp_path / "expanded.csv"
    write_manifest(parent, rows[:count])
    write_manifest(manifest, rows)
    bundle = tmp_path / "parent.pt"
    torch.save(
        {
            "labels": labels,
            "descriptor": "cls_patch",
            "training_manifest": data.manifest_digest(parent),
        },
        bundle,
    )
    anchor = np.full((count, 3), np.nan)
    for i in range(count):
        if rows[i]["split"] == "val":
            anchor[i] = 0.01
            anchor[i, labels.index(rows[i]["label"])] = 0.98
    np.save(bundle.with_suffix(".probabilities.npy"), anchor)
    cache = tmp_path / "features.npy"
    features = np.array(features)
    for i, row in enumerate(rows):
        if row["split"] == "test":
            features[i] = np.nan
    np.save(cache, features)
    monkeypatch.setattr(balancing, "frozen_features", lambda *args: cache)
    monkeypatch.setattr(balancing, "error_review", lambda *args: 0)
    report = balancing.balance_study(
        manifest, parent, bundle, tmp_path / "run", alphas=[0, 0.25]
    )
    assert len(report["candidates"]) == 2
    assert report["selected_alpha"] == 0.25
    assert not report["test_evaluated"] and not report["candidate_promoted"]
    saved = np.load(tmp_path / "run/alpha-0.25.probabilities.npy")
    assert all(
        np.isfinite(saved[i]).all() if r["split"] == "val" else np.isnan(saved[i]).all()
        for i, r in enumerate(rows)
    )
    protocol = json.loads((tmp_path / "run/protocol.json").read_text())
    assert all(i < count for i in protocol["base_indices"])
    with pytest.raises(ValueError, match="changed protocol"):
        balancing.balance_study(
            manifest, parent, bundle, tmp_path / "run", alphas=[0, 0.5]
        )


def test_frozen_cache_resumes_without_opening_completed_or_test_images(
    tmp_path, monkeypatch
):
    rows = [
        {"path": str(i), "split": split}
        for i, split in enumerate(["train", "val", "test"])
    ]
    manifest, bundle = tmp_path / "data.csv", tmp_path / "encoder.pt"
    write_manifest(manifest, rows)
    torch.save({"encoder": "dinov2", "preprocess": {"views": "full"}}, bundle)

    class Model:
        encoder = None

        def to(self, device):
            return self

        def eval(self):
            return self

    class Predictor:
        model = Model()

        def __init__(self, path):
            pass

    def images(selected, config):
        assert all(row["split"] in {"train", "val"} for row in selected)
        return torch.tensor([[float(row["path"])] for row in selected])

    monkeypatch.setattr(balancing, "Predictor", Predictor)
    monkeypatch.setattr(balancing, "Images", images)
    monkeypatch.setattr(balancing, "DataLoader", lambda images, **kwargs: [images])
    monkeypatch.setattr(
        balancing, "encode_images", lambda model, images: images.repeat(1, 768)
    )
    path = balancing.frozen_features(manifest, bundle, tmp_path, [0, 1])
    values = np.load(path)
    assert np.all(values[0] == 0) and np.all(values[1] == 1)
    assert np.isnan(values[2]).all()

    def forbidden(*args):
        raise AssertionError("Completed cache should not construct an image loader")

    monkeypatch.setattr(balancing, "Images", forbidden)
    assert balancing.frozen_features(manifest, bundle, tmp_path, [0, 1]) == path
    assert (
        balancing.frozen_features(
            manifest, bundle, tmp_path / "reuse", [0, 1], existing=path
        )
        == path
    )
    assert (
        balancing.frozen_features(manifest, bundle, tmp_path, [0], existing=path)
        == path
    )
    metadata = path.with_suffix(".json")
    corrupted = json.loads(metadata.read_text())
    corrupted["bundle_sha256"] = "wrong-encoder"
    metadata.write_text(json.dumps(corrupted))
    with pytest.raises(ValueError, match="encoder"):
        balancing.frozen_features(manifest, bundle, tmp_path, [0], existing=path)


def test_class_mass_mode_preserves_every_class_total_and_source_proportions():
    rows = [
        {"label": label, "source": source}
        for label, source in [
            ("a", "lab"),
            ("a", "field"),
            ("b", "lab"),
            ("a", "new"),
            ("a", "new"),
        ]
    ]
    base, extra = np.array([0, 1, 2]), np.array([3, 4])
    before = balancing.additive_weights(rows, base, extra, 0)
    for alpha in [0, 0.1, 0.25, 1]:
        actual = balancing.additive_weights(rows, base, extra, alpha, "class_mass")
        for label in ["a", "b"]:
            mask = np.array([r["label"] == label for r in rows])
            assert actual[mask].sum() == pytest.approx(before[mask].sum())
        assert actual[0] / actual[1] == pytest.approx(before[0] / before[1])
        assert actual[2] == before[2]


def test_review_exports_only_validation_and_training_neighbors(tmp_path):
    from PIL import Image

    labels = sorted(CATALOG)[:3]
    rows = []
    for i, split in enumerate(["train", "val", "test"]):
        path = tmp_path / f"{i}.jpg"
        if split != "test":
            Image.new("RGB", (16, 16), "green").save(path)
        rows.append(
            {
                "path": str(path),
                "source": "field",
                "label": labels[0],
                "group": str(i),
                "split": split,
            }
        )
    features = np.ones((3, 768), dtype="float32")
    features[2] = np.nan
    assert (
        balancing.error_review(
            rows,
            np.array([1]),
            np.array([[1.0, 0.0, 0.0]]),
            np.array([[0.0, 1.0, 0.0]]),
            features,
            np.array([0]),
            labels,
            tmp_path / "review",
        )
        == 1
    )
    cases = json.loads((tmp_path / "review/cases.json").read_text())["cases"]
    assert cases[0]["new_regression"]
    assert cases[0]["training_neighbor"] == rows[0]["path"]
    assert cases[0]["review_status"] == "unreviewed"
    assert not Path(rows[2]["path"]).exists()
    review_csv = tmp_path / "review/cases.csv"
    review_csv.write_text(
        review_csv.read_text().replace(
            "unreviewed,", "needs_source_review,Preserve this observation"
        )
    )
    balancing.error_review(
        rows,
        np.array([1]),
        np.array([[1.0, 0.0, 0.0]]),
        np.array([[0.0, 1.0, 0.0]]),
        features,
        np.array([0]),
        labels,
        tmp_path / "review",
    )
    saved = json.loads((tmp_path / "review/cases.json").read_text())["cases"][0]
    assert saved["review_status"] == "needs_source_review"
    assert saved["review_note"] == "Preserve this observation"
