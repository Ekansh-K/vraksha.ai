import numpy as np
import pytest

from cropcare import head_probe


def examples():
    rows, values = [], []
    labels = ["a", "b", "c"]
    rng = np.random.default_rng(42)
    for source in ["plantvillage", "field"]:
        for label, name in enumerate(labels):
            for _ in range(9):
                rows.append(
                    {
                        "split": "train",
                        "source": source,
                        "label": name,
                        "group": str(len(rows)),
                    }
                )
                values.append(np.tile(np.eye(3)[label], 2) + rng.normal(0, 0.005, 6))
    return rows, np.asarray(values, dtype="float32"), labels


def test_training_folds_balance_cells_and_reject_leakage():
    rows, _, _ = examples()
    folds = head_probe.training_folds(rows)
    np.testing.assert_array_equal(folds, head_probe.training_folds(rows))
    for source in ["plantvillage", "field"]:
        for label in ["a", "b", "c"]:
            selected = [
                i
                for i, row in enumerate(rows)
                if row["source"] == source and row["label"] == label
            ]
            assert np.bincount(folds[selected]).tolist() == [3, 3, 3]
    with pytest.raises(ValueError, match="training rows"):
        head_probe.training_folds([{**rows[0], "split": "val"}, *rows[1:]])
    with pytest.raises(ValueError, match="representative"):
        head_probe.training_folds([rows[0], *rows])
    with pytest.raises(ValueError, match="all conditions"):
        head_probe.training_folds(
            [
                {"group": str(i), "split": "train", "source": "field", "label": str(i)}
                for i in range(3)
            ]
        )


def test_training_only_selection_ties_and_interrupted_fold_reuse(tmp_path, monkeypatch):
    rows, features, labels = examples()
    folds = head_probe.training_folds(rows)
    original = head_probe.fit_head
    calls = []

    def interrupted(*args):
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError("interrupt after one fold")
        return original(*args)

    monkeypatch.setattr(head_probe, "fit_head", interrupted)
    with pytest.raises(RuntimeError, match="interrupt"):
        head_probe.select_training_head(
            features, rows, labels, folds, tmp_path, lambda *a, **kw: None
        )
    cached = np.load(tmp_path / "inner-C1.npy")
    assert np.isfinite(cached[folds == 0]).all()
    assert np.isnan(cached[folds != 0]).all()
    monkeypatch.setattr(head_probe, "fit_head", original)
    best, candidates, head = head_probe.select_training_head(
        features, rows, labels, folds, tmp_path, lambda *a, **kw: None
    )
    assert best["C"] == 1.0
    assert all(candidate["selection_score"] == 1.0 for candidate in candidates)
    assert head.classes_.tolist() == [0, 1, 2]
    assert len(candidates[0]["fold_fit_seconds_this_invocation"]) == 2
    assert np.isfinite(np.load(tmp_path / "inner-C1.npy")).all()
    with pytest.raises(ValueError, match="training rows only"):
        head_probe.select_training_head(
            features,
            [{**rows[0], "split": "val"}, *rows[1:]],
            labels,
            folds,
            tmp_path,
            lambda *a, **kw: None,
        )
