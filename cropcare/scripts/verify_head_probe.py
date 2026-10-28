"""Recompute training-only head selection and validate saved development outputs."""

import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "cropcare/src"))
from cropcare.adaptation import save_json
from cropcare.encoder_probe import normalized_features
from cropcare.external import file_sha256
from cropcare.head_probe import training_folds
from cropcare.representation import validation_summary

from cropcare.data import manifest_digest, read_manifest


def main():
    directory = ROOT / "cropcare/artifacts/encoder-head-cv"
    source = ROOT / "cropcare/artifacts/encoder-probe"
    protocol = json.loads((directory / "protocol.json").read_text())
    parent_protocol = json.loads((source / "protocol.json").read_text())
    assert file_sha256(source / "probe.json") == protocol["source_probe_sha256"]
    assert file_sha256(source / "protocol.json") == protocol["source_protocol_sha256"]
    assert (
        file_sha256(ROOT / "cropcare/src/cropcare/head_probe.py")
        == protocol["code_sha256"]
    )
    assert (
        manifest_digest(ROOT / "cropcare/artifacts/tomato-training.csv")
        == parent_protocol["manifest"]
    )
    assert (
        manifest_digest(ROOT / "cropcare/artifacts/disease-training.csv")
        == parent_protocol["parent"]
    )
    teacher = (
        ROOT
        / "cropcare/artifacts/adaptation-pilot/confirmation/adapt-dino-9c84e9d6d28c.pt"
    )
    assert file_sha256(teacher) == parent_protocol["teacher_sha256"]
    for path, digest in parent_protocol["protected"].items():
        assert manifest_digest(path) == digest
    for name, digest in parent_protocol["code"].items():
        assert file_sha256(ROOT / "cropcare/src/cropcare" / name) == digest
    parent_report = json.loads((source / "probe.json").read_text())
    result = json.loads((directory / "results.json").read_text())
    assert result["protocol"] == protocol
    rows = read_manifest(ROOT / "cropcare/artifacts/tomato-training.csv")
    labels = sorted({row["label"] for row in rows})
    train = np.asarray(protocol["training_indices"])
    val = np.asarray(parent_protocol["validation_indices"])
    training = [rows[i] for i in train]
    assert train.tolist() == parent_protocol["train_indices"]
    folds = training_folds(training)
    assert folds.tolist() == protocol["fold_assignment"]
    assert not {row["group"] for row in training} & {rows[i]["group"] for i in val}
    assert not protocol["validation_used_for_head_selection"]
    assert not result["candidate_promoted"] and not result["external_evaluated"]
    truth = np.array([labels.index(row["label"]) for row in training])
    excluded = np.ones(len(rows), dtype=bool)
    excluded[val] = False
    verified, census = {}, []
    for name, record in result["models"].items():
        candidates = record["training_oof_candidates"]
        assert [candidate["C"] for candidate in candidates] == protocol["C_candidates"]
        for candidate in candidates:
            path = directory / name / f"inner-C{candidate['C']:g}.npy"
            assert file_sha256(path) == candidate["oof_sha256"]
            oof = np.load(path)
            assert oof.shape == (len(train), len(labels)) and np.isfinite(oof).all()
            np.testing.assert_allclose(oof.sum(1), 1, atol=1e-6)
            metrics = validation_summary(
                training, np.arange(len(training)), oof, truth, labels
            )
            score = float(
                np.mean([metrics[k]["macro_f1"] for k in ["plantvillage", "field_all"]])
            )
            assert score == candidate["selection_score"]
        selected = max(candidates, key=lambda candidate: candidate["selection_score"])
        assert selected["C"] == record["selected_C"]
        features = np.load(source / f"{name}.features.npy", mmap_mode="r")
        assert (
            file_sha256(source / f"{name}.features.npy")
            == parent_report["models"][name]["features_sha256"]
        )
        for suffix, key in [
            ("probabilities.npy", "predictions_sha256"),
            ("head.npz", "head_sha256"),
        ]:
            assert file_sha256(directory / name / suffix) == record[key]
        values = np.load(directory / name / "probabilities.npy", mmap_mode="r")
        assert np.isfinite(values[val]).all() and np.isnan(values[excluded]).all()
        with np.load(directory / name / "head.npz") as head:
            assert head["labels"].tolist() == labels
            logits = (
                normalized_features(features[val]) @ head["coef"].T + head["intercept"]
            )
        logits -= logits.max(1, keepdims=True)
        actual = np.exp(logits)
        actual /= actual.sum(1, keepdims=True)
        delta = float(np.abs(actual - values[val]).max())
        assert delta <= 1e-6
        assert record["real_image_parity"]["pass"]
        assert record["real_image_parity"]["max_probability_difference"] <= 1e-4
        verified[name] = {
            "selected_C": selected["C"],
            "saved_head_prediction_delta": delta,
            "training_only_selection_recomputed": True,
        }
        oof = np.load(directory / name / f"inner-C{selected['C']:g}.npy")
        predicted = oof.argmax(1)
        for label in labels:
            for domain in ["plantvillage", "field_all"]:
                cell = np.array(
                    [
                        row["label"] == label
                        and (row["source"] == "plantvillage")
                        == (domain == "plantvillage")
                        for row in training
                    ]
                )
                counts = np.bincount(predicted[cell], minlength=len(labels))
                errors = counts.copy()
                errors[labels.index(label)] = 0
                most = int(errors.argmax())
                census.append(
                    {
                        "encoder": name,
                        "condition": label,
                        "training_domain": domain,
                        "groups": int(cell.sum()),
                        "correct": int(counts[labels.index(label)]),
                        "recall": float(counts[labels.index(label)] / cell.sum())
                        if cell.any()
                        else None,
                        "top_wrong_condition": labels[most] if errors.sum() else None,
                        "top_wrong_groups": int(errors[most]),
                    }
                )
    if result["state"] == "complete":
        assert set(verified) == set(parent_protocol["specs"])
    with (directory / "training-confusions.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(census[0]))
        writer.writeheader()
        writer.writerows(census)
    output = {
        "state": result["state"],
        "models": verified,
        "outer_validation_not_used_for_C_selection": True,
        "nonvalidation_final_predictions_missing": True,
        "no_protected_photographs_loaded": True,
        "source_inputs_teacher_and_protected_hashes_unchanged": True,
    }
    save_json(output, directory / "verification.json")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
