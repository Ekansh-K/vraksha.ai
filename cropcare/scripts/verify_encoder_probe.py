"""Verify saved frozen-probe artifacts without loading protected photographs."""

import csv
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "cropcare/src"))
from cropcare.adaptation import save_json
from cropcare.balancing import fixed_groups
from cropcare.encoder_probe import normalized_features
from cropcare.external import file_sha256
from cropcare.training import summarize

from cropcare.data import manifest_digest, read_manifest


def main():
    directory = ROOT / "cropcare/artifacts/encoder-probe"
    protocol = json.loads((directory / "protocol.json").read_text())
    progress = json.loads((directory / "progress.json").read_text())
    rows = read_manifest(ROOT / "cropcare/artifacts/tomato-training.csv")
    parent = read_manifest(ROOT / "cropcare/artifacts/disease-training.csv")
    teacher = (
        ROOT
        / "cropcare/artifacts/adaptation-pilot/confirmation/adapt-dino-9c84e9d6d28c.pt"
    )
    assert (
        manifest_digest(ROOT / "cropcare/artifacts/tomato-training.csv")
        == protocol["manifest"]
    )
    assert (
        manifest_digest(ROOT / "cropcare/artifacts/disease-training.csv")
        == protocol["parent"]
    )
    assert file_sha256(teacher) == protocol["teacher_sha256"]
    for path, digest in protocol["protected"].items():
        assert manifest_digest(path) == digest
    for name, digest in protocol["code"].items():
        assert file_sha256(ROOT / "cropcare/src/cropcare" / name) == digest
    report_path = directory / "probe.json"
    report = (
        json.loads(report_path.read_text())
        if report_path.exists()
        else {"models": {}, "state": "pending"}
    )
    import torch

    labels = torch.load(teacher, map_location="cpu", weights_only=True)["labels"]
    train, additional, val = fixed_groups(parent, rows, labels, 500)
    assert train.tolist() == protocol["train_indices"]
    assert val.tolist() == protocol["validation_indices"]
    assert protocol["additional_training_groups"] == 0
    assert all(i < len(parent) and rows[i]["split"] == "train" for i in train)
    assert all(rows[i]["split"] == "val" for i in val)
    assert not set(train) & set(val)
    assert not {rows[i]["group"] for i in train} & {rows[i]["group"] for i in val}
    selected = np.concatenate([train, val])
    excluded = np.ones(len(rows), dtype=bool)
    excluded[selected] = False
    prediction_excluded = np.ones(len(rows), dtype=bool)
    prediction_excluded[val] = False
    verified = {}
    for name, result in report["models"].items():
        assert result["spec"] == protocol["specs"][name]
        for suffix, key in [
            ("features.npy", "features_sha256"),
            ("probabilities.npy", "predictions_sha256"),
            ("head.npz", "head_sha256"),
        ]:
            assert file_sha256(directory / f"{name}.{suffix}") == result[key]
        features = np.load(directory / f"{name}.features.npy", mmap_mode="r")
        predictions = np.load(directory / f"{name}.probabilities.npy", mmap_mode="r")
        assert features.shape == (len(rows), 2 * result["spec"]["width"])
        assert (
            np.isfinite(features[selected]).all() and np.isnan(features[excluded]).all()
        )
        assert predictions.shape == (len(rows), len(labels))
        assert (
            np.isfinite(predictions[val]).all()
            and np.isnan(predictions[prediction_excluded]).all()
        )
        with np.load(directory / f"{name}.head.npz") as head:
            assert head["labels"].tolist() == labels
            logits = (
                normalized_features(features[val]) @ head["coef"].T + head["intercept"]
            )
        logits -= logits.max(1, keepdims=True)
        actual = np.exp(logits)
        actual /= actual.sum(1, keepdims=True)
        delta = float(np.abs(actual - predictions[val]).max())
        assert delta <= 1e-6
        assert result["real_image_parity"]["pass"]
        assert result["real_image_parity"]["images"] > 0
        assert result["real_image_parity"]["probability_max_difference"] <= 1e-4
        assert len(result["frozen_encoder_sha256"]) == 64
        verified[name] = {
            "saved_head_prediction_delta": delta,
            "real_image_parity": result["real_image_parity"],
        }
    process = Path(f"/proc/{progress['pid']}")
    command = (
        (process / "cmdline").read_bytes().replace(b"\0", b" ").decode()
        if process.exists()
        else ""
    )
    alive = "probe-encoders" in command and os.readlink(process / "cwd") == str(ROOT)
    if report["state"] == "complete":
        assert set(verified) == set(protocol["specs"])
    assert not report.get("candidate_promoted", False)
    assert not report.get("external_evaluated", False)
    teacher_path = (
        ROOT
        / "cropcare/artifacts/fixed-replay-scaled/standard-reduced-old/checkpoints/update-000000.probabilities.npy"
    )
    assert file_sha256(teacher_path) == protocol["teacher_predictions_sha256"]
    old_field = [
        i for i in val if i < len(parent) and rows[i]["source"] != "plantvillage"
    ]
    teacher_values = np.load(teacher_path, mmap_mode="r")
    teacher_metrics = summarize(
        teacher_values[old_field],
        np.array([labels.index(rows[i]["label"]) for i in old_field]),
        labels,
        1.01,
    )
    if set(report["models"]) == set(protocol["specs"]):
        with (directory / "disease-recalls.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(
                stream,
                fieldnames=[
                    "condition",
                    "support",
                    "teacher_recall",
                    "frozen_small_recall",
                    "frozen_base_recall",
                    "base_minus_teacher",
                ],
            )
            writer.writeheader()
            for label in labels:
                teacher_recall = teacher_metrics["per_class"][label]["recall"]
                base = report["models"]["base"]["cohorts"]["old_field"]["per_class"][
                    label
                ]
                writer.writerow(
                    {
                        "condition": label,
                        "support": int(base["support"]),
                        "teacher_recall": teacher_recall,
                        "frozen_small_recall": report["models"]["small"]["cohorts"][
                            "old_field"
                        ]["per_class"][label]["recall"],
                        "frozen_base_recall": base["recall"],
                        "base_minus_teacher": base["recall"] - teacher_recall,
                    }
                )
    output = {
        "state": report["state"],
        "progress": progress,
        "worker_alive": alive,
        "verified_models": verified,
        "parent_teacher_protected_code_hashes_unchanged": True,
        "training_groups": len(train),
        "additional_training_groups_excluded": len(additional),
        "validation_groups": len(val),
        "no_protected_photographs_loaded": True,
    }
    save_json(output, directory / "verification.json")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
