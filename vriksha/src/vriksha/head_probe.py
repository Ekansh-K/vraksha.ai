"""Select frozen-probe regularization using only original training groups."""

import argparse
import fcntl
import json
import os
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
from torch.utils.data import DataLoader

from .adaptation import save_json
from .balancing import cohort_metrics, fixed_groups, selection_checks
from .data import manifest_digest, read_manifest
from .encoder_probe import SPECS, encoder_fingerprint, load_encoder, normalized_features
from .external import file_sha256
from .models import encode_images
from .representation import source_class_weights, validation_summary
from .retention_audit import compare_predictions, verify_prediction_cache
from .training import Images, choose_threshold, summarize


def training_folds(rows, folds=3, seed=42):
    """Balance source/condition cells across folds of distinct training groups."""
    if folds < 2 or any(row["split"] != "train" for row in rows):
        raise ValueError("Inner folds require original training rows")
    if len({row["group"] for row in rows}) != len(rows):
        raise ValueError("Use one representative per training group")
    cells = defaultdict(list)
    for i, row in enumerate(rows):
        cells[row["source"], row["label"]].append(i)
    assignment = np.full(len(rows), -1, dtype=int)
    rng, offset = np.random.default_rng(seed), 0
    for key in sorted(cells):
        indices = rng.permutation(cells[key])
        assignment[indices] = (np.arange(len(indices)) + offset) % folds
        offset = (offset + len(indices)) % folds
    for fold in range(folds):
        if not np.any(assignment == fold) or {
            row["label"] for i, row in enumerate(rows) if assignment[i] != fold
        } != {row["label"] for row in rows}:
            raise ValueError("Every inner training fold must retain all conditions")
    return assignment


def fit_head(x, truth, rows, indices, c):
    with threadpool_limits(limits=4):
        head = LogisticRegression(C=c, max_iter=1000, random_state=42).fit(
            x[indices],
            truth[indices],
            sample_weight=source_class_weights(rows, indices),
        )
    if np.max(head.n_iter_) >= head.max_iter:
        raise ValueError("Head did not converge; preserve the failed study")
    return head


def select_training_head(raw, rows, labels, assignment, directory, progress):
    """This selector receives training features and training labels only."""
    if any(row["split"] != "train" for row in rows) or len(raw) != len(rows):
        raise ValueError("Select regularization using training rows only")
    x = normalized_features(raw)
    truth = np.asarray([labels.index(row["label"]) for row in rows])
    candidates, best = [], None
    for c in [1.0, 10.0, 100.0]:
        path = directory / f"inner-C{c:g}.npy"
        if path.exists():
            oof = np.load(path, mmap_mode="r+")
            if oof.shape != (len(rows), len(labels)):
                raise ValueError("Inner prediction dimensions changed")
        else:
            oof = np.lib.format.open_memmap(
                path, mode="w+", dtype="float32", shape=(len(rows), len(labels))
            )
            oof[:] = np.nan
            oof.flush()
        durations = []
        for fold in range(3):
            fit = np.flatnonzero(assignment != fold)
            held = np.flatnonzero(assignment == fold)
            if np.isfinite(oof[held]).all():
                continue
            if not np.isnan(oof[held]).all():
                raise ValueError("Incomplete fold write; inspect before resuming")
            progress(
                "inner_fit", C=c, fold=fold + 1, candidates_completed=len(candidates)
            )
            started = time.monotonic()
            head = fit_head(x, truth, rows, fit, c)
            if not np.array_equal(head.classes_, np.arange(len(labels))):
                raise ValueError("Missing training condition in inner head")
            with threadpool_limits(limits=4):
                oof[held] = head.predict_proba(x[held])
            oof.flush()
            durations.append(time.monotonic() - started)
        metrics = validation_summary(rows, np.arange(len(rows)), oof, truth, labels)
        score = float(
            np.mean([metrics[key]["macro_f1"] for key in ["plantvillage", "field_all"]])
        )
        candidate = {
            "C": c,
            "training_oof": metrics,
            "selection_score": score,
            "fold_fit_seconds_this_invocation": durations,
            "oof_sha256": file_sha256(path),
        }
        candidates.append(candidate)
        save_json(candidates, directory / "inner-candidates.json")
        # Ascending C and a strict comparison give the smaller C any exact tie.
        if best is None or score > best["selection_score"]:
            best = candidate
    return best, candidates, fit_head(x, truth, rows, np.arange(len(rows)), best["C"])


def head_selection(
    manifest, parent_manifest, teacher, teacher_predictions, probe_directory, output
):
    output, probe_directory = Path(output), Path(probe_directory)
    output.mkdir(parents=True, exist_ok=True)
    with (output / "study.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError("Preserve the active head-selection worker") from None
        try:
            return _study(
                manifest,
                parent_manifest,
                teacher,
                teacher_predictions,
                probe_directory,
                output,
            )
        except Exception as error:
            save_json(
                {
                    "pid": os.getpid(),
                    "updated_unix": time.time(),
                    "stage": "failed",
                    "error": str(error),
                },
                output / "progress.json",
            )
            raise


def _study(
    manifest, parent_manifest, teacher, teacher_predictions, probe_directory, output
):
    probe_path = probe_directory / "probe.json"
    probe = json.loads(probe_path.read_text())
    protocol = json.loads((probe_directory / "protocol.json").read_text())
    rows, parent = read_manifest(manifest), read_manifest(parent_manifest)
    if (
        probe["state"] != "complete"
        or probe["protocol"] != protocol
        or SPECS != protocol["specs"]
    ):
        raise ValueError("Use the completed matching frozen-encoder probe")
    if (
        manifest_digest(manifest) != protocol["manifest"]
        or manifest_digest(parent_manifest) != protocol["parent"]
        or file_sha256(teacher) != protocol["teacher_sha256"]
        or file_sha256(teacher_predictions) != protocol["teacher_predictions_sha256"]
    ):
        raise ValueError("Parent, teacher or predictions changed")
    for name, digest in protocol["code"].items():
        if file_sha256(Path(__file__).with_name(name)) != digest:
            raise ValueError("Preserve the source probe code")
    for path, digest in protocol["protected"].items():
        if manifest_digest(path) != digest:
            raise ValueError("Protected manifest changed")
    for name, result in probe["models"].items():
        for suffix, key in [
            ("features.npy", "features_sha256"),
            ("probabilities.npy", "predictions_sha256"),
            ("head.npz", "head_sha256"),
        ]:
            if file_sha256(probe_directory / f"{name}.{suffix}") != result[key]:
                raise ValueError("Frozen probe artifact changed")
        if not result["real_image_parity"]["pass"]:
            raise ValueError("Source features need real-image verification")
    labels = torch.load(teacher, map_location="cpu", weights_only=True)["labels"]
    train, _, val = fixed_groups(parent, rows, labels, 500)
    if (
        train.tolist() != protocol["train_indices"]
        or val.tolist() != protocol["validation_indices"]
    ):
        raise ValueError("Training or validation groups changed")
    training = [rows[i] for i in train]
    assignment = training_folds(training)
    identity = {
        "recipe": "training-only-frozen-head-cv-v1",
        "source_probe_sha256": file_sha256(probe_path),
        "source_protocol_sha256": file_sha256(probe_directory / "protocol.json"),
        "code_sha256": file_sha256(__file__),
        "C_candidates": [1.0, 10.0, 100.0],
        "folds": 3,
        "seed": 42,
        "training_indices": train.tolist(),
        "fold_assignment": assignment.tolist(),
        "selection_rule": "mean pooled-field and PlantVillage macro F1 from training-only out-of-fold predictions; smaller C breaks exact ties",
        "validation_used_for_head_selection": False,
        "additional_training_groups": 0,
    }
    frozen = output / "protocol.json"
    if frozen.exists() and json.loads(frozen.read_text()) != identity:
        raise ValueError("Head-selection inputs changed; use a new study")
    save_json(identity, frozen)
    result_path = output / "results.json"
    if result_path.exists():
        result = json.loads(result_path.read_text())
        if result["state"] == "complete":
            for name, record in result["models"].items():
                for suffix, key in [
                    ("probabilities.npy", "predictions_sha256"),
                    ("head.npz", "head_sha256"),
                ]:
                    if file_sha256(output / name / suffix) != record[key]:
                        raise ValueError("Completed selected-head artifacts changed")
            return result
    result = {
        "state": "running",
        "protocol": identity,
        "models": {},
        "candidate_promoted": False,
        "external_evaluated": False,
        "limitation": "Training-only regularization selection on previously inspected sources. Conditional development comparisons do not establish regional or independent-farm reliability.",
    }
    truth = np.asarray([labels.index(row["label"]) for row in rows])
    teacher_values = verify_prediction_cache(teacher_predictions, rows, val, labels)
    old_val = val[val < len(parent)]
    anchor = cohort_metrics(rows, old_val, teacher_values[old_val], labels, len(parent))
    masks = {
        "old_field": [
            i for i in val if i < len(parent) and rows[i]["source"] != "plantvillage"
        ],
        "old_healthy": [
            i
            for i in val
            if i < len(parent)
            and rows[i]["source"] != "plantvillage"
            and rows[i]["label"].endswith("___healthy")
        ],
        "old_diseased": [
            i
            for i in val
            if i < len(parent)
            and rows[i]["source"] != "plantvillage"
            and not rows[i]["label"].endswith("___healthy")
        ],
        "new_collection": [i for i in val if i >= len(parent)],
    }
    torch.set_num_threads(4)
    for name in SPECS:
        directory = output / name
        directory.mkdir(exist_ok=True)

        def progress(stage, encoder=name, **values):
            save_json(
                {
                    "pid": os.getpid(),
                    "updated_unix": time.time(),
                    "stage": stage,
                    "encoder": encoder,
                    **values,
                },
                output / "progress.json",
            )

        raw = np.load(probe_directory / f"{name}.features.npy", mmap_mode="r")
        selected, candidates, head = select_training_head(
            raw[train], training, labels, assignment, directory, progress
        )
        # Only now does this selected head receive the outer validation features.
        progress("outer_validation", selected_C=selected["C"])
        coef, intercept = (
            head.coef_.astype("float32"),
            head.intercept_.astype("float32"),
        )

        def probabilities(features, coef=coef, intercept=intercept):
            logits = normalized_features(features) @ coef.T + intercept
            logits -= logits.max(1, keepdims=True)
            values = np.exp(logits)
            return values / values.sum(1, keepdims=True)

        values = probabilities(raw[val])
        with threadpool_limits(limits=4):
            delta = float(
                np.abs(values - head.predict_proba(normalized_features(raw[val]))).max()
            )
        if not np.isfinite(values).all() or delta > 1e-4:
            raise ValueError("Selected-head export mismatch")
        predictions = np.full((len(rows), len(labels)), np.nan, dtype="float32")
        predictions[val] = values
        np.save(directory / "probabilities.npy", predictions)
        np.savez(
            directory / "head.npz",
            coef=coef,
            intercept=intercept,
            labels=np.asarray(labels),
        )
        progress("real_image_verification")
        model = load_encoder(name).eval().requires_grad_(False).to("cpu")
        if encoder_fingerprint(model) != probe["models"][name]["frozen_encoder_sha256"]:
            raise ValueError("Frozen encoder weights changed")
        sample, seen = [], set()
        for i in val:
            key = rows[i]["label"], i >= len(parent)
            if key not in seen:
                seen.add(key)
                sample.append(int(i))
        with torch.inference_mode():
            actual_features = np.concatenate(
                [
                    encode_images(model, images).numpy()
                    for images in DataLoader(
                        Images([rows[i] for i in sample], protocol["preprocess"]),
                        batch_size=2,
                        num_workers=0,
                    )
                ]
            )
        real_delta = float(
            np.abs(probabilities(actual_features) - predictions[sample]).max()
        )
        if (
            real_delta > 1e-4
            or encoder_fingerprint(model)
            != probe["models"][name]["frozen_encoder_sha256"]
            or any(p.grad is not None for p in model.parameters())
        ):
            raise ValueError("Selected-head real-image parity failed")
        cohorts = cohort_metrics(rows, val, values, labels, len(parent))
        comparisons = {}
        fixed = np.load(probe_directory / f"{name}.probabilities.npy", mmap_mode="r")
        if selected["C"] == 10.0 and float(np.abs(values - fixed[val]).max()) > 1e-6:
            raise ValueError("Matched C10 refit changed predictions")
        for cohort, indices in masks.items():
            if not indices:
                continue
            cohorts[cohort] = summarize(
                predictions[indices], truth[indices], labels, 1.01
            )
            comparisons[cohort] = {
                "against_teacher": compare_predictions(
                    rows, indices, teacher_values, predictions, labels
                ),
                "against_fixed_C10": compare_predictions(
                    rows, indices, fixed, predictions, labels
                ),
            }
            if name == "base":
                small = np.load(output / "small/probabilities.npy", mmap_mode="r")
                comparisons[cohort]["against_selected_small"] = compare_predictions(
                    rows, indices, small, predictions, labels
                )
        threshold, acceptance = choose_threshold(
            values, truth[val], domains=[rows[i]["source"] for i in val]
        )
        result["models"][name] = {
            "selected_C": selected["C"],
            "training_oof_candidates": candidates,
            "cohorts": cohorts,
            "comparisons": comparisons,
            "parent_checks": selection_checks(cohorts, anchor),
            "threshold": threshold,
            "threshold_selection": acceptance,
            "head_export_max_difference": delta,
            "real_image_parity": {
                "images": len(sample),
                "max_probability_difference": real_delta,
                "pass": True,
            },
            "predictions_sha256": file_sha256(directory / "probabilities.npy"),
            "head_sha256": file_sha256(directory / "head.npz"),
        }
        save_json(result, result_path)
        del model, raw
    if (
        manifest_digest(manifest) != protocol["manifest"]
        or manifest_digest(parent_manifest) != protocol["parent"]
        or file_sha256(teacher) != protocol["teacher_sha256"]
        or any(
            manifest_digest(path) != digest
            for path, digest in protocol["protected"].items()
        )
    ):
        raise ValueError("Inputs changed during the head-selection study")
    result["state"] = "complete"
    save_json(result, result_path)
    progress("complete", candidate_promoted=False)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in [
        "manifest",
        "parent-manifest",
        "teacher",
        "teacher-predictions",
        "probe-directory",
        "output",
    ]:
        parser.add_argument("--" + argument, required=True)
    args = parser.parse_args()
    result = head_selection(**vars(args))
    print(json.dumps({"state": result["state"], "output": args.output}))


if __name__ == "__main__":
    main()
