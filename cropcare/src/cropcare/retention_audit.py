"""Audit selected and rejected retained-classifier checkpoints on development data."""

import json
import math
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from .adaptation import infer, save_json
from .balancing import cohort_metrics, error_review, fixed_groups, selection_checks
from .data import manifest_digest, read_manifest
from .external import file_sha256, paired_accuracy_change
from .models import Predictor
from .representation import frozen_reference_validation
from .training import partition, summarize


def paired_macro_f1(truth, before, after, classes, resamples=1000):
    """Resample matching distinct development groups with a fixed represented-label set."""
    truth, before, after = (np.asarray(a, dtype=int) for a in (truth, before, after))
    if (
        not len(truth)
        or truth.ndim != 1
        or truth.shape != before.shape
        or truth.shape != after.shape
    ):
        raise ValueError("Use matching nonempty one-dimensional predictions")
    if (
        min(truth.min(), before.min(), after.min()) < 0
        or max(truth.max(), before.max(), after.max()) >= classes
    ):
        raise ValueError("Predictions must use the declared label indices")
    represented = np.unique(truth)

    def score(y, prediction):
        matrix = np.bincount(y * classes + prediction, minlength=classes**2).reshape(
            classes, classes
        )
        denominator = matrix.sum(0) + matrix.sum(1)
        f1 = np.divide(
            2 * np.diag(matrix),
            denominator,
            out=np.zeros(classes),
            where=denominator > 0,
        )
        return float(f1[represented].mean())

    rng = np.random.default_rng(2026)
    draws = []
    for _ in range(resamples):
        indices = rng.integers(len(truth), size=len(truth))
        draws.append(
            score(truth[indices], after[indices])
            - score(truth[indices], before[indices])
        )
    return {
        "change": score(truth, after) - score(truth, before),
        "paired_bootstrap_95_interval": np.quantile(draws, [0.025, 0.975]).tolist(),
        "resamples": resamples,
        "seed": 2026,
        "note": "Conditional development-group bootstrap with fixed represented labels; excludes model-selection and regional uncertainty",
    }


def compare_predictions(rows, indices, before, after, labels):
    truth = np.array([labels.index(rows[i]["label"]) for i in indices])
    b, a = before[indices].argmax(1), after[indices].argmax(1)
    accuracy = paired_accuracy_change(b == truth, a == truth)
    accuracy["note"] = (
        "Conditional on these development groups; not independent field evidence"
    )
    return {"accuracy": accuracy, "macro_f1": paired_macro_f1(truth, b, a, len(labels))}


def verify_prediction_cache(path, rows, val, labels):
    values = np.load(path, mmap_mode="r")
    if values.shape != (len(rows), len(labels)) or not np.isfinite(values[val]).all():
        raise ValueError("Incomplete or incompatible validation predictions")
    nonval = [i for i, row in enumerate(rows) if row["split"] != "val"]
    if not np.isnan(values[nonval]).all():
        raise ValueError(
            "Audit requires training and protected predictions to remain missing"
        )
    return values


def audit_retention(manifest, campaign_path, output, batch_size=8):
    """Evaluate actual latest snapshots while preserving the selected release and cohorts."""
    campaign = json.loads(Path(campaign_path).read_text())
    if campaign["state"] != "complete" or any(
        r["state"] != "complete" for r in campaign["runs"].values()
    ):
        raise ValueError(
            "Preserve active or failed workers; audit a completed campaign"
        )
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    first = next(iter(campaign["runs"].values()))["command"]

    def argument(flag):
        return Path(first[first.index(flag) + 1])

    reference, parent_path, features = (
        argument(flag)
        for flag in ["--initialization", "--parent-manifest", "--features"]
    )
    identity = campaign["identity"]
    rows, parent = read_manifest(manifest), read_manifest(parent_path)
    if (
        manifest_digest(manifest) != identity["manifest"]
        or manifest_digest(parent_path) != identity["parent"]
        or rows[: len(parent)] != parent
    ):
        raise ValueError("Campaign and parent data differ")
    if (
        file_sha256(reference) != identity["teacher_sha256"]
        or file_sha256(features) != identity["features_sha256"]
    ):
        raise ValueError("Frozen teacher or neighbor features changed")
    protected = {name: Path(manifest).parent / name for name in identity["protected"]}
    if any(
        manifest_digest(path) != identity["protected"][name]
        for name, path in protected.items()
    ):
        raise ValueError("Protected cohort changed")
    teacher = torch.load(reference, map_location="cpu", weights_only=True)
    labels = teacher["labels"]
    val = partition(rows, "val", {r["source"] for r in rows})
    old_field = np.array(
        [i for i in val if i < len(parent) and rows[i]["source"] != "plantvillage"]
    )
    new = val[val >= len(parent)]
    frozen = {
        "manifest": identity["manifest"],
        "teacher": identity["teacher_sha256"],
        "features": identity["features_sha256"],
        "campaign": file_sha256(campaign_path),
        "models": {},
    }
    for name, record in campaign["runs"].items():
        bundle = Path(record["bundle"])
        frozen["models"][name] = {
            "bundle": file_sha256(bundle),
            "latest": file_sha256(bundle.with_suffix(".resume.pt")),
        }
    frozen_path = output / "frozen.json"
    if frozen_path.exists() and json.loads(frozen_path.read_text()) != frozen:
        raise ValueError("Audit inputs changed; use a separate output directory")
    save_json(frozen, frozen_path)
    frozen_reference_validation(manifest, reference, output)
    refpath = (
        output
        / f"reference-{teacher['version']}-{identity['manifest'][:12]}.probabilities.npy"
    )
    reference_values = verify_prediction_cache(refpath, rows, val, labels)
    report = {
        "frozen": frozen,
        "runs": {},
        "external_evaluated": False,
        "candidate_promoted": False,
        "interpretation": "Selected epoch-zero snapshots are the unchanged teacher. Latest epoch snapshots below were rejected and remain diagnostics. Epoch-one predictions were not saved, so exact paired epoch-one changes cannot be recovered from aggregate histories.",
    }
    latest_values = {}
    feature_values = np.load(features, mmap_mode="r")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    for name, record in campaign["runs"].items():
        save_json({"stage": "auditing", "run": name}, output / "progress.json")
        bundle = Path(record["bundle"])
        selected = torch.load(bundle, map_location="cpu", weights_only=True)
        latest = torch.load(
            bundle.with_suffix(".resume.pt"), map_location="cpu", weights_only=True
        )
        run = selected["training"]["run"]
        if (
            latest["run"] != run
            or latest["epoch"] != run["epochs"]
            or run["initialization_sha256"] != identity["teacher_sha256"]
            or selected["training_manifest"] != identity["manifest"]
        ):
            raise ValueError("Latest checkpoint does not match the selected experiment")
        export = json.loads((bundle.parent / "export-verification.json").read_text())
        if (
            not export["pass"]
            or export != record["export"]
            or not selected["training"]["initial_prediction_parity"]["pass"]
        ):
            raise ValueError("Export or initialization verification failed")
        selected_values = verify_prediction_cache(
            bundle.with_suffix(".probabilities.npy"), rows, val, labels
        )
        same_teacher = all(
            torch.equal(value, teacher["state_dict"][key])
            for key, value in selected["state_dict"].items()
        )
        if selected["training"]["best_epoch"] == 0 and not same_teacher:
            raise ValueError("Epoch-zero fallback differs from the parent")
        target = output / f"{name}-latest.probabilities.npy"
        if target.exists() and target.with_suffix(".json").exists():
            if (
                json.loads(target.with_suffix(".json").read_text())
                != frozen["models"][name]
            ):
                raise ValueError("Latest prediction cache identity differs")
            probabilities = verify_prediction_cache(target, rows, val, labels)
        else:
            predictor = Predictor(bundle)
            predictor.model.load_state_dict(latest["state_dict"])
            predictor.model.to(device).eval()
            probabilities = np.full((len(rows), len(labels)), np.nan, dtype="float32")
            probabilities[val] = infer(
                predictor.model, rows, val, selected["preprocess"], batch_size, device
            )
            temporary = target.with_suffix(".partial.npy")
            np.save(temporary, probabilities)
            temporary.replace(target)
            save_json(frozen["models"][name], target.with_suffix(".json"))
            del predictor
        latest_values[name] = probabilities
        cohorts = cohort_metrics(rows, val, probabilities[val], labels, len(parent))
        healthy = np.array(
            [i for i in old_field if rows[i]["label"].endswith("___healthy")]
        )
        cohorts["old_healthy"] = summarize(
            probabilities[healthy],
            np.array([labels.index(rows[i]["label"]) for i in healthy]),
            labels,
            1.01,
        )
        base, extra, _ = fixed_groups(parent, rows, labels, run["max_per_class"])
        train = np.concatenate([base, extra]) if run["new_data_weight"] else base
        with threadpool_limits(limits=4):
            cases = error_review(
                rows,
                val,
                reference_values[val],
                probabilities[val],
                feature_values,
                train,
                labels,
                output / name / "review",
            )
        report["runs"][name] = {
            "selected_epoch": selected["training"]["best_epoch"],
            "selected_is_original_teacher": same_teacher,
            "selected_export": export,
            "initialization_parity": selected["training"]["initial_prediction_parity"],
            "latest_epoch": latest["epoch"],
            "history": selected["training"]["history"],
            "latest_cohorts": cohorts,
            "latest_checks": selection_checks(
                cohorts, selected["training"]["history"][0]["cohorts"]
            ),
            "selected_vs_teacher": {
                key: compare_predictions(
                    rows, indices, reference_values, selected_values, labels
                )
                for key, indices in [("old_field", old_field), ("new_collection", new)]
            },
            "latest_vs_teacher": {
                key: compare_predictions(
                    rows, indices, reference_values, probabilities, labels
                )
                for key, indices in [("old_field", old_field), ("new_collection", new)]
            },
            "optimizer_steps": run["epochs"]
            * math.ceil(
                math.ceil(len(train) / run["batch_size"]) / run["accumulation"]
            ),
            "review_cases": cases,
            "neighbor_representation": "Frozen parent encoder; neighbors are training rows only and do not establish label correctness",
        }
        save_json(report, output / "audit.json")
        print(
            json.dumps(
                {
                    "run": name,
                    "selected_epoch": selected["training"]["best_epoch"],
                    "latest_old_field_f1": cohorts["old_field"]["macro_f1"],
                    "latest_new_accuracy": cohorts["new_collection"]["accuracy"],
                }
            ),
            flush=True,
        )
    control = latest_values["block1-old-only"]
    report["latest_vs_old_only"] = {
        name: {
            key: compare_predictions(rows, indices, control, values, labels)
            for key, indices in [("old_field", old_field), ("new_collection", new)]
        }
        for name, values in latest_values.items()
        if name != "block1-old-only"
    }
    report["control_limitation"] = (
        "Epoch counts match, but mixed-data runs have more optimizer steps because additional training rows were included. Controls are not compute-matched."
    )
    for name, record in campaign["runs"].items():
        bundle = Path(record["bundle"])
        if (
            file_sha256(bundle) != frozen["models"][name]["bundle"]
            or file_sha256(bundle.with_suffix(".resume.pt"))
            != frozen["models"][name]["latest"]
        ):
            raise ValueError("A checkpoint changed during audit")
    if file_sha256(reference) != frozen["teacher"] or any(
        manifest_digest(path) != identity["protected"][name]
        for name, path in protected.items()
    ):
        raise ValueError("Frozen parent or protected data changed during audit")
    report["verified_unchanged_inputs"] = True
    save_json(report, output / "audit.json")
    save_json({"stage": "complete"}, output / "progress.json")
    return report
