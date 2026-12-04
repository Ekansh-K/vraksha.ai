"""Repeatable perturbation and unsupported-crop probes for saved classifiers."""

import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageFilter, ImageOps

from .catalog import CATALOG
from .data import manifest_digest, read_manifest
from .models import Predictor
from .training import choose_threshold, evaluate_predictions, partition, summarize


def data_coverage(manifest, output):
    """Count distinct groups, making unsupported field coverage visible before training."""
    rows = read_manifest(manifest)
    classes = []
    for label in sorted(CATALOG):
        counts = {}
        for source in sorted({r["source"] for r in rows}):
            counts[source] = {
                split: len(
                    {
                        r["group"]
                        for r in rows
                        if r["label"] == label
                        and r["source"] == source
                        and r["split"] == split
                    }
                )
                for split in ("train", "val", "test")
            }
        field_train = len(
            {
                r["group"]
                for r in rows
                if r["label"] == label
                and r["source"] != "plantvillage"
                and r["split"] == "train"
            }
        )
        field_val = len(
            {
                r["group"]
                for r in rows
                if r["label"] == label
                and r["source"] != "plantvillage"
                and r["split"] == "val"
            }
        )
        classes.append(
            {
                "label": label,
                "field_train_groups": field_train,
                "field_validation_groups": field_val,
                "field_training_gap": field_train == 0,
                "scarce_field_training": field_train < 20,
                "sources": counts,
            }
        )
    report = {
        "manifest": manifest_digest(manifest),
        "classes": classes,
        "missing_field_training": [
            r["label"] for r in classes if r["field_training_gap"]
        ],
        "missing_field_validation": [
            r["label"] for r in classes if not r["field_validation_groups"]
        ],
        "unknown_condition_evaluation": False,
        "regional_field_trial": False,
        "limitations": "Duplicate grouping does not establish plant, session, or farm independence when capture metadata is missing",
    }
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    Path(output).write_text(json.dumps(report, indent=2))
    return report


def validation_errors(manifest, bundle, output):
    """Count source/class imbalance and mistakes without opening test predictions."""
    checkpoint = torch.load(bundle, map_location="cpu", weights_only=True)
    if checkpoint["training_manifest"] != manifest_digest(manifest):
        raise ValueError("Model and manifest differ")
    rows, labels = read_manifest(manifest), checkpoint["labels"]
    probabilities = np.load(Path(bundle).with_suffix(".probabilities.npy"))
    report = {
        "training_method": checkpoint.get("training", {}).get("method", "unspecified"),
        "manifest": manifest_digest(manifest),
        "model": checkpoint["version"],
        "selection_data": "validation only, one image per duplicate group",
        "classes": [],
        "confusions": [],
    }
    confusion = Counter()
    for source in sorted({r["source"] for r in rows}):
        train = partition(rows, "train", [source])
        val = partition(rows, "val", [source])
        for label in labels:
            selected = [i for i in val if rows[i]["label"] == label]
            if selected and not np.isfinite(probabilities[selected]).all():
                raise ValueError(
                    "Validation error analysis requires finite predictions"
                )
            predicted = [labels[int(probabilities[i].argmax())] for i in selected]
            for prediction in predicted:
                if prediction != label:
                    confusion[(source, label, prediction)] += 1
            report["classes"].append(
                {
                    "source": source,
                    "label": label,
                    "train_groups": sum(rows[i]["label"] == label for i in train),
                    "validation_groups": len(selected),
                    "correct": predicted.count(label),
                    "wrong_crop": sum(
                        CATALOG[p]["crop"] != CATALOG[label]["crop"] for p in predicted
                    ),
                }
            )
    report["confusions"] = [
        {"source": s, "truth": t, "predicted": p, "count": n}
        for (s, t, p), n in confusion.most_common()
    ]
    field_sources = {r["source"] for r in rows} - {"plantvillage"}
    field_train = partition(rows, "train", field_sources)
    field_val = partition(rows, "val", field_sources)
    priorities = []
    for label in labels:
        train = [i for i in field_train if rows[i]["label"] == label]
        val = [i for i in field_val if rows[i]["label"] == label]
        priorities.append(
            {
                "label": label,
                "field_training_groups": len(train),
                "field_training_sources": sorted({rows[i]["source"] for i in train}),
                "field_validation_groups": len(val),
                "field_validation_recall": float(
                    np.mean(
                        [labels[int(probabilities[i].argmax())] == label for i in val]
                    )
                )
                if val
                else None,
                "missing_training": not train,
                "missing_validation": not val,
            }
        )
    report["data_priorities"] = sorted(
        priorities,
        key=lambda r: (
            not r["missing_training"],
            not r["missing_validation"],
            r["field_validation_recall"]
            if r["field_validation_recall"] is not None
            else -1,
            r["field_training_groups"],
            r["label"],
        ),
    )
    Path(output).write_text(json.dumps(report, indent=2))
    return report


def select_threshold(manifest, bundle, output):
    """Recheck source-separated validation acceptance without changing weights."""
    checkpoint = torch.load(bundle, map_location="cpu", weights_only=True)
    if checkpoint["training_manifest"] != manifest_digest(manifest):
        raise ValueError("Model and manifest differ")
    rows = read_manifest(manifest)
    labels = checkpoint["labels"]
    probabilities = np.load(Path(bundle).with_suffix(".probabilities.npy"))
    truth = np.asarray([labels.index(r["label"]) for r in rows])
    val = partition(rows, "val", {r["source"] for r in rows})
    threshold, selection = choose_threshold(
        probabilities[val], truth[val], domains=[rows[i]["source"] for i in val]
    )
    checkpoint.update(
        threshold=threshold,
        threshold_selection=selection,
        version=checkpoint["version"] + "-source-threshold",
        derived_from=str(bundle),
    )
    torch.save(checkpoint, output)
    np.save(Path(output).with_suffix(".probabilities.npy"), probabilities)
    evaluate_predictions(
        rows,
        probabilities,
        labels,
        threshold,
        Path(output).with_suffix(".metrics.json"),
    )
    return {"bundle": str(output), "threshold": threshold, "selection": selection}


def evaluate_baseline(manifest, directory):
    """Evaluate an existing fitted baseline without repeating training."""
    import joblib

    directory = Path(directory)
    artifact = joblib.load(directory / "hybrid-svm.joblib")
    digest = manifest_digest(manifest)
    if artifact["manifest"] != digest:
        raise ValueError("SVM artifact and manifest differ")
    rows = read_manifest(manifest)
    cnn = np.load(directory / f"resnet-{digest[:12]}.npy", mmap_mode="r")
    traditional = np.load(directory / f"traditional-{digest[:12]}.npy", mmap_mode="r")
    outputs = []
    for start in range(0, len(rows), 256):
        features = np.concatenate(
            [
                artifact["traditional_scaler"].transform(
                    traditional[start : start + 256]
                ),
                artifact["cnn_scaler"].transform(cnn[start : start + 256]),
            ],
            axis=1,
        )
        outputs.append(artifact["model"].predict_proba(features))
    probabilities = np.vstack(outputs)
    np.save(directory / "hybrid-svm.probabilities.npy", probabilities)
    val = partition(rows, "val", ("plantvillage", "plantdoc"))
    labels = artifact["labels"]
    truth = np.asarray([labels.index(r["label"]) for r in rows])
    threshold, selection = choose_threshold(
        probabilities[val], truth[val], domains=[rows[i]["source"] for i in val]
    )
    artifact.update(threshold=threshold, threshold_selection=selection)
    joblib.dump(artifact, directory / "hybrid-svm.joblib")
    return evaluate_predictions(
        rows, probabilities, labels, threshold, directory / "hybrid-svm.metrics.json"
    )


def verify_export(manifest, bundle):
    """Compare real image inference to the experiment's cached predictions."""
    import time

    predictor = Predictor(bundle)
    if predictor.metadata["training_manifest"] != manifest_digest(manifest):
        raise ValueError("Model and manifest differ")
    rows = read_manifest(manifest)
    expected = np.load(Path(bundle).with_suffix(".probabilities.npy"))
    indices = []
    validation = partition(rows, "val", {r["source"] for r in rows})
    for source in sorted({r["source"] for r in rows}):
        for crop in ["tomato", "potato", "maize", "pepper"]:
            candidates = [
                i
                for i in validation
                if rows[i]["source"] == source and rows[i]["crop"] == crop
            ]
            indices.extend(candidates[:3])
    if not indices or not np.isfinite(expected[indices]).all():
        raise ValueError(
            "Export verification requires finite cached validation predictions"
        )
    timings, errors = [], []
    for i in indices:
        with Image.open(rows[i]["path"]) as original:
            image = ImageOps.exif_transpose(original).convert("RGB")
        started = time.monotonic()
        actual = predictor.probabilities(image)
        timings.append((time.monotonic() - started) * 1000)
        errors.append(float(np.max(np.abs(actual - expected[i]))))
    if max(errors) > 0.001:
        raise ValueError(f"Export changed predictions: max difference {max(errors)}")
    return {
        "model": predictor.version,
        "images": len(indices),
        "max_probability_difference": max(errors),
        "cpu_inference_median_ms": float(np.median(timings)),
        "cpu_inference_p95_ms": float(np.quantile(timings, 0.95)),
        "bundle_bytes": Path(bundle).stat().st_size,
        "pass": True,
    }


def compare(manifest, directory, output):
    """Select saved classifiers by validation only, then display regression results."""
    from .representation import validation_summary

    directory = Path(directory)
    rows, labels = read_manifest(manifest), sorted(CATALOG)
    truth = np.asarray([labels.index(r["label"]) for r in rows])
    digest = manifest_digest(manifest)
    comparisons = []
    for bundle in sorted(directory.glob("*.pt")):
        checkpoint = torch.load(bundle, map_location="cpu", weights_only=True)
        if checkpoint.get("training_manifest") != digest:
            continue
        probabilities = np.load(bundle.with_suffix(".probabilities.npy"))
        indices = partition(rows, "val", {r["source"] for r in rows})
        validation = validation_summary(
            rows, indices, probabilities[indices], truth[indices], labels
        )
        test = json.loads(bundle.with_suffix(".metrics.json").read_text())
        compact_test = {
            key: {
                k: value[k]
                for k in (
                    "samples",
                    "accuracy",
                    "macro_f1",
                    "coverage",
                    "accepted_accuracy",
                )
            }
            for key, value in test.items()
            if isinstance(value, dict) and "samples" in value
        }
        comparisons.append(
            {
                "bundle": str(bundle),
                "training": checkpoint["training"],
                "threshold": checkpoint["threshold"],
                "acceptance_checked_per_source": bool(
                    checkpoint["threshold_selection"].get("by_source")
                    or checkpoint["threshold_selection"].get("source_samples")
                ),
                "validation": validation,
                "test": compact_test,
                "selection_score": float(
                    np.mean(
                        [
                            validation[s]["macro_f1"]
                            for s in ("plantvillage", "field_all")
                            if s in validation
                        ]
                    )
                ),
            }
        )
    if not comparisons:
        raise ValueError("No compatible classifier bundles found")
    selected = max(
        comparisons,
        key=lambda r: (r["selection_score"], r["acceptance_checked_per_source"]),
    )
    report = {
        "manifest": digest,
        "selection_rule": "mean macro F1 on PlantVillage and pooled field validation for every bundle, one image per group; ties prefer source-checked acceptance",
        "selected_bundle": selected["bundle"],
        "models": comparisons,
        "limitations": [
            "Small PlantDoc test; not every class represented",
            "No northern India field trial",
            "Known-class confidence threshold does not establish unknown-disease rejection",
            "PlantDoc test has been inspected during development; a fresh evaluation is required for a final generalization claim",
        ],
    }
    baseline = directory / "hybrid-svm.metrics.json"
    if baseline.exists():
        metrics = json.loads(baseline.read_text())
        report["hybrid_baseline_test"] = {
            key: {k: value[k] for k in ("samples", "accuracy", "macro_f1")}
            for key, value in metrics.items()
        }
    Path(output).write_text(json.dumps(report, indent=2))
    return report


def stress_test(manifest, bundle, village, output, per_class=20):
    predictor = Predictor(bundle)
    rows = read_manifest(manifest)
    labels = predictor.labels
    device = "cuda" if torch.cuda.is_available() else "cpu"
    predictor.model.to(device)
    selected = []
    rng = np.random.default_rng(2026)
    for source in sorted({r["source"] for r in rows}):
        for label in labels:
            candidates = [
                r
                for r in rows
                if r["split"] == "test"
                and r["source"] == source
                and r["label"] == label
            ]
            seen = set()
            for i in rng.permutation(len(candidates)):
                row = candidates[i]
                if row["group"] not in seen:
                    selected.append(row)
                    seen.add(row["group"])
                if len(seen) >= per_class:
                    break
    changes = {
        "original": lambda im: im,
        "low_light": lambda im: ImageEnhance.Brightness(im).enhance(0.45),
        "bright": lambda im: ImageEnhance.Brightness(im).enhance(1.6),
        "blur": lambda im: im.filter(ImageFilter.GaussianBlur(radius=2)),
        "low_resolution": lambda im: im.resize((80, 80)).resize(im.size),
    }
    report = {
        "model": predictor.version,
        "manifest": manifest_digest(manifest),
        "note": "Synthetic perturbations supplement independent-source tests. They are not field validation.",
        "per_class_group_cap": per_class,
        "conditions": {},
    }
    for name, change in changes.items():
        outputs = []
        for start in range(0, len(selected), 64):
            batch = []
            for row in selected[start : start + 64]:
                with Image.open(row["path"]) as original:
                    batch.append(
                        predictor.preprocess(
                            change(ImageOps.exif_transpose(original).convert("RGB"))
                        )
                    )
            with torch.inference_mode():
                outputs.append(
                    predictor.model(torch.stack(batch).to(device))
                    .softmax(1)
                    .cpu()
                    .numpy()
                )
        probabilities = np.vstack(outputs)
        by_source = {}
        for source in sorted({r["source"] for r in selected}):
            indices = [i for i, r in enumerate(selected) if r["source"] == source]
            truth = np.asarray([labels.index(selected[i]["label"]) for i in indices])
            metrics = summarize(
                probabilities[indices], truth, labels, predictor.threshold
            )
            by_source[source] = {
                k: metrics[k]
                for k in (
                    "samples",
                    "accuracy",
                    "macro_f1",
                    "coverage",
                    "accepted_accuracy",
                )
            }
        report["conditions"][name] = by_source
    unknown = []
    for folder in sorted((Path(village) / "raw/color").iterdir()):
        if folder.is_dir() and folder.name not in CATALOG:
            candidates = sorted(
                p
                for p in folder.iterdir()
                if p.suffix.lower() in {".jpg", ".png", ".jpeg"}
            )
            unknown.extend(candidates[:10])
    scores = []
    for start in range(0, len(unknown), 64):
        batch = []
        for path in unknown[start : start + 64]:
            with Image.open(path) as original:
                batch.append(predictor.preprocess(original.convert("RGB")))
        with torch.inference_mode():
            scores.extend(
                predictor.model(torch.stack(batch).to(device))
                .softmax(1)
                .max(1)
                .values.cpu()
                .tolist()
            )
    report["unsupported_crop_probe"] = {
        "samples": len(scores),
        "threshold": predictor.threshold,
        "false_acceptance_rate": float(
            np.mean(np.asarray(scores) >= predictor.threshold)
        ),
        "note": "Other PlantVillage crops; no claim of comprehensive unknown-image detection.",
    }
    Path(output).write_text(json.dumps(report, indent=2))
    return report
