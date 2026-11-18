"""Frozen visual representations with validation-selected, balanced linear heads."""

import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from .catalog import CATALOG
from .data import manifest_digest, read_manifest
from .models import (
    DINO_MODEL,
    DINO_PREPROCESS,
    DINO_REVISION,
    PREPROCESS,
    FeatureClassifier,
    descriptor_features,
)
from .training import (
    choose_threshold,
    evaluate_predictions,
    extract,
    partition,
    summarize,
)


def training_groups(rows, labels, max_per_class=500):
    """Retain scarce field examples before filling each cap with laboratory examples."""
    sources = {r["source"] for r in rows if r["split"] == "train"}
    if "plantwild_v2" in sources:
        raise ValueError("PlantWild evaluation data must not enter training")
    indices = partition(rows, "train", sources)
    rng = np.random.default_rng(42)
    selected = []
    for label in labels:
        # Round-robin among field sources so a large new source cannot consume the cap.
        by_source = [
            list(
                rng.permutation(
                    [
                        i
                        for i in indices
                        if rows[i]["label"] == label and rows[i]["source"] == s
                    ]
                )
            )
            for s in sorted(sources - {"plantvillage"})
        ]
        field = [
            items[position]
            for position in range(max(map(len, by_source), default=0))
            for items in by_source
            if position < len(items)
        ]
        village = rng.permutation(
            [
                i
                for i in indices
                if rows[i]["label"] == label and rows[i]["source"] == "plantvillage"
            ]
        )
        # Keep laboratory coverage when a new field source alone exceeds the cap.
        field_cap = max_per_class - min(len(village), max_per_class // 2)
        chosen_field = field[:field_cap]
        selected.extend(chosen_field)
        selected.extend(list(village[: max(0, max_per_class - len(chosen_field))]))
    return np.asarray(selected, dtype=int)


def source_class_weights(rows, indices):
    """Equal total weight per class, then per available source within that class."""
    counts = Counter((rows[i]["label"], rows[i]["source"]) for i in indices)
    sources = Counter(label for label, source in counts)
    weights = np.asarray(
        [
            1
            / (
                sources[rows[i]["label"]]
                * counts[(rows[i]["label"], rows[i]["source"])]
            )
            for i in indices
        ]
    )
    return weights / weights.mean()


def validation_summary(rows, indices, probabilities, truth, labels):
    """Include healthy and diseased field conditions in model selection."""
    selected = [rows[i] for i in indices]
    domains = np.asarray([r["source"] for r in selected])
    validation = {}
    masks = {str(source): domains == source for source in sorted(set(domains))}
    masks["field_all"] = domains != "plantvillage"
    healthy = np.asarray([r["label"].endswith("___healthy") for r in selected])
    masks["field_healthy"] = masks["field_all"] & healthy
    masks["field_diseased"] = masks["field_all"] & ~healthy
    for source, mask in masks.items():
        if mask.any():
            metrics = summarize(probabilities[mask], truth[mask], labels, 1.01)
            validation[source] = {
                k: metrics[k] for k in ("samples", "accuracy", "macro_f1")
            }
            validation[source]["represented_labels"] = sorted(
                {r["label"] for r, keep in zip(selected, mask) if keep}
            )
    return validation


def train_representation(
    manifest,
    directory,
    encoder="dinov2",
    batch_size=32,
    max_per_class=500,
    views="center",
    augment=False,
):
    directory = Path(directory)
    preprocess = {
        **(DINO_PREPROCESS if encoder in {"dinov2", "fusion"} else PREPROCESS),
        "views": views,
    }
    raw = representation_values(manifest, directory, encoder, views, batch_size)
    rows, labels = read_manifest(manifest), sorted(CATALOG)
    y = np.asarray([labels.index(row["label"]) for row in rows])
    train = training_groups(rows, labels, max_per_class)
    sources = sorted({r["source"] for r in rows if r["split"] == "train"})
    val = partition(rows, "val", sources)
    if set(y[train]) != set(range(len(labels))):
        raise ValueError("Every label requires a training group")
    weights = source_class_weights(rows, train)
    descriptors = (
        ["cls", "cls_patch"]
        if encoder == "dinov2"
        else ["fusion" if encoder == "fusion" else "global"]
    )
    augmented = None
    if augment:
        from .augmentation import augmented_features

        augmented = augmented_features(
            manifest, rows, train, directory, encoder, preprocess, batch_size
        )
    run = {
        "encoder": encoder,
        "descriptors": descriptors,
        "C_candidates": [1.0, 10.0, 100.0],
        "max_per_class": max_per_class,
        "seed": 42,
        "recipe": "class-source-balanced-l2-linear-v3",
        "views": views,
        "augment": augment,
        "selection_sources": ["plantvillage", "field_all"],
    }
    candidates, best = [], None
    digest = manifest_digest(manifest)
    run_id = hashlib.sha256(json.dumps(run, sort_keys=True).encode()).hexdigest()[:6]
    version = f"representation-{encoder}-{digest[:10]}-{run_id}"
    bundle = directory / f"{version}.pt"
    if (
        bundle.exists()
        and bundle.with_suffix(".probabilities.npy").exists()
        and bundle.with_suffix(".metrics.json").exists()
    ):
        saved = torch.load(bundle, map_location="cpu", weights_only=True)
        if saved["training_manifest"] == digest and saved["training"]["run"] == run:
            print(f"Reusing completed experiment {bundle}", flush=True)
            return bundle
    torch.set_num_threads(4)
    for descriptor in descriptors:
        features = descriptor_features(
            torch.from_numpy(np.array(raw)), descriptor
        ).numpy()
        fit_features, fit_y, fit_weights = features[train], y[train], weights
        if augmented is not None:
            augmented_descriptor = descriptor_features(
                torch.from_numpy(augmented), descriptor
            ).numpy()
            fit_features = np.concatenate([fit_features, augmented_descriptor])
            fit_y, fit_weights = np.tile(fit_y, 2), np.tile(weights, 2) / 2
        for c in run["C_candidates"]:
            head = LogisticRegression(
                C=c, solver="lbfgs", max_iter=1000, random_state=42
            )
            with threadpool_limits(limits=4):
                head.fit(fit_features, fit_y, sample_weight=fit_weights)
                probabilities = head.predict_proba(features[val])
            validation = validation_summary(rows, val, probabilities, y[val], labels)
            score = float(
                np.mean([validation[s]["macro_f1"] for s in run["selection_sources"]])
            )
            candidate = {
                "descriptor": descriptor,
                "C": c,
                "validation": validation,
                "selection_score": score,
            }
            candidates.append(candidate)
            print(json.dumps(candidate), flush=True)
            if best is None or score > best[0]:
                best = (score, head, descriptor, features, candidate)
    _, head, descriptor, features, selected = best
    with threadpool_limits(limits=4):
        probabilities = head.predict_proba(features).astype("float32")
    threshold, acceptance = choose_threshold(
        probabilities[val], y[val], domains=[rows[i]["source"] for i in val]
    )
    network = FeatureClassifier(
        encoder, len(labels), descriptor, pretrained=True
    ).eval()
    with torch.no_grad():
        network.head.weight.copy_(torch.from_numpy(head.coef_.astype("float32")))
        network.head.bias.copy_(torch.from_numpy(head.intercept_.astype("float32")))
        # Check the exported torch head against the fitted estimator before saving.
        actual = network.head(torch.from_numpy(features[val])).softmax(1).numpy()
        delta = float(np.abs(actual - probabilities[val]).max())
        if delta > 0.0001:
            raise ValueError(f"Linear head export mismatch {delta}")
    checkpoint = {
        "schema": 3,
        "encoder": encoder,
        "descriptor": descriptor,
        "version": version,
        "labels": labels,
        "preprocess": preprocess,
        "training_manifest": digest,
        "training_sources": sources,
        "threshold": threshold,
        "threshold_selection": acceptance,
        "state_dict": network.state_dict(),
        "training": {
            "method": "frozen representation + class/source-balanced multinomial logistic regression",
            "run": run,
            "selection_sources": run["selection_sources"],
            "selection_rule": "mean validation macro F1 on PlantVillage and pooled field sources, each source also reported separately",
            "selected": selected,
            "candidates": candidates,
            "train_groups": len(train),
            "validation_groups": len(val),
            "train_source_counts": dict(Counter(rows[i]["source"] for i in train)),
            "head_export_max_difference": delta,
            "pretrained_models": (
                {DINO_MODEL: DINO_REVISION, "torchvision/resnet50": "IMAGENET1K_V1"}
                if encoder == "fusion"
                else {DINO_MODEL: DINO_REVISION}
                if encoder == "dinov2"
                else {"torchvision/resnet50": "IMAGENET1K_V1"}
            ),
            "test_role": "Previously inspected regression benchmark; not an untouched final field trial",
        },
    }
    torch.save(checkpoint, bundle)
    np.save(bundle.with_suffix(".probabilities.npy"), probabilities)
    report = evaluate_predictions(
        rows, probabilities, labels, threshold, bundle.with_suffix(".metrics.json")
    )
    summary = {
        "bundle": str(bundle),
        "selected": selected,
        "threshold": threshold,
        "test_regression": {
            k: {m: v[m] for m in ("samples", "accuracy", "macro_f1", "coverage")}
            for k, v in report.items()
        },
    }
    print(json.dumps(summary, indent=2), flush=True)
    return bundle


def representation_values(manifest, directory, encoder, views, batch_size):
    """Compose cached encoders and views without repeating their GPU passes."""
    base = DINO_PREPROCESS if encoder in {"dinov2", "fusion"} else PREPROCESS

    def one(kind, view):
        config = base if view == "center" else {**base, "views": view}
        return np.load(
            extract(
                manifest, directory, kind=kind, batch_size=batch_size, preprocess=config
            ),
            mmap_mode="r",
        )

    kinds = ["dinov2", "resnet"] if encoder == "fusion" else [encoder]
    blocks = []
    for kind in kinds:
        if views == "dual":
            blocks.append(
                (np.asarray(one(kind, "center")) + np.asarray(one(kind, "full"))) / 2
            )
        else:
            blocks.append(one(kind, views))
    return np.concatenate(blocks, axis=1) if len(blocks) > 1 else blocks[0]


def experiment_suite(manifest, directory, batch_size=32):
    """Choose views on fixed validation cohorts, then test augmentation and fusion."""
    directory = Path(directory)
    report_path = directory / f"experiments-{manifest_digest(manifest)[:12]}.json"
    report = {
        "manifest": manifest_digest(manifest),
        "models": [],
        "selection_rule": "mean macro F1 on PlantVillage and pooled field validation; PlantDoc and each new source reported separately",
        "protocol": "compare center/full/dual, then augmentation, fusion, and augmented fusion using the validation-winning view",
        "compression_requirements": {
            "field_validation_macro_f1": 0.85,
            "plantvillage_validation_macro_f1": 0.90,
        },
    }

    def run(encoder, views, augment):
        bundle = train_representation(
            manifest, directory, encoder, batch_size, views=views, augment=augment
        )
        checkpoint = torch.load(bundle, map_location="cpu", weights_only=True)
        result = {
            "bundle": str(bundle),
            "encoder": encoder,
            "views": views,
            "augment": augment,
            **checkpoint["training"]["selected"],
        }
        report["models"].append(result)
        report_path.write_text(json.dumps(report, indent=2))
        return result

    candidates = [run("dinov2", view, False) for view in ("center", "full", "dual")]
    chosen_view = max(candidates, key=lambda r: r["selection_score"])["views"]
    run("dinov2", chosen_view, True)
    run("fusion", chosen_view, False)
    run("fusion", chosen_view, True)
    best = max(report["models"], key=lambda r: r["selection_score"])
    report["selected_bundle"] = best["bundle"]
    report["compression_ready"] = all(
        best["validation"][s]["macro_f1"] >= target
        for s, target in (("field_all", 0.85), ("plantvillage", 0.90))
    )
    report["compression_note"] = (
        "Targets are research criteria, not deployment guarantees. Distillation waits for sufficient teacher accuracy."
    )
    report_path.write_text(json.dumps(report, indent=2))
    return report


def frozen_reference_validation(manifest, bundle, directory):
    """Score fixed parent weights on expanded development data without refitting."""
    from torch.utils.data import DataLoader

    from .models import Predictor
    from .training import Images

    checkpoint = torch.load(bundle, map_location="cpu", weights_only=True)
    expansion = json.loads(Path(manifest).with_suffix(".provenance.json").read_text())
    if checkpoint["training_manifest"] != expansion["parent_digest"]:
        raise ValueError("Reference is not a model of the declared parent data")
    rows, labels = read_manifest(manifest), checkpoint["labels"]
    parent_path = Path(expansion["parent_manifest"])
    parent_rows = read_manifest(parent_path)
    if (
        manifest_digest(parent_path) != expansion["parent_digest"]
        or rows[: len(parent_rows)] != parent_rows
    ):
        raise ValueError("Expanded data does not preserve the declared parent")
    y = np.asarray([labels.index(r["label"]) for r in rows])
    indices = partition(rows, "val", {r["source"] for r in rows})
    probabilities = np.full((len(rows), len(labels)), np.nan, dtype="float32")
    cache = Path(bundle).with_suffix(".probabilities.npy")
    reused = []
    if cache.exists():
        previous = np.load(cache, mmap_mode="r")
        if previous.shape != (len(parent_rows), len(labels)):
            raise ValueError("Parent prediction cache shape differs")
        reused = [
            i
            for i in indices
            if i < len(parent_rows) and np.isfinite(previous[i]).all()
        ]
        probabilities[reused] = previous[reused]
    missing = [i for i in indices if not np.isfinite(probabilities[i]).all()]
    if missing:
        predictor = Predictor(bundle)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        predictor.model.to(device)
        loader = DataLoader(
            Images([rows[i] for i in missing], checkpoint["preprocess"]),
            batch_size=8,
            num_workers=4,
        )
        offset = 0
        with torch.inference_mode():
            for images in loader:
                scores = predictor.model(images.to(device)).softmax(1).cpu().numpy()
                probabilities[missing[offset : offset + len(scores)]] = scores
                offset += len(scores)
    validation = validation_summary(
        rows, indices, probabilities[indices], y[indices], labels
    )
    report = {
        "bundle": str(bundle),
        "training_manifest": checkpoint["training_manifest"],
        "evaluation_manifest": manifest_digest(manifest),
        "validation": validation,
        "selection_score": float(
            np.mean([validation[s]["macro_f1"] for s in ("plantvillage", "field_all")])
        ),
        "note": "Saved parent encoder and head held fixed; no training, test predictions, or threshold selection",
        "reused_validation_groups": len(reused),
        "inferred_validation_groups": len(missing),
    }
    prefix = (
        Path(directory)
        / f"reference-{checkpoint['version']}-{manifest_digest(manifest)[:12]}"
    )
    Path(directory).mkdir(parents=True, exist_ok=True)
    Path(str(prefix) + ".json").write_text(json.dumps(report, indent=2))
    np.save(str(prefix) + ".probabilities.npy", probabilities)
    return report
