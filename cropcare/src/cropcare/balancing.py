"""Fixed-parent data ablations with validation safeguards and reviewable mistakes."""

import csv
import hashlib
import html
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
from torch.utils.data import DataLoader

from .adaptation import save_json, selection_score
from .data import check_manifest, manifest_digest, read_manifest
from .external import file_sha256, paired_accuracy_change
from .models import Predictor, descriptor_features, encode_images
from .representation import source_class_weights, training_groups
from .training import Images, partition, summarize

POLICY = {
    "minimum_class_groups": 10,
    "field_macro_f1_tolerance": 0.01,
    "diseased_macro_f1_tolerance": 0.01,
    "source_macro_f1_tolerance": 0.03,
    "class_recall_tolerance": 0.05,
    "plantvillage_macro_f1_tolerance": 0.01,
}


def fixed_groups(parent, rows, labels, cap=500):
    """Adding a collection must not replace any selected parent training group."""
    if rows[: len(parent)] != parent:
        raise ValueError("Expanded manifest must preserve every parent row")
    base = training_groups(parent, labels, cap)
    train = partition(rows, "train", {r["source"] for r in rows})
    additions = train[train >= len(parent)]
    val = partition(rows, "val", {r["source"] for r in rows})
    if not len(additions) or not np.any(val >= len(parent)):
        raise ValueError("Expansion needs additional training and validation groups")
    return base, additions, val


def additive_weights(rows, base, additions, alpha, mode="additive"):
    """Preserve old weights; add alpha times each represented class's old mass."""
    if not np.isfinite(alpha) or alpha < 0 or mode not in {"additive", "class_mass"}:
        raise ValueError("Additional-data weight must be finite and nonnegative")
    weights = source_class_weights(rows, base)
    masses = Counter()
    for i, weight in zip(base, weights):
        masses[rows[i]["label"]] += float(weight)
    counts = Counter(rows[i]["label"] for i in additions)
    extra = np.array(
        [alpha * masses[rows[i]["label"]] / counts[rows[i]["label"]] for i in additions]
    )
    combined = np.concatenate([weights, extra])
    if mode == "class_mass":
        # Retain each old source's proportion while sharing a fixed class total.
        combined /= np.array(
            [
                1 + alpha if rows[i]["label"] in counts else 1
                for i in np.concatenate([base, additions])
            ]
        )
    return combined


def frozen_features(manifest, bundle, directory, indices, batch_size=8, existing=None):
    """Resume extraction of only declared development rows from saved encoder weights."""
    rows = read_manifest(manifest)
    if any(rows[i]["split"] not in {"train", "val"} for i in indices):
        raise ValueError("Only development images may be encoded")
    checkpoint = torch.load(bundle, map_location="cpu", weights_only=True)
    identity = {
        "manifest": manifest_digest(manifest),
        "bundle_sha256": file_sha256(bundle),
        "preprocess": checkpoint["preprocess"],
        "indices": np.asarray(indices).tolist(),
    }
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:16]
    path = Path(directory) / f"fixed-features-{key}.npy"
    if existing is not None:
        path = Path(existing)
        saved_identity = json.loads(path.with_suffix(".json").read_text())
        if any(
            saved_identity.get(k) != v for k, v in identity.items() if k != "indices"
        ) or not set(identity["indices"]) <= set(saved_identity["indices"]):
            raise ValueError("Existing features do not match encoder, data, or indices")
        raw = np.load(path, mmap_mode="r")
        if raw.shape != (len(rows), 768) or not np.isfinite(raw[indices]).all():
            raise ValueError("Existing development features are incomplete")
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata = path.with_suffix(".json")
    if path.exists():
        if json.loads(metadata.read_text()) != identity:
            raise ValueError("Frozen feature identity differs")
        raw = np.load(path, mmap_mode="r+")
        if raw.shape != (len(rows), 768):
            raise ValueError("Frozen feature shape differs")
    else:
        save_json(identity, metadata)
        raw = np.lib.format.open_memmap(
            path, mode="w+", dtype="float32", shape=(len(rows), 768)
        )
        raw[:] = np.nan
        raw.flush()
    missing = [int(i) for i in indices if not np.isfinite(raw[i]).all()]
    if missing:
        predictor = Predictor(bundle)
        if checkpoint["encoder"] != "dinov2":
            raise ValueError("This ablation requires DINO features")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        predictor.model.to(device).eval()
        loader = DataLoader(
            Images([rows[i] for i in missing], checkpoint["preprocess"]),
            batch_size=batch_size,
            num_workers=4,
        )
        offset = 0
        with torch.inference_mode():
            for images in loader:
                values = encode_images(predictor.model.encoder, images.to(device))
                values = values.cpu().numpy()
                raw[missing[offset : offset + len(values)]] = values
                offset += len(values)
                raw.flush()
                if offset % (batch_size * 25) == 0 or offset == len(missing):
                    print(
                        f"Frozen development features {offset}/{len(missing)}",
                        flush=True,
                    )
                    save_json(
                        {
                            "stage": "features",
                            "completed": offset,
                            "remaining": len(missing) - offset,
                            "bundle": str(bundle),
                        },
                        Path(directory) / "progress.json",
                    )
    return path


def cohort_metrics(rows, val, probabilities, labels, parent_count):
    y = np.asarray([labels.index(rows[i]["label"]) for i in val])
    old = val < parent_count
    field = np.array([rows[i]["source"] != "plantvillage" for i in val])
    healthy = np.array([rows[i]["label"].endswith("___healthy") for i in val])
    masks = {
        "old_field": old & field,
        "old_diseased": old & field & ~healthy,
        "new_collection": ~old,
        "plantvillage": old & ~field,
    }
    masks.update(
        {
            f"source/{s}": old & np.array([rows[i]["source"] == s for i in val])
            for s in sorted(
                {r["source"] for r in rows if r["source"] != "plantvillage"}
            )
        }
    )
    return {
        name: summarize(probabilities[mask], y[mask], labels, 1.01)
        for name, mask in masks.items()
        if mask.any()
    }


def selection_checks(candidate, reference, policy=POLICY):
    """Fail visibly on old-source regressions; sparse classes are reported, not certified."""
    failures = []
    tolerances = {
        "old_field": policy["field_macro_f1_tolerance"],
        "old_diseased": policy["diseased_macro_f1_tolerance"],
        "plantvillage": policy["plantvillage_macro_f1_tolerance"],
    }
    for name, before in reference.items():
        if name == "new_collection":
            continue
        after = candidate[name]
        tolerance = tolerances.get(name, policy["source_macro_f1_tolerance"])
        if after["macro_f1"] < before["macro_f1"] - tolerance - 1e-9:
            failures.append(f"{name}: macro F1 regression")
    before = reference["old_field"]["per_class"]
    after = candidate["old_field"]["per_class"]
    for label, metrics in before.items():
        if (
            isinstance(metrics, dict)
            and metrics["support"] >= policy["minimum_class_groups"]
            and after[label]["recall"]
            < metrics["recall"] - policy["class_recall_tolerance"] - 1e-9
        ):
            failures.append(f"{label}: recall regression")
    return {"pass": not failures, "failures": failures}


def error_review(rows, val, before, after, features, train, labels, output, limit=36):
    """Export validation mistakes plus train-only neighbors without changing any label."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    previous = {}
    if (output / "cases.csv").exists():
        with (output / "cases.csv").open(newline="") as stream:
            previous = {row["group"]: row for row in csv.DictReader(stream)}
    truth = np.array([labels.index(rows[i]["label"]) for i in val])
    old_prediction, prediction = before.argmax(1), after.argmax(1)
    mistakes = [
        j
        for j in range(len(val))
        if prediction[j] != truth[j] and rows[val[j]]["source"] != "plantvillage"
    ]
    mistakes.sort(
        key=lambda j: (
            old_prediction[j] != truth[j],
            -float(after[j].max()),
            rows[val[j]]["path"],
        )
    )
    cases, cards = [], []
    normalized = descriptor_features(
        torch.from_numpy(np.array(features[train])), "cls_patch"
    ).numpy()
    for case, j in enumerate(mistakes[:limit]):
        i = int(val[j])
        query = descriptor_features(
            torch.from_numpy(np.array(features[i : i + 1])), "cls_patch"
        ).numpy()[0]
        neighbor = int(train[int((normalized @ query).argmax())])
        entry = {
            "group": rows[i]["group"],
            "source": rows[i]["source"],
            "validation_path": rows[i]["path"],
            "truth": rows[i]["label"],
            "predicted": labels[prediction[j]],
            "new_regression": bool(old_prediction[j] == truth[j]),
            "training_neighbor": rows[neighbor]["path"],
            "training_neighbor_label": rows[neighbor]["label"],
            "review_status": "unreviewed",
            "review_note": "",
        }
        if entry["group"] in previous:
            for field in ("review_status", "review_note"):
                entry[field] = previous[entry["group"]].get(field, entry[field])
        images = []
        for suffix, index in (("validation", i), ("train", neighbor)):
            thumbnail = f"{case:03d}-{suffix}.jpg"
            with Image.open(rows[index]["path"]) as source:
                image = ImageOps.exif_transpose(source).convert("RGB")
                image.thumbnail((320, 240))
                image.save(output / thumbnail)
            images.append(f'<img src="{thumbnail}" alt="{suffix}">')
        text = html.escape(
            f"Expected {entry['truth']}; predicted {entry['predicted']}. Nearest training label: {entry['training_neighbor_label']}. New regression: {entry['new_regression']}"
        )
        cards.append(f"<article><p>{text}</p>{''.join(images)}</article>")
        cases.append(entry)
    save_json(
        {
            "cases": cases,
            "note": "Validation mistakes and training-only nearest neighbors. Similarity does not prove mislabeling. No labels or splits were changed.",
        },
        output / "cases.json",
    )
    if cases:
        with (output / "cases.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(cases[0]))
            writer.writeheader()
            writer.writerows(cases)
    (output / "index.html").write_text(
        '<!doctype html><html lang="en"><meta charset="utf-8"><title>Development error review</title><style>body{font-family:sans-serif;max-width:1000px;margin:auto}article{border-bottom:1px solid #aaa;padding:16px}img{max-width:45%;margin:8px}</style><h1>Development error review</h1><p>Validation photograph followed by its nearest training example. Cases remain unreviewed. Visual similarity does not establish disease identity.</p>'
        + "".join(cards)
        + "</html>"
    )
    return len(cases)


def balance_study(
    manifest,
    parent_manifest,
    bundle,
    directory,
    alphas=(0, 0.1, 0.25, 0.5, 1),
    cap=500,
    batch_size=8,
    features=None,
    weight_mode="additive",
):
    """Screen additive data weights, keeping the parent sample, weights and C fixed."""
    check_manifest(manifest)
    rows, parent = read_manifest(manifest), read_manifest(parent_manifest)
    checkpoint = torch.load(bundle, map_location="cpu", weights_only=True)
    if checkpoint["training_manifest"] != manifest_digest(parent_manifest):
        raise ValueError("Use an encoder trained on the declared parent only")
    labels = checkpoint["labels"]
    base, additions, val = fixed_groups(parent, rows, labels, cap)
    alphas = sorted({float(a) for a in alphas})
    if (
        not alphas
        or alphas[0] != 0
        or not all(np.isfinite(a) and a >= 0 for a in alphas)
    ):
        raise ValueError("Weights must include zero and be finite and nonnegative")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    identity = {
        "recipe": "fixed-parent-additive-v1",
        "manifest": manifest_digest(manifest),
        "parent": manifest_digest(parent_manifest),
        "encoder_sha256": file_sha256(bundle),
        "base_indices": base.tolist(),
        "additional_indices": additions.tolist(),
        "validation_indices": val.tolist(),
        "alphas": alphas,
        "policy": POLICY,
        "C_candidates": [1.0, 10.0, 100.0],
    }
    if weight_mode != "additive":
        identity.update(recipe="fixed-parent-class-mass-v1", weight_mode=weight_mode)
    record = directory / "protocol.json"
    if record.exists() and json.loads(record.read_text()) != identity:
        raise ValueError("Use a separate output directory for a changed protocol")
    save_json(identity, record)
    indices = np.concatenate([base, additions, val])
    cache = frozen_features(manifest, bundle, directory, indices, batch_size, features)
    raw = np.load(cache, mmap_mode="r")
    train = np.concatenate([base, additions])
    x = descriptor_features(
        torch.from_numpy(np.array(raw[train])), checkpoint["descriptor"]
    ).numpy()
    v = descriptor_features(
        torch.from_numpy(np.array(raw[val])), checkpoint["descriptor"]
    ).numpy()
    y = np.array([labels.index(rows[i]["label"]) for i in train])
    torch.set_num_threads(4)

    def fit(alpha, c):
        weights = additive_weights(rows, base, additions, alpha, weight_mode)
        used = weights > 0
        head = LogisticRegression(C=c, max_iter=1000, random_state=42)
        with threadpool_limits(limits=4):
            head.fit(x[used], y[used], sample_weight=weights[used])
            p = head.predict_proba(v).astype("float32")
        if not np.array_equal(head.classes_, np.arange(len(labels))):
            raise ValueError("All labels must be represented by the head")
        return p

    controls = []
    for c in identity["C_candidates"]:
        p = fit(0, c)
        metrics = cohort_metrics(rows, val, p, labels, len(parent))
        score = selection_score(
            {"plantvillage": metrics["plantvillage"], "field_all": metrics["old_field"]}
        )
        controls.append((score, c, p, metrics))
    _, c, before, reference = max(controls, key=lambda item: item[0])
    # The existing teacher is a second anchor: re-fitting its head must not erase gains.
    saved = np.load(Path(bundle).with_suffix(".probabilities.npy"))
    anchor_val = val[val < len(parent)]
    if not np.isfinite(saved[anchor_val]).all():
        raise ValueError("Missing original parent validation predictions")
    anchor = cohort_metrics(rows, anchor_val, saved[anchor_val], labels, len(parent))
    report = {
        "feature_cache": str(cache),
        "feature_cache_sha256": file_sha256(cache),
        "protocol": identity,
        "fixed_C": c,
        "control_C_scores": [{"C": c0, "score": score} for score, c0, _, _ in controls],
        "control": reference,
        "parent_anchor": anchor,
        "candidates": [],
        "test_evaluated": False,
        "limitations": "Development screening after model selection; confidence intervals are conditional on these photographs. No farm independence, label correctness, or deployment reliability established.",
    }
    probabilities = {}
    for alpha in alphas:
        p = before if alpha == 0 else fit(alpha, c)
        metrics = cohort_metrics(rows, val, p, labels, len(parent))
        candidate = {
            "alpha": alpha,
            "metrics": metrics,
            "against_control": selection_checks(metrics, reference),
            "against_saved_parent": selection_checks(metrics, anchor),
        }
        for cohort, mask in (
            (
                "old_field",
                np.array(
                    [
                        i < len(parent) and rows[i]["source"] != "plantvillage"
                        for i in val
                    ]
                ),
            ),
            ("new_collection", val >= len(parent)),
        ):
            truth = np.array([labels.index(rows[i]["label"]) for i in val[mask]])
            change = paired_accuracy_change(
                before[mask].argmax(1) == truth, p[mask].argmax(1) == truth
            )
            change["note"] = (
                "2000 paired development-group resamples, seed 2026; conditional on selected heads, not independent test evidence"
            )
            candidate[f"{cohort}_paired_change"] = change
        candidate["eligible"] = (
            alpha > 0
            and candidate["against_control"]["pass"]
            and candidate["against_saved_parent"]["pass"]
        )
        report["candidates"].append(candidate)
        probabilities[alpha] = p
        output = np.full((len(rows), len(labels)), np.nan, dtype="float32")
        output[val] = p
        np.save(directory / f"alpha-{alpha:g}.probabilities.npy", output)
        save_json(report, directory / "balance-study.json")
        print(
            json.dumps(
                {
                    "alpha": alpha,
                    "old_field_f1": metrics["old_field"]["macro_f1"],
                    "new_accuracy": metrics["new_collection"]["accuracy"],
                    "eligible": candidate["eligible"],
                }
            ),
            flush=True,
        )
    eligible = [r for r in report["candidates"] if r["eligible"]]
    chosen = (
        max(
            eligible,
            key=lambda r: np.mean(
                [
                    r["metrics"]["old_diseased"]["macro_f1"],
                    r["metrics"]["new_collection"]["macro_f1"],
                ]
            ),
        )
        if eligible
        else None
    )
    report["selected_alpha"] = chosen["alpha"] if chosen else None
    report["selection_rule"] = (
        "Require old-cohort checks against both matched control and saved parent, then maximize mean old-diseased and new-collection macro F1. Research candidate only."
    )
    diagnostic = chosen or max(
        report["candidates"], key=lambda r: r["metrics"]["new_collection"]["macro_f1"]
    )
    report["review_alpha"] = diagnostic["alpha"]
    report["review_cases"] = error_review(
        rows,
        val,
        before,
        probabilities[diagnostic["alpha"]],
        raw,
        train,
        labels,
        directory / "review",
    )
    report["candidate_promoted"] = False
    save_json(report, directory / "balance-study.json")
    save_json(
        {"stage": "complete", "selected_alpha": report["selected_alpha"]},
        directory / "progress.json",
    )
    return report
