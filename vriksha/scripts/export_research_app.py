"""Fit, freeze, and replay the private app's four published research recipes."""

import argparse
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import torch
from threadpoolctl import threadpool_limits
from transformers import Dinov2Model

from run_collection_transfer import fit_logistic, source_basis
from run_field_source_addition import encode, scan, screen
from run_selected_crop_study import crop_scores
from run_tomato_dinov2_large import CONFIG_SHA256, LARGE_SHA256, encode as encode_leaves
from run_tomato_full_catalog import CATALOG_LABELS
from run_tomato_siglip2 import prepare_matched_study
from run_transfer_refinement import load_features, marginal_weights
from vriksha.adaptation import save_json
from vriksha.catalog import CATALOG
from vriksha.data import check_manifest, read_manifest
from vriksha.external import file_sha256
from vriksha.representation import source_class_weights
from vriksha.research import ENCODER_REVISIONS, PREPROCESS, RESEARCH_LABELS, RICE_LABELS, FrozenHead


BASE_SHA256 = "d73036b56966966d07975d696bde331762f37297e2f095de8cea0040c3aa0841"
BASE_CONFIG_SHA256 = "f7ff4cfa73d2f70647dbf6950541ad25d73082d54c2e7e9bded160c7656b2a70"


def linear(estimator, order=None):
    order = np.arange(len(estimator.classes_)) if order is None else order
    return {"weights": estimator.coef_[order].tolist(), "bias": estimator.intercept_[order].tolist()}


def provenance(rows):
    return [{key: row[key] for key in ("source", "group", "label", "file_sha256", "reference_box") if key in row}
            for row in rows]


def verify(crop, data, values, expected, rows):
    replay = FrozenHead(crop, data, values.shape[1]).scores(values)
    np.testing.assert_allclose(replay, expected, atol=1e-7, rtol=1e-6)
    labels = data["labels"]
    outputs = [labels[i] for i in replay.argmax(axis=1)]
    assert np.array_equal(replay.argmax(axis=1), expected.argmax(axis=1))
    checks = [{**record, "prediction": output} for record, output in zip(provenance(rows), outputs, strict=True)]
    return {"cases": len(checks), "predictions": checks, "maximum_score_difference": float(abs(replay - expected).max())}


def tomato(args, device):
    _, rows, folds = prepare_matched_study(args)
    train, test = ([rows[i] for i in indices] for indices in folds["taiwan"])
    print(f"Tomato: encode {len(train)} fitting leaves and {len(test)} Taiwan development leaves", flush=True)
    model = Dinov2Model.from_pretrained(args.checkpoint, local_files_only=True, use_safetensors=True)
    cache, _, _ = encode_leaves(train + test, {"large": model}, device)
    del model
    features = cache["large_balanced"]
    labels = sorted(RESEARCH_LABELS["tomato"])
    y = [CATALOG_LABELS.index(row["label"]) for row in train]
    head = fit_logistic(features[:len(train)], y, source_class_weights(train, range(len(train))))
    order = [CATALOG_LABELS.index(label) for label in labels]
    validation = features[len(train):]
    expected = head.predict_proba(validation)[:, order]
    data = {"labels": labels, "linear": linear(head, order)}
    replay = verify("tomato", data, validation, expected, test)
    replay["correct"] = sum(row["prediction"] == row["label"] for row in replay["predictions"])
    return data, train, replay


def pooled(args, rows):
    labels = sorted(CATALOG)
    crops = np.asarray([CATALOG[label]["crop"] for label in labels])
    concepts = np.asarray([0 if label.endswith("___healthy") else 1 if label.endswith("___Bacterial_spot") else 2
                           for label in labels])
    values, _ = load_features(args.manifest, args.features, True, len(rows))
    train_positions = [i for i, row in enumerate(rows) if row["split"] == "train"]
    train = [rows[i] for i in train_positions]
    truth = np.asarray([labels.index(row["label"]) for row in train])
    x = values[train_positions]
    weights = source_class_weights(train, range(len(train)))
    basis = source_basis(x, truth, np.asarray([row["source"] for row in train]))
    adjusted = x - .75 * (x @ basis.T) @ basis
    marginal = fit_logistic(adjusted, concepts[truth], marginal_weights(concepts[truth], weights))
    heads, reports = {}, {}
    for crop in ("potato", "maize"):
        positions = [i for i, row in enumerate(rows) if row["split"] == "val" and row["crop"] == crop][:64]
        raw = values[positions]
        validation = raw - .75 * (raw @ basis.T) @ basis
        use = crops[truth] == crop
        local_weights = weights[use]
        head = fit_logistic(adjusted[use], truth[use], local_weights / local_weights.mean())
        data = {"labels": [labels[i] for i in head.classes_], "linear": linear(head),
                "source_basis": basis.tolist(), "marginal": linear(marginal)}
        expected = crop_scores(adjusted, truth, validation, weights, crops, concepts)[1][crop][1]
        heads[crop] = data
        reports[crop] = verify(crop, data, raw, expected, [rows[i] for i in positions])
    return heads, train, reports


def rice(args, references, device):
    inputs = [json.loads(path.read_bytes()) for path in (args.ricey, args.rice_iot, args.riceleaf)]
    sources = [{row["source"] for row in records} for records in inputs]
    if any(len(source) != 1 for source in sources) or len(set.union(*sources)) != 3:
        raise ValueError("Use the three distinct rice study sources")
    with ThreadPoolExecutor(6) as pool:
        scanned = list(pool.map(scan, [row for records in inputs for row in records]))
    rows, _ = screen(references, scanned, [*RICE_LABELS, "leaf_scald", "narrow_brown_spot"])
    base, holdout, addition = ([row for row in rows if row["source"] in source] for source in sources)
    train = base + addition
    labels = sorted(RICE_LABELS)
    # Retain the IoT release for overlap checking and development replay only.
    test = [row for row in holdout if row["label"] in labels]
    values, _ = encode(train + test, device)
    weights = source_class_weights(train, range(len(train)))
    weights *= len(base) / weights.sum()
    head = fit_logistic(values[:len(train)], [labels.index(row["label"]) for row in train], weights)
    data = {"labels": [f"rice___{label}" for label in labels], "linear": linear(head)}
    validation = values[len(train):]
    replay = verify("rice", data, validation, head.predict_proba(validation), test)
    replay["correct"] = sum(row["prediction"] == f"rice___{row['label']}" for row in replay["predictions"])
    return data, train, replay


def run(args):
    check_manifest(args.manifest, development_only=True)
    if (file_sha256(args.checkpoint / "model.safetensors") != LARGE_SHA256
            or file_sha256(args.checkpoint / "config.json") != CONFIG_SHA256
            or args.base_checkpoint.name != ENCODER_REVISIONS["base"]
            or file_sha256(args.base_checkpoint / "model.safetensors") != BASE_SHA256
            or file_sha256(args.base_checkpoint / "config.json") != BASE_CONFIG_SHA256):
        raise ValueError("Use the pinned DINOv2 checkpoints")
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    rows = read_manifest(args.manifest)
    refs = rows + [row for path in args.reference for row in read_manifest(path)]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    with threadpool_limits(limits=4):
        tomato_head, tomato_train, tomato_report = tomato(args, device)
        print("Fitting potato and maize from the verified Base cache", flush=True)
        pooled_heads, pooled_train, pooled_reports = pooled(args, rows)
        print("Fitting the two-source rice head", flush=True)
        rice_head, rice_train, rice_report = rice(args, refs, device)
    with TemporaryDirectory(dir=args.output.parent, prefix="research-export-") as temporary:
        package = Path(temporary) / "models"
        package.mkdir()
        encoders = {}
        for name, source in (("base", args.base_checkpoint), ("large", args.checkpoint)):
            (package / name).mkdir()
            encoders[name] = {"revision": ENCODER_REVISIONS[name], "preprocess": PREPROCESS[name]}
            for filename in ("config.json", "model.safetensors"):
                copyfile(source / filename, package / name / filename)
                encoders[name][filename] = file_sha256(package / name / filename)
        inputs = [getattr(args, key) for key in ("manifest", "features", "nazirpur", "boxes", "baseline", "taiwan_archive",
                                                 "previous", "ricey", "rice_iot", "riceleaf")] + args.reference
        training = {"inputs_sha256": {str(path): file_sha256(path) for path in inputs}, "fit_device": device,
                    "groups": {"tomato": provenance(tomato_train), "pooled": provenance(pooled_train),
                               "rice": provenance(rice_train)}}
        save_json(training, package / "training.json")
        bundle = {"schema": 1, "training_sha256": file_sha256(package / "training.json"), "encoders": encoders,
                  "heads": {"tomato": tomato_head, **pooled_heads, "rice": rice_head}}
        save_json(bundle, package / "models.json")
        save_json({"manifest_sha256": file_sha256(package / "models.json"),
                   "replay": {"tomato": tomato_report, **pooled_reports, "rice": rice_report},
                   "training_counts": {group: dict(Counter(row["label"] for row in records))
                                       for group, records in training["groups"].items()}},
                  package / "verification.json")
        package.rename(args.output)
    print(f"Model manifest SHA-256: {file_sha256(args.output / 'models.json')}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "features", "nazirpur", "boxes", "baseline", "taiwan", "taiwan-archive", "previous",
                 "checkpoint", "base-checkpoint", "ricey", "rice-iot", "riceleaf", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--reference", type=Path, nargs="+", required=True)
    torch.set_num_threads(2)
    run(parser.parse_args())
