"""Matched frozen-encoder probes on the original training pool and development data."""

import fcntl
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
from torch.utils.data import DataLoader

from .adaptation import save_json
from .balancing import cohort_metrics, fixed_groups, selection_checks
from .data import check_manifest, manifest_digest, read_manifest
from .external import file_sha256
from .models import DINO_MODEL, DINO_REVISION, encode_images
from .representation import source_class_weights
from .retention_audit import compare_predictions, verify_prediction_cache
from .training import Images, choose_threshold, summarize

SPECS = {
    "small": {"model": DINO_MODEL, "revision": DINO_REVISION, "width": 384},
    "base": {
        "model": "facebook/dinov2-base",
        "revision": "f9e44c814b77203eaa57a6bdbbd535f21ede1415",
        "width": 768,
    },
}


class FrozenDino(torch.nn.Module):
    def __init__(self, network):
        super().__init__()
        self.network = network
        self.requires_grad_(False)

    def forward(self, images):
        tokens = self.network(pixel_values=images).last_hidden_state
        return torch.cat([tokens[:, 0], tokens[:, 1:].mean(1)], dim=1)


def load_encoder(name):
    from transformers import Dinov2Model

    spec = SPECS[name]
    return FrozenDino(
        Dinov2Model.from_pretrained(
            spec["model"], revision=spec["revision"], use_safetensors=True
        )
    )


def normalized_features(values):
    """Give CLS and mean-patch blocks equal weight at either encoder width."""
    values = torch.as_tensor(np.asarray(values, dtype="float32"))
    if values.ndim != 2 or values.shape[1] % 2 or not torch.isfinite(values).all():
        raise ValueError("Use complete CLS-plus-patch feature rows")
    left, right = values.chunk(2, dim=1)
    return torch.cat(
        [
            torch.nn.functional.normalize(left, dim=1),
            torch.nn.functional.normalize(right, dim=1),
        ],
        dim=1,
    ).numpy() / np.sqrt(2)


def encoder_fingerprint(model):
    digest = hashlib.sha256()
    for key, value in model.state_dict().items():
        digest.update(key.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def feature_store(
    rows,
    indices,
    model,
    width,
    config,
    path,
    identity,
    batch_size,
    progress,
    legacy=None,
):
    if any(
        rows[i]["split"] not in {"train", "val"} or rows[i]["source"] == "plantwild_v2"
        for i in indices
    ):
        raise ValueError("Only declared development rows may be encoded")
    path = Path(path)
    metadata = path.with_suffix(".json")
    cache_identity = {"protocol": identity, "indices": indices.tolist(), "width": width}
    if path.exists():
        if json.loads(metadata.read_text()) != cache_identity:
            raise ValueError("Frozen feature identity changed")
        values = np.load(path, mmap_mode="r+")
        if values.shape != (len(rows), 2 * width):
            raise ValueError("Frozen feature dimensions changed")
    else:
        values = np.lib.format.open_memmap(
            path, mode="w+", dtype="float32", shape=(len(rows), 2 * width)
        )
        values[:] = np.nan
        if legacy is not None:
            old_indices, old_values = legacy
            if (
                not set(old_indices) <= set(indices)
                or old_values.shape != (len(old_indices), 2 * width)
                or not np.isfinite(old_values).all()
            ):
                raise ValueError(
                    "Legacy cache does not match development indices or width"
                )
            values[old_indices] = old_values
        values.flush()
        save_json(cache_identity, metadata)
    excluded = np.ones(len(rows), dtype=bool)
    excluded[indices] = False
    if not np.isnan(values[excluded]).all():
        raise ValueError("Unselected feature rows must remain missing")
    missing = [int(i) for i in indices if not np.isfinite(values[i]).all()]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.eval().to(device)
    started, offset = time.monotonic(), 0
    progress(
        "extracting_features",
        completed=len(indices) - len(missing),
        remaining=len(missing),
        newly_encoded=0,
    )
    with torch.inference_mode():
        loader = DataLoader(
            Images([rows[i] for i in missing], config),
            batch_size=batch_size,
            num_workers=4,
        )
        for images in loader:
            result = encode_images(model, images.to(device)).cpu().numpy()
            if result.shape[1] != 2 * width or not np.isfinite(result).all():
                raise ValueError("Invalid encoder feature output")
            values[missing[offset : offset + len(result)]] = result
            offset += len(result)
            values.flush()
            if offset % (batch_size * 25) == 0 or offset == len(missing):
                progress(
                    "extracting_features",
                    completed=len(indices) - len(missing) + offset,
                    remaining=len(missing) - offset,
                    newly_encoded=offset,
                    elapsed_seconds=time.monotonic() - started,
                )
    return values


def legacy_small_features(cache, bundle, parent, config):
    saved = torch.load(bundle, map_location="cpu", weights_only=True)
    with np.load(cache) as source:
        identity = json.loads(source["identity"].item())
        raw = source["features"].copy()
    if (
        saved["training"]["run"]["blocks"] != 0
        or saved["preprocess"] != config
        or saved["training_manifest"] != manifest_digest(parent)
        or identity["manifest"] != manifest_digest(parent)
        or identity["preprocess"] != config
        or identity["initialization_sha256"]
        != saved["training"]["run"]["initialization_sha256"]
    ):
        raise ValueError("Use the verified parent-only frozen-small cache")
    return np.asarray(identity["indices"], dtype=int), raw


def frozen_encoder_probe(
    manifest,
    parent_manifest,
    teacher,
    teacher_predictions,
    directory,
    *,
    batch_size=2,
    legacy_cache=None,
    legacy_bundle=None,
    protected_manifests=(),
):
    check_manifest(manifest)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "probe.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError("Preserve the active frozen-encoder probe") from None
        try:
            return _probe(
                manifest,
                parent_manifest,
                teacher,
                teacher_predictions,
                directory,
                batch_size,
                legacy_cache,
                legacy_bundle,
                protected_manifests,
            )
        except Exception as error:
            save_json(
                {
                    "pid": os.getpid(),
                    "updated_unix": time.time(),
                    "stage": "failed",
                    "error": str(error),
                },
                directory / "progress.json",
            )
            raise


def _probe(
    manifest,
    parent_manifest,
    teacher,
    teacher_predictions,
    directory,
    batch_size,
    legacy_cache,
    legacy_bundle,
    protected_manifests,
):
    if batch_size < 1 or (legacy_cache is None) != (legacy_bundle is None):
        raise ValueError(
            "Use a positive batch size and both legacy cache inputs together"
        )
    rows, parent = read_manifest(manifest), read_manifest(parent_manifest)
    saved = torch.load(teacher, map_location="cpu", weights_only=True)
    if saved["training_manifest"] != manifest_digest(parent_manifest):
        raise ValueError("Teacher must match the original parent manifest")
    labels, config = saved["labels"], saved["preprocess"]
    train, _, val = fixed_groups(parent, rows, labels, 500)
    indices = np.concatenate([train, val])
    metadata_path = Path(teacher_predictions).with_suffix("").with_suffix(".json")
    metadata = json.loads(metadata_path.read_text())
    if (
        metadata["optimizer_updates"] != 0
        or metadata["run"]["initialization_sha256"] != file_sha256(teacher)
        or metadata["run"]["manifest"] != manifest_digest(manifest)
        or metadata["probabilities_sha256"] != file_sha256(teacher_predictions)
        or metadata["validation_indices"] != val.tolist()
    ):
        raise ValueError(
            "Use verified epoch-zero teacher predictions on the same validation groups"
        )
    teacher_values = verify_prediction_cache(teacher_predictions, rows, val, labels)
    anchor = cohort_metrics(
        rows,
        val[val < len(parent)],
        teacher_values[val[val < len(parent)]],
        labels,
        len(parent),
    )
    identity = {
        "recipe": "matched-frozen-encoder-probe-v1",
        "manifest": manifest_digest(manifest),
        "parent": manifest_digest(parent_manifest),
        "teacher_sha256": file_sha256(teacher),
        "teacher_predictions_sha256": file_sha256(teacher_predictions),
        "specs": SPECS,
        "preprocess": config,
        "train_indices": train.tolist(),
        "validation_indices": val.tolist(),
        "head": {
            "C": 10.0,
            "max_iter": 1000,
            "seed": 42,
            "weights": "class-source-balanced",
        },
        "batch_size": batch_size,
        "encoder_training": False,
        "additional_training_groups": 0,
        "legacy_cache_sha256": file_sha256(legacy_cache) if legacy_cache else None,
        "legacy_bundle_sha256": file_sha256(legacy_bundle) if legacy_bundle else None,
        "protected": {
            str(Path(path).resolve()): manifest_digest(path)
            for path in protected_manifests
        },
        "code": {
            name: file_sha256(Path(__file__).with_name(name))
            for name in [
                "encoder_probe.py",
                "models.py",
                "representation.py",
                "training.py",
                "balancing.py",
                "retention_audit.py",
            ]
        },
    }
    protocol = directory / "protocol.json"
    if protocol.exists() and json.loads(protocol.read_text()) != identity:
        raise ValueError("Probe inputs or code changed; use an explicitly new study")
    save_json(identity, protocol)
    report_path = directory / "probe.json"
    if report_path.exists():
        finished = json.loads(report_path.read_text())
        if finished.get("state") == "complete":
            for name, result in finished["models"].items():
                for suffix, key in [
                    ("probabilities.npy", "predictions_sha256"),
                    ("features.npy", "features_sha256"),
                    ("head.npz", "head_sha256"),
                ]:
                    if file_sha256(directory / f"{name}.{suffix}") != result[key]:
                        raise ValueError("Completed probe artifacts changed")
            return finished
    report = {
        "protocol": identity,
        "state": "running",
        "models": {},
        "candidate_promoted": False,
        "external_evaluated": False,
        "limitation": "One fixed deterministic linear probe on adaptively inspected development cohorts. No encoder gradients, protected images, additional training source, or new regional trial. Model size is not a guarantee of better field recognition.",
    }

    def progress(stage, **values):
        save_json(
            {
                "pid": os.getpid(),
                "updated_unix": time.time(),
                "stage": stage,
                "encoder": name,
                **values,
            },
            directory / "progress.json",
        )

    truth = np.asarray([labels.index(row["label"]) for row in rows])
    weights = source_class_weights(rows, train)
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
    for name, spec in SPECS.items():
        progress("loading_encoder")
        model = load_encoder(name).eval().requires_grad_(False)
        before_hash = encoder_fingerprint(model)
        legacy = (
            legacy_small_features(legacy_cache, legacy_bundle, parent_manifest, config)
            if name == "small" and legacy_cache
            else None
        )
        raw = feature_store(
            rows,
            indices,
            model,
            spec["width"],
            config,
            directory / f"{name}.features.npy",
            identity,
            batch_size,
            progress,
            legacy,
        )
        progress("fitting_head", training_groups=len(train), validation_groups=len(val))
        x, v = normalized_features(raw[train]), normalized_features(raw[val])
        with threadpool_limits(limits=4):
            head = LogisticRegression(C=10.0, max_iter=1000, random_state=42).fit(
                x, truth[train], sample_weight=weights
            )
            expected = head.predict_proba(v)
        if not np.array_equal(head.classes_, np.arange(len(labels))):
            raise ValueError("Every condition needs a training group")
        coef, intercept = (
            head.coef_.astype("float32"),
            head.intercept_.astype("float32"),
        )
        logits = v @ coef.T + intercept
        logits -= logits.max(1, keepdims=True)
        values = np.exp(logits)
        values /= values.sum(1, keepdims=True)
        delta = float(np.abs(expected - values).max())
        if not np.isfinite(values).all() or delta > 1e-4:
            raise ValueError("Exported head prediction mismatch")
        predictions = np.full((len(rows), len(labels)), np.nan, dtype="float32")
        predictions[val] = values
        np.save(directory / f"{name}.probabilities.npy", predictions)
        np.savez(
            directory / f"{name}.head.npz",
            coef=coef,
            intercept=intercept,
            labels=np.asarray(labels),
        )
        progress("verifying_real_images")
        sample, seen = [], set()
        for i in val:
            key = rows[i]["label"], i >= len(parent)
            if key not in seen:
                seen.add(key)
                sample.append(int(i))
        sample = np.asarray(sample)
        model.to("cpu")
        with torch.inference_mode():
            actual_features = []
            for images in DataLoader(
                Images([rows[i] for i in sample], config),
                batch_size=batch_size,
                num_workers=4,
            ):
                actual_features.append(encode_images(model, images).numpy())
        actual_features = normalized_features(np.concatenate(actual_features))
        feature_delta = float(
            np.abs(actual_features - normalized_features(raw[sample])).max()
        )
        actual_logits = actual_features @ coef.T + intercept
        actual_logits -= actual_logits.max(1, keepdims=True)
        actual = np.exp(actual_logits)
        actual /= actual.sum(1, keepdims=True)
        real_delta = float(np.abs(actual - predictions[sample]).max())
        if (
            max(feature_delta, real_delta) > 1e-4
            or encoder_fingerprint(model) != before_hash
            or any(p.grad is not None for p in model.parameters())
        ):
            raise ValueError("Frozen weights or real-image prediction parity failed")
        cohorts = cohort_metrics(rows, val, values, labels, len(parent))
        comparisons = {}
        for cohort, selected in masks.items():
            if not selected:
                continue
            cohorts[cohort] = summarize(
                predictions[selected], truth[selected], labels, 1.01
            )
            comparisons[cohort] = {
                "against_teacher": compare_predictions(
                    rows, selected, teacher_values, predictions, labels
                )
            }
            if name == "base":
                small = np.load(directory / "small.probabilities.npy", mmap_mode="r")
                comparisons[cohort]["against_frozen_small"] = compare_predictions(
                    rows, selected, small, predictions, labels
                )
        threshold, acceptance = choose_threshold(
            values, truth[val], domains=[rows[i]["source"] for i in val]
        )
        report["models"][name] = {
            "spec": spec,
            "cohorts": cohorts,
            "comparisons": comparisons,
            "parent_checks": selection_checks(cohorts, anchor),
            "threshold": threshold,
            "threshold_selection": acceptance,
            "frozen_encoder_sha256": before_hash,
            "head_export_max_difference": delta,
            "real_image_parity": {
                "images": len(sample),
                "feature_max_difference": feature_delta,
                "probability_max_difference": real_delta,
                "pass": True,
            },
            "features_sha256": file_sha256(directory / f"{name}.features.npy"),
            "head_sha256": file_sha256(directory / f"{name}.head.npz"),
            "predictions_sha256": file_sha256(directory / f"{name}.probabilities.npy"),
        }
        save_json(report, report_path)
        del model, raw, x, v
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    report["state"] = "complete"
    if (
        manifest_digest(manifest) != identity["manifest"]
        or manifest_digest(parent_manifest) != identity["parent"]
        or file_sha256(teacher) != identity["teacher_sha256"]
        or any(
            manifest_digest(path) != digest
            for path, digest in identity["protected"].items()
        )
    ):
        raise ValueError(
            "Parent, teacher or protected manifest changed during the probe"
        )
    save_json(report, report_path)
    progress("complete", candidate_promoted=False)
    return report
