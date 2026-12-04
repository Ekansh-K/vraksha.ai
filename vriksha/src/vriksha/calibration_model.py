"""Bind calibration to an automatic bundle or an explicit supplied-crop model."""

import hashlib
import json
from pathlib import Path

import numpy as np

from .catalog import CATALOG, CROPS
from .external import file_sha256
from .potato_adapter import potato_indices

RECIPE = "supplied-crop-calibration-model-v1"


def resolve_model(bundle, references, spec_path=None):
    """Check composite identities without loading images or fitting a model."""
    teacher_hash = file_sha256(bundle)
    if spec_path is None:
        return {
            "mode": "automatic",
            "model_sha256": teacher_hash,
            "artifact_inputs": {},
            "implementation_inputs": {},
        }
    spec_path = Path(spec_path)
    spec = json.loads(spec_path.read_text())
    from .tomato_policy import RECIPE as TOMATO_RECIPE, implementation_hashes

    if spec.get("recipe") == TOMATO_RECIPE:
        if spec.get("bundle_sha256") != teacher_hash:
            raise ValueError("Tomato specification differs from its DINOv3 bundle")
        runtime = implementation_hashes()
        return {
            "mode": TOMATO_RECIPE,
            "model_sha256": hashlib.sha256(json.dumps([teacher_hash, runtime], sort_keys=True).encode()).hexdigest(),
            "artifact_inputs": {str(spec_path.resolve()): file_sha256(spec_path)},
            "implementation_inputs": {str(Path(__file__).with_name(name).resolve()): digest for name, digest in runtime.items()},
        }
    if spec.get("recipe") != RECIPE or spec.get("teacher_sha256") != teacher_hash:
        raise ValueError("Research model specification differs from its teacher")
    artifacts = spec["artifact_inputs"]
    head = str(Path(spec["head"]).resolve())
    training = str(Path(spec["head_training_manifest"]).resolve())
    if not {head, training} <= set(artifacts):
        raise ValueError("Bind the research head and its training manifest")
    reference_hashes = {file_sha256(p) for p in references}
    if artifacts[training] not in reference_hashes:
        raise ValueError(
            "Include the research head's training manifest among references"
        )
    required_code = {
        str(Path(__file__).resolve()),
        *[
            str(Path(__file__).with_name(name).resolve())
            for name in [
                "models.py",
                "crop_conditioning.py",
                "catalog.py",
                "potato_adapter.py",
            ]
        ],
    }
    if set(spec["implementation_inputs"]) != required_code:
        raise ValueError("Bind the complete supplied-crop inference implementation")
    for path, digest in {**artifacts, **spec["implementation_inputs"]}.items():
        if file_sha256(path) != digest:
            raise ValueError("Pinned research model artifact or implementation changed")
    return {
        **spec,
        "mode": "supplied_crop",
        "model_sha256": file_sha256(spec_path),
        "artifact_inputs": {
            **artifacts,
            str(spec_path.resolve()): file_sha256(spec_path),
        },
    }


def observed_crops(rows, mode):
    """Never derive a crop hint from a reference label, filename or prediction."""
    hints = []
    for row in rows:
        origin, crop = row["crop_input_origin"], row.get("supplied_crop", "")
        if origin == "not_used" and not crop:
            hints.append(None)
        elif mode != "automatic" and origin == "observed_user" and crop in CROPS:
            hints.append(crop)
        else:
            raise ValueError(
                "Require recorded observed_user crop inputs or not_used with no hint"
            )
    return hints


def head_arrays(model, teacher_hash, labels, weight, bias):
    """Validate the saved correction against the exact retained teacher head."""
    with np.load(model["head"], allow_pickle=False) as head:
        if (
            str(head["recipe"]) != "supplied-crop-diagnostic-v1"
            or str(head["teacher_sha256"]) != teacher_hash
            or head["labels"].tolist() != labels
            or not np.array_equal(head["weight"], weight)
            or not np.array_equal(head["bias"], bias)
        ):
            raise ValueError("Research head does not match the frozen teacher")
        residual = head["residual"].astype(np.float64)
    potato_indices(labels)
    if residual.shape != (3, weight.shape[1] + 1) or not all(
        np.isfinite(a).all() for a in [weight, bias, residual]
    ):
        raise ValueError("Invalid supplied-crop classifier weights")
    return residual


def supplied_logits(features, weight, bias, residual, labels, crops):
    """Return raw crop-conditioned logits, retaining -inf for excluded classes.

    Missing hints retain the joint teacher. A wrong hint remains wrong; do not
    substitute the known crop or use reference labels to repair it.
    """
    x = np.asarray(features, dtype=np.float64)
    w, b, delta = [np.asarray(a, dtype=np.float64) for a in [weight, bias, residual]]
    indices = potato_indices(labels)
    if (
        x.ndim != 2
        or w.shape != (len(labels), x.shape[1])
        or b.shape != (len(labels),)
        or delta.shape != (3, x.shape[1] + 1)
        or len(crops) != len(x)
        or any(c is not None and c not in CROPS for c in crops)
        or any(label not in CATALOG for label in labels)
        or not all(np.isfinite(a).all() for a in [x, w, b, delta])
    ):
        raise ValueError("Invalid supplied-crop logit inputs")
    scores = x @ w.T + b
    for i, crop in enumerate(crops):
        if crop is None:
            continue
        allowed = np.array([CATALOG[label]["crop"] == crop for label in labels])
        if not allowed.any():
            raise ValueError("Supplied crop has no classifier conditions")
        if crop == "potato":
            scores[i, indices] += x[i] @ delta[:, :-1].T + delta[:, -1]
        scores[i, ~allowed] = -np.inf
    return scores
