"""Blinded target-leaf annotation and paired development-only view diagnostics."""

import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

from .adaptation import save_json
from .data import check_manifest, manifest_digest, read_manifest
from .external import file_sha256
from .models import Predictor, leaf_candidate, transform
from .retention_audit import compare_predictions
from .training import partition, summarize


def select_cases(rows, labels, per_class=4, seed=2026):
    if per_class < 1 or seed < 0:
        raise ValueError("Use a positive class count and nonnegative seed")
    sources = {r["source"] for r in rows} - {"plantvillage", "plantwild_v2"}
    indices = partition(rows, "val", sources)
    rng = np.random.default_rng(seed)
    selected = []
    for label in labels:
        pools = [
            list(
                rng.permutation(
                    [
                        int(i)
                        for i in indices
                        if rows[i]["label"] == label and rows[i]["source"] == source
                    ]
                )
            )
            for source in sorted(sources)
        ]
        interleaved = [
            pool[k]
            for k in range(max(map(len, pools), default=0))
            for pool in pools
            if k < len(pool)
        ]
        selected.extend(interleaved[:per_class])
    rng.shuffle(selected)
    return selected


def checked_box(box):
    if (
        not isinstance(box, list)
        or len(box) != 4
        or any(isinstance(v, bool) for v in box)
    ):
        raise ValueError("Use four normalized box coordinates")
    values = np.asarray(box, dtype=float)
    if (
        not np.isfinite(values).all()
        or values.min() < 0
        or values.max() > 1
        or not (values[0] < values[2] and values[1] < values[3])
    ):
        raise ValueError("Box must have positive area inside the photograph")
    return values


def target_crop(image, box, margin=0.1):
    if not np.isfinite(margin) or margin < 0:
        raise ValueError("Use a finite nonnegative crop margin")
    x0, y0, x1, y1 = checked_box(box)
    dx, dy = (x1 - x0) * margin, (y1 - y0) * margin
    left, top = int(max(0, x0 - dx) * image.width), int(max(0, y0 - dy) * image.height)
    right, bottom = (
        int(np.ceil(min(1, x1 + dx) * image.width)),
        int(np.ceil(min(1, y1 + dy) * image.height)),
    )
    return image.crop((left, top, right, bottom))


def prepare_leaf_diagnostic(manifest, bundle, output, per_class=4, seed=2026):
    check_manifest(manifest)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    rows = read_manifest(manifest)
    saved = torch.load(bundle, map_location="cpu", weights_only=True)
    identity = {
        "manifest": manifest_digest(manifest),
        "bundle_sha256": file_sha256(bundle),
        "per_class": per_class,
        "seed": seed,
        "sampling": "class-and-source-balanced-validation-v1",
    }
    path = output / "sample.json"
    if path.exists():
        plan = json.loads(path.read_text())
        if plan["identity"] != identity:
            raise ValueError(
                "Leaf diagnostic inputs changed; preserve the existing annotation study"
            )
        if any(
            file_sha256(output / "images" / f"{case['case_id']}.jpg")
            != case["display_sha256"]
            for case in plan["cases"]
        ):
            raise ValueError("A blinded display photograph changed")
        return plan
    indices = select_cases(rows, saved["labels"], per_class, seed)
    if not indices:
        raise ValueError("No field development validation photographs")
    images = output / "images"
    images.mkdir(exist_ok=True)
    cases = []
    for number, index in enumerate(indices, 1):
        case_id = f"case-{number:03d}"
        row = rows[index]
        with Image.open(row["path"]) as raw:
            image = ImageOps.exif_transpose(raw).convert("RGB")
            image.save(images / f"{case_id}.jpg", quality=95)
        cases.append(
            {
                "case_id": case_id,
                "index": int(index),
                "group": row["group"],
                "original_file_sha256": file_sha256(row["path"]),
                "display_sha256": file_sha256(images / f"{case_id}.jpg"),
            }
        )
    plan = {
        "identity": identity,
        "cases": cases,
        "labels_visible_in_ui": False,
        "predictions_used_for_sampling": False,
        "role": "Blinded target-leaf diagnostic on development validation only",
        "annotation_instructions": "Mark the single intended leaf including discolored tissue. Mark ambiguous when the intended leaf cannot be identified from the photograph alone. Do not open sample.json, labels, or model predictions while annotating.",
    }
    template = [
        {"case_id": c["case_id"], "status": "pending", "box": None, "notes": ""}
        for c in cases
    ]
    save_json(template, output / "annotations-template.json")
    page = (Path(__file__).with_name("leaf_annotation.html")).read_text()
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:16]
    page = page.replace("__CASES__", json.dumps(template)).replace("__STUDY__", key)
    (output / "annotate.html").write_text(page)
    save_json(plan, path)
    save_json(
        {
            "stage": "awaiting_blinded_annotations",
            "cases": len(cases),
            "automatic_boxes_used": False,
        },
        output / "progress.json",
    )
    return plan


def read_annotations(cases, path):
    records = json.loads(Path(path).read_text())
    if not isinstance(records, list) or any(not isinstance(r, dict) for r in records):
        raise ValueError("Use the annotation page's JSON export")
    if any(not {"case_id", "status", "box"} <= set(record) for record in records):
        raise ValueError("Each annotation needs its case ID, status, and box")
    by_id = {r["case_id"]: r for r in records}
    if len(by_id) != len(records) or set(by_id) != {c["case_id"] for c in cases}:
        raise ValueError("Annotations must contain each sampled case exactly once")
    for record in records:
        if record["status"] not in {"boxed", "ambiguous", "no_target"}:
            raise ValueError(
                "Finish every case before evaluating; do not select only easy cases"
            )
        if record["status"] == "boxed":
            checked_box(record["box"])
        elif record.get("box") is not None:
            raise ValueError("Excluded cases must not carry a target box")
    return by_id


def load_leaf_study(manifest, bundle, directory, annotations):
    """Verify every frozen case before any study model inference."""
    directory = Path(directory)
    plan = json.loads((directory / "sample.json").read_text())
    if plan["identity"]["manifest"] != manifest_digest(manifest) or plan["identity"][
        "bundle_sha256"
    ] != file_sha256(bundle):
        raise ValueError("Leaf study data or classifier changed")
    marked = read_annotations(plan["cases"], annotations)
    rows = read_manifest(manifest)
    indices = [
        c["index"] for c in plan["cases"] if marked[c["case_id"]]["status"] == "boxed"
    ]
    if not indices:
        raise ValueError("No unambiguous annotated target leaves to evaluate")
    for case in plan["cases"]:
        index = case["index"]
        row = rows[index]
        if (
            row["split"] != "val"
            or row["source"] in {"plantvillage", "plantwild_v2"}
            or row["group"] != case["group"]
        ):
            raise ValueError(
                "The diagnostic may read only its frozen field validation groups"
            )
        if file_sha256(row["path"]) != case["original_file_sha256"]:
            raise ValueError("An annotated source photograph changed")
        if (
            file_sha256(directory / "images" / f"{case['case_id']}.jpg")
            != case["display_sha256"]
        ):
            raise ValueError("A blinded display photograph changed")
    if len({c["group"] for c in plan["cases"]}) != len(plan["cases"]):
        raise ValueError("Leaf comparisons require distinct development groups")
    return plan, marked, rows, indices


@torch.inference_mode()
def evaluate_leaf_diagnostic(manifest, bundle, directory, annotations):
    directory = Path(directory)
    plan, marked, rows, indices = load_leaf_study(
        manifest, bundle, directory, annotations
    )
    # CPU inference avoids competing with the pinned local training campaign.
    torch.set_num_threads(2)
    predictor = Predictor(bundle)
    saved = torch.load(bundle, map_location="cpu", weights_only=True)
    full = transform({**saved["preprocess"], "views": "full"})
    modes = [
        "whole_image", "green_leaf", "current_full_leaf", "manual_leaf", "full_manual"
    ]
    probabilities = {
        name: np.full((len(rows), len(predictor.labels)), np.nan, dtype="float32")
        for name in modes
    }
    for case in plan["cases"]:
        index = case["index"]
        row = rows[index]
        record = marked[case["case_id"]]
        if record["status"] != "boxed":
            continue
        with Image.open(row["path"]) as raw:
            image = ImageOps.exif_transpose(raw).convert("RGB")
        whole, green, manual = (
            full(image),
            full(leaf_candidate(image)),
            full(target_crop(image, record["box"])),
        )
        tensors = [
            whole,
            green,
            torch.stack([whole, green]),
            manual,
            torch.stack([whole, manual]),
        ]
        for mode, tensor in zip(modes, tensors):
            probabilities[mode][index] = (
                predictor.model(tensor.unsqueeze(0)).softmax(1)[0].numpy()
            )
    truth = np.array([predictor.labels.index(rows[i]["label"]) for i in indices])
    report = {
        "identity": plan["identity"],
        "annotations_sha256": file_sha256(annotations),
        "sampled_cases": len(plan["cases"]),
        "evaluated_cases": len(indices),
        "annotation_statuses": dict(Counter(r["status"] for r in marked.values())),
        "annotation_reviewers": sorted(
            {r.get("reviewer", "unspecified") for r in marked.values()}
        ),
        "crop_margin_fraction": 0.1,
        "manual_boxes_are_deployable": False,
        "class_support": dict(Counter(rows[i]["label"] for i in indices)),
        "modes": {},
        "limitation": "Conditional on target-identifiable development photographs; manually marked boxes are a localization diagnostic, not automatic field performance. Margin and modes fixed before inspection.",
    }
    for name, values in probabilities.items():
        np.save(directory / f"{name}.probabilities.npy", values)
        report["modes"][name] = {
            "metrics": summarize(values[indices], truth, predictor.labels, 1.01),
            "paired_against_current": compare_predictions(
                rows,
                indices,
                probabilities["current_full_leaf"],
                values,
                predictor.labels,
            ),
        }
    save_json(report, directory / "results.json")
    save_json(
        {
            "stage": "complete",
            "evaluated_cases": len(indices),
            "candidate_promoted": False,
        },
        directory / "progress.json",
    )
    return report
