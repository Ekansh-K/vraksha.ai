"""Deterministic replay streams with an exact optimizer-update budget."""

from collections import Counter

import numpy as np
from torch.utils.data import Dataset


def replay_keys(size, seed, start, count):
    """Visit each pool member once per shuffled cycle, including across restarts."""
    if size < 1 or min(seed, start, count) < 0:
        raise ValueError("Replay needs a nonempty pool and nonnegative positions")
    cycle, offset = divmod(start, size)
    while count:
        order = np.random.default_rng(
            np.random.SeedSequence([seed, cycle])
        ).permutation(size)
        take = min(size - offset, count)
        for index in order[offset : offset + take]:
            yield cycle + 1, int(index)
        count -= take
        cycle, offset = cycle + 1, 0


class FixedUpdateBatches:
    def __init__(self, size, seed, batch_size, accumulation, start_update, stop_update):
        self.size, self.seed = size, seed
        self.batch_size, self.accumulation = batch_size, accumulation
        self.start, self.stop = start_update, stop_update
        if (
            min(size, batch_size, accumulation) < 1
            or not 0 <= start_update < stop_update
        ):
            raise ValueError("Invalid fixed-update replay window")

    def __len__(self):
        return (self.stop - self.start) * self.accumulation

    def __iter__(self):
        keys = iter(
            replay_keys(
                self.size,
                self.seed,
                self.start * self.batch_size * self.accumulation,
                len(self) * self.batch_size,
            )
        )
        for _ in range(len(self)):
            yield [next(keys) for _ in range(self.batch_size)]


class ReplayDataset(Dataset):
    def __init__(self, dataset, images):
        self.dataset, self.images = dataset, images

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, key):
        return self.dataset[key if self.images else key[1]]


def replay_coverage(rows, train, seed, updates, effective_batch):
    counts = Counter(
        index
        for _, index in replay_keys(len(train), seed, 0, updates * effective_batch)
    )
    cells = {}
    for position, index in enumerate(train):
        row = rows[index]
        key = row["label"], row["source"]
        cell = cells.setdefault(
            key,
            {
                "label": key[0],
                "source": key[1],
                "available_groups": 0,
                "seen_groups": 0,
                "exposures": 0,
            },
        )
        cell["available_groups"] += 1
        cell["seen_groups"] += int(counts[position] > 0)
        cell["exposures"] += counts[position]
    return {
        "optimizer_updates": updates,
        "effective_batch_size": effective_batch,
        "available_groups": len(train),
        "seen_groups": len(counts),
        "exposures": updates * effective_batch,
        "complete_cycles": updates * effective_batch // len(train),
        "by_class_source": list(cells.values()),
        "group_exposures": {
            rows[train[i]]["group"]: counts[i] for i in range(len(train))
        },
    }


def eligible_updates(history):
    """Epoch-zero fallbacks never establish that an actual update was retained."""
    return [
        item["optimizer_updates"]
        for item in history
        if item.get("optimizer_updates", 0) > 0 and item["parent_checks"]["pass"]
    ]


def replay_report(manifest, parent_manifest, bundle, output, control=None):
    """Compare saved validation checkpoints, keeping protected predictions missing."""
    import json
    from pathlib import Path

    import torch

    from .adaptation import infer, save_json
    from .data import manifest_digest, read_manifest
    from .external import file_sha256
    from .models import FeatureClassifier
    from .retention_audit import compare_predictions, verify_prediction_cache
    from .training import summarize

    bundle, output = Path(bundle), Path(output)
    saved = torch.load(bundle, map_location="cpu", weights_only=True)
    run = saved["training"]["run"]
    rows, parent = read_manifest(manifest), read_manifest(parent_manifest)
    if (
        run.get("recipe") != "retained-fixed-update-replay-v2"
        or run["manifest"] != manifest_digest(manifest)
        or run["parent_manifest"] != manifest_digest(parent_manifest)
        or rows[: len(parent)] != parent
    ):
        raise ValueError("Use the exact fixed-update study inputs")
    labels = saved["labels"]
    checkpoints = bundle.parent / "checkpoints"
    zero = json.loads((checkpoints / "update-000000.json").read_text())
    val = np.asarray(zero["validation_indices"], dtype=int)
    if any(rows[i]["split"] != "val" for i in val):
        raise ValueError("Only development validation can enter the report")
    before = verify_prediction_cache(
        checkpoints / "update-000000.probabilities.npy", rows, val, labels
    )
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
    report = {
        "run": run,
        "bundle_sha256": file_sha256(bundle),
        "eligible_updates": eligible_updates(saved["training"]["history"]),
        "selected_update": saved["training"]["best_update"],
        "candidate_promoted": False,
        "external_evaluated": False,
        "limitation": "Adaptive development evidence; intervals exclude selection and farm/region uncertainty",
        "checkpoints": [],
    }
    for item in saved["training"]["history"]:
        updates = item["optimizer_updates"]
        path = checkpoints / f"update-{updates:06d}.pt"
        metadata = json.loads(path.with_suffix(".json").read_text())
        probabilities_path = path.with_suffix(".probabilities.npy")
        if (
            metadata["run"] != run
            or metadata["optimizer_updates"] != updates
            or metadata["validation_indices"] != val.tolist()
            or metadata["snapshot_sha256"] != file_sha256(path)
            or metadata["probabilities_sha256"] != file_sha256(probabilities_path)
        ):
            raise ValueError("Snapshot identity or predictions changed")
        values = verify_prediction_cache(probabilities_path, rows, val, labels)
        result = {
            "optimizer_updates": updates,
            "parent_checks": item["parent_checks"],
            "cohorts": item["cohorts"],
            "comparisons": {},
        }
        matched = None
        if control is not None:
            control_path = Path(control) / "checkpoints" / probabilities_path.name
            control_meta = json.loads(
                (
                    Path(control) / "checkpoints" / path.with_suffix(".json").name
                ).read_text()
            )
            control_run = control_meta["run"]
            matching = [
                "recipe",
                "manifest",
                "parent_manifest",
                "initialization_sha256",
                "max_updates",
                "eval_every",
                "seed",
                "batch_size",
                "accumulation",
                "max_per_class",
                "encoder_lr",
                "head_lr",
                "blocks",
                "preprocess",
                "profile",
            ]
            if (
                any(control_run[key] != run[key] for key in matching)
                or control_run["new_data_weight"] != 0
                or control_meta["optimizer_updates"] != updates
                or control_meta["validation_indices"] != val.tolist()
                or control_meta["probabilities_sha256"] != file_sha256(control_path)
            ):
                raise ValueError(
                    "Old-only control does not match the candidate recipe and update"
                )
            matched = verify_prediction_cache(control_path, rows, val, labels)
        for name, indices in masks.items():
            if not indices:
                continue
            truth = np.array([labels.index(rows[i]["label"]) for i in indices])
            result["cohorts"][name] = summarize(values[indices], truth, labels, 1.01)
            result["comparisons"][name] = {
                "against_teacher": compare_predictions(
                    rows, indices, before, values, labels
                )
            }
            if matched is not None:
                result["comparisons"][name]["against_matching_old_only"] = (
                    compare_predictions(rows, indices, matched, values, labels)
                )
        report["checkpoints"].append(result)
    # Exercise the actual last weights, including rejected updates, on real images.
    latest = checkpoints / f"update-{run['max_updates']:06d}.pt"
    latest_state = torch.load(latest, map_location="cpu", weights_only=True)
    model = FeatureClassifier("dinov2", len(labels), saved["descriptor"])
    model.load_state_dict(latest_state["state_dict"])
    sample, counts = [], Counter()
    for i in val:
        key = rows[i]["label"], i >= len(parent)
        if counts[key] < 1:
            sample.append(int(i))
            counts[key] += 1
    torch.set_num_threads(4)
    actual = infer(model, rows, sample, saved["preprocess"], 4, "cpu")
    expected = np.load(latest.with_suffix(".probabilities.npy"), mmap_mode="r")[sample]
    delta = float(np.abs(actual - expected).max())
    report["latest_real_image_parity"] = {
        "images": len(sample),
        "max_probability_difference": delta,
        "pass": delta <= 1e-4,
    }
    if not report["latest_real_image_parity"]["pass"]:
        raise ValueError("Actual final snapshot does not match saved predictions")
    save_json(report, output)
    return report
