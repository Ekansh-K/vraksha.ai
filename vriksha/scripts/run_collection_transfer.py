"""Compare practical changes on matched, collection-held-out development folds."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
from torch.utils.data import DataLoader

from compare_field_encoders import features, load_encoder
from vriksha.adaptation import save_json
from vriksha.catalog import CATALOG
from vriksha.data import check_manifest, manifest_digest, read_manifest
from vriksha.external import file_sha256, paired_accuracy_change
from vriksha.generalization import source_fold
from vriksha.models import DINO_PREPROCESS, DINO_REVISION, descriptor_features, image_config
from vriksha.representation import source_class_weights
from vriksha.training import Images, summarize


def fit_logistic(train, truth, weights):
    head = LogisticRegression(C=10, max_iter=1000, random_state=42)
    head.fit(train, truth, sample_weight=weights)
    return head


def logistic(train, truth, validation, weights):
    return fit_logistic(train, truth, weights).predict_proba(validation)


def normalize(values):
    return values / np.maximum(np.linalg.norm(values, axis=1, keepdims=True), 1e-8)


def prototypes(train, truth, validation, weights):
    means = np.stack([
        np.average(train[truth == label], axis=0, weights=weights[truth == label])
        for label in np.unique(truth)
    ])
    return softmax(12 * normalize(validation) @ normalize(means).T, axis=1)


def field_weights(truth, domains, weights):
    field = weights * np.where(domains == "plantvillage", 1.0, 3.0)
    for label in np.unique(truth):
        use = truth == label
        field[use] *= weights[use].sum() / field[use].sum()
    return field


def source_basis(train, truth, domains, rank=4):
    if rank == 0:
        return train[:0]
    directions = []
    for label in np.unique(truth):
        use = truth == label
        sources = np.unique(domains[use])
        if len(sources) > 1:
            centers = np.stack([train[use & (domains == source)].mean(0) for source in sources])
            directions.extend(centers - centers.mean(0))
    if not directions:
        return train[:0]
    _, strength, right = np.linalg.svd(directions, full_matrices=False)
    return right[:min(rank, int((strength > 1e-6).sum()))]


def source_adjusted(train, validation, truth, domains, rank=4, shrinkage=.75):
    basis = source_basis(train, truth, domains, rank)
    if not len(basis):
        return train, validation
    return tuple(array - shrinkage * (array @ basis.T) @ basis for array in (train, validation))


def crop_diagnostics(train, truth, validation, reference_crops, label_crops, weights, baseline):
    masked = np.zeros_like(baseline)
    separate = np.zeros_like(baseline)
    for crop in np.unique(reference_crops):
        val_crop = reference_crops == crop
        labels = np.flatnonzero(label_crops == crop)
        val_indexes = np.flatnonzero(val_crop)
        use = np.isin(truth, labels)
        slots = np.ix_(val_indexes, labels)
        restricted = baseline[slots]
        masked[slots] = restricted / restricted.sum(1, keepdims=True)
        separate[slots] = logistic(train[use], truth[use], validation[val_crop], weights[use])
    return {"reference_crop_mask": masked, "reference_crop_heads": separate}


def verified_small_cache(manifest, cache):
    digest = manifest_digest(manifest)
    metadata = json.loads(cache.with_suffix(".json").read_bytes())
    provenance = json.loads((manifest.parent / "results.json").read_bytes())
    if (
        metadata["manifest"] != digest or metadata["revision"] != DINO_REVISION
        or metadata["preprocess"] != DINO_PREPROCESS or provenance["manifest"] != digest
        or provenance["features_sha256"] != file_sha256(cache)
    ):
        raise ValueError("Use the verified DINOv2-Small baseline cache")
    raw = np.load(cache, mmap_mode="r")
    if raw.shape != (metadata["rows"], 768):
        raise ValueError("Frozen feature cache has unexpected dimensions")
    return raw, provenance["features_sha256"]


@torch.inference_mode()
def extract_views(rows, indices, device, batch_size, include_extra_views):
    """Reuse the original full view and the existing green-region heuristic."""
    for index in indices:
        row = rows[index]
        if file_sha256(row["path"]) != row["file_sha256"]:
            raise ValueError(f"Changed development photo at manifest row {index}")
    model, identity = load_encoder("dinov2-base")
    model.eval().to(device)
    views = image_config("dinov2", "full_leaf" if include_extra_views else "full", 224)
    dataset = Images([rows[index] for index in indices], views)
    loader = DataLoader(dataset, batch_size=batch_size)
    if not include_extra_views:
        original = []
        for photos in loader:
            with torch.autocast(device_type=device, dtype=torch.float16, enabled=device == "cuda"):
                encoded = features(model, "dinov2-base", photos.to(device))
            original.append(encoded.float().cpu().numpy())
        return {"original": np.concatenate(original)}, identity

    rng = np.random.default_rng(42)
    jitter = rng.uniform([.75, .8, .60], [1.25, 1.2, 1.25], (len(indices), 3))
    jitter = torch.from_numpy(jitter.astype("float32")).to(device)
    mean = torch.tensor(views["mean"], device=device).view(1, 3, 1, 1)
    std = torch.tensor(views["std"], device=device).view(1, 3, 1, 1)
    luminance = torch.tensor([.299, .587, .114], device=device).view(1, 3, 1, 1)
    encoded = {name: [] for name in ("original", "illumination", "whole_plus_crop")}
    offset = 0
    for photos in loader:
        whole, crop = (view.to(device) for view in photos.unbind(dim=1))
        pixels = whole * std + mean
        brightness, contrast, saturation = jitter[offset:offset + len(whole)].T[:, :, None, None, None]
        gray = (pixels * luminance).sum(1, keepdim=True)
        varied = ((gray + saturation * (pixels - gray) - .5) * contrast + .5) * brightness
        varied = (varied.clamp(0, 1) - mean) / std
        with torch.autocast(device_type=device, dtype=torch.float16, enabled=device == "cuda"):
            original = features(model, "dinov2-base", whole)
            modified = features(model, "dinov2-base", varied)
            region = features(model, "dinov2-base", crop)
        combined = descriptor_features((original + region) / 2, "cls_patch")
        for name, descriptor in zip(encoded, (original, modified, combined)):
            encoded[name].append(descriptor.float().cpu().numpy())
        offset += len(whole)
        if offset % (batch_size * 32) == 0 or offset == len(indices):
            print(f"DINOv2-Base views encoded for {offset}/{len(indices)} photos", flush=True)
    return {name: np.concatenate(items) for name, items in encoded.items()}, identity


def run(args):
    check_manifest(args.manifest, development_only=True)
    rows, labels = read_manifest(args.manifest), sorted(CATALOG)
    sources = sorted({row["source"] for row in rows if row["split"] == "val"} - {"plantvillage"})
    folds = {source: source_fold(rows, labels, source, args.max_per_class) for source in sources}
    indices = sorted({i for train, valid in folds.values() for i in (*train, *valid)})
    positions = {idx: i for i, idx in enumerate(indices)}
    cache, cache_hash = verified_small_cache(args.manifest, args.features)
    small = descriptor_features(torch.from_numpy(cache[indices]), "cls_patch").numpy()
    identity = {
        "manifest_sha256": manifest_digest(args.manifest),
        "small_feature_sha256": cache_hash,
        "script_sha256": file_sha256(__file__),
        "training_group_cap_per_class": args.max_per_class,
        "development_sources": sources,
        "feature_rows": len(indices),
        "mode": args.mode,
        "device": "cpu" if args.mode == "heads" else args.device,
        "batch_size": args.batch_size,
        "torch": torch.__version__,
        "scope": "Inspected development folds, no protected data or release qualification",
        "methods": (
            ["balanced_logistic", "field_weighted", "balanced_prototypes", "remove_source_directions"]
            if args.mode != "views" else
            ["balanced_logistic", "colour_augmentation", "whole_plus_crop", "small_and_base_ensemble"]
        ),
    }
    args.output.mkdir(parents=True)
    save_json(identity, args.output / "protocol.json")
    views = None
    if args.mode != "heads":
        views, model_identity = extract_views(
            rows, indices, args.device, args.batch_size, include_extra_views=args.mode == "views"
        )
        identity["base_encoder"] = model_identity
        save_json(identity, args.output / "protocol.json")
    truth = np.asarray([labels.index(row["label"]) for row in rows])
    label_crops = np.asarray([CATALOG[label]["crop"] for label in labels])
    report = {"protocol": identity, "labels": labels, "sources": {}}
    for source, (train, valid) in folds.items():
        t, v = ([positions[idx] for idx in selection] for selection in (train, valid))
        y = truth[train]
        w = source_class_weights(rows, train)
        original = small if views is None else views["original"]
        x, target = original[t], original[v]
        with threadpool_limits(limits=4):
            baseline = logistic(x, y, target, w)
            if args.mode != "views":
                domains = np.asarray([rows[idx]["source"] for idx in train])
                adjusted, adjusted_target = source_adjusted(x, target, y, domains)
                alternatives = {
                    "field_weighted": logistic(x, y, target, field_weights(y, domains, w)),
                    "balanced_prototypes": prototypes(x, y, target, w),
                    "remove_source_directions": logistic(adjusted, y, adjusted_target, w),
                    **crop_diagnostics(x, y, target, label_crops[truth[valid]], label_crops, w, baseline),
                }
            else:
                region = views["whole_plus_crop"]
                alternatives = {
                    "colour_augmentation": logistic(
                        np.concatenate((x, views["illumination"][t])), np.tile(y, 2),
                        target, np.tile(w * .5, 2),
                    ),
                    "whole_plus_crop": logistic(region[t], y, region[v], w),
                    "small_and_base_ensemble": (logistic(small[t], y, small[v], w) + baseline) / 2,
                }
        expected = truth[valid]
        control_correct = baseline.argmax(1) == expected
        metrics = {}
        for method, scores in {"balanced_logistic": baseline, **alternatives}.items():
            metrics[method] = summarize(scores, expected, labels, 1.01)
            metrics[method]["paired_accuracy_change"] = paired_accuracy_change(
                control_correct, scores.argmax(1) == expected
            )
            metrics[method]["uses_reference_crop"] = method.startswith("reference_crop_")
        report["sources"][source] = {"fit_groups": len(train), "validation_rows": valid.tolist(), "methods": metrics}
        print(source, {name: round(item["macro_f1"], 4) for name, item in metrics.items()}, flush=True)
    report["mean_source_macro_f1"] = {
        name: float(np.mean([item["methods"][name]["macro_f1"] for item in report["sources"].values()]))
        for name in metrics
    }
    save_json(report, args.output / "results.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=("heads", "base-heads", "views"), required=True)
    parser.add_argument("--max-per-class", type=int, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    if args.max_per_class < 2 or args.batch_size < 1:
        parser.error("Require a positive batch size and at least two groups per class")
    torch.set_num_threads(2)
    run(args)


if __name__ == "__main__":
    main()
