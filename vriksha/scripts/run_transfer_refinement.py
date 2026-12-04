"""Compare feature and classifier refinements without fitting on held-out collections."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.special import logsumexp, softmax
from sklearn.metrics import f1_score
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

from compare_field_encoders import DINOV2, PREPROCESS
from run_collection_transfer import logistic, normalize, source_adjusted, verified_small_cache
from vriksha.adaptation import save_json
from vriksha.catalog import CATALOG
from vriksha.data import check_manifest, manifest_digest, read_manifest
from vriksha.external import file_sha256, paired_accuracy_change
from vriksha.generalization import source_fold
from vriksha.models import descriptor_features
from vriksha.representation import source_class_weights, training_groups
from vriksha.training import partition, summarize


PROJECTIONS = ((0, 0.), (2, .5), (4, .75), (8, .75))
GUARD_KEYS = ("group", "sha256", "file_sha256", "capture_guard")


def marginal_weights(truth, weights):
    mass = np.bincount(truth, weights)
    return weights / mass[truth] * (weights.sum() / len(mass))


def balanced_marginal(train, truth, validation, weights):
    return logistic(train, truth, validation, marginal_weights(truth, weights))


def replace_marginal(probabilities, group_ids, group_probability):
    mass = np.stack([
        probabilities[:, group_ids == group].sum(1)
        for group in range(group_probability.shape[1])
    ], axis=1)
    if (mass <= 0).any():
        raise ValueError("Every pooled outcome needs positive classifier mass")
    return probabilities * (group_probability / mass)[:, group_ids]


def symptom_heads(train, truth, validation, weights, baseline, healthy, crops, concepts):
    health_score = balanced_marginal(train, healthy[truth], validation, weights)
    crop_score = balanced_marginal(train, crops[truth], validation, weights)
    joint = (crop_score[:, :, None] * health_score[:, None, :]).reshape(len(validation), -1)
    concept_score = balanced_marginal(train, concepts[truth], validation, weights)
    crop_concept = 3 * crops + concepts
    supported = np.unique(crop_concept)
    concept_joint = (crop_score[:, :, None] * concept_score[:, None, :]).reshape(len(validation), -1)
    concept_joint = concept_joint[:, supported]
    concept_joint /= concept_joint.sum(1, keepdims=True)
    return {
        "pooled_symptom_head": replace_marginal(baseline, healthy, health_score),
        "crop_and_symptom_heads": replace_marginal(baseline, 2 * crops + healthy, joint),
        "pooled_healthy_and_spot_head": replace_marginal(baseline, concepts, concept_score),
        "crop_and_pooled_spot_heads": replace_marginal(
            baseline, np.searchsorted(supported, crop_concept), concept_joint
        ),
    }


def factorial_methods(x, x_fixed, y, v, v_fixed, weights, baseline, fixed, healthy, crops, concepts):
    group_ids = 2 * crops + healthy
    joint = balanced_marginal(x, group_ids[y], v, weights)
    original = symptom_heads(x, y, v, weights, baseline, healthy, crops, concepts)
    adjusted = symptom_heads(x_fixed, y, v_fixed, weights, fixed, healthy, crops, concepts)
    return {
        "crop_and_symptom_heads": original["crop_and_symptom_heads"],
        "crop_and_pooled_spot_heads": original["crop_and_pooled_spot_heads"],
        "projection_with_crop_and_symptom_heads": adjusted["crop_and_symptom_heads"],
        "projection_with_crop_and_pooled_spot_heads": adjusted["crop_and_pooled_spot_heads"],
        "joint_crop_and_symptom_head": replace_marginal(baseline, group_ids, joint),
    }


def variance_scaled(train, validation, truth, weights):
    variances = []
    for label in np.unique(truth):
        use = truth == label
        mean = np.average(train[use], weights=weights[use], axis=0)
        variances.append(np.average((train[use] - mean) ** 2, weights=weights[use], axis=0))
    within = np.mean(variances, axis=0)
    typical = max(float(np.median(within)), 1e-12)
    scale = np.sqrt((within + typical) / (2 * typical))
    return train / scale, validation / scale


def source_prototypes(train, truth, validation, weights, domains):
    query = normalize(validation)
    scores = []
    for label in np.unique(truth):
        label_rows = truth == label
        centers = []
        for domain in np.unique(domains[label_rows]):
            use = label_rows & (domains == domain)
            centers.append(np.average(train[use], axis=0, weights=weights[use]))
        similarity = 12 * query @ normalize(np.stack(centers)).T
        scores.append(logsumexp(similarity, axis=1) - np.log(len(centers)))
    return softmax(np.stack(scores, axis=1), axis=1)


def inner_fold(rows, labels, source):
    held = [row for row in rows if row["source"] == source]
    guards = {key: {row[key] for row in held if row.get(key)} for key in GUARD_KEYS}
    allowed = [
        dict(row, split="excluded")
        if any(row.get(key) in guards[key] for key in GUARD_KEYS) else row
        for row in rows
    ]
    return training_groups(allowed, labels, 32), partition(rows, "train", {source})


def choose_projection(train, truth, rows, labels, domains):
    scores = {choice: {} for choice in PROJECTIONS}
    for source in sorted(set(domains) - {"plantvillage"}):
        fit, validate = inner_fold(rows, labels, source)
        if not len(validate) or len(np.unique(truth[fit])) != len(labels):
            continue
        weights = source_class_weights(rows, fit)
        for config in PROJECTIONS:
            x, v = source_adjusted(train[fit], train[validate], truth[fit], domains[fit], *config)
            prediction = logistic(x, truth[fit], v, weights).argmax(1)
            scores[config][source] = float(f1_score(
                truth[validate], prediction, labels=np.unique(truth[validate]),
                average="macro", zero_division=0,
            ))
    valid = [(float(np.mean(list(scores[choice].values()))), choice) for choice in PROJECTIONS if scores[choice]]
    if not valid:
        raise ValueError("Training-only projection selection needs inner field folds")
    # Declaration order breaks ties toward fewer or no source directions removed.
    _, selected = max(valid, key=lambda item: item[0])
    details = [
        {"rank": config[0], "shrinkage": config[1], "by_training_source": scores[config]}
        for config in PROJECTIONS
    ]
    return selected, details


def load_features(manifest, path, base, rows):
    if not base:
        raw, checksum = verified_small_cache(manifest, path)
        return descriptor_features(torch.from_numpy(np.array(raw)), "cls_patch").numpy(), checksum
    metadata = json.loads(path.with_suffix(".json").read_bytes())
    checksum = file_sha256(path)
    repo, revision = DINOV2["dinov2-base"]
    if (
        metadata["manifest_sha256"] != manifest_digest(manifest)
        or metadata["features_sha256"] != checksum
        or metadata["preprocess"] != PREPROCESS
        or metadata["encoder"] != {"weights": repo, "revision": revision}
    ):
        raise ValueError("Use the pinned full-manifest DINOv2-Base feature cache")
    data = np.load(path, mmap_mode="r")
    if data.shape != (rows, 1536):
        raise ValueError("Base descriptors must follow the exact manifest order")
    return data, checksum


def run(args):
    check_manifest(args.manifest, development_only=True)
    rows = read_manifest(args.manifest)
    labels = sorted(CATALOG)
    values, checksum = load_features(args.manifest, args.features, args.all_data, len(rows))
    available = {row["source"] for row in rows if row["split"] == "val"} - {"plantvillage"}
    sources = sorted(set(args.sources) if args.sources else available)
    if not sources or not set(sources) <= available:
        raise ValueError("Use field collections with development validation groups")
    healthy = np.asarray([label.endswith("___healthy") for label in labels], dtype=int)
    spot = np.asarray([label.endswith("___Bacterial_spot") for label in labels])
    concepts = np.where(healthy, 0, np.where(spot, 1, 2))
    _, crops = np.unique([CATALOG[label]["crop"] for label in labels], return_inverse=True)
    targets = np.asarray([labels.index(row["label"]) for row in rows])
    args.output.mkdir(parents=True)
    report = {
        "protocol": {
            "manifest_sha256": manifest_digest(args.manifest),
            "features_sha256": checksum,
            "script_sha256": file_sha256(__file__),
            "projection_implementation_sha256": file_sha256(Path(__file__).with_name("run_collection_transfer.py")),
            "training": "all eligible training rows" if args.all_data else "96 duplicate groups per condition at most",
            "evaluation_sources": sources,
            "refinement_selection": (
                "Fixed combinations of separate or joint crop and symptom heads"
                if args.factorial else
                "Leave one of the training field sources out, with 32 fitting groups per label at most"
            ),
            "scope": "Inspected development data only",
        },
        "labels": labels, "sources": {},
    }
    for source in sources:
        train, validation = source_fold(rows, labels, source, 96, all_rows=args.all_data)
        fit_rows = [rows[i] for i in train]
        domains = np.asarray([row["source"] for row in fit_rows])
        x, y, v = values[train], targets[train], values[validation]
        weights = source_class_weights(rows, train)
        with threadpool_limits(limits=4):
            baseline = logistic(x, y, v, weights)
            x_fixed, v_fixed = source_adjusted(x, v, y, domains)
            fixed = logistic(x_fixed, y, v_fixed, weights)
            methods = {"balanced_logistic": baseline, "fixed_projection": fixed}
            if args.factorial:
                config, inner = None, []
                methods.update(factorial_methods(
                    x, x_fixed, y, v, v_fixed, weights, baseline, fixed, healthy, crops, concepts,
                ))
            else:
                config, inner = choose_projection(x, y, fit_rows, labels, domains)
                if config == (0, 0.):
                    tuned = baseline
                elif config == (4, .75):
                    tuned = fixed
                else:
                    x_tuned, v_tuned = source_adjusted(x, v, y, domains, *config)
                    tuned = logistic(x_tuned, y, v_tuned, weights)
                x_scaled, v_scaled = variance_scaled(x, v, y, weights)
                methods.update({
                    "training_source_selected_projection": tuned,
                    "average_original_and_projected": (baseline + fixed) / 2,
                    "within_condition_scaling": logistic(x_scaled, y, v_scaled, weights),
                    "per_source_prototypes": source_prototypes(x, y, v, weights, domains),
                    **symptom_heads(x, y, v, weights, baseline, healthy, crops, concepts),
                })
            if not args.all_data and not args.factorial:
                nonlinear = SVC(C=10, gamma="scale", decision_function_shape="ovr")
                nonlinear.fit(x, y, sample_weight=weights)
                methods["rbf_svm"] = softmax(nonlinear.decision_function(v), axis=1)
        expected = targets[validation]
        control_correct = baseline.argmax(1) == expected
        metrics = {}
        for name, scores in methods.items():
            predicted = scores.argmax(1)
            metrics[name] = {
                **summarize(scores, expected, labels, 1.01),
                "predictions": predicted.tolist(),
                "paired_against_control": paired_accuracy_change(control_correct, predicted == expected),
            }
        report["sources"][source] = {
            "fit_rows": len(train), "validation_rows": validation.tolist(),
            "selected_projection": config, "training_only_projection_scores": inner,
            "methods": metrics,
        }
        save_json(report, args.output / "results.json")
        print(source, {method: round(m["macro_f1"], 4) for method, m in metrics.items()}, flush=True)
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
    parser.add_argument("--all-data", action="store_true", help="Use the full DINOv2-Base feature cache")
    parser.add_argument("--factorial", action="store_true", help="Compare source adjustment and pooled heads together")
    parser.add_argument("--sources", nargs="+", help="Restrict scoring to named development field collections")
    args = parser.parse_args()
    torch.set_num_threads(2)
    run(args)


if __name__ == "__main__":
    main()
