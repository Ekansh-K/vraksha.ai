"""Test additional tomato training sources with Taiwan held out."""

import argparse
import random
from collections import Counter, defaultdict
from itertools import zip_longest
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from run_collection_transfer import logistic
from run_tomato_classifier_options import evaluate, label_indices
from run_tomato_full_catalog import CATALOG_LABELS
from run_tomato_leaf_classifier import LABELS, PREPROCESS, encode
from run_tomato_lesion_study import baseline_features
from run_tomato_lookalike_study import weights
from run_tomato_siglip2 import prepare_matched_study
from vriksha.adaptation import save_json
from vriksha.external import file_sha256


def size_matched_field(rows, reference, added):
    """Keep the reference class counts and give each available field source a turn."""
    requested = Counter(rows[i]["label"] for i in reference)
    by_label = defaultdict(lambda: defaultdict(list))
    for i in reference + added:
        row = rows[i]
        by_label[row["label"]][row["source"]].append(i)
    rng = random.Random(42)
    matched = []
    for label, count in requested.items():
        sources = by_label[label]
        if len(sources) == 1:
            matched.extend(next(iter(sources.values())))
            continue
        pools = [sorted(sources[source], key=lambda i: rows[i]["file_sha256"]) for source in sorted(sources)]
        for pool in pools:
            rng.shuffle(pool)
        mixed = [i for round_ in zip_longest(*pools) for i in round_ if i is not None]
        matched.extend(mixed[:count])
    if Counter(rows[i]["label"] for i in matched) != requested:
        raise ValueError("The size-matched comparison changed class counts")
    return matched


def run(args):
    prior, rows, cohorts = prepare_matched_study(args)
    prior_fit, prior_test = cohorts["plantdoc_bangladesh"]
    existing, test = cohorts["taiwan"]
    _, added = cohorts["nazirpur"]
    original = [i for i in prior_fit if rows[i]["label"] in LABELS]
    extra = [i for i in prior_fit if rows[i]["label"] not in LABELS]
    from_cache = original + prior_test + extra
    uncached = sorted(set(range(len(rows))) - set(from_cache))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cached, encoder = baseline_features(args, [rows[i] for i in from_cache], device)
    print(f"Encoding {len(uncached)} field and Taiwan photos with the existing DINOv2 recipe", flush=True)
    new, fresh_encoder = encode([rows[i] for i in uncached], device)
    if encoder != fresh_encoder:
        raise ValueError("DINOv2 cache and new inputs use different encoders")
    descriptors = np.empty((len(rows), cached.shape[1]), dtype=cached.dtype)
    descriptors[from_cache] = cached
    descriptors[uncached] = new[:, 1]

    lab = [i for i in existing if rows[i]["source"] == "plantvillage"]
    field = [i for i in existing if rows[i]["source"] != "plantvillage"]
    size_matched = lab + size_matched_field(rows, field, added)
    fits = {"existing_field_pool": existing, "pooled_same_class_counts": size_matched,
            "pooled_all_cleared_groups": existing + added}
    test_rows = [rows[i] for i in test]
    expected = label_indices(test_rows)
    predicted = {}
    for name, selected in fits.items():
        fit_rows = [rows[i] for i in selected]
        for field_name in ("group", "file_sha256"):
            if {row[field_name] for row in fit_rows} & {row[field_name] for row in test_rows}:
                raise ValueError("A Taiwan evaluation group entered fitting")
        if len(set(selected)) != len(selected) or {row["label"] for row in fit_rows} != set(CATALOG_LABELS):
            raise ValueError("Fitting groups must be unique and cover all ten labels")
        fit_weights = weights(fit_rows)
        fit_weights *= len(existing) / fit_weights.sum()
        with threadpool_limits(limits=4):
            predicted[name] = logistic(descriptors[selected], label_indices(fit_rows), descriptors[test], fit_weights).argmax(1)

    control = predicted["existing_field_pool"]
    saved = [r["predictions"]["linear"] for r in prior["cohorts"]["taiwan"]["groups"]]
    if saved != [CATALOG_LABELS[i] for i in control]:
        raise ValueError("The comparison failed to reproduce the saved Taiwan control predictions")
    report = {
        "scope": "All ten classes trained. The entire Taiwan source stayed out of fitting; three labels scored for development.",
        "labels": CATALOG_LABELS, "encoder": encoder, "preprocess": PREPROCESS, "device": device,
        "baseline_report_sha256": file_sha256(args.previous), "baseline_features_sha256": file_sha256(args.cache),
        "total_training_weight": len(existing), "runner_sha256": file_sha256(__file__),
        "arms": {
            name: {**evaluate(values, expected, control), "training_groups": len(fits[name]),
                   "training_counts": dict(Counter(f"{rows[i]['source']}/{rows[i]['label']}" for i in fits[name]))}
            for name, values in predicted.items()
        },
        "groups": [{"group": row["group"], "label": row["label"],
                    "predictions": {name: CATALOG_LABELS[values[i]] for name, values in predicted.items()}}
                   for i, row in enumerate(test_rows)],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_json(report, args.output)
    print({name: (arm["training_groups"], arm["correct"], arm["total"]) for name, arm in report["arms"].items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "nazirpur", "boxes", "baseline", "full-baseline", "cache", "taiwan", "taiwan-archive", "previous", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--reference", required=True, nargs="+", type=Path)
    torch.set_num_threads(2)
    run(parser.parse_args())
