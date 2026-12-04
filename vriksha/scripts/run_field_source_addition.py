"""Measure one publisher-labeled source addition on fixed development tests."""

import argparse
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits
from torch.utils.data import DataLoader

from compare_field_encoders import PREPROCESS, features, load_encoder
from run_collection_transfer import logistic
from run_transfer_refinement import load_features
from vriksha.adaptation import save_json
from vriksha.catalog import CATALOG
from vriksha.data import check_manifest, image_hashes, manifest_digest, read_manifest
from vriksha.external import decontaminate, file_sha256, paired_accuracy_change
from vriksha.generalization import source_fold
from vriksha.representation import source_class_weights
from vriksha.training import Images, summarize


def scan(record):
    digest = file_sha256(record["path"])
    if record.get("file_sha256", digest) != digest:
        raise ValueError("Research input image differs from its staged file hash")
    sha, dhash = image_hashes(record["path"])
    return dict(record, file_sha256=digest, sha256=sha, dhash=f"{dhash:016x}", leaf="", official_split="")


def screen(reference, candidates, eligible_labels):
    checked, excluded = decontaminate(reference, candidates)
    byte_hashes = {row.get("file_sha256") for row in reference}
    excluded_groups = {
        row["group"] for row in checked
        if row["split"] == "quarantine" or row["file_sha256"] in byte_hashes
    }
    group_sources = {}
    for row in checked:
        group_sources.setdefault(row["group"], set()).add(row["source"])
    # Related images cannot bridge the additional fitting and external test collections.
    crossed = {group for group, sources in group_sources.items() if len(sources) > 1}
    excluded_groups.update(crossed)
    representatives = {}
    for row in checked:
        if row["label"] in eligible_labels and row["group"] not in excluded_groups:
            representatives.setdefault(row["group"], row)
    return list(representatives.values()), {**excluded, "groups_crossing_new_sources": len(crossed)}


@torch.inference_mode()
def encode(rows, device):
    model, identity = load_encoder("dinov2-base")
    model.eval().to(device)
    descriptors = []
    for batch in DataLoader(Images(rows, PREPROCESS), batch_size=32):
        with torch.autocast(device_type=device, dtype=torch.float16, enabled=device == "cuda"):
            descriptors.append(features(model, "dinov2-base", batch.to(device)).float().cpu().numpy())
    encoded = np.concatenate(descriptors)
    if len(encoded) != len(rows) or not np.isfinite(encoded).all():
        raise ValueError("Nonfinite or incomplete encoded inputs")
    return encoded, identity


def evaluate(train, values, added, added_values, truth, test_values, labels):
    rows = train + added
    expected = np.asarray([labels.index(row["label"]) for row in rows])
    weights = source_class_weights(rows, range(len(rows)))
    weights *= len(train) / weights.sum()
    descriptors = np.concatenate((values, added_values))
    if set(expected) != set(range(len(labels))):
        raise ValueError("A fitted head must cover every condition for the crop")
    with threadpool_limits(limits=4):
        scores = logistic(descriptors, expected, test_values, weights)
    return scores, summarize(scores, truth, labels, 1.01)


def run(args):
    check_manifest(args.manifest, development_only=True)
    rows = read_manifest(args.manifest)
    labels = sorted(label for label, item in CATALOG.items() if item["crop"] == args.crop)
    features_cache, feature_hash = load_features(args.manifest, args.features, True, len(rows))
    candidate_rows = json.loads(args.candidate.read_bytes())
    external_rows = json.loads(args.external.read_bytes()) if args.external else []
    candidate_sources = {row["source"] for row in candidate_rows}
    external_sources = {row["source"] for row in external_rows}
    if len(candidate_sources) != 1 or candidate_sources & external_sources or len(external_sources) > 1:
        raise ValueError("Use one new addition source and a distinct optional test source")
    if (candidate_sources | external_sources) & {row["source"] for row in rows}:
        raise ValueError("New sources cannot already appear in the baseline")
    baseline_sources = {row["source"] for row in rows if row["split"] == "val"} - {"plantvillage"}
    if not set(args.holdout) <= baseline_sources or (not args.holdout and not args.external):
        raise ValueError("Choose a known development collection or an external research test")
    if len({record["path"] for record in candidate_rows + external_rows}) != len(candidate_rows + external_rows):
        raise ValueError("Every staged image must have a distinct path")
    with ThreadPoolExecutor(6) as pool:
        scanned = list(pool.map(scan, candidate_rows + external_rows))
    reference = rows + [row for path in args.reference for row in read_manifest(path)]
    screened, exclusions = screen(reference, scanned, labels)
    added = [row for row in screened if row["source"] in candidate_sources]
    external = [row for row in screened if row["source"] in external_sources]
    if not added or (args.external and not external):
        raise ValueError("No examples passed the screening for a requested source")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    new_values, encoder = encode(added + external, device)
    added_values = new_values[:len(added)]
    tests = []
    for source in args.holdout:
        fit, val = source_fold(rows, sorted(CATALOG), source, all_rows=True)
        fit = [i for i in fit if rows[i]["label"] in labels]
        val = [i for i in val if rows[i]["label"] in labels]
        tests.append((source, fit, [rows[i] for i in val], features_cache[val]))
    if external:
        fit = [i for i, row in enumerate(rows) if row["split"] == "train" and row["label"] in labels]
        tests.append((next(iter(external_sources)), fit, external, new_values[len(added):]))

    report = {
        "protocol": {
            "scope": "Exploratory research using publisher labels. No admission, release, or final qualification.",
            "encoder": encoder,
            "preprocessing": PREPROCESS,
            "device": device,
            "head": "crop-specific weighted logistic regression, C=10, 1000 iterations, seed 42",
            "manifest_sha256": manifest_digest(args.manifest),
            "features_sha256": feature_hash,
            "reference_sha256": {str(path): manifest_digest(path) for path in args.reference},
            "candidate_sha256": file_sha256(args.candidate),
            "external_sha256": file_sha256(args.external) if args.external else None,
            "runner_sha256": file_sha256(__file__),
        },
        "labels": labels,
        "screen_exclusions": exclusions,
        "candidate_groups_by_label": dict(Counter(row["label"] for row in added)),
        "candidate_groups": [{key: row[key] for key in ("group", "source", "label", "file_sha256")} for row in added],
        "tests": {},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for source, fit, test, vectors in tests:
        train = [rows[i] for i in fit]
        truth = np.asarray([labels.index(row["label"]) for row in test])
        baseline, control = evaluate(train, features_cache[fit], [], added_values[:0], truth, vectors, labels)
        candidate, result = evaluate(train, features_cache[fit], added, added_values, truth, vectors, labels)
        report["tests"][source] = {
            "test_groups": [{key: row[key] for key in ("group", "label", "file_sha256")} for row in test],
            "control_training_rows": len(train),
            "control": control,
            "addition": result,
            "paired_accuracy_change": paired_accuracy_change(baseline.argmax(1) == truth, candidate.argmax(1) == truth),
        }
        save_json(report, args.output)
        print(f"{args.crop} / {source}: {len(test)} groups, macro F1 {control['macro_f1']:.3f} to {result['macro_f1']:.3f}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--crop", choices=("tomato", "maize"), required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--external", type=Path)
    parser.add_argument("--reference", type=Path, nargs="+", required=True)
    parser.add_argument("--holdout", nargs="*", default=[])
    parser.add_argument("--output", type=Path, required=True)
    torch.set_num_threads(2)
    run(parser.parse_args())
