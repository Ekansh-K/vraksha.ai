"""Compare pretrained DINOv2-Base and Large on the same 336-pixel tomato leaves."""

import argparse
import json
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import median

import numpy as np
import torch
from threadpoolctl import threadpool_limits
from torch.utils.data import DataLoader

from compare_field_encoders import load_encoder, token_descriptor
from run_collection_transfer import logistic
from run_field_source_addition import scan, screen
from run_tomato_classifier_options import evaluate, label_indices
from run_tomato_full_catalog import CATALOG_LABELS
from run_tomato_leaf_classifier import PREPROCESS
from run_tomato_lookalike_study import weights
from run_tomato_siglip2 import SelectedLeaves, prepare_matched_study, score_matched_study
from vriksha.adaptation import save_json
from vriksha.data import read_manifest
from vriksha.external import file_sha256
from vriksha.models import separate_token_blocks, transform


LARGE = "facebook/dinov2-large"
LARGE_REVISION = "47b73eefe95e8d44ec3623f8890bd894b6ea2d6c"
LARGE_SHA256 = "399fba97a95f22c36834418bc69373364a99af3a1153da1c0fb31db567c92e23"
CONFIG_SHA256 = "12df51c069a2dc1305e34ba71ef58bc2407ea553b75f4722a1715c1bce3bbed0"


@torch.inference_mode()
def encode(rows, models, device):
    cache, compute = defaultdict(list), defaultdict(float)
    loader = DataLoader(SelectedLeaves(rows, transform(PREPROCESS)), batch_size=8)
    for model in models.values():
        model.to(device).eval()
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    cpu_sample = None
    for i, pixels in enumerate(loader, start=1):
        if cpu_sample is None:
            cpu_sample = pixels
        batch = pixels.to(device)
        for name, model in models.items():
            tick = time.perf_counter()
            with torch.autocast(device_type=device, dtype=torch.float16, enabled=device == "cuda"):
                tokens = model(pixel_values=batch).last_hidden_state
                legacy = token_descriptor(tokens, 1)
                balanced = separate_token_blocks(tokens)
            cache[f"{name}_legacy"].append(legacy.cpu().numpy())
            cache[f"{name}_balanced"].append(balanced.cpu().numpy())
            compute[name] += time.perf_counter() - tick
        if i % 40 == 0 or i == len(loader):
            print(f"Encoded {min(i * 8, len(rows))}/{len(rows)} photos", flush=True)
    values = {name: np.concatenate(batches) for name, batches in cache.items()}
    if any(value.shape[0] != len(rows) or not np.isfinite(value).all() for value in values.values()):
        raise ValueError("Incomplete or invalid descriptors")
    return values, cpu_sample, {"rows": len(rows), "batch_size": 8, "seconds_with_shared_preprocessing": time.perf_counter() - started,
                                "encoder_seconds_with_descriptor_copy": dict(compute),
                                "peak_allocated_mib_with_both_models": torch.cuda.max_memory_allocated() / 2**20
                                if device == "cuda" else None}


@torch.inference_mode()
def cpu_forward(models, pixels):
    measured = {}
    for name, model in models.items():
        model.cpu()
        model(pixel_values=pixels[:1])
        times = []
        for i in range(len(pixels)):
            started = time.perf_counter()
            model(pixel_values=pixels[i:i + 1])
            times.append(1000 * (time.perf_counter() - started))
        measured[name] = {"samples": len(times), "median_ms": median(times), "times_ms": times}
    return measured


def screen_external_tomato(args, rows):
    sample = json.loads(args.external.read_bytes())
    sources = {row["source"] for row in sample}
    classes = {row["label"] for row in sample}
    if (len(sources) != 1 or sources & {row["source"] for row in rows}
            or len(classes) < 2 or not classes <= set(CATALOG_LABELS)):
        raise ValueError("Use a distinct external source with supported tomato labels")
    refs = read_manifest(args.manifest) + [row for path in args.reference for row in read_manifest(path)]
    known_hashes = {row.get("file_sha256") for row in refs}
    earlier = {row["file_sha256"]: row for row in rows if row["file_sha256"] not in known_hashes}
    with ThreadPoolExecutor(6) as pool:
        refs.extend(pool.map(scan, earlier.values()))
        candidates = list(pool.map(scan, sample))
    test, excluded = screen(refs, candidates, CATALOG_LABELS)
    if {row["label"] for row in test} != classes:
        raise ValueError("The external source lost a selected class in overlap screening")
    return test, excluded


def external_study(args, rows, train, models, device):
    test, excluded = screen_external_tomato(args, rows)
    training = [rows[i] for i in train]
    truth, expected = label_indices(training), label_indices(test)
    if set(truth) != set(range(len(CATALOG_LABELS))):
        raise ValueError("The fixed fitting recipe must cover all ten tomato outcomes")
    values, _, timing = encode(training + test, models, device)
    mass = weights(training)
    with threadpool_limits(limits=4):
        predictions = {
            name: logistic(values[name][:len(training)], truth, values[name][len(training):], mass).argmax(1)
            for name in ("base_balanced", "large_balanced")
        }
    control = predictions["base_balanced"]
    return {
        "scope": "External development test with publisher labels. Training recipe reused from the Taiwan comparison.",
        "inputs_sha256": {str(path): file_sha256(path) for path in
                          (args.external, args.manifest, args.nazirpur, args.boxes, args.baseline,
                           args.taiwan_archive, args.previous, *args.reference)},
        "exclusions": excluded, "feature_extraction": timing,
        "training_groups": dict(Counter(f"{row['source']}/{row['label']}" for row in training)),
        "test_groups": [{**{key: row[key] for key in ("group", "label", "file_sha256")},
                         "predictions": {key: CATALOG_LABELS[pred[i]] for key, pred in predictions.items()}}
                        for i, row in enumerate(test)],
        "arms": {name: evaluate(pred, expected, control) for name, pred in predictions.items()},
    }


def run(args):
    from transformers import Dinov2Model

    if (file_sha256(args.checkpoint / "model.safetensors") != LARGE_SHA256
            or file_sha256(args.checkpoint / "config.json") != CONFIG_SHA256):
        raise ValueError("DINOv2-Large config or weights differ from the pinned release")
    prior, rows, cohorts = prepare_matched_study(args)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    base, base_identity = load_encoder("dinov2-base")
    large = Dinov2Model.from_pretrained(args.checkpoint, local_files_only=True, use_safetensors=True)
    models = {"base": base, "large": large}
    identities = {"base": base_identity, "large": {"repo": LARGE, "revision": LARGE_REVISION, "sha256": LARGE_SHA256}}
    if args.external:
        report = external_study(args, rows, cohorts["taiwan"][0], models, device)
        report.update(identities, device=device, preprocess=PREPROCESS, labels=CATALOG_LABELS,
                      runner_sha256=file_sha256(__file__))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        save_json(report, args.output)
        print({name: (arm["correct"], arm["total"], round(arm["macro_f1_observed_classes"], 3))
               for name, arm in report["arms"].items()}, flush=True)
        return
    print(f"Extracting both pretrained encoders on {device} at 336 pixels", flush=True)
    descriptors, pixels, timing = encode(rows, models, device)
    print("Timing CPU forward passes on identical preprocessed images", flush=True)
    cpu = cpu_forward(models, pixels)
    report = {"scope": "Previously inspected development cohorts; frozen encoders, equal class weights",
              "device": device, "preprocess": PREPROCESS, "labels": CATALOG_LABELS,
              **identities,
              "feature_extraction": timing, "cpu_forward_fp32": cpu, "cpu_threads": torch.get_num_threads(),
              "previous_report_sha256": file_sha256(args.previous), "runner_sha256": file_sha256(__file__),
              "cohorts": score_matched_study(prior, rows, cohorts, descriptors)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_json(report, args.output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "nazirpur", "boxes", "baseline", "taiwan", "taiwan-archive", "checkpoint", "previous", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--reference", type=Path, nargs="+", required=True)
    parser.add_argument("--external", type=Path, help="Score a distinct publisher-labeled development source")
    torch.set_num_threads(2)
    run(parser.parse_args())
