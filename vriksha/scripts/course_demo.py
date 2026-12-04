"""Present local research predictions and reproduce a bounded development result."""

import argparse
import json
import statistics
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

from vriksha.catalog import CATALOG
from vriksha.data import check_manifest, manifest_digest, read_manifest
from vriksha.dinov3_pilot import PREPROCESS, DinoV3Pilot
from vriksha.external import file_sha256


def photo(row):
    path = Path(row["path"])
    if file_sha256(path) != row["file_sha256"]:
        raise ValueError("The photograph differs from the development manifest")
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def timed_scores(pilot, pixels, batch_size):
    def synchronize():
        if pilot.device.type == "cuda":
            torch.cuda.synchronize(pilot.device)

    # Both devices start with the same preprocessed FP32 inputs on the device.
    batches = pixels.to(pilot.device).split(batch_size)
    for batch in batches[:2]:
        pilot.score_batch(batch)
    durations = []
    for _ in range(3):
        synchronize()
        started = time.perf_counter()
        outputs = [pilot.score_batch(batch) for batch in batches]
        synchronize()
        durations.append(time.perf_counter() - started)
    median = statistics.median(durations)
    timing = {"seconds": durations, "median_seconds": median, "images_per_second": len(pixels) / median}
    if pilot.device.type == "cuda":
        timing["peak_allocated_bytes"] = torch.cuda.max_memory_allocated(pilot.device)
    else:
        try:
            import psutil
        except ImportError:
            pass
        else:
            memory = psutil.Process().memory_info()
            if hasattr(memory, "peak_wset"):
                timing["process_peak_working_set_bytes"] = memory.peak_wset
    return torch.cat(outputs).cpu().numpy(), timing


def audit(args, rows, pilot, saved):
    positions = np.linspace(0, len(saved) - 1, args.samples, dtype=int)
    validation = list(saved)
    indices = [validation[position] for position in positions]
    started = time.perf_counter()
    pixels = torch.stack([pilot.preprocess(photo(rows[i])) for i in indices])
    preparation = time.perf_counter() - started
    cpu, cpu_timing = timed_scores(pilot, pixels, args.batch_size)
    labels = pilot.labels
    predicted = np.argmax(cpu, axis=1)
    actual = np.asarray([labels.index(rows[i]["label"]) for i in indices])
    expected = np.asarray([saved[i] for i in indices])
    cases = []
    for want_correct in (True, False):
        for i, guess in saved.items():
            row = rows[i]
            if row["source"] != "plantdoc" or row["label"] not in {
                "Tomato___Bacterial_spot", "Tomato___Septoria_leaf_spot",
            } or (labels[guess] == row["label"]) != want_correct:
                continue
            logits = pilot.logits(photo(row))
            if (labels[int(logits.argmax())] == row["label"]) == want_correct:
                cases.append({"row": i, "reference": row["label"], "predicted": labels[int(logits.argmax())]})
                break
    result = {
        "scope": "Bounded replay of collection-inclusive development predictions",
        "manifest_sha256": manifest_digest(args.manifest), "model_version": pilot.version,
        "bundle_sha256": pilot.bundle_sha256, "samples": len(indices),
        "row_indices": indices,
        "train_label_counts": dict(Counter(row["label"] for row in rows if row["split"] == "train")),
        "validation_label_counts": dict(Counter(row["label"] for row in rows if row["split"] == "val")),
        "replayed_labels": dict(Counter(labels[i] for i in actual)),
        "correct_top1": int((predicted == actual).sum()),
        "agrees_with_saved_top1": int((predicted == expected).sum()),
        "demo_cases": cases,
        "hpc": {"torch": torch.__version__, "cpu_threads": torch.get_num_threads(),
                "batch_size": args.batch_size, "preparation_seconds": preparation,
                "precision": "FP32", "cpu": cpu_timing},
    }
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        gpu, timing = timed_scores(DinoV3Pilot(args.bundle, device="cuda"), pixels, args.batch_size)
        result["hpc"].update(cuda=timing, gpu_name=torch.cuda.get_device_name(),
                             top1_agreement=int((predicted == gpu.argmax(1)).sum()),
                             max_absolute_logit_difference=float(np.max(np.abs(cpu - gpu))))
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(result, output, indent=2)
        output.write("\n")
    print(f"Replayed {len(indices)} development rows. Saved {args.output}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--bundle", type=Path, required=True)
    actions = parser.add_subparsers(dest="action", required=True)
    show = actions.add_parser("show")
    show.add_argument("--row", type=int, required=True)
    replay = actions.add_parser("audit")
    replay.add_argument("--samples", type=int, default=64)
    replay.add_argument("--batch-size", type=int, default=8)
    replay.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    check_manifest(args.manifest, development_only=True)
    rows = read_manifest(args.manifest)
    protocol = json.loads((args.study / "protocol.json").read_bytes())
    pilot = DinoV3Pilot(args.bundle)
    identity = json.loads(args.bundle.with_suffix(".json").read_bytes())
    if (
        protocol["manifest_sha256"] != manifest_digest(args.manifest)
        or protocol["manifest_sha256"] != pilot.training_manifest
        or protocol["labels"] != pilot.labels or protocol["preprocess"] != PREPROCESS
        or identity["bundle_sha256"] != pilot.bundle_sha256
    ):
        parser.error("The protocol, manifest, or model bundle does not match the saved study")
    report = json.loads((args.study / "dinov3-small.json").read_bytes())["inclusive"]
    saved = dict(zip(report["validation"], report["predictions"], strict=True))
    if set(saved) != {i for i, row in enumerate(rows) if row["split"] == "val"}:
        parser.error("The saved scores differ from the development validation split")
    if args.action == "audit":
        if not 2 <= args.samples <= len(saved) or not 1 <= args.batch_size <= args.samples:
            parser.error("Select at least two validation rows and a valid batch size")
        audit(args, rows, pilot, saved)
    else:
        if args.row not in saved:
            parser.error("Use an annotated row from the saved development validation split")
        row = rows[args.row]
        logits = pilot.logits(photo(row))
        print(f"Research prediction | {pilot.version} | Development collection {row['source']}")
        print(f"Dataset reference | {CATALOG[row['label']]['en']} ({row['crop']})")
        for rank, index in enumerate(np.argsort(-logits, kind="stable")[:3], 1):
            label = CATALOG[pilot.labels[index]]
            print(f"{rank}. {label['en']} ({label['crop']}) | raw score {logits[index]:+.4f}")


if __name__ == "__main__":
    main()
