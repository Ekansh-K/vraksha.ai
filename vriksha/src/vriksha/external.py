"""Keep a second field dataset separate from fitting and model selection."""

import csv
import hashlib
import json
import shutil
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import torch
from torch.utils.data import DataLoader

from .catalog import CATALOG, PLANTWILD_LABELS
from .data import FIELDS, assign_splits, image_hashes, manifest_digest, read_manifest
from .download import fetch
from .models import Predictor
from .training import Images, evaluate_predictions

WILD_REVISION = "527a72eb8f00c95e41698bb09d982c7d4625dce3"
WILD_SHA256 = "5c3fd0c6ecf9a346c9d2dd03ff47769c71e581eb1170a68477d718ab43cfee5b"
WILD_ROOT = f"https://huggingface.co/datasets/uqtwei2/PlantWild/resolve/{WILD_REVISION}"


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while chunk := stream.read(4 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def decontaminate(reference, external):
    """Exclude every external component touching any previously used photograph."""
    combined = assign_splits([dict(r) for r in reference + external])
    old_groups = {r["group"] for r in combined[: len(reference)]}
    result, reasons = [], Counter()
    for row in combined[len(reference) :]:
        reason = (
            "overlap_with_existing_data"
            if row["group"] in old_groups
            else "conflicting_external_labels"
            if row["split"] == "quarantine"
            else None
        )
        if reason:
            row["split"] = "quarantine"
            reasons[reason] += 1
        else:
            row["split"] = "test"
        result.append(row)
    return result, dict(reasons)


def paired_accuracy_change(before, after):
    """Bootstrap paired correctness on distinct image groups, conditional on this cohort."""
    before, after = np.asarray(before, dtype=bool), np.asarray(after, dtype=bool)
    if before.ndim != 1 or before.shape != after.shape or not len(before):
        raise ValueError("Use matching nonempty one-dimensional correctness arrays")
    differences = after.astype(float) - before.astype(float)
    rng = np.random.default_rng(2026)
    draws = rng.choice(differences, size=(2000, len(differences))).mean(1)
    return {
        "groups": len(before),
        "accuracy_change": float(differences.mean()),
        "paired_bootstrap_95_interval": np.quantile(draws, [0.025, 0.975]).tolist(),
        "corrected_errors": int((~before & after).sum()),
        "new_errors": int((before & ~after).sum()),
        "note": "2000 paired group resamples, seed 2026; uncertainty within this web-image cohort, not a regional field-trial interval",
    }


def prepare_plantwild(reference_manifest, destination, output):
    destination, output = Path(destination), Path(output)
    destination.mkdir(parents=True, exist_ok=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    archive = (
        Path(__file__).resolve().parents[3]
        / "scratch/cropcare/plantwild-v2-527a72e.zip"
    )
    archive.parent.mkdir(parents=True, exist_ok=True)
    if not archive.exists():
        temporary = archive.with_suffix(".partial")
        print("Downloading pinned PlantWild v2 archive, 1.64 GB", flush=True)
        with (
            urlopen(WILD_ROOT + "/plantwild_v2.zip", timeout=60) as response,
            temporary.open("wb") as stream,
        ):
            shutil.copyfileobj(response, stream, length=4 * 1024 * 1024)
        if file_sha256(temporary) != WILD_SHA256:
            raise ValueError("PlantWild archive checksum mismatch")
        temporary.replace(archive)
    if file_sha256(archive) != WILD_SHA256:
        raise ValueError("PlantWild archive checksum mismatch")
    paths = []
    with zipfile.ZipFile(archive) as compressed:
        for name in sorted(compressed.namelist()):
            parts = name.split("/")
            if (
                len(parts) != 3
                or parts[0] != "plantwild_v2"
                or parts[1] not in PLANTWILD_LABELS
            ):
                continue
            if Path(parts[2]).suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
                continue
            target = destination / parts[1] / parts[2]
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(compressed.read(name))
            paths.append((target, PLANTWILD_LABELS[parts[1]]))

    def scan(item):
        path, label = item
        sha, dhash = image_hashes(path)
        return {
            "path": str(path.resolve()),
            "label": label,
            "crop": CATALOG[label]["crop"],
            "source": "plantwild_v2",
            "official_split": "",
            "sha256": sha,
            "dhash": f"{dhash:016x}",
            "leaf": "",
            "group": "",
            "split": "test",
        }

    with ThreadPoolExecutor(max_workers=8) as pool:
        rows = list(pool.map(scan, paths))
    rows, exclusions = decontaminate(read_manifest(reference_manifest), rows)
    with output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    (destination / "README.source.md").write_bytes(fetch(WILD_ROOT + "/README.md"))
    provenance = {
        "dataset": "uqtwei2/PlantWild, plantwild_v2.zip",
        "revision": WILD_REVISION,
        "archive_sha256": WILD_SHA256,
        "license": "CC BY-NC-ND 4.0",
        "source": "https://tqwei05.github.io/PlantWild/",
        "authors": "Tianqi Wei, Zhi Chen, Zi Huang, Xin Yu",
        "role": "evaluation only; no training or validation selection",
        "reference_manifest": manifest_digest(reference_manifest),
        "external_manifest": manifest_digest(output),
        "label_mapping": PLANTWILD_LABELS,
        "images": len(rows),
        "exclusions": exclusions,
        "retained_images": sum(r["split"] == "test" for r in rows),
        "retained_groups": len({r["group"] for r in rows if r["split"] == "test"}),
        "limitations": [
            "Exact RGB hashes and dHash distance <=2 do not catch all web-image overlap",
            "Source disease aliases have not received a local agronomic label audit",
            "No healthy-class evaluation and no northern India sampling guarantee",
            "Foundation-model pretraining overlap is unknown",
        ],
    }
    output.with_suffix(".provenance.json").write_text(json.dumps(provenance, indent=2))
    return provenance


def evaluate_external(reference_manifest, external_manifest, bundles, output):
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    digest = manifest_digest(reference_manifest)
    provenance = json.loads(
        Path(external_manifest).with_suffix(".provenance.json").read_text()
    )
    external_digest = manifest_digest(external_manifest)
    allowed_training = {digest}
    ancestor = Path(reference_manifest)
    visited = set()
    while provenance["reference_manifest"] != manifest_digest(ancestor):
        ancestor_digest = manifest_digest(ancestor)
        if ancestor_digest in visited:
            raise ValueError("Cyclic training provenance")
        visited.add(ancestor_digest)
        expansion_path = ancestor.with_suffix(".provenance.json")
        expansion = (
            json.loads(expansion_path.read_text()) if expansion_path.exists() else {}
        )
        if expansion.get(
            "manifest_digest"
        ) != ancestor_digest or external_digest not in {
            expansion.get("protected_digest"),
            *expansion.get("additional_protected_manifests", {}).values(),
        }:
            raise ValueError(
                "Expanded training data has not been audited against this evaluation cohort"
            )
        ancestor = Path(expansion["parent_manifest"])
        if manifest_digest(ancestor) != expansion["parent_digest"]:
            raise ValueError("Parent training manifest changed")
        allowed_training.add(expansion["parent_digest"])
    if provenance["external_manifest"] != external_digest:
        raise ValueError("External audit does not match the supplied manifests")
    # Write model identities before evaluating. External labels never select a model.
    frozen = {
        "reference_manifest": digest,
        "external_manifest": manifest_digest(external_manifest),
        "models": [],
    }
    correctness = []
    for bundle in bundles:
        checkpoint = torch.load(bundle, map_location="cpu", weights_only=True)
        if checkpoint["training_manifest"] not in allowed_training:
            raise ValueError("Model and training manifest differ")
        frozen["models"].append(
            {
                "bundle": str(Path(bundle).resolve()),
                "sha256": file_sha256(bundle),
                "version": checkpoint["version"],
            }
        )
    frozen_path = output.with_suffix(".frozen.json")
    if frozen_path.exists() and json.loads(frozen_path.read_text()) != frozen:
        raise ValueError("Use a new output path for a changed evaluation cohort")
    frozen_path.write_text(json.dumps(frozen, indent=2))
    rows = read_manifest(external_manifest)
    selected = [i for i, row in enumerate(rows) if row["split"] == "test"]
    if not selected:
        raise ValueError("No external groups remain after the overlap audit")
    report = {"frozen": frozen, "data": provenance, "models": {}}
    for bundle in bundles:
        predictor = Predictor(bundle)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        predictor.model.to(device)
        dataset = Images([rows[i] for i in selected])
        dataset.transform = predictor.preprocess
        predictions = []
        with torch.inference_mode():
            for batch in DataLoader(dataset, batch_size=8, num_workers=4):
                predictions.append(
                    predictor.model(batch.to(device)).softmax(1).cpu().numpy()
                )
        probabilities = np.full(
            (len(rows), len(predictor.labels)), np.nan, dtype="float32"
        )
        probabilities[selected] = np.vstack(predictions)
        prefix = output.parent / f"{output.stem}-{predictor.version}"
        np.save(str(prefix) + ".probabilities.npy", probabilities)
        metrics = evaluate_predictions(
            rows,
            probabilities,
            predictor.labels,
            predictor.threshold,
            str(prefix) + ".metrics.json",
        )
        report["models"][predictor.version] = {
            "threshold": predictor.threshold,
            "test": {
                k: {
                    m: v[m]
                    for m in (
                        "samples",
                        "accuracy",
                        "macro_f1",
                        "coverage",
                        "accepted_accuracy",
                        "one_image_per_group",
                    )
                }
                for k, v in metrics.items()
            },
        }
        first_per_group = {}
        for i in selected:
            first_per_group.setdefault(rows[i]["group"], i)
        distinct = list(first_per_group.values())
        correct = np.asarray(
            [
                predictor.labels[int(probabilities[i].argmax())] == rows[i]["label"]
                for i in distinct
            ]
        )
        correctness.append((predictor.version, correct))
        print(
            json.dumps(
                {
                    "model": predictor.version,
                    "all": {
                        k: v
                        for k, v in report["models"][predictor.version]["test"].items()
                        if k.endswith("/all")
                    },
                }
            ),
            flush=True,
        )
        del predictor
    if len(correctness) > 1:
        before_version, before = correctness[0]
        report["paired_comparisons_to_first_model"] = {
            version: {
                "reference_model": before_version,
                **paired_accuracy_change(before, after),
            }
            for version, after in correctness[1:]
        }
    output.write_text(json.dumps(report, indent=2))
    return report
