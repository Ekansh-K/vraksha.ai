"""Cached feature extraction, transfer learning, and source-specific evaluation."""

import hashlib
import json
import time
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
import torch
from PIL import Image, ImageOps
from sklearn.decomposition import PCA
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from torch.utils.data import DataLoader, Dataset

from .catalog import CATALOG
from .data import check_manifest, manifest_digest, read_manifest
from .models import (
    DINO_PREPROCESS,
    DINO_REVISION,
    PREPROCESS,
    CompactClassifier,
    backbone,
    encode_images,
    transform,
)


class Images(Dataset):
    def __init__(self, rows, preprocess=None):
        self.rows, self.transform = rows, transform(preprocess)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        with Image.open(self.rows[index]["path"]) as original:
            image = ImageOps.exif_transpose(original).convert("RGB")
            return self.transform(image)


def extract(
    manifest, directory, kind="mobilenet", batch_size=64, preprocess=None, *,
    development_only=False,
):
    if development_only:
        check_manifest(manifest, development_only=True)
    else:
        check_manifest(manifest)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    digest = manifest_digest(manifest)
    preprocess = preprocess or (DINO_PREPROCESS if kind == "dinov2" else PREPROCESS)
    revision = DINO_REVISION if kind == "dinov2" else "torchvision-imagenet1k-v1"
    suffix = ""
    default = DINO_PREPROCESS if kind == "dinov2" else PREPROCESS
    if preprocess != default:
        suffix = (
            "-"
            + hashlib.sha256(
                json.dumps(preprocess, sort_keys=True).encode()
            ).hexdigest()[:8]
        )
    target = directory / f"{kind}-{digest[:12]}{suffix}.npy"
    meta = target.with_suffix(".json")
    if target.exists() and meta.exists():
        metadata = json.loads(meta.read_text())
        if (
            metadata.get("manifest") == digest
            and metadata.get("preprocess") == preprocess
            and (kind != "dinov2" or metadata.get("revision") == revision)
        ):
            return target
    rows = read_manifest(manifest)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(4)
    network, dimensions = backbone(kind)
    network.eval().to(device)
    temporary = target.with_suffix(".partial.npy")
    values = np.lib.format.open_memmap(
        temporary, mode="w+", dtype="float32", shape=(len(rows), dimensions)
    )
    start, offset = time.monotonic(), 0
    provenance = Path(manifest).with_suffix(".provenance.json")
    if provenance.exists():
        parent = json.loads(provenance.read_text())
        if parent.get("parent_manifest"):
            parent_path = Path(parent["parent_manifest"])
            if manifest_digest(parent_path) != parent["parent_digest"]:
                raise ValueError("Parent training manifest changed")
            old_rows = read_manifest(parent_path)
            parent_target = (
                directory / f"{kind}-{parent['parent_digest'][:12]}{suffix}.npy"
            )
            parent_meta = parent_target.with_suffix(".json")
            if (
                rows[: len(old_rows)] == old_rows
                and parent_target.exists()
                and parent_meta.exists()
            ):
                metadata = json.loads(parent_meta.read_text())
                if (
                    metadata["manifest"] == parent["parent_digest"]
                    and metadata["preprocess"] == preprocess
                    and (kind != "dinov2" or metadata.get("revision") == revision)
                ):
                    cached = np.load(parent_target, mmap_mode="r")
                    if cached.shape == (len(old_rows), dimensions):
                        values[: len(old_rows)] = cached
                        offset = len(old_rows)
                        print(
                            f"{kind}: reused {offset} verified parent features",
                            flush=True,
                        )
    loader = DataLoader(
        Images(rows[offset:], preprocess),
        batch_size=batch_size,
        num_workers=4,
        pin_memory=device == "cuda",
    )
    with torch.inference_mode():
        for batch_number, batch in enumerate(loader, 1):
            encoded = encode_images(network, batch.to(device)).cpu().numpy()
            values[offset : offset + len(batch)] = encoded
            offset += len(batch)
            if batch_number % 20 == 0 or offset == len(rows):
                print(
                    f"{kind}: {offset}/{len(rows)} images, {time.monotonic() - start:.0f}s",
                    flush=True,
                )
    values.flush()
    del values
    temporary.replace(target)
    meta.write_text(
        json.dumps(
            {
                "manifest": digest,
                "kind": kind,
                "preprocess": preprocess,
                "revision": revision,
                "rows": len(rows),
                "seconds": time.monotonic() - start,
            },
            indent=2,
        )
    )
    return target


def partition(rows, split, sources):
    # One representative per duplicate component prevents repeated photos dominating fits.
    seen, result = set(), []
    for i, row in enumerate(rows):
        if (
            row["split"] == split
            and row["source"] in sources
            and row["group"] not in seen
        ):
            seen.add(row["group"])
            result.append(i)
    return np.asarray(result, dtype=int)


def choose_threshold(probabilities, truth, target_precision=0.9, domains=None):
    confidence = probabilities.max(1)
    correct = probabilities.argmax(1) == truth
    domains = np.asarray(
        domains if domains is not None else ["validation"] * len(truth)
    )
    for threshold in np.linspace(0.5, 0.99, 50):
        accepted = confidence >= threshold
        by_source = {}
        passes = True
        for domain in np.unique(domains):
            mask = domains == domain
            selected = accepted & mask
            accuracy = float(correct[selected].mean()) if selected.any() else None
            by_source[str(domain)] = {
                "samples": int(mask.sum()),
                "accepted": int(selected.sum()),
                "accepted_accuracy": accuracy,
            }
            if (
                selected.sum() < min(30, mask.sum())
                or accuracy is None
                or accuracy < target_precision
            ):
                passes = False
        if passes:
            return float(threshold), {
                "method": "target accepted accuracy met separately for every validation source",
                "target_accuracy": target_precision,
                "minimum_accepted_per_source": 30,
                "accepted": int(accepted.sum()),
                "samples": len(truth),
                "accepted_accuracy": float(correct[accepted].mean()),
                "unknown_input_validation": False,
                "by_source": by_source,
            }
    return 1.01, {
        "method": "no threshold met the per-source validation target; abstain on all",
        "target_accuracy": target_precision,
        "minimum_accepted_per_source": 30,
        "samples": len(truth),
        "unknown_input_validation": False,
        "source_samples": {
            str(d): int((domains == d).sum()) for d in np.unique(domains)
        },
    }


def summarize(probabilities, truth, labels, threshold):
    if not len(truth) or not np.isfinite(probabilities).all():
        raise ValueError(
            "Evaluation requires finite predictions for every selected image"
        )
    predictions = probabilities.argmax(1)
    accepted = probabilities.max(1) >= threshold
    return {
        "samples": len(truth),
        "accuracy": float(accuracy_score(truth, predictions)),
        "accuracy_95_wilson": wilson_interval(
            int((truth == predictions).sum()), len(truth)
        ),
        "coverage_curve": coverage_curve(probabilities, truth),
        "macro_f1": float(
            f1_score(
                truth,
                predictions,
                labels=np.unique(truth),
                average="macro",
                zero_division=0,
            )
        ),
        "coverage": float(accepted.mean()),
        "accepted_accuracy": float((predictions[accepted] == truth[accepted]).mean())
        if accepted.any()
        else None,
        "per_class": classification_report(
            truth,
            predictions,
            labels=np.arange(len(labels)),
            target_names=labels,
            output_dict=True,
            zero_division=0,
        ),
        "confusion_matrix": confusion_matrix(
            truth, predictions, labels=np.arange(len(labels))
        ).tolist(),
    }


def evaluate_predictions(rows, probabilities, labels, threshold, output):
    truth = np.asarray([labels.index(r["label"]) for r in rows])
    report = {}
    for source in sorted({r["source"] for r in rows}):
        for crop in ["all", "tomato", "potato", "maize", "pepper"]:
            indices = [
                i
                for i, r in enumerate(rows)
                if r["split"] == "test"
                and r["source"] == source
                and (crop == "all" or r["crop"] == crop)
            ]
            if indices:
                key = f"{source}/{crop}"
                report[key] = summarize(
                    probabilities[indices], truth[indices], labels, threshold
                )
                distinct = {}
                for i in indices:
                    distinct.setdefault(rows[i]["group"], i)
                group_indices = list(distinct.values())
                group_report = summarize(
                    probabilities[group_indices],
                    truth[group_indices],
                    labels,
                    threshold,
                )
                report[key]["one_image_per_group"] = group_report
                report[key]["supported_test_labels"] = sorted(
                    {rows[i]["label"] for i in indices}
                )
                report[key]["missing_test_labels"] = [
                    l
                    for l in labels
                    if (crop == "all" or CATALOG[l]["crop"] == crop)
                    and l not in report[key]["supported_test_labels"]
                ]
    Path(output).write_text(json.dumps(report, indent=2))
    return report


def wilson_interval(correct, total):
    """Binomial interval conditional on the sampled cohort, not a farm-trial claim."""
    if not total:
        return None
    p, z = correct / total, 1.96
    denominator = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denominator
    margin = (
        z * ((p * (1 - p) / total + z * z / (4 * total * total)) ** 0.5) / denominator
    )
    return [float(max(0, center - margin)), float(min(1, center + margin))]


def coverage_curve(probabilities, truth):
    confidence = probabilities.max(1)
    correct = probabilities.argmax(1) == truth
    result = []
    for threshold in (0.0, 0.5, 0.7, 0.8, 0.9, 0.95, 0.99, 1.01):
        selected = confidence >= threshold
        n, right = int(selected.sum()), int(correct[selected].sum())
        result.append(
            {
                "threshold": threshold,
                "accepted": n,
                "coverage": n / len(truth),
                "accepted_accuracy": right / n if n else None,
                "accepted_accuracy_95_wilson": wilson_interval(right, n),
            }
        )
    return result


def train_compact(
    manifest, directory, sources=("plantvillage",), steps=500, max_per_class=500
):
    directory = Path(directory)
    feature_path = extract(manifest, directory)
    rows, labels = read_manifest(manifest), sorted(CATALOG)
    values = np.load(feature_path, mmap_mode="r")
    train = partition(rows, "train", sources)
    val = partition(rows, "val", sources)
    y = np.asarray([labels.index(r["label"]) for r in rows])
    rng = np.random.default_rng(42)
    train = np.concatenate(
        [
            rng.permutation(train[y[train] == i])[:max_per_class]
            for i in range(len(labels))
        ]
    )
    torch.manual_seed(42)
    torch.set_num_threads(4)
    # Fit feature normalization to training data only, then fold it into the head.
    scaler = StandardScaler().fit(values[train])
    x_train = torch.from_numpy(scaler.transform(values[train]).astype("float32"))
    x_val = torch.from_numpy(scaler.transform(values[val]).astype("float32"))
    y_train, y_val = torch.from_numpy(y[train]), torch.from_numpy(y[val])
    weights = len(train) / (len(labels) * np.bincount(y[train], minlength=len(labels)))
    if not np.isfinite(weights).all():
        raise ValueError("Every class requires training images")
    head = torch.nn.Linear(values.shape[1], len(labels))
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.01, weight_decay=0.01)
    loss_fn = torch.nn.CrossEntropyLoss(
        weight=torch.tensor(weights, dtype=torch.float32)
    )
    best_loss, best, best_step = float("inf"), None, 0
    for step in range(steps):
        optimizer.zero_grad()
        loss = loss_fn(head(x_train), y_train)
        loss.backward()
        optimizer.step()
        if step % 10 == 0:
            with torch.no_grad():
                val_loss = torch.nn.functional.cross_entropy(head(x_val), y_val).item()
            if val_loss < best_loss:
                best_loss, best_step = val_loss, step
                best = {k: v.detach().clone() for k, v in head.state_dict().items()}
    head.load_state_dict(best)
    with torch.no_grad():
        probabilities = (
            head(torch.tensor(scaler.transform(values).astype("float32")))
            .softmax(1)
            .numpy()
        )
    acceptance_val = partition(rows, "val", ("plantvillage", "plantdoc"))
    threshold, selection = choose_threshold(
        probabilities[acceptance_val],
        y[acceptance_val],
        domains=[rows[i]["source"] for i in acceptance_val],
    )
    network = CompactClassifier(len(labels), pretrained=True)
    with torch.no_grad():
        network.head.weight.copy_(
            head.weight / torch.tensor(scaler.scale_, dtype=torch.float32)
        )
        network.head.bias.copy_(
            head.bias
            - torch.sum(
                network.head.weight * torch.tensor(scaler.mean_, dtype=torch.float32),
                dim=1,
            )
        )
    run = {
        "sources": list(sources),
        "steps": steps,
        "max_per_class": max_per_class,
        "seed": 42,
    }
    run_id = hashlib.sha256(json.dumps(run, sort_keys=True).encode()).hexdigest()[:6]
    version = (
        "compact-"
        + ("mixed" if "plantdoc" in sources else "village")
        + "-"
        + manifest_digest(manifest)[:10]
        + "-"
        + run_id
    )
    bundle = directory / f"{version}.pt"
    checkpoint = {
        "schema": 1,
        "version": version,
        "labels": labels,
        "preprocess": PREPROCESS,
        "training_manifest": manifest_digest(manifest),
        "training_sources": list(sources),
        "threshold": threshold,
        "threshold_selection": selection,
        "state_dict": network.state_dict(),
        "training": {
            "method": "frozen MobileNetV3 Small + trained linear head",
            "best_step": best_step,
            "train_groups": len(train),
            "val_groups": len(val),
            "max_per_class": max_per_class,
            "run": run,
        },
    }
    torch.save(checkpoint, bundle)
    np.save(directory / f"{version}.probabilities.npy", probabilities)
    report = evaluate_predictions(
        rows, probabilities, labels, threshold, directory / f"{version}.metrics.json"
    )
    print(
        json.dumps(
            {
                "bundle": str(bundle),
                "threshold": threshold,
                "test": {
                    k: {m: v[m] for m in ("samples", "accuracy", "coverage")}
                    for k, v in report.items()
                },
            },
            indent=2,
        )
    )
    return bundle


def train_baseline(manifest, directory, max_per_class=500):
    """Repaired notebook-style HOG/LBP/color + ResNet RBF SVM baseline.

    Use the same --max-per-class training cap for any paired model comparison.
    """
    from .traditional import extract_traditional

    directory = Path(directory)
    rows, labels = read_manifest(manifest), sorted(CATALOG)
    cnn = np.load(extract(manifest, directory, kind="resnet"), mmap_mode="r")
    cache = directory / f"traditional-{manifest_digest(manifest)[:12]}.npy"
    if not cache.exists():
        extract_traditional(rows, cache)
    traditional = np.load(cache, mmap_mode="r")
    indices = partition(rows, "train", ("plantvillage",))
    y = np.asarray([labels.index(r["label"]) for r in rows])
    rng = np.random.default_rng(42)
    selected = np.concatenate(
        [
            rng.permutation(indices[y[indices] == i])[:max_per_class]
            for i in range(len(labels))
        ]
    )
    # Separate block scalers preserve the original feature-fusion approach.
    trad_scaler, cnn_scaler = (
        StandardScaler().fit(traditional[selected]),
        StandardScaler().fit(cnn[selected]),
    )
    x_train = np.concatenate(
        [
            trad_scaler.transform(traditional[selected]),
            cnn_scaler.transform(cnn[selected]),
        ],
        axis=1,
    )
    pipeline = make_pipeline(
        PCA(
            n_components=min(256, len(selected) - 1),
            svd_solver="randomized",
            random_state=42,
        ),
        SVC(
            C=10,
            gamma="scale",
            class_weight="balanced",
            probability=True,
            random_state=42,
        ),
    )
    pipeline.fit(x_train, y[selected])
    predictions = []
    for start in range(0, len(rows), 256):
        features = np.concatenate(
            [
                trad_scaler.transform(traditional[start : start + 256]),
                cnn_scaler.transform(cnn[start : start + 256]),
            ],
            axis=1,
        )
        predictions.append(pipeline.predict_proba(features))
    probabilities = np.vstack(predictions)
    np.save(directory / "hybrid-svm.probabilities.npy", probabilities)
    val = partition(rows, "val", ("plantvillage", "plantdoc"))
    threshold, selection = choose_threshold(
        probabilities[val], y[val], domains=[rows[i]["source"] for i in val]
    )
    joblib.dump(
        {
            "schema": 1,
            "model": pipeline,
            "traditional_scaler": trad_scaler,
            "cnn_scaler": cnn_scaler,
            "labels": labels,
            "manifest": manifest_digest(manifest),
            "threshold": threshold,
            "threshold_selection": selection,
            "train_indices": selected.tolist(),
            "max_per_class": max_per_class,
        },
        directory / "hybrid-svm.joblib",
    )
    return evaluate_predictions(
        rows, probabilities, labels, threshold, directory / "hybrid-svm.metrics.json"
    )


class LabeledImages(Images):
    def __init__(self, rows, labels, augment=False):
        super().__init__(rows)
        self.labels = labels
        if augment:
            from torchvision import transforms

            self.transform = transforms.Compose(
                [
                    transforms.RandomResizedCrop(224, scale=(0.65, 1.0)),
                    transforms.RandomHorizontalFlip(),
                    transforms.RandomRotation(15),
                    transforms.ColorJitter(
                        brightness=0.25, contrast=0.25, saturation=0.2
                    ),
                    transforms.RandomApply(
                        [transforms.GaussianBlur(3, sigma=(0.1, 1.2))], p=0.15
                    ),
                    transforms.ToTensor(),
                    transforms.Normalize(PREPROCESS["mean"], PREPROCESS["std"]),
                ]
            )

    def __getitem__(self, index):
        return super().__getitem__(index), self.labels.index(self.rows[index]["label"])


def fine_tune(manifest, bundle, directory, epochs=4, batch_size=64, max_per_class=500):
    """Unfreeze the compact CNN on mixed sources, with training-only augmentation."""
    torch.manual_seed(42)
    torch.set_num_threads(4)
    directory = Path(directory)
    checkpoint = torch.load(bundle, map_location="cpu", weights_only=True)
    if checkpoint.get("schema") != 1:
        raise ValueError(
            "fine-tune requires a compact MobileNet bundle; use train-representation for frozen backbones"
        )
    if checkpoint["training_manifest"] != manifest_digest(manifest):
        raise ValueError("Warm-start bundle and training manifest differ")
    rows, labels = read_manifest(manifest), checkpoint["labels"]
    indices = partition(rows, "train", ("plantvillage", "plantdoc"))
    rng = np.random.default_rng(42)
    selected = []
    for label in labels:
        # Retain field training examples first; fill the class cap with controlled images.
        field = [
            i
            for i in indices
            if rows[i]["label"] == label and rows[i]["source"] == "plantdoc"
        ]
        lab = [
            i
            for i in indices
            if rows[i]["label"] == label and rows[i]["source"] == "plantvillage"
        ]
        selected.extend(list(rng.permutation(field)[: max_per_class // 2]))
        selected.extend(
            list(
                rng.permutation(lab)[
                    : max_per_class - min(len(field), max_per_class // 2)
                ]
            )
        )
    train_rows = [rows[i] for i in selected]
    pair_counts = Counter((r["label"], r["source"]) for r in train_rows)
    source_counts = {
        label: len({r["source"] for r in train_rows if r["label"] == label})
        for label in labels
    }
    weights = [
        1.0 / (pair_counts[(r["label"], r["source"])] * source_counts[r["label"]])
        for r in train_rows
    ]
    sampler = torch.utils.data.WeightedRandomSampler(
        weights,
        len(train_rows),
        replacement=True,
        generator=torch.Generator().manual_seed(42),
    )
    loader = DataLoader(
        LabeledImages(train_rows, labels, augment=True),
        batch_size=batch_size,
        sampler=sampler,
        num_workers=4,
        pin_memory=True,
    )
    validation = partition(rows, "val", ("plantvillage", "plantdoc"))
    validation_rows = [rows[i] for i in validation]
    val_loader = DataLoader(
        LabeledImages(validation_rows, labels), batch_size=batch_size, num_workers=4
    )
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = CompactClassifier(len(labels))
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0001, weight_decay=0.01)
    best_score, best_state, history = -1, None, []
    for epoch in range(epochs):
        model.train()
        losses = []
        started = time.monotonic()
        for images, targets in loader:
            optimizer.zero_grad()
            loss = torch.nn.functional.cross_entropy(
                model(images.to(device)), targets.to(device)
            )
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        model.eval()
        predictions, truths = [], []
        with torch.inference_mode():
            for images, targets in val_loader:
                predictions.extend(model(images.to(device)).argmax(1).cpu().tolist())
                truths.extend(targets.tolist())
        by_source = {}
        for source in sorted({r["source"] for r in validation_rows}):
            positions = [
                i for i, r in enumerate(validation_rows) if r["source"] == source
            ]
            by_source[source] = float(
                f1_score(
                    np.asarray(truths)[positions],
                    np.asarray(predictions)[positions],
                    labels=np.unique(np.asarray(truths)[positions]),
                    average="macro",
                    zero_division=0,
                )
            )
        score = float(np.mean(list(by_source.values())))
        history.append(
            {
                "epoch": epoch + 1,
                "loss": float(np.mean(losses)),
                "validation_macro_f1": by_source,
                "selection_score": score,
                "seconds": time.monotonic() - started,
            }
        )
        print(json.dumps(history[-1]), flush=True)
        if score > best_score:
            best_score = score
            best_state = {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            }
    model.load_state_dict(best_state)
    model.eval()
    all_loader = DataLoader(Images(rows), batch_size=batch_size, num_workers=4)
    outputs = []
    with torch.inference_mode():
        for images in all_loader:
            outputs.append(model(images.to(device)).softmax(1).cpu().numpy())
    probabilities = np.vstack(outputs)
    truth = np.asarray([labels.index(r["label"]) for r in rows])
    threshold, selection = choose_threshold(
        probabilities[validation],
        truth[validation],
        domains=[rows[i]["source"] for i in validation],
    )
    run = {
        "warm_start_sha256": hashlib.sha256(Path(bundle).read_bytes()).hexdigest(),
        "warm_start_version": checkpoint["version"],
        "epochs": epochs,
        "batch_size": batch_size,
        "max_per_class": max_per_class,
        "seed": 42,
    }
    run_id = hashlib.sha256(json.dumps(run, sort_keys=True).encode()).hexdigest()[:6]
    checkpoint.update(
        state_dict=best_state,
        version="finetuned-mixed-" + manifest_digest(manifest)[:10] + "-" + run_id,
        threshold=threshold,
        threshold_selection=selection,
        training_sources=["plantvillage", "plantdoc"],
        training={
            "method": "full CNN fine-tuning with training-only augmentation",
            "epochs": history,
            "selection": "mean validation macro F1 across sources; no test selection",
            "train_groups": len(train_rows),
            "max_per_class": max_per_class,
            "run": run,
        },
    )
    target = directory / f"{checkpoint['version']}.pt"
    torch.save(checkpoint, target)
    np.save(directory / f"{checkpoint['version']}.probabilities.npy", probabilities)
    evaluate_predictions(
        rows, probabilities, labels, threshold, target.with_suffix(".metrics.json")
    )
    print(f"Saved {target}", flush=True)
    return target
