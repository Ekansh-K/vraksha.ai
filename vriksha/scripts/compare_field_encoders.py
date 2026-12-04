"""Compare frozen 224-pixel encoders across withheld field collections."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
from torch.utils.data import DataLoader
from torchvision import models

from vriksha.adaptation import save_json
from vriksha.catalog import CATALOG
from vriksha.data import check_manifest, manifest_digest, read_manifest
from vriksha.external import file_sha256, paired_accuracy_change
from vriksha.generalization import source_fold
from vriksha.models import DINO_MODEL, DINO_REVISION, descriptor_features, image_config
from vriksha.representation import source_class_weights
from vriksha.training import Images, summarize

DINOV2 = {
    "dinov2-small": (DINO_MODEL, DINO_REVISION),
    "dinov2-base": ("facebook/dinov2-base", "f9e44c814b77203eaa57a6bdbbd535f21ede1415"),
}
DINOV3 = {
    "dinov3-small": ("vit_small_patch16_dinov3", "3bf4720a82ec2066db88137180ff1f83a675cef0"),
    "dinov3-base": ("vit_base_patch16_dinov3", "c6a5fb7d12bbd3cf3b0079253141c3332aaed7da"),
}
CNN = {
    "mobilenet-small": (models.mobilenet_v3_small, models.MobileNet_V3_Small_Weights.IMAGENET1K_V1),
    "mobilenet-large": (models.mobilenet_v3_large, models.MobileNet_V3_Large_Weights.IMAGENET1K_V2),
    "efficientnet-b0": (models.efficientnet_b0, models.EfficientNet_B0_Weights.IMAGENET1K_V1),
}
ENCODERS = (*DINOV2, *DINOV3, *CNN)
PREPROCESS = image_config("dinov2", "full", 224)


def load_encoder(name):
    if name in DINOV2:
        from transformers import Dinov2Model

        repo, revision = DINOV2[name]
        model = Dinov2Model.from_pretrained(repo, revision=revision, use_safetensors=True)
        return model, {"weights": repo, "revision": revision}
    if name in DINOV3:
        import timm
        from huggingface_hub import hf_hub_download
        from safetensors.torch import load_file

        architecture, revision = DINOV3[name]
        repo = f"timm/{architecture}.lvd1689m"
        checkpoint = hf_hub_download(repo, "model.safetensors", revision=revision)
        model = timm.create_model(architecture, pretrained=False, num_classes=0, img_size=224)
        model.load_state_dict(load_file(checkpoint), strict=True)
        return model, {"weights": repo, "revision": revision, "weights_sha256": file_sha256(checkpoint)}
    factory, weights = CNN[name]
    model = factory(weights=weights)
    model.classifier = torch.nn.Identity()
    return model, {"weights": weights.url, "revision": weights.name}


def features(model, name, images):
    if name in CNN:
        return descriptor_features(model(images).float(), "global")
    if name in DINOV2:
        tokens = model(pixel_values=images).last_hidden_state
        first_patch = 1
    else:
        tokens = model.forward_features(images)
        first_patch = model.num_prefix_tokens
    return token_descriptor(tokens, first_patch)


def token_descriptor(tokens, first_patch):
    # DINOv3 register tokens are excluded from the mean of image patches.
    tokens = tokens.float()
    descriptor = torch.cat([tokens[:, 0], tokens[:, first_patch:].mean(1)], dim=1)
    return descriptor_features(descriptor, "cls_patch")


@torch.inference_mode()
def prepare_images(rows, indices, batch_size):
    dataset = Images([rows[i] for i in indices], PREPROCESS)
    side = PREPROCESS["crop"]
    images = torch.empty((len(dataset), 3, side, side), dtype=torch.float32)
    print(f"Preparing {len(dataset)} shared photo inputs", flush=True)
    start = 0
    for step, batch in enumerate(DataLoader(dataset, batch_size=batch_size), start=1):
        end = start + len(batch)
        images[start:end].copy_(batch)
        start = end
        if step % 100 == 0 or start == len(dataset):
            print(f"Prepared {start}/{len(dataset)} photos", flush=True)
    return images


@torch.inference_mode()
def prepare_image_cache(rows, indices, path):
    if path.exists():
        return np.load(path, mmap_mode="r")
    dataset = Images([rows[i] for i in indices], PREPROCESS)
    side = PREPROCESS["crop"]
    partial = path.with_suffix(".partial.npy")
    cache = np.lib.format.open_memmap(
        partial, mode="w+", dtype=np.float32, shape=(len(dataset), 3, side, side),
    )
    print(f"Preparing {len(dataset)} shared photo inputs on disk", flush=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for start in range(0, len(dataset), 128):
            end = min(start + 128, len(dataset))
            for index, image in enumerate(pool.map(dataset.__getitem__, range(start, end)), start):
                cache[index] = image.numpy()
            if start % 2048 == 0 or end == len(dataset):
                print(f"Prepared {end}/{len(dataset)} photos", flush=True)
    cache.flush()
    del cache
    partial.replace(path)
    return np.load(path, mmap_mode="r")


@torch.inference_mode()
def run_encoder(name, rows, indices, images, folds, labels, device, batch_size, amp, full):
    model, weight_info = load_encoder(name)
    model.eval().to(device)
    started = perf_counter()
    encoded = []
    for start in range(0, len(images), batch_size):
        batch = images[start:start + batch_size]
        if isinstance(batch, np.ndarray):
            batch = torch.from_numpy(batch.copy())
        with torch.autocast(device_type=device, dtype=torch.float16, enabled=amp):
            encoded.append(features(model, name, batch.to(device)).float().cpu().numpy())
        if full and start % (batch_size * 200) == 0:
            print(f"{name}: encoded {start + len(batch)}/{len(images)}", flush=True)
    values = np.concatenate(encoded)
    if not np.isfinite(values).all():
        raise ValueError("The encoder returned nonfinite features")
    seconds = perf_counter() - started
    positions = {index: pos for pos, index in enumerate(indices)}
    truth = np.asarray([labels.index(row["label"]) for row in rows])

    def for_rows(selected):
        return values[[positions[i] for i in selected]]

    sources = {}
    def score(train, val):
        head = LogisticRegression(C=10, max_iter=1000, random_state=42)
        with threadpool_limits(limits=4):
            head.fit(for_rows(train), truth[train], sample_weight=source_class_weights(rows, train))
            probability = head.predict_proba(for_rows(val))
        return probability

    def metrics(train, val, probability):
        return {
            "fit_rows": len(train), "fit_groups": len({rows[i]["group"] for i in train}),
            "validation": val.tolist(),
            "predictions": probability.argmax(1).tolist(),
            **summarize(probability, truth[val], labels, 1.01),
        }

    inclusive = None
    if full:
        train = np.asarray([i for i, row in enumerate(rows) if row["split"] == "train"])
        val = np.asarray([i for i, row in enumerate(rows) if row["split"] == "val"])
        probability = score(train, val)
        inclusive = metrics(train, val, probability)
        for category, mask in (
            ("field", np.asarray([rows[i]["source"] != "plantvillage" for i in val])),
            ("plantvillage", np.asarray([rows[i]["source"] == "plantvillage" for i in val])),
        ):
            inclusive[category] = metrics(train, val[mask], probability[mask])
    for source, (train, val) in folds.items():
        if full:
            all_val = np.asarray([i for i, row in enumerate(rows) if row["source"] == source and row["split"] == "val"])
            probability = score(train, all_val)
            positions_by_index = {i: k for k, i in enumerate(all_val)}
            sources[source] = metrics(train, val, probability[[positions_by_index[i] for i in val]])
            sources[source]["all_validation_rows"] = metrics(train, all_val, probability)
        else:
            sources[source] = metrics(train, val, score(train, val))
        print(f"{name}: scored {source}", flush=True)

    model.cpu()
    first_validation = next(iter(folds.values()))[1]
    samples = [torch.as_tensor(np.array(images[positions[i]])).unsqueeze(0)
               if full else images[positions[i]].unsqueeze(0) for i in first_validation[:16]]
    for image in samples[:3]:
        features(model, name, image)
    timings = []
    for image in samples:
        start = perf_counter()
        features(model, name, image)
        timings.append((perf_counter() - start) * 1_000)

    return {
        **weight_info,
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "features": values.shape[1], "extraction_seconds": seconds,
        "cpu_forward": {
            "threads": torch.get_num_threads(), "samples": len(timings),
            "p50_ms": float(np.median(timings)), "p95_ms": float(np.percentile(timings, 95)),
        },
        "mean_source_macro_f1": float(np.mean([source["macro_f1"] for source in sources.values()])),
        "sources": sources,
        "inclusive": inclusive,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--encoders", nargs="+", choices=ENCODERS, default=ENCODERS)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-per-class", type=int, default=96)
    parser.add_argument("--all-data", action="store_true", help="Use every verified train and validation row")
    parser.add_argument("--amp", action="store_true", help="Use half-precision autocast for CUDA feature extraction")
    args = parser.parse_args()
    if args.batch_size < 1 or args.max_per_class < 2:
        parser.error("Use a positive batch size and at least two training groups per class")
    if args.amp and args.device != "cuda":
        parser.error("--amp requires CUDA")
    check_manifest(args.manifest, development_only=True)
    rows, labels = read_manifest(args.manifest), sorted(CATALOG)
    sources = sorted({row["source"] for row in rows if row["split"] == "val" and row["source"] != "plantvillage"})
    folds = {source: source_fold(rows, labels, source, args.max_per_class, all_rows=args.all_data) for source in sources}
    if not folds:
        parser.error("The manifest needs at least one field collection with validation groups")
    indices = list(range(len(rows))) if args.all_data else sorted({i for train, val in folds.values() for i in (*train, *val)})
    identity = {
        "manifest_sha256": manifest_digest(args.manifest), "script_sha256": file_sha256(__file__),
        "device": args.device, "batch_size": args.batch_size,
        "max_per_class": None if args.all_data else args.max_per_class,
        "all_data": args.all_data, "amp": args.amp,
        "preprocess": PREPROCESS, "labels": labels, "unique_feature_rows": len(indices),
        "sources": sources, "torch": torch.__version__,
        "scope": "Collection-held-out development data; no protected evaluation or promotion",
    }
    args.output.mkdir(parents=True, exist_ok=True)
    protocol = args.output / "protocol.json"
    if protocol.exists():
        if json.loads(protocol.read_bytes()) != identity:
            raise ValueError("Comparison protocol changed. Use a new output directory.")
    torch.set_num_threads(2)
    images = None
    if any(not (args.output / f"{name}.json").exists() for name in args.encoders):
        for i in indices:
            row = rows[i]
            if not row.get("file_sha256") or file_sha256(row["path"]) != row["file_sha256"]:
                raise ValueError(f"Image bytes do not match manifest: {row['path']}")
        if not protocol.exists():
            save_json(identity, protocol)
        images = (prepare_image_cache(rows, indices, args.output / "inputs.npy")
                  if args.all_data else prepare_images(rows, indices, args.batch_size))
    report = {}
    for name in args.encoders:
        path = args.output / f"{name}.json"
        if path.exists():
            report[name] = json.loads(path.read_bytes())
        else:
            print(f"Extracting {name} on {len(indices)} photos", flush=True)
            report[name] = run_encoder(name, rows, indices, images, folds, labels, args.device,
                                       args.batch_size, args.amp, args.all_data)
            save_json(report[name], path)
        print(name, round(report[name]["mean_source_macro_f1"], 4), flush=True)
    baseline = report.get("dinov2-small")
    if baseline:
        for result in report.values():
            for source, fold in result["sources"].items():
                actual = np.asarray([labels.index(rows[i]["label"]) for i in fold["validation"]])
                reference = baseline["sources"][source]
                if fold["validation"] != reference["validation"]:
                    raise ValueError("Encoder validation rows differ")
                fold["paired_against_dinov2_small"] = paired_accuracy_change(
                    np.asarray(reference["predictions"]) == actual, np.asarray(fold["predictions"]) == actual,
                )
    save_json(report, args.output / "results.json")


if __name__ == "__main__":
    main()
