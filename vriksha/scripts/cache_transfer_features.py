"""Freeze reusable DINOv2-Base descriptors for the complete development manifest."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import transformers

from compare_field_encoders import PREPROCESS, features, load_encoder
from vriksha.adaptation import save_json
from vriksha.catalog import CATALOG
from vriksha.data import check_manifest, manifest_digest
from vriksha.external import file_sha256


@torch.inference_mode()
def cache(manifest, image_cache, output, device, batch_size):
    rows = check_manifest(manifest, development_only=True)["images"]
    digest = manifest_digest(manifest)
    protocol_path = image_cache.with_name("protocol.json")
    protocol = json.loads(protocol_path.read_bytes())
    if (
        protocol["manifest_sha256"] != digest or protocol["all_data"] is not True
        or protocol["preprocess"] != PREPROCESS or protocol["unique_feature_rows"] != rows
        or protocol["labels"] != sorted(CATALOG)
    ):
        raise ValueError("Require the full image cache for the exact development manifest")
    images = np.load(image_cache, mmap_mode="r")
    size = PREPROCESS["crop"]
    if images.shape != (rows, 3, size, size) or images.dtype != np.float32:
        raise ValueError("Unexpected frozen image cache shape or dtype")
    output.mkdir(parents=True)
    print(f"Binding the frozen image cache for {rows} rows", flush=True)
    image_digest = file_sha256(image_cache)
    model, encoder = load_encoder("dinov2-base")
    model.eval().to(device)
    temporary = output / "features.partial.npy"
    descriptor_size = model.config.hidden_size * 2
    values = np.lib.format.open_memmap(
        temporary, mode="w+", dtype=np.float32, shape=(rows, descriptor_size),
    )
    start_time = perf_counter()
    for start in range(0, rows, batch_size):
        end = min(start + batch_size, rows)
        batch = torch.from_numpy(np.array(images[start:end])).to(device)
        with torch.autocast(device_type=device, dtype=torch.float16, enabled=device == "cuda"):
            output_values = features(model, "dinov2-base", batch).float().cpu().numpy()
        if not np.isfinite(output_values).all():
            raise ValueError(f"Nonfinite descriptor at batch starting at {start}")
        values[start:end] = output_values
        if (start // batch_size) % 64 == 0 or end == rows:
            print(f"Encoded {end}/{rows} rows", flush=True)
    values.flush()
    del values
    target = output / "features.npy"
    temporary.replace(target)
    save_json({
        "manifest_sha256": digest,
        "images_sha256": image_digest,
        "image_protocol_sha256": file_sha256(protocol_path),
        "features_sha256": file_sha256(target),
        "rows": rows,
        "dimensions": descriptor_size,
        "preprocess": PREPROCESS,
        "encoder": encoder,
        "device": device,
        "batch_size": batch_size,
        "precision": "float16 autocast" if device == "cuda" else "float32",
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "extraction_seconds": perf_counter() - start_time,
        "script_sha256": file_sha256(__file__),
    }, target.with_suffix(".json"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--image-cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    torch.set_num_threads(2)
    cache(args.manifest, args.image_cache, args.output, args.device, args.batch_size)


if __name__ == "__main__":
    main()
