"""Deterministic training-only corruption features for frozen visual encoders."""

import hashlib
import io
import json
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageFilter, ImageOps
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from .data import manifest_digest
from .models import DINO_REVISION, backbone, encode_images, transform

AUGMENTATION = {
    "recipe": "augmix-corruptions-v1",
    "severity": 3,
    "mixture_width": 3,
    "seed": 42,
}

PROFILES = ("none", "lighting", "blur", "resolution", "jpeg", "moderate", "augmix")


def augment_image(image, seed, profile="moderate"):
    """One-factor ablations use the same draw as the corresponding combined factor."""
    if profile not in PROFILES:
        raise ValueError("Unknown augmentation profile")
    if profile == "augmix":
        return corrupt_training_image(image, seed)
    rng = random.Random(seed)
    brightness, contrast = rng.uniform(0.75, 1.25), rng.uniform(0.85, 1.15)
    blur, side, quality = (
        rng.uniform(0.2, 0.9),
        rng.randint(144, 224),
        rng.randint(55, 90),
    )
    if profile in {"lighting", "moderate"}:
        image = ImageEnhance.Contrast(
            ImageEnhance.Brightness(image).enhance(brightness)
        ).enhance(contrast)
    if profile in {"blur", "moderate"}:
        image = image.filter(ImageFilter.GaussianBlur(blur))
    if profile in {"resolution", "moderate"}:
        image = ImageOps.contain(
            image, (side, side), method=Image.Resampling.BILINEAR
        ).resize(image.size, Image.Resampling.BILINEAR)
    if profile in {"jpeg", "moderate"}:
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=quality)
        with Image.open(io.BytesIO(buffer.getvalue())) as decoded:
            image = decoded.convert("RGB")
    return image


def corrupt_training_image(image, seed):
    """AugMix plus lighting, optical blur, and resolution loss; no label changes."""
    rng = random.Random(seed)
    image = ImageOps.contain(image, (384, 384), method=Image.Resampling.BICUBIC)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        image = transforms.AugMix(severity=3, mixture_width=3)(image)
    if rng.random() < 0.65:
        image = ImageEnhance.Brightness(image).enhance(rng.uniform(0.45, 1.7))
    if rng.random() < 0.4:
        image = image.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 2.0)))
    if rng.random() < 0.4:
        side = rng.randint(64, 160)
        small = ImageOps.contain(image, (side, side), method=Image.Resampling.BILINEAR)
        image = small.resize(image.size, Image.Resampling.BILINEAR)
    return image


class AugmentedImages(Dataset):
    def __init__(self, rows, preprocess):
        if any(row["split"] != "train" for row in rows):
            raise ValueError("Augmentation features may only use training images")
        self.rows, self.transform = rows, transform(preprocess)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        seed = int(hashlib.sha256(f"42:{row['group']}".encode()).hexdigest()[:8], 16)
        with Image.open(row["path"]) as original:
            image = ImageOps.exif_transpose(original).convert("RGB")
            return self.transform(corrupt_training_image(image, seed))


def augmented_features(
    manifest, rows, indices, directory, encoder, preprocess, batch_size
):
    metadata = {
        "manifest": manifest_digest(manifest),
        "indices": indices.tolist(),
        "encoder": encoder,
        "preprocess": preprocess,
        "revision": DINO_REVISION,
        "augmentation": AUGMENTATION,
    }
    identity = hashlib.sha256(
        json.dumps(metadata, sort_keys=True).encode()
    ).hexdigest()[:16]
    target = Path(directory) / f"augmentation-{encoder}-{identity}.npy"
    if (
        target.exists()
        and target.with_suffix(".json").exists()
        and json.loads(target.with_suffix(".json").read_text()) == metadata
    ):
        return np.load(target)
    dataset = AugmentedImages([rows[i] for i in indices], preprocess)
    network, dimensions = backbone(encoder)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    network.eval().to(device)
    result = np.empty((len(indices), dimensions), dtype="float32")
    offset = 0
    with torch.inference_mode():
        for batch in DataLoader(dataset, batch_size=batch_size, num_workers=4):
            encoded = encode_images(network, batch.to(device)).cpu().numpy()
            result[offset : offset + len(batch)] = encoded
            offset += len(batch)
            if offset % (batch_size * 20) == 0:
                print(
                    f"{encoder} training augmentation {offset}/{len(indices)}",
                    flush=True,
                )
    np.save(target, result)
    target.with_suffix(".json").write_text(json.dumps(metadata, indent=2))
    return result
