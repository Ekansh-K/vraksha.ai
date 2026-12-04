"""Shared transforms and model loading for training and inference."""

import io
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torchvision import models, transforms

from .catalog import CATALOG, CROPS

PREPROCESS = {
    "resize": 256,
    "crop": 224,
    "mean": [0.485, 0.456, 0.406],
    "std": [0.229, 0.224, 0.225],
}
DINO_PREPROCESS = {**PREPROCESS, "interpolation": "bicubic"}
DINO_MODEL = "facebook/dinov2-small"
DINO_REVISION = "ed25f3a31f01632728cabb09d1542f84ab7b0056"
DINO_CONFIG = {
    "hidden_size": 384,
    "image_size": 518,
    "num_attention_heads": 6,
    "num_hidden_layers": 12,
    "patch_size": 14,
    "layer_norm_eps": 1e-6,
}


def image_config(encoder="dinov2", views="full", resolution=224):
    if resolution not in {224, 336, 448}:
        raise ValueError("Use resolution 224, 336, or 448")
    if views not in {"center", "full", "dual", "leaf", "full_leaf"}:
        raise ValueError("Unsupported image views")
    config = dict(DINO_PREPROCESS if encoder in {"dinov2", "fusion"} else PREPROCESS)
    config.update(crop=resolution, resize=resolution * 8 // 7, views=views)
    if views in {"leaf", "full_leaf"}:
        config["leaf_crop"] = "excess-green-component-margin-v1"
    return config


def leaf_candidate(image):
    """A foreground heuristic for an ablation, not a validated leaf detector."""
    from scipy import ndimage

    small = ImageOps.contain(image, (256, 256))
    pixels = np.asarray(small, dtype=np.float32)
    r, g, b = pixels.transpose(2, 0, 1)
    mask = (g > r * 1.05) & (g > b * 1.05) & (g > 40)
    mask = ndimage.binary_fill_holes(ndimage.binary_closing(mask, iterations=3))
    components, count = ndimage.label(mask)
    if not count:
        return image
    sizes = np.bincount(components.ravel())
    sizes[0] = 0
    component = int(sizes.argmax())
    if sizes[component] < mask.size * 0.02:
        return image
    ys, xs = np.where(components == component)
    # Keep a wide margin for brown symptoms adjacent to remaining green tissue.
    margin = max(xs.max() - xs.min() + 1, ys.max() - ys.min() + 1) * 0.3
    box = (
        max(0, xs.min() - margin) * image.width / small.width,
        max(0, ys.min() - margin) * image.height / small.height,
        min(small.width, xs.max() + 1 + margin) * image.width / small.width,
        min(small.height, ys.max() + 1 + margin) * image.height / small.height,
    )
    return image.crop(tuple(round(v) for v in box))


def transform(config=None):
    config = PREPROCESS if config is None else config
    interpolation = (
        transforms.InterpolationMode.BICUBIC
        if config.get("interpolation") == "bicubic"
        else transforms.InterpolationMode.BILINEAR
    )
    center = transforms.Compose(
        [
            transforms.Resize(config["resize"], interpolation=interpolation),
            transforms.CenterCrop(config["crop"]),
            transforms.ToTensor(),
            transforms.Normalize(config["mean"], config["std"]),
        ]
    )
    views = config.get("views", "center")
    if views == "center":
        return center
    if views not in {"full", "dual", "leaf", "full_leaf"}:
        raise ValueError(f"Unknown image views {views}")
    return ImageViews(config, center)


class ImageViews:
    """Preserve the whole image with mean-color padding; optionally add a close view."""

    def __init__(self, config, center):
        self.config, self.center = config, center
        self.tensor = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize(config["mean"], config["std"]),
            ]
        )

    def __call__(self, image):
        if self.config["views"] == "leaf":
            return self.full(leaf_candidate(image))
        if self.config["views"] == "full_leaf":
            return torch.stack([self.full(image), self.full(leaf_candidate(image))])
        full = self.full(image)
        if self.config["views"] == "full":
            return full
        return torch.stack([self.center(image), full])

    def full(self, image):
        side = self.config["crop"]
        fill = tuple(round(v * 255) for v in self.config["mean"])
        resized = ImageOps.contain(image, (side, side), method=Image.Resampling.BICUBIC)
        canvas = Image.new("RGB", (side, side), fill)
        canvas.paste(
            resized, ((side - resized.width) // 2, (side - resized.height) // 2)
        )
        return self.tensor(canvas)


def encode_images(encoder, images):
    if images.ndim == 5:
        batch, views = images.shape[:2]
        return encoder(images.flatten(0, 1)).reshape(batch, views, -1).mean(1)
    return encoder(images)


def decode_image(data):
    if not data or len(data) > 3 * 1024 * 1024:
        raise ValueError("Use a JPEG or PNG photograph smaller than 3 MB.")
    try:
        with Image.open(io.BytesIO(data)) as original:
            if original.format not in {"JPEG", "PNG", "WEBP"}:
                raise ValueError("Use a JPEG, PNG, or WebP photograph.")
            if original.width * original.height > 16_000_000:
                raise ValueError("Photograph is too large. Resize it before sending.")
            if min(original.size) < 100:
                raise ValueError(
                    "Photograph is too small. Take a closer, clearer photograph."
                )
            image = ImageOps.exif_transpose(original).convert("RGB")
            image.load()
            return image
    except (OSError, Image.DecompressionBombError) as error:
        raise ValueError("The photograph could not be read.") from error


def backbone(kind, pretrained=True):
    if kind == "fusion":
        return FusionEncoder(pretrained), 2816
    if kind == "dinov2":
        return DinoEncoder(pretrained), 768
    if kind == "mobilenet":
        network = models.mobilenet_v3_small(
            weights=models.MobileNet_V3_Small_Weights.IMAGENET1K_V1
            if pretrained
            else None
        )
        network.classifier = torch.nn.Identity()
        return network, 576
    if kind == "resnet":
        network = models.resnet50(
            weights=models.ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
        )
        network.fc = torch.nn.Identity()
        return network, 2048
    raise ValueError(f"Unknown backbone {kind}")


class CompactClassifier(torch.nn.Module):
    def __init__(self, n_classes, pretrained=False):
        super().__init__()
        self.encoder, dimensions = backbone("mobilenet", pretrained)
        self.head = torch.nn.Linear(dimensions, n_classes)

    def forward(self, images):
        return self.head(self.encoder(images))


class DinoEncoder(torch.nn.Module):
    def __init__(self, pretrained=False):
        super().__init__()
        from transformers import Dinov2Config, Dinov2Model

        self.network = (
            Dinov2Model.from_pretrained(
                DINO_MODEL, revision=DINO_REVISION, use_safetensors=True
            )
            if pretrained
            else Dinov2Model(Dinov2Config(**DINO_CONFIG))
        )

    def forward(self, images):
        tokens = self.network(pixel_values=images).last_hidden_state
        return torch.cat([tokens[:, 0], tokens[:, 1:].mean(1)], dim=1)


class FusionEncoder(torch.nn.Module):
    def __init__(self, pretrained=False):
        super().__init__()
        self.dino = DinoEncoder(pretrained)
        self.resnet, _ = backbone("resnet", pretrained)

    def forward(self, images):
        return torch.cat([self.dino(images), self.resnet(images)], dim=1)


def separate_token_blocks(tokens):
    tokens = tokens.float()
    normalize = torch.nn.functional.normalize
    return torch.cat((normalize(tokens[:, 0], dim=1), normalize(tokens[:, 1:].mean(1), dim=1)), 1) / np.sqrt(2)


def descriptor_features(features, descriptor):
    """Normalize each representation block before fitting or using a linear head."""
    normalize = torch.nn.functional.normalize
    if descriptor == "cls":
        return normalize(features[:, :384], dim=1)
    if descriptor == "cls_patch":
        return torch.cat(
            [
                normalize(features[:, :384], dim=1),
                normalize(features[:, 384:], dim=1),
            ],
            dim=1,
        ) / (2**0.5)
    if descriptor == "global":
        return normalize(features, dim=1)
    if descriptor == "fusion":
        return torch.cat(
            [
                descriptor_features(features[:, :768], "cls_patch"),
                normalize(features[:, 768:], dim=1),
            ],
            dim=1,
        ) / (2**0.5)
    raise ValueError(f"Unknown descriptor {descriptor}")


class FeatureClassifier(torch.nn.Module):
    def __init__(self, kind, n_classes, descriptor, pretrained=False):
        super().__init__()
        if (kind, descriptor) not in {
            ("dinov2", "cls"),
            ("dinov2", "cls_patch"),
            ("resnet", "global"),
            ("fusion", "fusion"),
        }:
            raise ValueError("Incompatible encoder and descriptor")
        self.encoder, dimensions = backbone(kind, pretrained)
        self.descriptor = descriptor
        self.head = torch.nn.Linear(
            384 if descriptor == "cls" else dimensions, n_classes
        )

    def forward(self, images):
        return self.head(
            descriptor_features(encode_images(self.encoder, images), self.descriptor)
        )


class Predictor:
    def __init__(self, bundle):
        # Only load artifacts produced by the local training command or a trusted release.
        threads = os.environ.get("VRIKSHA_CPU_THREADS", os.environ.get("CROPCARE_CPU_THREADS", "2"))
        torch.set_num_threads(int(threads))
        checkpoint = torch.load(Path(bundle), map_location="cpu", weights_only=True)
        schema = checkpoint.get("schema")
        expected = (
            DINO_PREPROCESS
            if checkpoint.get("encoder") in {"dinov2", "fusion"}
            else PREPROCESS
        )
        if schema == 3:
            views = checkpoint.get("preprocess", {}).get("views")
            if views not in {"center", "full", "dual"}:
                raise ValueError("Invalid saved image views")
            expected = {**expected, "views": views}
        if schema == 4:
            config = checkpoint.get("preprocess", {})
            expected = image_config(
                checkpoint["encoder"], config.get("views"), config.get("crop")
            )
        if schema not in {1, 2, 3, 4} or checkpoint.get("preprocess") != expected:
            raise ValueError("Incompatible model bundle or preprocessing")
        self.labels = checkpoint["labels"]
        self.model = (
            CompactClassifier(len(self.labels))
            if schema == 1
            else FeatureClassifier(
                checkpoint["encoder"], len(self.labels), checkpoint["descriptor"]
            )
        )
        self.model.load_state_dict(checkpoint["state_dict"])
        self.model.eval()
        self.threshold = checkpoint["threshold"]
        self.version = checkpoint["version"]
        self.metadata = {
            key: checkpoint[key]
            for key in (
                "schema",
                "version",
                "training_manifest",
                "training_sources",
                "threshold",
                "threshold_selection",
            )
        }
        self.preprocess = transform(checkpoint["preprocess"])

    @torch.inference_mode()
    def probabilities(self, image):
        scores = self.model(self.preprocess(image).unsqueeze(0)).softmax(1)[0]
        return scores.numpy()


def quality_issue(image):
    gray = np.asarray(image.convert("L").resize((224, 224)), dtype=np.float32)
    if gray.std() < 8 or gray.mean() < 15 or gray.mean() > 245:
        return "The image has too little detail or unsuitable lighting."
    return None


def predict_image(bundle, image_path, crop=None):
    if crop is not None and crop not in CROPS:
        raise ValueError("Unsupported crop")
    predictor = Predictor(bundle)
    image = decode_image(Path(image_path).read_bytes())
    issue = quality_issue(image)
    if issue:
        return {"status": "retake", "reason": issue, "model_version": predictor.version}
    scores = predictor.probabilities(image)
    order = np.argsort(scores)[::-1]
    label = predictor.labels[int(order[0])]
    status = (
        "identified" if float(scores[order[0]]) >= predictor.threshold else "uncertain"
    )
    if crop is not None and CATALOG[label]["crop"] != crop:
        status = "crop_mismatch"
    return {
        "status": status,
        "condition": CATALOG[label] if status == "identified" else None,
        "research_top3": [
            {"label": predictor.labels[int(i)], "score": float(scores[i])}
            for i in order[:3]
        ],
        "score_is_diagnosis_probability": False,
        "threshold": predictor.threshold,
        "acceptance_policy": predictor.metadata["threshold_selection"]["method"],
        "model_version": predictor.version,
        "unknown_input_validation": False,
    }
