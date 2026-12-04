"""Load and score a local DINOv3-Small research bundle on CPU."""

import os
from pathlib import Path
from threading import Lock

import torch

from .catalog import CATALOG
from .external import file_sha256
from .models import descriptor_features, image_config, transform

ARCHITECTURE = "vit_small_patch16_dinov3"
REVISION = "3bf4720a82ec2066db88137180ff1f83a675cef0"
PREPROCESS = image_config("dinov2", "full", 224)


def new_encoder():
    import timm

    return timm.create_model(ARCHITECTURE, pretrained=False, num_classes=0, img_size=224)


def encode(model, images):
    tokens = model.forward_features(images).float()
    return descriptor_features(
        torch.cat([tokens[:, 0], tokens[:, model.num_prefix_tokens:].mean(1)], dim=1),
        "cls_patch",
    )


class DinoV3Pilot:
    def __init__(self, path, device="cpu"):
        path = Path(path)
        torch.set_num_threads(int(os.environ.get("VRIKSHA_CPU_THREADS", "2")))
        bundle = torch.load(path, map_location="cpu", weights_only=True)
        if (
            bundle.get("schema") != 1 or bundle.get("encoder") != ARCHITECTURE
            or bundle.get("revision") != REVISION or bundle.get("preprocess") != PREPROCESS
            or bundle.get("labels") != sorted(CATALOG) or bundle.get("threshold") != 1.01
        ):
            raise ValueError("Incompatible DINOv3 pilot bundle or acceptance policy")
        self.labels = bundle["labels"]
        self.threshold = bundle["threshold"]
        self.bundle_sha256 = file_sha256(path)
        self.version = "dinov3-small-" + self.bundle_sha256[:12]
        self.training_manifest = bundle.get("training_manifest")
        self.model = new_encoder().eval()
        self.model.load_state_dict(bundle["state_dict"], strict=True)
        self.weight, self.bias = bundle["weight"], bundle["bias"]
        if (
            self.weight.shape != (len(self.labels), 2 * self.model.num_features)
            or self.bias.shape != (len(self.labels),)
            or not torch.isfinite(self.weight).all() or not torch.isfinite(self.bias).all()
        ):
            raise ValueError("Invalid DINOv3 classifier head")
        self.preprocess = transform(PREPROCESS)
        self.device = torch.device(device)
        self.model.to(self.device)
        self.weight, self.bias = self.weight.to(self.device), self.bias.to(self.device)

    @torch.inference_mode()
    def score_batch(self, pixels):
        return torch.nn.functional.linear(encode(self.model, pixels), self.weight, self.bias)

    def logits(self, image):
        return self.score_batch(self.preprocess(image).unsqueeze(0).to(self.device))[0].cpu().numpy()

    @torch.inference_mode()
    def probabilities(self, image):
        pixels = self.preprocess(image).unsqueeze(0).to(self.device)
        return self.score_batch(pixels).softmax(1)[0].cpu().numpy()


class DeferredDinoV3Pilot:
    """Keep the private predictor out of public classifier startup."""

    def __init__(self, path):
        torch.set_num_threads(int(os.environ.get("VRIKSHA_CPU_THREADS", "2")))
        self.version = "dinov3-small-" + file_sha256(path)[:12]
        self._path = path
        self._lock = Lock()
        self._pilot = None

    def probabilities(self, image):
        with self._lock:
            if self._pilot is None:
                self._pilot = DinoV3Pilot(self._path)
        return self._pilot.probabilities(image)
