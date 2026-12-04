"""Load the experimental tomato classifier for the loopback leaf study."""

import hashlib
import json
from pathlib import Path

import torch

from .catalog import CATALOG
from .models import descriptor_features, image_config, transform


class TomatoResearch:
    def __init__(self, path):
        from transformers import Dinov2Model

        payload = Path(path).read_bytes()
        head = json.loads(payload)
        encoder = head["encoder"]
        preprocess = image_config("dinov2", "full", 336)
        tomato = {label for label, entry in CATALOG.items() if entry["crop"] == "tomato"}
        self.labels = head["labels"]
        if (set(self.labels) != tomato or len(self.labels) != len(tomato) or head["preprocess"] != preprocess
                or encoder != {"weights": "facebook/dinov2-base", "revision": "f9e44c814b77203eaa57a6bdbbd535f21ede1415"}):
            raise ValueError("The tomato research head does not match its encoder or catalog")
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.weights = torch.as_tensor(head["coefficients"], dtype=torch.float32, device=self.device)
        self.bias = torch.as_tensor(head["intercept"], dtype=torch.float32, device=self.device)
        if (self.weights.shape != (len(tomato), 1536) or self.bias.shape != (len(tomato),)
                or not (self.weights.isfinite().all() and self.bias.isfinite().all())):
            raise ValueError("The tomato research head has invalid coefficients")
        self.model = Dinov2Model.from_pretrained(encoder["weights"], revision=encoder["revision"],
                                                  use_safetensors=True).to(self.device).eval()
        self.prepare = transform(preprocess)
        self.version = "tomato-dinov2-study-" + hashlib.sha256(payload).hexdigest()[:12]

    @torch.inference_mode()
    def __call__(self, leaf):
        pixels = self.prepare(leaf).unsqueeze(0).to(self.device)
        with torch.autocast(device_type=self.device, dtype=torch.float16, enabled=self.device == "cuda"):
            tokens = self.model(pixel_values=pixels).last_hidden_state.float()
        descriptor = descriptor_features(torch.cat((tokens[:, 0], tokens[:, 1:].mean(1)), 1), "cls_patch")
        index = (descriptor @ self.weights.T + self.bias).argmax(1).item()
        label = self.labels[index]
        name = "No visible supported symptoms" if label == "Tomato___healthy" else CATALOG[label]["en"]
        return {"id": label, "name": name}
