"""Frozen classifiers for the private crop-selected research app."""

import json
from pathlib import Path
from threading import Lock

import numpy as np
import torch
from scipy.special import softmax

from .catalog import CATALOG
from .external import file_sha256
from .models import descriptor_features, image_config, separate_token_blocks, transform


MODEL_ENCODER = {"tomato": "large", "potato": "base", "maize": "base", "rice": "base"}
OPTIONAL_MODEL_ENCODER = {"pepper": "base", "chilli": "base", "cassava": "base"}
ENCODER_REVISIONS = {
    "base": "f9e44c814b77203eaa57a6bdbbd535f21ede1415",
    "large": "47b73eefe95e8d44ec3623f8890bd894b6ea2d6c",
}
PREPROCESS = {"base": image_config("dinov2", "full", 224), "large": image_config("dinov2", "full", 336)}
RICE_LABELS = {
    "bacterial_leaf_blight": "Bacterial leaf blight",
    "brown_spot": "Brown spot",
    "healthy": "No visible supported symptoms",
    "leaf_blast": "Leaf blast",
}
RESEARCH_LABELS = {
    crop: {key: "No visible supported symptoms" if key.endswith("___healthy") else value["en"]
           for key, value in CATALOG.items() if value["crop"] == crop}
    for crop in ("tomato", "potato", "maize")
} | {
    "rice": {f"rice___{key}": name for key, name in RICE_LABELS.items()},
    "pepper": {
        "pepper___bacterial_spot": "Bacterial spot",
        "pepper___frogeye_leaf_spot": "Frogeye leaf spot",
        "pepper___healthy": "No visible supported symptoms",
        "pepper___powdery_mildew": "Powdery mildew",
    },
    "chilli": {
        "chilli___bacterial_spot": "Bacterial spot",
        "chilli___cercospora_leaf_spot": "Cercospora leaf spot",
        "chilli___fusarium_wilt": "Fusarium wilt",
        "chilli___healthy": "No visible supported symptoms",
        "chilli___murda_complex": "Murda complex",
        "chilli___powdery_mildew": "Powdery mildew",
    },
    "cassava": {
        "cassava___brown_leaf_spot": "Brown leaf spot",
        "cassava___cassava_bacterial_blight": "Cassava bacterial blight",
        "cassava___cassava_mosaic_disease": "Cassava mosaic disease",
        "cassava___green_mite_damage": "Green mite damage",
        "cassava___healthy": "No visible supported symptoms",
    },
}


def read_array(value, shape, dtype=np.float64):
    array = np.asarray(value, dtype=dtype)
    if array.shape != shape or not np.isfinite(array).all():
        raise ValueError("Invalid research model parameters")
    return array


class FrozenLinear:
    def __init__(self, data, width, classes):
        self.weights = read_array(data["weights"], (classes, width))
        self.bias = read_array(data["bias"], (classes,))

    def scores(self, values):
        logits = values.astype(np.float64, copy=False) @ self.weights.T + self.bias
        return softmax(logits, axis=1)


class FrozenHead:
    def __init__(self, crop, data, width):
        self.labels = data["labels"]
        public_pepper = crop == "pepper" and self.labels == ["pepper___bacterial_spot", "pepper___healthy"]
        if self.labels != sorted(RESEARCH_LABELS[crop]) and not public_pepper:
            raise ValueError("Research label order does not match the crop catalog")
        self.linear = FrozenLinear(data["linear"], width, len(self.labels))
        self.pooled = crop in {"potato", "maize"}
        if self.pooled:
            basis = data["source_basis"]
            if len(basis) > 4:
                raise ValueError("Invalid source projection rank")
            self.basis = read_array(basis, (len(basis), width), dtype=np.float32) if basis else np.empty((0, width), np.float32)
            self.marginal = FrozenLinear(data["marginal"], width, 3)
            self.groups = np.asarray([0 if label.endswith("___healthy") else 2 for label in self.labels])

    def scores(self, values):
        if self.pooled and len(self.basis):
            values = values - .75 * (values @ self.basis.T) @ self.basis
        direct = self.linear.scores(values)
        if not self.pooled:
            return direct
        marginal = self.marginal.scores(values)[:, [0, 2]]
        marginal /= marginal.sum(axis=1, keepdims=True)
        disease_mass = direct[:, self.groups == 2].sum(axis=1, keepdims=True)
        direct[:, self.groups == 0] = marginal[:, :1]
        direct[:, self.groups == 2] *= marginal[:, 1:] / disease_mass
        return direct


@torch.no_grad()
def load_grouped_encoder(root, filenames):
    from safetensors import safe_open
    from transformers import Dinov2Config, Dinov2Model

    # Stored weights replace every parameter; skip allocating and randomizing them first.
    config = Dinov2Config.from_pretrained(root, local_files_only=True)
    with torch.device("meta"):
        encoder = Dinov2Model(config)
    remaining = encoder.state_dict()
    weights = {}
    for filename in filenames:
        with safe_open(root / filename, framework="pt", device="cpu") as shard:
            for key in shard.keys():
                if key.endswith(".scale"):
                    continue
                values = shard.get_tensor(key)
                if values.dtype == torch.int8:
                    scales = shard.get_tensor(key + ".scale").float().unsqueeze(-1)
                    values = (values.reshape(*scales.shape[:-1], 64).float() * scales).reshape(values.shape)
                destination = remaining.pop(key)
                if values.shape != destination.shape:
                    raise ValueError("Invalid compact encoder tensor shape")
                weights[key] = values.to(dtype=destination.dtype)
    if remaining:
        raise ValueError("Compact encoder weights are incomplete")
    encoder.load_state_dict(weights, assign=True)
    return encoder.eval()


class ResearchModels:
    def __init__(self, manifest, expected_sha256, *, verify_encoder_weights=True):
        manifest = Path(manifest)
        if file_sha256(manifest) != expected_sha256:
            raise ValueError("Research manifest hash mismatch")
        bundle = json.loads(manifest.read_bytes())
        available = set(bundle["heads"])
        encoders = MODEL_ENCODER | OPTIONAL_MODEL_ENCODER
        if bundle["schema"] != 1 or not MODEL_ENCODER.keys() <= available <= encoders.keys():
            raise ValueError("Invalid crop classifier bundle")
        self.root = manifest.parent
        self.version = f"research-{expected_sha256[:12]}"
        self.grouped_encoders = {}
        if file_sha256(self.root / "training.json") != bundle["training_sha256"]:
            raise ValueError("Research training manifest hash mismatch")
        for encoder, revision in ENCODER_REVISIONS.items():
            saved = bundle["encoders"][encoder]
            if saved["revision"] != revision or saved["preprocess"] != PREPROCESS[encoder]:
                raise ValueError("Research encoder configuration mismatch")
            if saved.get("format") == "int8-group-64":
                self.grouped_encoders[encoder] = tuple(sorted(saved["weights"]))
            hashes = {"config.json": saved["config.json"]}
            if verify_encoder_weights:
                weights = saved.get("weights") or {"model.safetensors": saved["model.safetensors"]}
                hashes.update(weights)
            for filename, digest in hashes.items():
                if file_sha256(self.root / encoder / filename) != digest:
                    raise ValueError("Research encoder hash mismatch")
        self.crop_encoders = {crop: encoders[crop] for crop in bundle["heads"]}
        self.heads = {crop: FrozenHead(crop, bundle["heads"][crop], 2048 if encoder == "large" else 1536)
                      for crop, encoder in self.crop_encoders.items()}
        self.transforms = {key: transform(value) for key, value in PREPROCESS.items()}
        self.lock = Lock()
        self.encoders = {}

    def _encoder(self, name):
        if name not in self.encoders:
            if name in self.grouped_encoders:
                encoder = load_grouped_encoder(self.root / name, self.grouped_encoders[name])
            else:
                from transformers import Dinov2Model

                encoder = Dinov2Model.from_pretrained(
                    self.root / name, local_files_only=True, use_safetensors=True
                ).eval()
            self.encoders[name] = encoder
        return self.encoders[name]

    def prepare(self, crop):
        with self.lock:
            self._encoder(self.crop_encoders[crop])

    @torch.inference_mode()
    def scores(self, crop, image):
        name = self.crop_encoders[crop]
        pixels = self.transforms[name](image).unsqueeze(0)
        with self.lock:
            tokens = self._encoder(name)(pixel_values=pixels).last_hidden_state
            features = (separate_token_blocks(tokens) if name == "large" else descriptor_features(
                torch.cat((tokens[:, 0], tokens[:, 1:].mean(1)), 1), "cls_patch"))
        head = self.heads[crop]
        scores = head.scores(features.numpy())[0]
        if not np.isfinite(scores).all():
            raise ValueError("Research model produced an invalid ranking")
        return scores

    def rank(self, crop, image):
        scores = self.scores(crop, image)
        labels = self.heads[crop].labels
        return [self.match(crop, labels[i]) for i in np.argsort(-scores, kind="stable")[:3]]

    @staticmethod
    def match(crop, label):
        return {"id": label, "crop": crop, "name": RESEARCH_LABELS[crop][label]}
