"""A local one-class tomato leaf detector for the phone study."""

import torch
from torchvision.models.detection import ssdlite320_mobilenet_v3_large
from torchvision.transforms.functional import pil_to_tensor

DETECTOR_ID = "tomato-leaf-ssdlite-v1"
MAX_SUGGESTIONS = 4


def new_detector():
    return ssdlite320_mobilenet_v3_large(
        weights=None, weights_backbone=None, num_classes=2,
        score_thresh=0.20, nms_thresh=0.35, detections_per_img=MAX_SUGGESTIONS,
    )


class LeafProposals:
    def __init__(self, bundle):
        saved = torch.load(bundle, map_location="cpu", weights_only=True)
        if saved.get("architecture") != DETECTOR_ID:
            raise ValueError("Use a compatible tomato leaf detector")
        self.model = new_detector().eval()
        self.model.load_state_dict(saved["state_dict"], strict=True)

    @torch.inference_mode()
    def __call__(self, image):
        pixels = pil_to_tensor(image).div(255.0)
        boxes = self.model([pixels])[0]["boxes"]
        scale = boxes.new_tensor([image.width, image.height] * 2)
        normalized = (boxes / scale).clamp(0, 1).tolist()
        return [box for box in normalized if box[0] < box[2] and box[1] < box[3]]
