"""Research-only photo rankings from the frozen supplied-crop experiment."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.special import softmax

from .catalog import CATALOG, CROPS
from .crop_conditioning import supplied_crop_probabilities
from .external import file_sha256
from .models import (
    Predictor,
    decode_image,
    descriptor_features,
    encode_images,
    quality_issue,
)


@torch.inference_mode()
def predict_supplied_crop(teacher_path, head_path, image_path, crop=None):
    """Require an explicit caller crop; preserve abstention and flag joint disagreement.

    This separate research command does not change predict_image or its policy.
    The teacher supplies the encoder, preprocessing and original global classifier.
    A supplied crop is never authenticated by renormalizing its disease scores.
    """
    if crop is not None and crop not in CROPS:
        raise ValueError("Unsupported crop")
    predictor = Predictor(teacher_path)
    if predictor.threshold != 1.01:
        raise ValueError(
            "This research export requires the unchanged abstention policy"
        )
    with np.load(head_path, allow_pickle=False) as head:
        if (
            str(head["recipe"]) != "supplied-crop-diagnostic-v1"
            or str(head["teacher_sha256"]) != file_sha256(teacher_path)
            or head["labels"].tolist() != predictor.labels
            or not np.array_equal(head["weight"], predictor.model.head.weight.numpy())
            or not np.array_equal(head["bias"], predictor.model.head.bias.numpy())
        ):
            raise ValueError("Research head does not match the frozen teacher")
        weight, bias, residual = (
            head[key].copy() for key in ["weight", "bias", "residual"]
        )
    image = decode_image(Path(image_path).read_bytes())
    issue = quality_issue(image)
    if issue:
        return {
            "status": "retake",
            "reason": issue,
            "research_only": True,
            "condition": None,
        }
    pixels = predictor.preprocess(image).unsqueeze(0)
    features = descriptor_features(
        encode_images(predictor.model.encoder, pixels), predictor.model.descriptor
    ).numpy()
    joint = softmax(
        features.astype("float64") @ weight.astype("float64").T + bias, axis=1
    )[0].astype("float32")
    conditional = supplied_crop_probabilities(
        features, weight, bias, predictor.labels, [crop], residual
    )[0]

    def ranking(scores, selected):
        return [
            {"label": predictor.labels[i], "score": float(scores[i])}
            for i in sorted(selected, key=lambda i: (-float(scores[i]), i))[:3]
        ]

    allowed = [
        i
        for i, label in enumerate(predictor.labels)
        if crop is None or CATALOG[label]["crop"] == crop
    ]
    return {
        "status": "uncertain",
        "condition": None,
        "research_only": True,
        "model_version": predictor.version,
        "teacher_sha256": file_sha256(teacher_path),
        "research_head_sha256": file_sha256(head_path),
        "supplied_crop": crop,
        "crop_input_origin": "explicit_caller_argument"
        if crop is not None
        else "not_supplied",
        "crop_input_verified": False,
        "joint_crop_disagrees_with_input": crop is not None
        and CATALOG[predictor.labels[joint.argmax()]]["crop"] != crop,
        "research_joint_top3": ranking(joint, range(len(predictor.labels))),
        "research_supplied_crop_top3": ranking(conditional, allowed),
        "score_is_diagnosis_probability": False,
        "threshold": predictor.threshold,
        "acceptance_policy": "Research rankings only; unchanged complete abstention. Conditional scores cannot establish crop identity, supported-disease membership or diagnosis confidence.",
        "unknown_input_validation": False,
        "candidate_promoted": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher", type=Path, required=True)
    parser.add_argument("--head", type=Path, required=True)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--crop", choices=sorted(CROPS))
    args = parser.parse_args()
    print(
        json.dumps(
            predict_supplied_crop(args.teacher, args.head, args.image, args.crop),
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
