"""Compare inputs on paired field cases and optionally fit matched development heads."""

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath
from time import perf_counter

import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageFilter, ImageOps
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
from torchvision import models

from vriksha.adaptation import save_json
from vriksha.catalog import PLANTDOC_LABELS
from vriksha.external import file_sha256, paired_accuracy_change
from vriksha.leaf_diagnostic import checked_box, target_crop
from vriksha.matched_leaf_training import git_blob
from vriksha.models import Predictor, descriptor_features, encode_images, image_config, transform
from vriksha.photo_api import retake_reason

REVISION = "4730a233a555b30ee98e0879c63ad25d82407455"
TOMATO_LABELS = {
    "Tomato___Bacterial_spot", "Tomato___Septoria_leaf_spot", "Tomato___healthy"
}


def prepare_plantdoc(package, annotations, output, labels=TOMATO_LABELS):
    """Match development photos to publisher boxes by original Git blob and dimensions."""
    tree = json.loads((annotations / "tree.json").read_text(encoding="utf-8"))
    if tree["sha"] != REVISION or tree["truncated"]:
        raise ValueError("Use the complete pinned PlantDoc detection tree")
    files = {entry["path"]: entry["sha"] for entry in tree["tree"] if entry["type"] == "blob"}
    boxes = defaultdict(list)
    for split in ("train", "test"):
        name = f"{split}_labels.csv"
        data = (annotations / name).read_bytes()
        if git_blob(data) != files[name]:
            raise ValueError(f"Publisher CSV changed: {name}")
        for row in csv.DictReader(data.decode("utf-8-sig").splitlines()):
            label = PLANTDOC_LABELS.get(row["class"])
            blob = files.get(f"{split.upper()}/{row['filename']}")
            if label in labels and blob:
                boxes[(blob, label)].append(row)
    cases, groups = [], set()
    with (package / "manifest.csv").open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            if row["source"] != "plantdoc" or row["label"] not in labels:
                continue
            if row["split"] not in {"train", "val"} or row["group"] in groups:
                continue
            relative = PurePosixPath(row["path"])
            path = package / "plantdoc-images" / Path(*relative.parts)
            data = path.read_bytes()
            digest = hashlib.sha256(data).hexdigest()
            if digest != row["file_sha256"]:
                raise ValueError(f"Field package image changed: {path.name}")
            candidates = []
            with Image.open(path) as image:
                if image.getexif().get(274, 1) == 1:
                    for box in boxes[(git_blob(data), row["label"])]:
                        if image.size != (int(box["width"]), int(box["height"])):
                            continue
                        normalized = [
                            int(box[key]) / image.size[index % 2]
                            for index, key in enumerate(("xmin", "ymin", "xmax", "ymax"))
                        ]
                        try:
                            checked_box(normalized)
                        except ValueError:
                            continue
                        candidates.append(normalized)
            # Use the largest agreeing publisher annotation when several exist.
            # These boxes are proxies for a target, since uploader intent is unknown.
            reference = max(candidates, key=box_area, default=None)
            groups.add(row["group"])
            cases.append({
                "id": row["group"], "group": row["group"], "split": row["split"],
                "label": row["label"], "source": "plantdoc", "original": str(path.resolve()),
                "original_sha256": digest, "reference_box": reference,
            })
    save_json({"cohort": "PlantDoc development proxy", "annotation_revision": REVISION, "cases": cases}, output)
    return Counter((case["split"], case["label"], case["reference_box"] is not None) for case in cases)


def box_area(box):
    return (box[2] - box[0]) * (box[3] - box[1])


def load_cohort(path):
    payload = json.loads(path.read_text(encoding="utf-8"))
    cases = payload["cases"]
    groups, photos = {}, {}
    ids = set()
    for case in cases:
        role = case["split"]
        if role not in {"val", "train"} or not case["group"] or case["id"] in ids:
            raise ValueError("Use unique case IDs and train/val roles")
        if groups.setdefault(case["group"], role) != role:
            raise ValueError("A capture group appears in training and validation")
        ids.add(case["id"])
        for key in ("original", "closeup"):
            if key == "original" or case.get(key):
                digest = case[f"{key}_sha256"].lower()
                if photos.setdefault(digest, role) != role:
                    raise ValueError("A photograph appears in training and validation")
        for key in ("reference_box", "tap_box"):
            if case.get(key) is not None:
                checked_box(case[key])
        if case.get("tap_target") not in {None, "correct", "wrong", "unreviewed"}:
            raise ValueError("Use correct, wrong, or unreviewed for tap_target")
    if not any(case["split"] == "val" for case in cases):
        raise ValueError("The cohort needs at least one validation case")
    return payload


def load_photo(root, case, key):
    path = root / case[key]
    if file_sha256(path) != case[f"{key}_sha256"]:
        raise ValueError(f"Photograph changed: {path.name}")
    with Image.open(path) as original:
        return ImageOps.exif_transpose(original).convert("RGB")


def views_for(root, case, margin):
    original = load_photo(root, case, "original")
    views = {"whole": original}
    if case.get("reference_box") is not None:
        views["reference"] = target_crop(original, case["reference_box"], margin=margin)
    # The tap box is the final crop as shown in the mobile preview.
    if case.get("tap_box") is not None:
        views["tap"] = target_crop(original, case["tap_box"], margin=0)
    if case.get("closeup"):
        views["closeup"] = load_photo(root, case, "closeup")
    return views


def successful(case, mode, predicted):
    if mode in {"tap", "whole_tap"} and case.get("tap_target") != "correct":
        return False
    return predicted is not None and predicted == case["label"]


def metrics(cases, predictions, baseline):
    results = {}
    for mode, labels in predictions.items():
        correct = [successful(case, mode, labels.get(case["id"])) for case in cases]
        resolved = [index for index, case in enumerate(cases) if case["id"] in labels]
        control = [successful(case, baseline, predictions[baseline].get(case["id"])) for case in cases]
        results[mode] = {
            "scored": len(resolved), "total": len(cases), "correct": sum(correct),
            "per_label": {
                label: {
                    "correct": sum(ok for case, ok in zip(cases, correct) if case["label"] == label),
                    "total": sum(case["label"] == label for case in cases),
                }
                for label in sorted({case["label"] for case in cases if case["label"] is not None})
            },
            "comparison_on_scored_cases": (
                paired_accuracy_change([control[i] for i in resolved], [correct[i] for i in resolved])
                if resolved and len({cases[i]["group"] for i in resolved}) == len(resolved) else None
            ),
            "comparison_all_cases": (
                paired_accuracy_change(control, correct)
                if len({case["group"] for case in cases}) == len(cases) else None
            ),
        }
    return results


@torch.inference_mode()
def compare_frozen(predictor, config, cases, root):
    full = transform({**config, "views": "full"})
    predictions = {mode: {} for mode in ("current", "whole", "reference", "whole_reference", "tap", "whole_tap", "closeup")}
    quality = {}
    started = perf_counter()
    for case in cases:
        views = views_for(root, case, margin=0.10)
        quality[case["id"]] = {name: retake_reason(image) for name, image in views.items()}
        current = predictor.probabilities(views["whole"])
        predictions["current"][case["id"]] = predictor.labels[int(current.argmax())]
        tensors = {mode: full(image) for mode, image in views.items()}
        for mode in ("reference", "tap"):
            if mode in tensors:
                tensors[f"whole_{mode}"] = torch.stack([tensors["whole"], tensors[mode]])
        for mode, tensor in tensors.items():
            prediction = predictor.model(tensor.unsqueeze(0))[0].argmax().item()
            predictions[mode][case["id"]] = predictor.labels[prediction]
    return {
        "metrics": metrics(cases, predictions, "current"), "predictions": predictions, "quality": quality,
        "small_targets": metrics(
            [case for case in cases if case.get("reference_box") and box_area(case["reference_box"]) <= .35],
            predictions, "current",
        ) if any(case.get("reference_box") and box_area(case["reference_box"]) <= .35 for case in cases) else {},
        "seconds": perf_counter() - started,
    }


@torch.inference_mode()
def matched_probe(predictor, config, cases, root, encoder, device, stress=False):
    selected = [case for case in cases if case.get("reference_box") and case["label"] is not None]
    train = [case for case in selected if case["split"] == "train"]
    valid = [case for case in selected if case["split"] == "val"]
    labels = sorted({case["label"] for case in train})
    if len(labels) < 2 or not valid or {case["label"] for case in valid} - set(labels):
        raise ValueError("Matched comparison needs boxed training and validation cases with common labels")
    if encoder == "teacher":
        network, descriptor = predictor.model.encoder, predictor.model.descriptor
        full = transform({**config, "views": "full"})
    else:
        factory, weights = {
            "mobilenet-small": (models.mobilenet_v3_small, models.MobileNet_V3_Small_Weights.DEFAULT),
            "mobilenet-large": (models.mobilenet_v3_large, models.MobileNet_V3_Large_Weights.DEFAULT),
            "efficientnet-b0": (models.efficientnet_b0, models.EfficientNet_B0_Weights.DEFAULT),
        }[encoder]
        network = factory(weights=weights)
        network.classifier = torch.nn.Identity()
        descriptor = "global"
        full = transform(image_config("mobilenet", "full", 224))
    network.to(device).eval()
    features = defaultdict(list)
    started = perf_counter()
    ordered = train + valid
    for start in range(0, len(ordered), 8):
        batch = [views_for(root, case, margin=0.10) for case in ordered[start:start + 8]]
        modes = {name: [views[name] for views in batch] for name in ("whole", "reference")}
        if stress:
            modes["low_light"] = [ImageEnhance.Brightness(image).enhance(0.45) for image in modes["whole"]]
            modes["defocus"] = [
                image.filter(ImageFilter.GaussianBlur(max(1, min(image.size) * 0.009)))
                for image in modes["whole"]
            ]
        for mode, images in modes.items():
            tensors = torch.stack([full(image) for image in images]).to(device)
            features[mode].append(descriptor_features(encode_images(network, tensors), descriptor).cpu().numpy())
    features = {name: np.concatenate(chunks) for name, chunks in features.items()}
    train_labels = [case["label"] for case in train]
    validation = [case for case in cases if case["split"] == "val"]
    predictions = {}
    for mode in ("whole", "reference", "whole_reference"):
        data = (
            np.concatenate([features[key] for key in ("whole", "reference")], axis=1) / np.sqrt(2)
            if mode == "whole_reference" else features[mode]
        )
        with threadpool_limits(limits=2):
            head = LogisticRegression(C=10, class_weight="balanced", max_iter=1000)
            head.fit(data[:len(train)], train_labels)
        predictions[mode] = dict(zip((case["id"] for case in valid), head.predict(data[len(train):]).tolist()))
    result = {
        "encoder": encoder, "device": device, "labels": labels, "train_count": len(train),
        "boxed_validation_count": len(valid), "metrics": metrics(validation, predictions, "whole"),
        "predictions": predictions, "seconds": perf_counter() - started,
    }
    if stress:
        domains = ("whole", "low_light", "defocus")
        runs = {}
        for approach, train_domains in (("original_only", ("whole",)), ("augmented", domains)):
            data = np.concatenate([features[domain][:len(train)] for domain in train_domains])
            sample_weight = np.full(len(data), 1 / len(train_domains))
            with threadpool_limits(limits=2):
                head = LogisticRegression(C=10, class_weight="balanced", max_iter=1000)
                head.fit(data, train_labels * len(train_domains), sample_weight=sample_weight)
            runs[approach] = {
                domain: dict(zip((case["id"] for case in valid), head.predict(features[domain][len(train):]).tolist()))
                for domain in domains
            }
        result["clarity_stress"] = {
            domain: metrics(validation, {name: values[domain] for name, values in runs.items()}, "original_only")
            for domain in domains
        }
        result["stress_predictions"] = runs
        result["stress_protocol"] = "Brightness 0.45 and Gaussian blur radius 0.009 times the short side. Simulated on both roles; no evidence of real phone retake benefit."
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare-plantdoc")
    prepare.add_argument("--package", type=Path, required=True)
    prepare.add_argument("--annotations", type=Path, required=True)
    prepare.add_argument("--output", type=Path, required=True)
    prepare.add_argument("--all-tomato", action="store_true", help="Include mapped tomato look-alikes")
    run = commands.add_parser("run")
    run.add_argument("--cases", type=Path, required=True)
    run.add_argument("--bundle", type=Path, required=True)
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--matched", choices=("teacher", "mobilenet-small", "mobilenet-large", "efficientnet-b0"))
    run.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    run.add_argument("--stress", action="store_true", help="Compare matched low-light and defocus training")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new output file to preserve prior results")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.command == "prepare-plantdoc":
        labels = (
            {label for label in PLANTDOC_LABELS.values() if label.startswith("Tomato___")}
            if args.all_tomato else TOMATO_LABELS
        )
        print(prepare_plantdoc(args.package, args.annotations, args.output, labels=labels))
        return
    if args.stress and not args.matched:
        parser.error("--stress requires --matched")
    payload = load_cohort(args.cases)
    predictor = Predictor(args.bundle)
    config = torch.load(args.bundle, map_location="cpu", weights_only=True)["preprocess"]
    cases = payload["cases"]
    validation = [case for case in cases if case["split"] == "val"]
    if {case["label"] for case in cases if case["label"] is not None} - set(predictor.labels):
        raise ValueError("The cohort contains an unsupported condition label")
    if args.matched:
        result = matched_probe(predictor, config, cases, args.cases.parent, args.matched, args.device, args.stress)
    else:
        result = compare_frozen(predictor, config, validation, args.cases.parent)
    report = {
        "cohort": payload["cohort"], "cases_sha256": file_sha256(args.cases),
        "bundle_sha256": file_sha256(args.bundle), "threshold": predictor.threshold,
        "candidate_promoted": False, "diagnoses_accepted": 0,
        "data_limits": {
            "reference_boxes": sum(case.get("reference_box") is not None for case in validation),
            "actual_tap_boxes": sum(case.get("tap_box") is not None for case in validation),
            "same_leaf_closeups": sum(bool(case.get("closeup")) for case in validation),
            "unlabeled_cases": sum(case["label"] is None for case in validation),
            "tap_target_reviews": dict(Counter(case.get("tap_target", "unreviewed") for case in validation if case.get("tap_box") is not None)),
        },
        **result,
    }
    save_json(report, args.output)
    print(json.dumps({key: (value["correct"], value["scored"], value["total"]) for key, value in report["metrics"].items()}))


if __name__ == "__main__":
    main()
