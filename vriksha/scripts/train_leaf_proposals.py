"""Train on screened tomato leaf boxes and test on held-out PlantDoc targets."""

import argparse
import csv
import io
import json
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

import numpy as np
import torch
import torchvision
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.models.detection import SSDLite320_MobileNet_V3_Large_Weights
from torchvision.ops import box_iou
from torchvision.transforms.functional import pil_to_tensor

from audit_jaas_export import read_export
from run_field_photo_study import REVISION, load_cohort, load_photo
from run_jaas_leaf_study import capture_groups
from vriksha.adaptation import save_json
from vriksha.data import manifest_digest
from vriksha.external import file_sha256
from vriksha.leaf_proposals import DETECTOR_ID, LeafProposals, new_detector
from vriksha.matched_leaf_training import git_blob


def plantdoc_training(annotations, targets):
    tree = json.loads((annotations / "tree.json").read_bytes())
    if tree["sha"] != REVISION or tree["truncated"]:
        raise ValueError("Use the complete pinned PlantDoc annotation tree")
    files = {item["path"]: item["sha"] for item in tree["tree"] if item["type"] == "blob"}
    csv_bytes = (annotations / "train_labels.csv").read_bytes()
    if git_blob(csv_bytes) != files["train_labels.csv"]:
        raise ValueError("PlantDoc training annotations changed")
    by_blob = defaultdict(list)
    for row in csv.DictReader(csv_bytes.decode("utf-8-sig").splitlines()):
        blob = files.get(f"TRAIN/{row['filename']}")
        if blob and row["class"].startswith("Tomato "):
            by_blob[blob].append(row)
    protected_blobs = {blob for path, blob in files.items() if path.startswith("TEST/")}
    cohort = load_cohort(targets)
    if cohort["annotation_revision"] != REVISION:
        raise ValueError("The PlantDoc cohort and box annotations must use the same revision")
    examples = []
    for case in cohort["cases"]:
        if case["split"] != "train" or not case["reference_box"]:
            continue
        path = targets.parent / case["original"]
        if file_sha256(path) != case["original_sha256"]:
            raise ValueError("A PlantDoc photograph changed")
        data = path.read_bytes()
        blob = git_blob(data)
        if blob in protected_blobs or blob not in by_blob:
            continue
        with Image.open(io.BytesIO(data)) as image:
            if image.getexif().get(274, 1) != 1:
                continue
            boxes = []
            for row in by_blob[blob]:
                x, y, right, bottom = (int(row[k]) for k in ("xmin", "ymin", "xmax", "ymax"))
                if (int(row["width"]), int(row["height"])) != image.size:
                    continue
                if 0 <= x < right <= image.width and 0 <= y < bottom <= image.height:
                    boxes.append([x, y, right, bottom])
        if boxes:
            examples.append((data, boxes, f"plantdoc:{case['group']}"))
    if not examples:
        raise ValueError("No eligible PlantDoc development training photos")
    return examples


class TomatoLeaves(Dataset):
    def __init__(self, path, photo_info):
        groups = capture_groups(photo_info)
        excluded = {groups[photo["image_id"]] for photo in photo_info if photo["overlaps_reference"]}
        self.rows = []
        with ZipFile(path) as archive:
            _, images, boxes = read_export(archive)
            if images.keys() != {photo["image_id"] for photo in photo_info}:
                raise ValueError("ZIP images differ from the audited inventory")
            for identifier, photo in images.items():
                if groups[identifier] in excluded:
                    continue
                leaves = [
                    [x, y, x + width, y + height]
                    for label, (x, y, width, height), valid in boxes[identifier]
                    if valid and label in {"Healthy", "Unhealthy"}
                ]
                if leaves:
                    content = archive.read(f"train/{photo['file_name']}")
                    self.rows.append((content, leaves, groups[identifier]))

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        encoded, leaves, _ = self.rows[index]
        with Image.open(io.BytesIO(encoded)) as image:
            pixels = pil_to_tensor(image.convert("RGB")).div(255.0)
        boxes = torch.tensor(leaves, dtype=torch.float32)
        if torch.rand(()) < .5:
            pixels = pixels.flip(-1)
            boxes[:, [0, 2]] = pixels.shape[-1] - boxes[:, [2, 0]]
        return pixels, {"boxes": boxes, "labels": torch.ones(len(boxes), dtype=torch.int64)}


def overlap(boxes, target):
    return box_iou(torch.tensor(boxes), torch.tensor([target])).flatten().tolist() if boxes else []


def evaluate(detector, path):
    cases = [case for case in load_cohort(path)["cases"] if case["split"] == "val" and case["reference_box"]]
    if not cases:
        raise ValueError("No held-out PlantDoc target boxes")
    results = []
    for case in cases:
        image = load_photo(path.parent, case, "original")
        start = perf_counter()
        suggestions = detector(image)
        elapsed_ms = (perf_counter() - start) * 1000
        matches = overlap(suggestions, case["reference_box"])
        results.append({
            "id": case["id"], "label": case["label"], "suggestions": suggestions,
            "top1_iou": matches[0] if matches else 0.0,
            "top4_iou": max(matches, default=0.0), "cpu_ms": elapsed_ms,
        })
    return {
        "groups": len(results), "by_label": dict(Counter(case["label"] for case in results)),
        "with_suggestions": sum(bool(case["suggestions"]) for case in results),
        "top1_iou_at_least_half": sum(case["top1_iou"] >= .5 for case in results),
        "top4_iou_at_least_half": sum(case["top4_iou"] >= .5 for case in results),
        "cpu_ms_after_first": np.quantile([case["cpu_ms"] for case in results[1:] or results], [.5, .95]).tolist(),
        "first_cpu_ms": results[0]["cpu_ms"], "cases": results,
    }


def train(args):
    audit = json.loads(args.audit.read_bytes())
    archive_hash = file_sha256(args.archive)
    if audit["archive_sha256"] != archive_hash or not any(
        item["manifest_sha256"] == manifest_digest(args.manifest)
        for item in audit["reference_checks"].values()
    ):
        raise ValueError("Use the overlap audit for this ZIP and development manifest")
    dataset = TomatoLeaves(args.archive, audit["photo_info"])
    jaas_count = len(dataset)
    if args.plantdoc_annotations:
        dataset.rows.extend(plantdoc_training(args.plantdoc_annotations, args.targets))
    if len(dataset) < args.batch:
        raise ValueError("Too few screened fitting images")
    torch.manual_seed(42)
    torch.set_num_threads(2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pretrained = SSDLite320_MobileNet_V3_Large_Weights.DEFAULT
    source = pretrained.get_state_dict(progress=True, check_hash=True)
    model = new_detector()
    initialization = {key: value for key, value in source.items() if not key.startswith("head.classification_head.")}
    missing, unexpected = model.load_state_dict(initialization, strict=False)
    if not missing or unexpected or any(not key.startswith("head.classification_head.") for key in missing):
        raise ValueError("The pretrained detector architecture differs")
    model.to(device).train()
    batches = DataLoader(dataset, batch_size=args.batch, shuffle=True, drop_last=True, collate_fn=lambda batch: tuple(zip(*batch)))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0005)
    losses = []
    for epoch in range(args.epochs):
        total = 0.0
        for images, labels in batches:
            targets = [{key: value.to(device) for key, value in target.items()} for target in labels]
            predictions = model([image.to(device) for image in images], targets)
            loss = sum(predictions.values())
            if not torch.isfinite(loss):
                raise ValueError("Training produced a nonfinite loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += loss.item()
        losses.append(total / len(batches))
        print(f"Epoch {epoch + 1}/{args.epochs}, mean loss {losses[-1]:.3f}", flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    bundle = args.output / "tomato-leaf-ssdlite.pt"
    torch.save({"architecture": DETECTOR_ID, "state_dict": model.cpu().state_dict()}, bundle)
    report = {
        "scope": "Leaf localization research. PlantDoc boxes are proxies for uploader intent.",
        "torch": torch.__version__, "torchvision": torchvision.__version__, "device": str(device),
        "initialization": pretrained.url, "seed": 42, "batch_size": args.batch, "epochs": args.epochs,
        "archive_sha256": archive_hash, "audit_sha256": file_sha256(args.audit),
        "targets_sha256": file_sha256(args.targets), "detector_sha256": file_sha256(bundle),
        "training_photos_by_source": {"jaas": jaas_count, "plantdoc": len(dataset) - jaas_count},
        "training_photos": len(dataset), "training_groups": len({row[2] for row in dataset.rows}),
        "training_leaf_boxes": sum(len(row[1]) for row in dataset.rows), "mean_training_loss": losses,
        "plantdoc_target_recall": evaluate(LeafProposals(bundle), args.targets),
    }
    save_json(report, args.output / "results.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "audit", "manifest", "targets", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--plantdoc-annotations", type=Path)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch < 2:
        parser.error("Use at least one epoch and a batch size of at least two")
    train(args)
