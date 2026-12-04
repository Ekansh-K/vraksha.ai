"""Measure broad leaf symptom ranking on the withheld JAAS export."""

import argparse
import io
import json
import math
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from audit_jaas_export import read_export
from compare_field_encoders import PREPROCESS, features, load_encoder
from run_transfer_refinement import balanced_marginal, load_features
from vriksha.adaptation import save_json
from vriksha.data import Groups, check_manifest, manifest_digest, read_manifest
from vriksha.external import file_sha256
from vriksha.models import transform
from vriksha.representation import source_class_weights


MIN_SIDE = 32
MARGIN = .15


def pixels(archive, image, boxes, prepare):
    with Image.open(io.BytesIO(archive.read(f"train/{image['file_name']}"))) as source:
        photo = source.convert("RGB")
    yield prepare(photo)
    for x, y, width, height in boxes:
        area = (
            max(0, math.floor(x - width * MARGIN)),
            max(0, math.floor(y - height * MARGIN)),
            min(photo.width, math.ceil(x + width * (1 + MARGIN))),
            min(photo.height, math.ceil(y + height * (1 + MARGIN))),
        )
        yield prepare(photo.crop(area))


def capture_groups(photo_info):
    """Keep detected duplicates and frames from the same named clip together."""
    groups = Groups(len(photo_info))
    duplicate_ids, clips = {}, {}
    for index, photo in enumerate(photo_info):
        key = photo["duplicate_group"]
        groups.join(index, duplicate_ids.setdefault(key, index))
        parent, marker, frame = photo["parent_filename"].rpartition("_frame_")
        if marker and frame.removesuffix("_jpg").isdigit():
            groups.join(index, clips.setdefault(parent, index))
    return {photo["image_id"]: groups.find(index) for index, photo in enumerate(photo_info)}


@torch.inference_mode()
def encode(archive_path, photo_info, device):
    model, identity = load_encoder("dinov2-base")
    model.eval().to(device)
    prepare = transform(PREPROCESS)
    groups = capture_groups(photo_info)
    excluded = {groups[photo["image_id"]] for photo in photo_info if photo["overlaps_reference"]}
    encoded, examples, batch = [], [], []
    with ZipFile(archive_path) as archive:
        _, images, boxes = read_export(archive)
        for image_id, image in images.items():
            if groups[image_id] in excluded:
                continue
            leaf = [(label == "Unhealthy", box) for label, box, valid in boxes[image_id]
                    if label in {"Healthy", "Unhealthy"} and valid and min(box[2:]) >= MIN_SIDE]
            if len({label for label, _ in leaf}) < 2:
                continue
            truth, areas = zip(*leaf)
            examples.append((image_id, groups[image_id], truth))
            for view in pixels(archive, image, areas, prepare):
                batch.append(view)
                if len(batch) == 48:
                    encoded.append(encode_batch(model, batch, device))
                    batch.clear()
        if batch:
            encoded.append(encode_batch(model, batch, device))
    if not examples:
        raise ValueError("No eligible mixed photos")
    return np.concatenate(encoded), examples, identity, len(excluded)


def encode_batch(model, batch, device):
    values = torch.stack(batch).to(device)
    with torch.autocast(device_type=device, dtype=torch.float16, enabled=device == "cuda"):
        return features(model, "dinov2-base", values).float().cpu().numpy()


def measure(scores, examples):
    grouped = defaultdict(list)
    healthy, unhealthy, whole_healthy, whole_unhealthy = [], [], [], []
    offset = 0
    for _, group, outcomes in examples:
        truth = np.asarray(outcomes)
        whole = scores[offset] >= .5
        crop = scores[offset + 1:offset + 1 + len(truth)]
        grouped[group].append(roc_auc_score(truth, crop))
        healthy.extend(crop[~truth] < .5)
        unhealthy.extend(crop[truth] >= .5)
        whole_healthy.extend(np.full((~truth).sum(), not whole))
        whole_unhealthy.extend(np.full(truth.sum(), whole))
        offset += 1 + len(truth)
    if offset != len(scores):
        raise ValueError("Prediction rows do not match the evaluated leaf boxes")
    group_rank = np.asarray([np.mean(values) for values in grouped.values()])
    bootstrap = np.random.default_rng(2026).choice(group_rank, (2000, len(group_rank))).mean(1)
    return {
        "mixed_photos": len(examples),
        "filename_or_duplicate_groups": len(grouped),
        "healthy_boxes": len(healthy),
        "unhealthy_boxes": len(unhealthy),
        "whole_photo_within_photo_roc_auc": .5,
        "selected_leaf_within_photo_roc_auc": float(group_rank.mean()),
        "selected_leaf_within_photo_roc_auc_group_bootstrap_95": np.quantile(bootstrap, [.025, .975]).tolist(),
        "whole_photo_at_half_score": {"healthy_correct": int(sum(whole_healthy)), "unhealthy_correct": int(sum(whole_unhealthy))},
        "selected_leaf_at_half_score": {"healthy_correct": int(sum(healthy)), "unhealthy_correct": int(sum(unhealthy))},
    }


def run(args):
    check_manifest(args.manifest, development_only=True)
    rows = read_manifest(args.manifest)
    data, cache_digest = load_features(args.manifest, args.features, True, len(rows))
    review = json.loads(args.audit.read_bytes())
    archive_digest = file_sha256(args.archive)
    manifest_hash = manifest_digest(args.manifest)
    if (review["archive_sha256"] != archive_digest or not any(
        item["manifest_sha256"] == manifest_hash for item in review["reference_checks"].values()
    )):
        raise ValueError("The ZIP audit must cover this exact archive and development manifest")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    descriptors, examples, encoder, excluded = encode(args.archive, review["photo_info"], device)
    train = [i for i, row in enumerate(rows) if row["split"] == "train"]
    targets = np.asarray([not rows[i]["label"].endswith("___healthy") for i in train], dtype=int)
    with threadpool_limits(limits=4):
        scores = balanced_marginal(data[train], targets, descriptors, source_class_weights(rows, train))[:, 1]
    result = {
        "protocol": {
            "archive_sha256": archive_digest,
            "audit_sha256": file_sha256(args.audit),
            "manifest_sha256": manifest_hash,
            "features_sha256": cache_digest,
            "runner_sha256": file_sha256(__file__),
            "encoder": encoder,
            "device": device,
            "preprocessing": PREPROCESS,
            "minimum_box_side_pixels": MIN_SIDE,
            "margin_fraction_per_side": MARGIN,
            "training_rows": len(train),
            "excluded_overlap_groups": excluded,
            "scope": "Research on publisher Healthy and Unhealthy boxes, no JAAS fitting or release qualification",
        },
        **measure(scores, examples),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_json(result, args.output)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    torch.set_num_threads(2)
    run(parser.parse_args())
