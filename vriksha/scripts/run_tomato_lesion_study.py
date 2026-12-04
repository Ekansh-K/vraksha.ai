"""Compare centered and lesion-guided training patches with ten tomato classes."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from threadpoolctl import threadpool_limits
from torch.utils.data import Dataset

from run_collection_transfer import logistic
from run_field_source_addition import screen
from run_tomato_full_catalog import CATALOG_LABELS, measure
from run_tomato_leaf_classifier import PREPROCESS, encode
from run_tomato_lookalike_study import prepare_named_cases, weights
from vriksha.adaptation import save_json
from vriksha.data import manifest_digest, read_manifest
from vriksha.external import file_sha256
from vriksha.models import leaf_candidate, transform


def paired_boxes(mask):
    """Choose two equally sized windows, of which only one uses the mask."""
    height, width = mask.shape
    side = max(1, int(round(.45 * min(height, width))))
    x = np.linspace(0, width - side, 17).astype(int)
    y = np.linspace(0, height - side, 17).astype(int)
    center = ((width - side) // 2, (height - side) // 2)
    points_y, points_x = np.nonzero(mask)
    x = np.unique(np.r_[x, center[0], np.clip(round(points_x.mean() - side / 2), 0, width - side)])
    y = np.unique(np.r_[y, center[1], np.clip(round(points_y.mean() - side / 2), 0, height - side)])
    grid_y, grid_x = np.ix_(y, x)
    summed = np.pad(mask.cumsum(0, dtype=np.int32).cumsum(1, dtype=np.int32), ((1, 0), (1, 0)))
    coverage = summed[grid_y + side, grid_x + side] - summed[grid_y, grid_x + side] - summed[grid_y + side, grid_x] + summed[grid_y, grid_x]
    closest = (grid_x - center[0]) ** 2 + (grid_y - center[1]) ** 2
    i, j = np.unravel_index(np.argmin(np.where(coverage == coverage.max(), closest, np.inf)), coverage.shape)
    return tuple((int(a), int(b), int(a + side), int(b + side)) for a, b in (center, (x[j], y[i])))


class LesionPhotos(Dataset):
    def __init__(self, rows):
        self.rows = rows
        self.prepare = transform(PREPROCESS)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        if file_sha256(row["path"]) != row["file_sha256"]:
            raise ValueError("An image changed after review")
        with Image.open(row["path"]) as raw:
            image = ImageOps.exif_transpose(raw).convert("RGB")
        if "marked_point" in row:
            side = max(1, int(round(.45 * min(image.size))))

            def box_at(point):
                left, top = [max(0, min(length - side, round(position * length - side / 2)))
                             for position, length in zip(point, image.size)]
                return left, top, left + side, top + side

            center, lesion = box_at((.5, .5)), box_at(row["marked_point"])
        else:
            if file_sha256(row["mask_path"]) != row["mask_sha256"]:
                raise ValueError("A mask changed after the intake review")
            with Image.open(row["mask_path"]) as annotation:
                mask = np.asarray(annotation.convert("L")) > 0
            center, lesion = paired_boxes(mask)
        return torch.stack(tuple(self.prepare(view) for view in
                                 (leaf_candidate(image), image.crop(center), image.crop(lesion))))


def baseline_features(args, rows, device):
    identity = {"cases": [[row["file_sha256"], row["label"], row.get("reference_box")] for row in rows],
                "preprocess": PREPROCESS, "device": device, "baseline_sha256": file_sha256(args.full_baseline)}
    cache = args.cache
    meta = cache.with_suffix(".json")
    if cache.exists() and meta.exists():
        saved = json.loads(meta.read_bytes())
        if saved["identity"] != identity or saved["sha256"] != file_sha256(cache):
            raise ValueError("The baseline feature cache belongs to a different run")
        values = np.load(cache, allow_pickle=False)
        if values.shape != (len(rows), 1536) or not np.isfinite(values).all():
            raise ValueError("The baseline cache has invalid features")
        return values, saved["encoder"]

    print(f"Encoding {len(rows)} existing fitting and development groups", flush=True)
    values, encoder = encode(rows, device)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache, values[:, 1].copy(), allow_pickle=False)
    save_json({"identity": identity, "sha256": file_sha256(cache), "encoder": encoder}, meta)
    return values[:, 1], encoder


def run(args):
    before, other, test, _, _ = prepare_named_cases(args)
    fit = before + other
    device = "cuda" if torch.cuda.is_available() else "cpu"
    features, encoder = baseline_features(args, before + test + other, device)
    if args.prepare_baseline:
        return
    train = np.concatenate((features[:len(before)], features[len(before) + len(test):]))
    validation = features[len(before):len(before) + len(test)]
    intake = json.loads(args.intake.read_bytes())
    reference = {str(path): manifest_digest(path) for path in [args.manifest, *args.reference]}
    if intake["reference_sha256"] != reference:
        raise ValueError("The intake was screened against different references")
    addition, exclusions = [], {}
    if args.existing_marks:
        by_hash = {row["file_sha256"]: (i, row) for i, row in enumerate(fit)}
        marked = json.loads(args.existing_marks.read_bytes())["marks"]
        indices, patch_rows = [], []
        for mark in marked:
            index, row = by_hash[mark["file_sha256"]]
            point = mark["point"]
            if (row["label"] != mark["label"] or len(point) != 2
                    or not all(0 <= value <= 1 for value in point)):
                raise ValueError("A marked point is invalid or belongs to a different training image")
            indices.append(index)
            patch_rows.append({**row, "marked_point": point, "review_id": mark["id"]})
        if not indices or len(set(indices)) != len(indices):
            raise ValueError("Use one marked point per existing training group")
    else:
        review = json.loads(args.review.read_bytes())
        if review["intake_sha256"] != file_sha256(args.intake):
            raise ValueError("The visual review belongs to a different intake")
        cases = {row["review_id"]: row for row in intake["review_cases"]}
        if not review["keep"] or len(set(review["keep"])) != len(review["keep"]) or any(key not in cases for key in review["keep"]):
            raise ValueError("Use unique visually reviewed case IDs")
        reviewed = [cases[key] for key in review["keep"]]
        addition, exclusions = screen([row for row in fit if row["source"] != "plantvillage"], reviewed, CATALOG_LABELS)
        test_hashes = {row["file_sha256"] for row in test}
        if not addition or test_hashes & {row["file_sha256"] for row in addition}:
            raise ValueError("No addition, or an addition overlaps the test set")
        indices = list(range(len(fit), len(fit) + len(addition)))
        patch_rows = addition
    print(f"Encoding {len(patch_rows)} groups with visibly marked areas", flush=True)
    extra, extra_encoder = encode(patch_rows, device, dataset=LesionPhotos)
    if encoder != extra_encoder:
        raise ValueError("The added views use a different encoder")
    before_report = json.loads(args.full_baseline.read_bytes())
    if [(r["group"], r["source"], r["label"]) for r in test] != [
        (r["group"], r["source"], r["label"]) for r in before_report["test_groups"]
    ]:
        raise ValueError("The evaluation set differs from the previous full-catalog run")
    truth = np.asarray([CATALOG_LABELS.index(row["label"]) for row in fit + addition])
    expected = np.asarray([CATALOG_LABELS.index(row["label"]) for row in test])
    stress, stress_exclusions = [], {}
    inference = validation
    if args.stress:
        reviews = json.loads(args.stress.read_bytes())
        refs = [row for path in [args.manifest, *args.reference] for row in read_manifest(path)]
        nonlab = [row for row in fit if row["source"] != "plantvillage"]
        stress, stress_exclusions = screen(refs + nonlab + addition + intake["protected_photo_fingerprints"],
                                           reviews, CATALOG_LABELS)
        if stress:
            stress_views, stress_encoder = encode(stress, device)
            if stress_encoder != encoder:
                raise ValueError("The public gallery uses a different encoder")
            inference = np.vstack((validation, stress_views[:, 1]))
    combined_train = np.vstack((train, extra[:, 0])) if addition else train
    split_weights = weights(fit + addition)
    parent_weights = split_weights[indices] / 2
    with threadpool_limits(limits=4):
        scores = {"existing": logistic(train, truth[:len(fit)], inference, weights(fit))}
        if addition:
            scores["whole_leaf_addition"] = logistic(combined_train, truth, inference, split_weights)
        split_weights[indices] = parent_weights
        for name, j in (("center_patch", 1), ("lesion_patch", 2)):
            scores[name] = logistic(np.vstack((combined_train, extra[:, j])), np.r_[truth, truth[indices]],
                                    inference, np.r_[split_weights, parent_weights])
    public = [{"id": row["id"], "label": row["label"], "page": row["page"], "collection": row["collection"],
               "predicted": {name: CATALOG_LABELS[value[len(test) + i].argmax()] for name, value in scores.items()}}
              for i, row in enumerate(stress)]
    scores = {name: value[:len(test)] for name, value in scores.items()}
    reference_score = np.asarray([row["scores"]["equal_class_weights"] for row in before_report["test_groups"]])
    if not np.allclose(reference_score, scores["existing"], atol=1e-4, rtol=1e-4):
        raise ValueError("The existing equal-weight baseline did not reproduce")
    control = scores["center_patch"].argmax(1) == expected
    results = {name: measure(value, expected, control) for name, value in scores.items()}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_json({"scope": "Repeated development groups. No publisher validation/test photos or masks used in model inputs.",
               "encoder": encoder, "preprocess": PREPROCESS, "labels": CATALOG_LABELS,
               "inputs": {str(path): file_sha256(path) for path in (args.intake, args.existing_marks or args.review, args.full_baseline,
                                                                    args.cache, Path(__file__))},
               "max_baseline_score_difference": float(np.abs(reference_score - scores["existing"]).max()),
               "paired_comparator": "center_patch", "added_counts": dict(Counter(row["label"] for row in addition)),
               "patch_counts": dict(Counter(row["label"] for row in patch_rows)),
               "patch_review_ids": [row["review_id"] for row in patch_rows], "extra_exclusions": exclusions, "arms": results,
               "public_gallery": public, "public_gallery_screen": stress_exclusions,
               "public_gallery_sha256": file_sha256(args.stress) if args.stress else None,
               "test_groups": [{"group": row["group"], "label": row["label"], "source": row["source"],
                                "scores": {name: values[i].tolist() for name, values in scores.items()}}
                               for i, row in enumerate(test)]}, args.output)
    for name, result in results.items():
        print(f"{name}: {result['correct']}/{result['total']}; macro F1 {result['macro_f1_observed_classes']:.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "nazirpur", "boxes", "baseline", "full-baseline", "cache", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--reference", type=Path, nargs="+", required=True)
    parser.add_argument("--prepare-baseline", action="store_true")
    parser.add_argument("--intake", type=Path)
    review_parser = parser.add_mutually_exclusive_group()
    review_parser.add_argument("--review", type=Path)
    review_parser.add_argument("--existing-marks", type=Path)
    parser.add_argument("--stress", type=Path)
    args = parser.parse_args()
    if not args.prepare_baseline and not (args.intake and (args.review or args.existing_marks)):
        parser.error("The comparison requires --intake plus --review or --existing-marks")
    torch.set_num_threads(2)
    run(args)
