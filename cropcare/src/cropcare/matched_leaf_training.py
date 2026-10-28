"""Matched, development-only retraining with identical leaf processing at inference."""

import argparse
import csv
import hashlib
import json
import os
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageOps
from scipy import ndimage
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
from torch.utils.data import DataLoader, Dataset

from .adaptation import atomic_save, configure_trainable, save_json
from .catalog import PLANTDOC_LABELS
from .data import manifest_digest, read_manifest
from .external import file_sha256, paired_accuracy_change
from .leaf_diagnostic import checked_box, load_leaf_study, target_crop
from .leaf_selection import PromptedLeafSegmenter, masked_crop
from .models import FeatureClassifier, descriptor_features, transform
from .replay import replay_keys
from .representation import source_class_weights
from .training import summarize

VIEWS = ("whole", "crop", "raw_mask", "filled_mask")


def git_blob(data):
    return hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()


def fill_leaf_holes(mask):
    """Restore enclosed original tissue without a green-pixel test."""
    mask = np.asarray(mask)
    if mask.dtype != np.bool_ or mask.ndim != 2:
        raise ValueError("Use a two-dimensional boolean mask")
    return ndimage.binary_fill_holes(mask)


def anchor_coverage(mask, box):
    """Check the supplied positive target neighborhood, without claiming lesion truth."""
    x0, y0, x1, y1 = checked_box(box)
    height, width = mask.shape
    cx, cy = (x0 + x1) * width / 2, (y0 + y1) * height / 2
    radius = max(2, int(min((x1 - x0) * width, (y1 - y0) * height) * .03))
    patch = mask[max(0, int(cy) - radius):min(height, int(cy) + radius + 1),
                 max(0, int(cx) - radius):min(width, int(cx) + radius + 1)]
    return float(patch.mean())


def annotation_candidates(rows, csv_path, tree):
    """Match publisher boxes to exact local bytes and existing development splits."""
    records = defaultdict(list)
    for record in csv.DictReader(Path(csv_path).open()):
        records[record["filename"]].append(record)
    blobs = defaultdict(set)
    for item in tree["tree"]:
        if item["type"] == "blob":
            blobs[Path(item["path"]).name].add(item["sha"])
    candidates, rejected = [], Counter()
    for index, row in enumerate(rows):
        if row["source"] != "plantdoc" or row["split"] not in {"train", "val"}:
            continue
        path = Path(row["path"])
        if path.name not in records:
            continue
        if git_blob(path.read_bytes()) not in blobs[path.name]:
            rejected["different_image_bytes"] += 1
            continue
        with Image.open(path) as raw:
            if raw.getexif().get(274, 1) != 1:
                rejected["oriented_coordinates_unverified"] += 1
                continue
            size = raw.size
        boxes = []
        for record in records[path.name]:
            if PLANTDOC_LABELS.get(record["class"]) != row["label"]:
                continue
            if size != (int(record["width"]), int(record["height"])):
                rejected["different_coordinate_dimensions"] += 1
                continue
            box = [float(record[key]) / size[j % 2] for j, key in enumerate(["xmin", "ymin", "xmax", "ymax"])]
            try:
                checked_box(box)
            except ValueError:
                rejected["invalid_box"] += 1
                continue
            boxes.append(box)
        if boxes:
            candidates.append({"index": index, "boxes": boxes})
    return candidates, dict(rejected)


def choose_cases(rows, candidates, labels, excluded, seed=2026, field_train=12, lab_train=12, field_val=4, lab_val=4):
    """Choose one target per existing group, preferring small annotated targets."""
    rng, chosen, seen = np.random.default_rng(seed), [], set()
    field = {c["index"]: c["boxes"] for c in candidates}
    for split, source, limit in [("train", "field", field_train), ("train", "lab", lab_train), ("val", "field", field_val), ("val", "lab", lab_val)]:
        for label in labels:
            pool = [i for i, r in enumerate(rows) if r["split"] == split and r["label"] == label
                    and ((i in field) if source == "field" else r["source"] == "plantvillage")
                    and (split != "val" or r["group"] not in excluded)]
            count = 0
            for i in rng.permutation(pool):
                row = rows[i]
                if row["group"] in seen:
                    continue
                boxes = field[int(i)] if source == "field" else [[0., 0., 1., 1.]]
                small = [b for b in boxes if (b[2] - b[0]) * (b[3] - b[1]) <= .35]
                box = (small or boxes)[int(rng.integers(len(small or boxes)))]
                chosen.append({"index": int(i), "role": "train" if split == "train" else "validation", "box": box,
                               "box_origin": "publisher_detection_annotation" if source == "field" else "whole_lab_photo_prompt"})
                seen.add(row["group"])
                count += 1
                if count == limit:
                    break
    return chosen


def prepare(manifest, teacher, previous, annotation_csv, tree_path, output):
    output.mkdir(parents=True, exist_ok=True)
    rows = read_manifest(manifest)
    saved = torch.load(teacher, map_location="cpu", weights_only=True)
    old, marked, _, _ = load_leaf_study(manifest, teacher, previous, previous / "annotations-agent-visual.json")
    tree = json.loads(tree_path.read_text())
    blob = next(t for t in tree["tree"] if t["path"] == "train_labels.csv")
    if git_blob(annotation_csv.read_bytes()) != blob["sha"] or tree.get("truncated"):
        raise ValueError("Publisher annotation snapshot is incomplete or changed")
    candidates, rejections = annotation_candidates(rows, annotation_csv, tree)
    cases = choose_cases(rows, candidates, saved["labels"], {c["group"] for c in old["cases"]})
    for case in old["cases"]:
        annotation = marked[case["case_id"]]
        if annotation["status"] == "boxed":
            cases.append({"index": case["index"], "role": "regression", "box": annotation["box"],
                          "box_origin": "previous_provisional_AI_box", "previous_case_id": case["case_id"]})
    for number, case in enumerate(cases):
        row = rows[case["index"]]
        case.update(case_id=f"target-{number:04d}", label=row["label"], source=row["source"], crop=row["crop"],
                    group=row["group"], split=row["split"], path=row["path"], photo_sha256=file_sha256(row["path"]),
                    target_area=(case["box"][2] - case["box"][0]) * (case["box"][3] - case["box"][1]))
    if len({c["group"] for c in cases}) != len(cases):
        raise ValueError("A source group occurs more than once")
    identity = {
        "recipe": "matched-leaf-processing-training-v2", "manifest_sha256": manifest_digest(manifest),
        "teacher_sha256": file_sha256(teacher), "annotation_revision": tree["sha"],
        "annotation_sha256": file_sha256(annotation_csv), "module_sha256": file_sha256(Path(__file__)),
        "helper_sha256": {name: file_sha256(Path(__file__).with_name(name)) for name in [
            "adaptation.py", "models.py", "leaf_diagnostic.py", "leaf_selection.py", "replay.py", "representation.py", "data.py"]},
        "previous_protocol_sha256": file_sha256(previous.parent / "leaf-selection/protocol.json"),
        "views": list(VIEWS), "seeds": [42, 43], "updates": 80, "batch_size": 2, "accumulation": 4,
        "head_C": 10., "head_lr": .001, "encoder_lr": .00001, "trainable_encoder_blocks": 1,
        "sampling_seed": 2026, "small_target_threshold": .35, "crop_margin": .1,
        "prompt": "box_plus_positive_box_center; simulated target point, not a farmer observation",
        "quality_fallback": "Use crop in both mask arms if filled-mask anchor neighborhood coverage is below 0.8 or mask is empty",
        "anchor_patch_half_width": "max(2px, 3 percent of smaller target-box side)",
        "selection": "fixed final update; no validation tuning or candidate promotion",
        "runtime": {"torch": str(torch.__version__), "numpy": np.__version__, "device": "cuda" if torch.cuda.is_available() else "cpu"},
        "protected": {name: file_sha256(manifest.parent / name) for name in ["plantwild-evaluation.csv", "cds-reserved.csv"]},
    }
    plan = {"identity": identity, "teacher": str(teacher.resolve()), "manifest": str(manifest.resolve()),
            "labels": saved["labels"], "preprocess": {**saved["preprocess"], "views": "full"},
            "cases": cases, "candidate_rejections": rejections,
            "status": "research_only_previously_used_development_splits",
            "mask_review": "pending; hole filling is not verified symptom preservation",
            "data_limitation": "Publisher leaf boxes and existing class mappings. No independent pathology, farm identities or actual farmer prompts. All new scenes are reused development photos; not a fresh final field cohort."}
    path = output / "plan.json"
    if path.exists() and json.loads(path.read_text()) != plan:
        raise ValueError("Plan changed; use a separate output directory")
    save_json(plan, path)
    return plan


def load_plan(output):
    plan = json.loads((output / "plan.json").read_text())
    identity = plan["identity"]
    if file_sha256(Path(__file__)) != identity["module_sha256"] or file_sha256(plan["teacher"]) != identity["teacher_sha256"] or manifest_digest(plan["manifest"]) != identity["manifest_sha256"]:
        raise ValueError("Frozen training code or inputs changed")
    if any(file_sha256(Path(__file__).with_name(name)) != digest for name, digest in identity["helper_sha256"].items()):
        raise ValueError("A frozen processing or training helper changed")
    for name, digest in identity["protected"].items():
        if file_sha256(Path(plan["manifest"]).parent / name) != digest:
            raise ValueError("A protected manifest changed")
    if len({c["group"] for c in plan["cases"]}) != len(plan["cases"]):
        raise ValueError("Source groups must stay disjoint")
    for case in plan["cases"]:
        if (case["role"] == "train") != (case["split"] == "train") or case["split"] not in {"train", "val"}:
            raise ValueError("Only declared training cases may receive gradients")
        if file_sha256(case["path"]) != case["photo_sha256"]:
            raise ValueError("A source photo changed")
    return plan


def render(image, config):
    side = config["crop"]
    result = Image.new("RGB", (side, side), tuple(round(v * 255) for v in config["mean"]))
    view = ImageOps.contain(image, (side, side), method=Image.Resampling.BICUBIC)
    result.paste(view, ((side - view.width) // 2, (side - view.height) // 2))
    return result


def materialize(output, cache):
    plan = load_plan(output)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(2)
    segmenter = PromptedLeafSegmenter(cache)
    segmenter.model.to(device)
    root = output / "processed"
    root.mkdir(exist_ok=True)
    review = output / "review"
    review.mkdir(exist_ok=True)
    fill = tuple(round(v * 255) for v in plan["preprocess"]["mean"])
    records = []
    for number, case in enumerate(plan["cases"], 1):
        folder = root / case["case_id"]
        receipt = folder / "receipt.json"
        if receipt.exists():
            record = json.loads(receipt.read_text())
            if record["photo_sha256"] != case["photo_sha256"] or any(file_sha256(folder / name) != digest for name, digest in record["files"].items()):
                raise ValueError("Processed image cache changed")
            records.append(record)
            continue
        folder.mkdir(exist_ok=True)
        with Image.open(case["path"]) as raw:
            image = ImageOps.exif_transpose(raw).convert("RGB")
        box = np.array(case["box"]) * [image.width, image.height, image.width, image.height]
        cx, cy = (box[:2] + box[2:]) / 2
        inputs = segmenter.processor(image, input_boxes=[[box.tolist()]],
                                    input_points=[[[float(cx), float(cy)]]], return_tensors="pt").to(device)
        start = time.perf_counter()
        with torch.inference_mode():
            values = segmenter.model(**inputs, multimask_output=False)
            mask = segmenter.processor.image_processor.post_process_masks(values.pred_masks.cpu(), inputs["original_sizes"].cpu(), inputs["reshaped_input_sizes"].cpu())[0][0][0].numpy()
        filled = fill_leaf_holes(mask)
        coverage = anchor_coverage(filled, case["box"])
        usable = bool(mask.any()) and coverage >= .8
        crop = target_crop(image, case["box"])
        views = {"whole": image, "crop": crop,
                 "raw_mask": masked_crop(image, case["box"], mask, fill) if usable else crop,
                 "filled_mask": masked_crop(image, case["box"], filled, fill) if usable else crop}
        for name, pixels in [("raw", mask), ("filled", filled)]:
            Image.fromarray(pixels.astype("uint8") * 255).save(folder / f"{name}.png")
        canvas = Image.new("RGB", (960, 268), "white")
        for column, (name, view) in enumerate(views.items()):
            frame = render(view, plan["preprocess"])
            frame.save(folder / f"{name}.png")
            canvas.paste(frame, (column * 240, 24))
            ImageDraw.Draw(canvas).text((column * 240, 4), name, fill="black")
        canvas.save(review / f"{case['case_id']}.jpg", quality=90)
        files = list(folder.glob("*.png"))
        record = {"case_id": case["case_id"], "photo_sha256": case["photo_sha256"],
                  "raw_mask_nonempty": bool(mask.any()), "filled_pixels_added": int((filled & ~mask).sum()),
                  "anchor_neighborhood_coverage": coverage, "crop_fallback_used": not usable,
                  "filled_is_superset": bool(filled[mask].all()),
                  "mask_score": float(values.iou_scores[0, 0, 0].cpu()), "seconds": time.perf_counter() - start,
                  "symptom_preservation_verified": False,
                  "files": {p.name: file_sha256(p) for p in files}}
        save_json(record, receipt)
        records.append(record)
        save_json({"stage": "materializing", "completed": number, "total": len(plan["cases"]), "pid": os.getpid()}, output / "progress.json")
        print(f"Processed {number}/{len(plan['cases'])}", flush=True)
    save_json({"segmenter_weights_sha256": segmenter.weights_sha256, "records": records}, output / "processing.json")
    if not (review / "template.json").exists():
        save_json([{"case_id": c["case_id"], "status": "pending", "target_correct": None,
                    "raw_symptoms_preserved": None, "filled_symptoms_preserved": None,
                    "notes": "", "reviewer": None} for c in plan["cases"]], review / "template.json")
    (review / "index.html").write_text('<!doctype html><meta charset="utf-8"><title>Matched leaf processing review</title><style>body{font:16px system-ui;max-width:1000px;margin:auto}img{width:100%}</style><h1>Check leaf and symptom preservation</h1><p>Metadata and predictions are hidden. Source captions may reveal labels. A failed positive-point neighborhood check uses the crop instead. Hole filling restores enclosed pixels but cannot recover missing outside margins. No mask has passed independent review.</p>' + ''.join(f'<h2>{c["case_id"]}</h2><img src="{c["case_id"]}.jpg" alt="Whole crop raw mask and filled mask">' for c in plan["cases"]))
    return records


class ProcessedImages(Dataset):
    def __init__(self, output, plan, indices, view):
        self.output, self.plan, self.indices, self.view = output, plan, list(indices), view
        self.convert = transform(plan["preprocess"])

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, position):
        case = self.plan["cases"][self.indices[position]]
        with Image.open(self.output / "processed" / case["case_id"] / f"{self.view}.png") as raw:
            tensor = self.convert(raw.convert("RGB"))
        return tensor


@torch.inference_mode()
def infer_processed(model, output, plan, indices, view, device, features=False):
    model.eval()
    values = []
    for batch in DataLoader(ProcessedImages(output, plan, indices, view), batch_size=8, num_workers=0):
        pixels = batch.to(device)
        result = descriptor_features(model.encoder(pixels), model.descriptor) if features else model(pixels).softmax(1)
        values.append(result.cpu().numpy())
    return np.concatenate(values)


def train(output):
    plan = load_plan(output)
    if not (output / "processing.json").exists():
        raise ValueError("Materialize all study views first")
    for record in json.loads((output / "processing.json").read_text())["records"]:
        if any(file_sha256(output / "processed" / record["case_id"] / name) != digest for name, digest in record["files"].items()):
            raise ValueError("Materialized views changed")
    torch.set_num_threads(2)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    initial = torch.load(plan["teacher"], map_location="cpu", weights_only=True)
    cases, labels, config = plan["cases"], plan["labels"], plan["identity"]
    training = [i for i, c in enumerate(cases) if c["role"] == "train"]
    evaluation = [i for i, c in enumerate(cases) if c["role"] != "train"]
    targets = np.array([labels.index(c["label"]) for c in cases])
    if set(targets[training]) != set(range(len(labels))):
        raise ValueError("Every supported label requires training examples")
    weights = source_class_weights(cases, training)
    model = FeatureClassifier("dinov2", len(labels), initial["descriptor"]).to(device)
    for view in VIEWS:
        feature_path = output / f"features-{view}.npz"
        if not feature_path.exists():
            model.load_state_dict(initial["state_dict"])
            features = infer_processed(model, output, plan, list(range(len(cases))), view, device, features=True)
            np.savez(feature_path, values=features)
            save_json({"sha256": file_sha256(feature_path), "plan_sha256": file_sha256(output / "plan.json")}, feature_path.with_suffix(".json"))
        feature_receipt = json.loads(feature_path.with_suffix(".json").read_text())
        if feature_receipt != {"sha256": file_sha256(feature_path), "plan_sha256": file_sha256(output / "plan.json")}:
            raise ValueError("A frozen feature cache changed")
        features = np.load(feature_path)["values"]
        teacher_logits = features[evaluation] @ initial["state_dict"]["head.weight"].numpy().T + initial["state_dict"]["head.bias"].numpy()
        teacher_scores = torch.from_numpy(teacher_logits).softmax(1).numpy()
        head = LogisticRegression(C=config["head_C"], max_iter=1500, random_state=42)
        with threadpool_limits(limits=2):
            head.fit(features[training], targets[training], sample_weight=weights)
        for seed in config["seeds"]:
            folder = output / f"{view}-seed-{seed}"
            folder.mkdir(exist_ok=True)
            if (folder / "complete.json").exists():
                continue
            torch.manual_seed(seed)
            model.load_state_dict(initial["state_dict"])
            with torch.no_grad():
                model.head.weight.copy_(torch.from_numpy(head.coef_.astype("float32")))
                model.head.bias.copy_(torch.from_numpy(head.intercept_.astype("float32")))
            before = infer_processed(model, output, plan, evaluation, view, device)
            encoder = configure_trainable(model, config["trainable_encoder_blocks"])
            optimizer = torch.optim.AdamW([{"params": encoder, "lr": config["encoder_lr"]},
                                           {"params": model.head.parameters(), "lr": config["head_lr"]}], weight_decay=.01)
            checkpoint = folder / "resume.pt"
            start = 0
            history = []
            if checkpoint.exists():
                resumed = torch.load(checkpoint, map_location=device, weights_only=True)
                model.load_state_dict(resumed["state_dict"])
                optimizer.load_state_dict(resumed["optimizer"])
                start, history = resumed["updates"], resumed["loss_history"]
            dataset = ProcessedImages(output, plan, training, view)
            for update in range(start, config["updates"]):
                model.train()
                optimizer.zero_grad(set_to_none=True)
                losses = []
                count = config["batch_size"] * config["accumulation"]
                order = [index for _, index in replay_keys(len(training), seed, update * count, count)]
                for offset in range(0, count, config["batch_size"]):
                    selected = order[offset:offset + config["batch_size"]]
                    images = torch.stack([dataset[j] for j in selected]).to(device)
                    truth = torch.tensor(targets[np.array(training)[selected]], device=device)
                    loss = torch.nn.functional.cross_entropy(model(images), truth, reduction="none")
                    loss = (loss * torch.tensor(weights[selected], dtype=loss.dtype, device=device)).mean()
                    (loss / config["accumulation"]).backward()
                    losses.append(float(loss.detach().cpu()))
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.)
                optimizer.step()
                history.append(float(np.mean(losses)))
                if (update + 1) % 20 == 0 or update + 1 == config["updates"]:
                    atomic_save({"state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                                 "optimizer": optimizer.state_dict(), "updates": update + 1, "loss_history": history}, checkpoint)
                    save_json({"stage": "training", "view": view, "seed": seed, "updates": update + 1,
                               "total_updates": config["updates"], "pid": os.getpid()}, output / "progress.json")
                    print(f"Training {view} seed {seed}: {update + 1}/{config['updates']}", flush=True)
            after = infer_processed(model, output, plan, evaluation, view, device)
            np.savez(folder / "predictions.npz", indices=np.array(evaluation), teacher=teacher_scores, before=before, after=after)
            atomic_save({"recipe": config["recipe"], "plan_sha256": file_sha256(output / "plan.json"),
                         "processing_sha256": file_sha256(output / "processing.json"), "view": view,
                         "seed": seed, "labels": labels, "preprocess": plan["preprocess"], "threshold": 1.01,
                         "updates": config["updates"], "research_only": True,
                         "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()}}, folder / "model.pt")
            save_json({"model_sha256": file_sha256(folder / "model.pt"), "predictions_sha256": file_sha256(folder / "predictions.npz"),
                       "loss_history": history, "updates": config["updates"], "candidate_promoted": False}, folder / "complete.json")
    return report(output)


def report(output):
    plan = load_plan(output)
    cases, labels = plan["cases"], plan["labels"]
    truth = np.array([labels.index(c["label"]) for c in cases])
    result = {"identity": plan["identity"], "counts": dict(Counter(c["role"] for c in cases)),
              "train_class_support": dict(Counter(c["label"] for c in cases if c["role"] == "train")),
              "mask_symptom_review_independent": False, "candidate_promoted": False,
              "limitation": plan["data_limitation"], "runs": {}}
    processing = json.loads((output / "processing.json").read_text())["records"]
    result["processing_checks"] = {
        "cases": len(processing), "crop_fallbacks": sum(r["crop_fallback_used"] for r in processing),
        "hole_filling_changed_masks": sum(r["filled_pixels_added"] > 0 for r in processing),
        "filled_masks_preserve_all_raw_mask_pixels": all(r["filled_is_superset"] for r in processing),
        "symptom_preservation_verified": False,
    }
    for view in VIEWS:
        for seed in plan["identity"]["seeds"]:
            folder = output / f"{view}-seed-{seed}"
            receipt = json.loads((folder / "complete.json").read_text())
            if file_sha256(folder / "model.pt") != receipt["model_sha256"] or file_sha256(folder / "predictions.npz") != receipt["predictions_sha256"]:
                raise ValueError("A completed training artifact changed")
            values = np.load(folder / "predictions.npz")
            indices = values["indices"]
            control = np.load(output / f"whole-seed-{seed}/predictions.npz")
            if not np.array_equal(indices, control["indices"]) or any(cases[i]["split"] != "val" for i in indices):
                raise ValueError("Matched evaluation cases differ")
            cohorts = {
                "new_field_validation": np.array([cases[i]["role"] == "validation" and cases[i]["source"] != "plantvillage" for i in indices]),
                "new_small_field_validation": np.array([cases[i]["role"] == "validation" and cases[i]["source"] != "plantvillage" and cases[i]["target_area"] <= .35 for i in indices]),
                "lab_validation": np.array([cases[i]["role"] == "validation" and cases[i]["source"] == "plantvillage" for i in indices]),
                "previous_44_regression": np.array([cases[i]["role"] == "regression" for i in indices]),
            }
            for crop in sorted({c["crop"] for c in cases}):
                cohorts[f"new_validation_{crop}"] = np.array([cases[i]["role"] == "validation" and cases[i]["crop"] == crop for i in indices])
            run = {}
            for name, mask in cohorts.items():
                if not mask.any():
                    continue
                y = truth[indices[mask]]
                scores = values["after"][mask]
                before = values["before"][mask]
                run[name] = {
                    "after": summarize(scores, y, labels, 1.01), "head_fit_before_finetuning": summarize(before, y, labels, 1.01),
                    "frozen_teacher_same_view": summarize(values["teacher"][mask], y, labels, 1.01),
                    "paired_vs_matched_trained_whole": paired_accuracy_change(control["after"][mask].argmax(1) == y, scores.argmax(1) == y),
                    "paired_vs_frozen_teacher_same_view": paired_accuracy_change(values["teacher"][mask].argmax(1) == y, scores.argmax(1) == y),
                    "paired_vs_frozen_teacher_whole": paired_accuracy_change(control["teacher"][mask].argmax(1) == y, scores.argmax(1) == y),
                    "paired_finetuning_change": paired_accuracy_change(before.argmax(1) == y, scores.argmax(1) == y),
                }
            result["runs"][f"{view}-seed-{seed}"] = run
    save_json(result, output / "results.json")
    save_json({"stage": "complete", "candidate_promoted": False, "independent_mask_review": "pending"}, output / "progress.json")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "materialize", "train", "report"])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--teacher", type=Path)
    parser.add_argument("--previous", type=Path)
    parser.add_argument("--annotations", type=Path)
    parser.add_argument("--tree", type=Path)
    parser.add_argument("--cache", type=Path, default=Path(__file__).resolve().parents[3] / "scratch/cropcare/leaf-selection/models")
    args = parser.parse_args()
    if args.stage == "prepare":
        result = prepare(args.manifest, args.teacher, args.previous, args.annotations, args.tree, args.output)
        print(json.dumps({"counts": dict(Counter(c["role"] for c in result["cases"])), "output": str(args.output)}))
    elif args.stage == "materialize":
        materialize(args.output, args.cache)
    elif args.stage == "train":
        train(args.output)
    else:
        report(args.output)


if __name__ == "__main__":
    main()
