"""Frozen-classifier development comparison of selected crops and prompted masks."""

import html
import json
import platform
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageOps

from .adaptation import save_json
from .external import file_sha256, paired_accuracy_change
from .leaf_diagnostic import checked_box, load_leaf_study, target_crop
from .models import Predictor, leaf_candidate, transform
from .retention_audit import compare_predictions
from .training import summarize


SAM_MODEL = "Zigeng/SlimSAM-uniform-77"
SAM_REVISION = "79c09c1ce6b4ae51f00634ed171d9b8e888f6911"
MODES = (
    "whole_image", "current_full_leaf", "selected_crop", "selected_mask",
    "full_selected", "full_masked",
)
SOURCES = [
    "https://arxiv.org/abs/2305.09418",
    "https://github.com/facebookresearch/sam2",
    "https://huggingface.co/Zigeng/SlimSAM-uniform-77",
    "https://huggingface.co/docs/transformers/v4.46.3/en/model_doc/sam",
]


def masked_crop(image, box, mask, fill, margin=0.1):
    """Replace only pixels outside the mask, then use the unchanged target box."""
    mask = np.asarray(mask)
    if mask.dtype != np.bool_ or mask.shape != (image.height, image.width):
        raise ValueError("Use a boolean mask matching the oriented photograph")
    if not mask.any():
        raise ValueError("Segmentation returned an empty mask")
    matte = Image.fromarray(mask.astype("uint8") * 255)
    foreground = Image.composite(image, Image.new("RGB", image.size, fill), matte)
    return target_crop(foreground, box, margin)


class PromptedLeafSegmenter:
    """A box-prompted SAM variant; no green filter or leaf identity guarantee."""

    def __init__(self, cache_dir):
        from transformers import SamModel, SamProcessor

        options = {"revision": SAM_REVISION, "cache_dir": str(cache_dir)}
        self.processor = SamProcessor.from_pretrained(SAM_MODEL, **options)
        self.model = SamModel.from_pretrained(
            SAM_MODEL, use_safetensors=True, **options
        ).eval()
        self.weights_sha256 = file_sha256(
            Path(cache_dir) / ("models--" + SAM_MODEL.replace("/", "--"))
            / "snapshots" / SAM_REVISION / "model.safetensors"
        )

    @torch.inference_mode()
    def segment(self, image, box):
        coordinates = checked_box(box) * np.array(
            [image.width, image.height, image.width, image.height]
        )
        inputs = self.processor(
            image, input_boxes=[[coordinates.tolist()]], return_tensors="pt"
        )
        output = self.model(**inputs, multimask_output=False)
        mask = self.processor.image_processor.post_process_masks(
            output.pred_masks, inputs["original_sizes"], inputs["reshaped_input_sizes"]
        )[0][0][0].numpy()
        return mask, float(output.iou_scores[0, 0, 0])


def cohort_report(rows, indices, probabilities, labels):
    truth = np.array([labels.index(rows[i]["label"]) for i in indices])
    return {
        mode: {
            "correct": int((values[indices].argmax(1) == truth).sum()),
            "metrics": summarize(values[indices], truth, labels, 1.01),
            "paired_against_whole": compare_predictions(
                rows, indices, probabilities["whole_image"], values, labels
            ),
            "paired_against_selected_crop": compare_predictions(
                rows, indices, probabilities["selected_crop"], values, labels
            ),
        }
        for mode, values in probabilities.items()
    }


def selection_workflow(rows, cases, probabilities, labels, mode):
    """Count unresolved targets and technical mask failures as abstentions."""
    truth = np.array([labels.index(rows[c["index"]]["label"]) for c in cases])
    indices = [c["index"] for c in cases]
    resolved = np.array([
        c["target_status"] == "boxed"
        and (mode not in {"selected_mask", "full_masked"} or c["mask_status"] == "generated")
        for c in cases
    ])
    correct = (probabilities[mode][indices].argmax(1) == truth) & resolved
    baseline = probabilities["whole_image"][indices].argmax(1) == truth
    return {
        "sampled_cases": len(cases),
        "resolved_targets": int(resolved.sum()),
        "abstained_targets": int((~resolved).sum()),
        "research_correct_over_all_cases": int(correct.sum()),
        "research_success_fraction": float(correct.mean()),
        "paired_against_whole_counting_abstentions_as_unsolved": paired_accuracy_change(baseline, correct),
        "diagnoses_accepted": 0,
        "note": "Resolution is technical only. Wrong-leaf and symptom-retention correctness require independent review. Classifier policy still abstains on every photo.",
    }


def save_preview(directory, case_id, image, box, mask, selected, masked):
    """Save label-free original, mask overlay, crop and masked crop for review."""
    original = image.copy()
    draw = ImageDraw.Draw(original)
    b = checked_box(box) * np.array([image.width, image.height] * 2)
    draw.rectangle(tuple(b), outline="orange", width=max(2, image.width // 200))
    overlay = image.copy()
    if mask is not None:
        tint = Image.blend(image, Image.new("RGB", image.size, "cyan"), 0.35)
        overlay = Image.composite(tint, image, Image.fromarray(mask.astype("uint8") * 255))
    canvas = Image.new("RGB", (960, 270), "white")
    for number, (view, caption) in enumerate(zip(
        [original, overlay, selected, masked],
        ["Target box", "Predicted mask", "Crop with margin", "Masked crop"],
    )):
        if view is not None:
            view = ImageOps.contain(view, (236, 236))
            canvas.paste(view, (number * 240 + (240 - view.width) // 2, 24))
        ImageDraw.Draw(canvas).text((number * 240 + 4, 4), caption, fill="black")
    canvas.save(directory / f"{case_id}.jpg", quality=90)


@torch.inference_mode()
def evaluate_leaf_selection(manifest, bundle, study, annotations, output, cache_dir):
    """Freeze the protocol, score all sampled photos, and expose every exclusion."""
    import transformers

    study, output = Path(study), Path(output)
    if study.resolve() == output.resolve():
        raise ValueError("Use a separate output directory to preserve the original study")
    plan, marked, rows, boxed = load_leaf_study(manifest, bundle, study, annotations)
    code = Path(__file__).parent
    identity = {
        "recipe": "selected-leaf-frozen-classifier-v1",
        "study": plan["identity"],
        "sample_sha256": file_sha256(study / "sample.json"),
        "annotations_sha256": file_sha256(annotations),
        "source_sha256": {name: file_sha256(code / name) for name in [
            "leaf_selection.py", "leaf_diagnostic.py", "models.py", "retention_audit.py",
            "external.py", "training.py",
        ]},
        "segmenter": {"model": SAM_MODEL, "revision": SAM_REVISION, "prompt": "existing_box", "multimask_output": False},
        "modes": list(MODES),
        "crop_margin_fraction": 0.1,
        "small_target_box_area_threshold": 0.35,
        "background": "classifier_preprocessing_mean_rgb",
        "unresolved_target_policy": "whole_image_fallback_for_ranking; abstain_in_selection_workflow",
        "mask_failure_policy": "selected_crop_fallback_for_ranking; abstain_in_mask_workflow",
        "runtime": {"python": platform.python_version(), "torch": torch.__version__, "transformers": transformers.__version__, "numpy": np.__version__, "device": "cpu", "threads": 2},
    }
    output.mkdir(parents=True, exist_ok=True)
    protocol_path = output / "protocol.json"
    if protocol_path.exists():
        if json.loads(protocol_path.read_text())["identity"] != identity:
            raise ValueError("Study protocol changed; use a new output directory")
    else:
        save_json({
            "identity": identity,
            "frozen_before_study_inference": True,
            "selection_data": "Reused development sample and provisional AI boxes; previously inspected",
            "sources": SOURCES,
            "promotion_rule": "No promotion from this diagnostic. Independent target and symptom review, qualifying training and fresh evaluation remain necessary.",
        }, protocol_path)
    result_path = output / "results.json"
    if result_path.exists():
        result = json.loads(result_path.read_text())
        if result["identity"] != identity or any(
            file_sha256(output / name) != digest
            for name, digest in result["artifact_sha256"].items()
        ):
            raise ValueError("Saved study artifacts changed")
        return result
    torch.set_num_threads(2)
    predictor = Predictor(bundle)
    saved = torch.load(bundle, map_location="cpu", weights_only=True)
    if predictor.threshold != 1.01:
        raise ValueError("This development experiment requires the unchanged abstention policy")
    full = transform({**saved["preprocess"], "views": "full"})
    fill = tuple(round(v * 255) for v in saved["preprocess"]["mean"])
    segmenter = PromptedLeafSegmenter(cache_dir)
    probabilities = {
        mode: np.full((len(rows), len(predictor.labels)), np.nan, dtype="float32")
        for mode in MODES
    }
    previews, masks = output / "review", output / "masks"
    previews.mkdir(exist_ok=True)
    masks.mkdir(exist_ok=True)
    cases, review = [], []
    for number, case in enumerate(plan["cases"], 1):
        index, case_id = case["index"], case["case_id"]
        annotation = marked[case_id]
        with Image.open(rows[index]["path"]) as raw:
            image = ImageOps.exif_transpose(raw).convert("RGB")
        whole = full(image)
        green = full(leaf_candidate(image))
        tensors = {"whole_image": whole, "current_full_leaf": torch.stack([whole, green])}
        record = {
            "case_id": case_id, "index": index, "group": case["group"],
            "crop": rows[index]["crop"], "source": rows[index]["source"],
            "target_status": annotation["status"], "mask_status": "not_attempted",
            "mask_review": "pending_independent_review",
        }
        if annotation["status"] == "boxed":
            box = annotation["box"]
            selected = target_crop(image, box)
            start = time.perf_counter()
            mask, score = segmenter.segment(image, box)
            record["segmentation_seconds"] = time.perf_counter() - start
            record["predicted_mask_iou_score"] = score
            record["mask_fraction"] = float(mask.mean())
            record["mask_status"] = "generated" if mask.any() else "empty"
            # A generated mask has not passed semantic leaf or lesion review.
            Image.fromarray(mask.astype("uint8") * 255).save(masks / f"{case_id}.png")
            masked = masked_crop(image, box, mask, fill) if mask.any() else selected
            crop_tensor, mask_tensor = full(selected), full(masked)
            tensors.update({
                "selected_crop": crop_tensor, "selected_mask": mask_tensor,
                "full_selected": torch.stack([whole, crop_tensor]),
                "full_masked": torch.stack([whole, mask_tensor]),
            })
            save_preview(previews, case_id, image, box, mask, selected, masked)
            review.append({
                "case_id": case_id, "status": "pending", "intended_leaf_correct": None,
                "symptomatic_tissue_preserved": None, "merged_leaves": None,
                "notes": "", "reviewer": None,
            })
        else:
            tensors.update({mode: whole for mode in MODES[2:]})
        start = time.perf_counter()
        for mode, tensor in tensors.items():
            probabilities[mode][index] = predictor.model(tensor.unsqueeze(0)).softmax(1)[0].numpy()
        record["classification_all_modes_seconds"] = time.perf_counter() - start
        cases.append(record)
        save_json({"stage": "inference", "completed": number, "total": len(plan["cases"])}, output / "progress.json")
        print(f"Leaf selection {number}/{len(plan['cases'])}: {case_id}, {record['mask_status']}", flush=True)
    indices = [case["index"] for case in plan["cases"]]
    report = {
        "identity": identity,
        "segmenter_weights_sha256": segmenter.weights_sha256,
        "labels": predictor.labels,
        "sampled_cases": len(indices), "boxed_cases": len(boxed),
        "annotation_statuses": dict(Counter(c["target_status"] for c in cases)),
        "mask_statuses": dict(Counter(c["mask_status"] for c in cases)),
        "boxed_target_comparison": cohort_report(rows, boxed, probabilities, predictor.labels),
        "all_cases_with_declared_fallbacks": cohort_report(rows, indices, probabilities, predictor.labels),
        "per_crop": {},
        "target_size_comparison": {},
        "selection_workflow": {
            mode: selection_workflow(rows, cases, probabilities, predictor.labels, mode)
            for mode in MODES[2:]
        },
        "cases": cases,
        "candidate_promoted": False, "training_performed": False,
        "ground_truth_masks_available": False,
        "wrong_leaf_rate_measured": False,
        "symptom_retention_measured": False,
        "limitation": "Previously inspected development data and one provisional AI box reviewer. Image labels are not verified leaf-level diagnoses. No farmer taps or independent mask review. Generated masks are not verified successes. No inference-only result establishes the effect of matched training or of SAM 2.",
    }
    for crop in sorted({rows[i]["crop"] for i in indices}):
        all_crop = [i for i in indices if rows[i]["crop"] == crop]
        boxed_crop = [i for i in boxed if rows[i]["crop"] == crop]
        report["per_crop"][crop] = {
            "sampled_cases": len(all_crop), "boxed_cases": len(boxed_crop),
            "all_with_fallbacks": cohort_report(rows, all_crop, probabilities, predictor.labels),
            "boxed": cohort_report(rows, boxed_crop, probabilities, predictor.labels) if boxed_crop else None,
        }
    small_indices = set()
    for case in plan["cases"]:
        record = marked[case["case_id"]]
        if record["status"] == "boxed":
            x0, y0, x1, y1 = record["box"]
            if (x1 - x0) * (y1 - y0) <= 0.35:
                small_indices.add(case["index"])
    for name, small in [("small_target", True), ("large_target", False)]:
        selected = [
            i for i in boxed if (i in small_indices) == small
        ]
        report["target_size_comparison"][name] = cohort_report(rows, selected, probabilities, predictor.labels) if selected else None
    for mode, values in probabilities.items():
        np.save(output / f"{mode}.probabilities.npy", values)
    # Never overwrite review work when an interrupted inference run resumes.
    review_path = previews / "annotations-template.json"
    if not review_path.exists():
        save_json(review, review_path)
    articles = "".join(
        f'<article><h2>{html.escape(r["case_id"])}</h2><img src="{html.escape(r["case_id"])}.jpg" alt="Target and predicted mask comparison"></article>'
        for r in review
    )
    (previews / "index.html").write_text(
        '<!doctype html><meta charset="utf-8"><title>Leaf mask review</title>'
        '<style>body{font:16px system-ui;max-width:1000px;margin:24px auto}img{width:100%}</style>'
        '<h1>Review the selected leaf and predicted mask</h1>'
        '<p>Labels and classifier predictions are hidden. Check the intended leaf, brown and yellow tissue, merged leaves and lost edges. '
        'No mask has passed independent review. Record review decisions in a copy of annotations-template.json.</p>' + articles
    )
    immutable = [output / f"{mode}.probabilities.npy" for mode in MODES]
    immutable += list(masks.glob("*.png")) + list(previews.glob("*.jpg")) + [previews / "index.html", protocol_path]
    report["artifact_sha256"] = {str(path.relative_to(output)): file_sha256(path) for path in immutable}
    save_json(report, result_path)
    save_json({"stage": "complete", "candidate_promoted": False, "mask_review": "pending"}, output / "progress.json")
    return report
