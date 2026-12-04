"""Generate frozen-bundle logits for one declared calibration/evaluation stage."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .calibration import audit_calibration_roles
from .calibration_model import (
    head_arrays,
    observed_crops,
    resolve_model,
    supplied_logits,
)
from .data import image_hashes, read_manifest
from .external import file_sha256
from .models import Predictor, decode_image, descriptor_features, encode_images
from .run_lock import lock_run
from .tomato_policy import RECIPE as TOMATO_RECIPE, check_final_sites, check_review_approval


def scoring_rows(rows, references, stage, held_sources=(), mode="automatic"):
    """Reject unresolved roles before reading images or constructing a model.

    Supplied-crop research heads require their own frozen composite identity.
    """
    if stage not in {"calibration", "final"}:
        raise ValueError("Use calibration or final scoring stage")
    audit = audit_calibration_roles(rows, references, held_sources)
    if not audit["eligible_for_calibration_content_check"]:
        raise ValueError("Cohort is ineligible: " + "; ".join(audit["issues"]))
    observed_crops(rows, mode)
    roles = (
        {"final_evaluation"}
        if stage == "final"
        else {"calibration_fit", "policy_selection"}
    )
    return np.array([r["study_role"] in roles for r in rows]), audit


@torch.inference_mode()
def photo_logits(predictor, path, research_head=None, crop=None):
    """Use the bundle's exact preprocessing and classifier, without acceptance."""
    image = decode_image(Path(path).read_bytes())
    pixels = predictor.preprocess(image).unsqueeze(0)
    if research_head is None:
        if crop is not None:
            raise ValueError(
                "Automatic classifier does not condition on supplied crops"
            )
        result = predictor.model(pixels).detach().cpu().numpy()[0]
    else:
        features = descriptor_features(
            encode_images(predictor.model.encoder, pixels), predictor.model.descriptor
        ).numpy()
        result = supplied_logits(
            features,
            predictor.model.head.weight.numpy(),
            predictor.model.head.bias.numpy(),
            research_head,
            predictor.labels,
            [crop],
        )[0]
    if (
        result.shape != (len(predictor.labels),)
        or np.isnan(result).any()
        or np.isposinf(result).any()
        or not np.isfinite(result).any()
    ):
        raise ValueError("Classifier returned invalid logits")
    return result


def score_cohort(
    bundle,
    cohort,
    reference_manifests,
    output,
    stage,
    held_sources=(),
    calibration_report=None,
    model_spec=None,
    review_approval=None,
):
    """Score only the active role, leaving every other array row NaN.

    Review assertions still need external authentication. Eligibility checks are
    not substitutes for independent capture groups or expert disease labels.
    """
    bundle, cohort, output = map(Path, [bundle, cohort, output])
    reference_manifests = list(map(Path, reference_manifests))
    sidecar = output.with_suffix(output.suffix + ".json")
    temporary = output.with_suffix(output.suffix + ".partial")
    paths = [
        bundle,
        cohort,
        *reference_manifests,
        Path(__file__),
        Path(__file__).with_name("models.py"),
        Path(__file__).with_name("calibration.py"),
        Path(__file__).with_name("data.py"),
        Path(__file__).with_name("external.py"),
        Path(__file__).with_name("calibration_model.py"),
    ]
    if calibration_report is not None:
        calibration_report = Path(calibration_report)
        paths.append(calibration_report)
    rows = read_manifest(cohort)
    references = [r for p in reference_manifests for r in read_manifest(p)]
    mode = "automatic"
    if model_spec is not None:
        recipe = json.loads(Path(model_spec).read_bytes()).get("recipe")
        mode = TOMATO_RECIPE if recipe == TOMATO_RECIPE else "supplied_crop"
    mask, audit = scoring_rows(rows, references, stage, held_sources, mode)
    model = resolve_model(bundle, reference_manifests, model_spec)
    if mode == TOMATO_RECIPE:
        check_final_sites(rows, references)
        if stage == "final" and calibration_report is not None:
            check_review_approval(review_approval, calibration_report)
            paths.append(Path(review_approval))
    paths.extend(
        Path(p) for p in {**model["artifact_inputs"], **model["implementation_inputs"]}
    )
    crops = observed_crops(rows, mode)
    active = [r for r, use in zip(rows, mask) if use]
    protected_paths = {p.resolve() for p in paths}
    protected_paths.update(Path(r["path"]).resolve() for r in rows)
    if any(p.resolve() in protected_paths for p in [output, sidecar, temporary]):
        raise ValueError("Do not overwrite input evidence")
    inputs = {str(p.resolve()): file_sha256(p) for p in paths}
    if stage == "final":
        if calibration_report is None:
            raise ValueError(
                "Freeze a qualified calibration report before final scoring"
            )
        frozen = json.loads(calibration_report.read_text())
        if (
            not frozen.get("calibration_fitted")
            or not frozen["research_calibration"]["policy_selection"][
                "policy_qualified_on_selection_cohort"
            ]
        ):
            raise ValueError(
                "Do not open final images before a selection policy qualifies"
            )
        for p in [bundle, cohort, *reference_manifests]:
            if frozen["inputs"].get(str(p.resolve())) != inputs[str(p.resolve())]:
                raise ValueError("Final scoring inputs differ from frozen calibration")
        expected = {
            p
            for p in frozen["inputs"]
            if p.endswith(".csv") and p != str(cohort.resolve())
        }
        if {str(p.resolve()) for p in reference_manifests} != expected:
            raise ValueError("Use the exact frozen reference-manifest set")
        if set(held_sources) != set(frozen["protected_whole_sources"]):
            raise ValueError("Keep the frozen whole-source holds")
        if (
            frozen.get("scoring_model_sha256", file_sha256(bundle))
            != model["model_sha256"]
        ):
            raise ValueError("Final scoring model differs from frozen calibration")
    elif calibration_report is not None:
        raise ValueError("Calibration stage does not consume a fitted policy")

    output.parent.mkdir(parents=True, exist_ok=True)
    lock_path = output.with_suffix(output.suffix + ".lock")
    if lock_path.resolve() in protected_paths:
        raise ValueError("Do not overwrite input evidence with a lock")
    with lock_path.open("a") as lock:
        lock_run(lock)
        if output.exists() or sidecar.exists():
            raise ValueError(
                "Score evidence already exists; do not rescore or overwrite"
            )
        # Verify active images only. Final file paths need not exist during fitting.
        photo_hashes = {}
        for row in active:
            path = Path(row["path"])
            sha, dhash = image_hashes(path)
            if sha != row["sha256"] or f"{dhash:016x}" != row["dhash"]:
                raise ValueError("Active photograph differs from reviewed fingerprints")
            digest = file_sha256(path)
            if row.get("file_sha256") and row["file_sha256"] != digest:
                raise ValueError("Active photograph differs from reviewed file bytes")
            photo_hashes[str(path.resolve())] = digest
        if mode == TOMATO_RECIPE:
            from .dinov3_pilot import DinoV3Pilot
            from .photo_api import checked_photo

            predictor = DinoV3Pilot(bundle)
            training_manifest = predictor.training_manifest
        else:
            predictor = Predictor(bundle)
            training_manifest = predictor.metadata["training_manifest"]
        if training_manifest not in {
            inputs[str(p.resolve())] for p in reference_manifests
        }:
            raise ValueError(
                "Include the model's exact training manifest among references"
            )
        residual = (
            head_arrays(
                model,
                file_sha256(bundle),
                predictor.labels,
                predictor.model.head.weight.detach().cpu().numpy(),
                predictor.model.head.bias.detach().cpu().numpy(),
            )
            if mode == "supplied_crop"
            else None
        )
        values = np.full((len(rows), len(predictor.labels)), np.nan, dtype=np.float64)
        eligibility = {}
        usable = np.zeros(len(rows), dtype=bool)
        for i in np.flatnonzero(mask):
            if mode == TOMATO_RECIPE:
                box = json.loads(rows[i]["tap_box"]) if rows[i].get("tap_box") else None
                image, issue = checked_photo(Path(rows[i]["path"]).read_bytes(), box, crop=crops[i])
                usable[i] = issue is None
                values[i] = predictor.logits(image)
            else:
                values[i] = photo_logits(predictor, rows[i]["path"], residual, crops[i])
        if mode == TOMATO_RECIPE:
            eligibility = {"eligible": usable & (np.asarray(crops, dtype=object) == "tomato"), "usable": usable}
        if any(file_sha256(p) != d for p, d in {**inputs, **photo_hashes}.items()):
            raise ValueError("Scoring inputs changed during inference")
        with temporary.open("wb") as stream:
            np.savez_compressed(
                stream,
                logits=values,
                sample_ids=np.array([r["sample_id"] for r in rows]),
                labels=np.array(predictor.labels),
                model_sha256=model["model_sha256"],
                **eligibility,
            )
        # Check the actual saved arrays, including inactive-role masking.
        with np.load(temporary, allow_pickle=False) as saved:
            if not np.array_equal(saved["logits"], values, equal_nan=True):
                raise ValueError("Saved logits differ from inference")
            if not np.isnan(saved["logits"][~mask]).all():
                raise ValueError("Inactive score rows must remain NaN")
        temporary.replace(output)
        report = {
            "recipe": "role-restricted-frozen-bundle-scoring-v1",
            "stage": stage,
            "inputs": inputs,
            "active_photo_file_hashes": photo_hashes,
            "protected_whole_sources": list(held_sources),
            "scoring_model_sha256": model["model_sha256"],
            "scoring_mode": mode,
            "role_audit": audit,
            "scored_rows": int(mask.sum()),
            "inactive_rows_left_nan": int((~mask).sum()),
            "score_archive_sha256": file_sha256(output),
            "inference": ("Frozen whole-photo logits with quality and tomato-hint eligibility flags."
                          if mode == TOMATO_RECIPE else "Frozen classifier logits with declared crop inputs only."),
            "model_or_threshold_modified": False,
            "candidate_promoted": False,
            "final_images_opened": len(active) if stage == "final" else 0,
        }
        sidecar.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--reference-manifests", type=Path, nargs="+", required=True)
    parser.add_argument("--stage", choices=["calibration", "final"], required=True)
    parser.add_argument("--held-source", action="append", default=[])
    parser.add_argument("--calibration-report", type=Path)
    parser.add_argument("--model-spec", type=Path)
    parser.add_argument("--review-approval", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = score_cohort(
        args.bundle,
        args.cohort,
        args.reference_manifests,
        args.output,
        args.stage,
        args.held_source,
        args.calibration_report,
        args.model_spec,
        args.review_approval,
    )
    print(
        json.dumps(
            {
                "scored_rows": report["scored_rows"],
                "inactive_rows_left_nan": report["inactive_rows_left_nan"],
                "candidate_promoted": False,
            }
        )
    )


if __name__ == "__main__":
    main()
