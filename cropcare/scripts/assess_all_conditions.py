"""Rebuild the four-crop evidence census using saved development predictions only."""

import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "cropcare/src"))
from cropcare.adaptation import save_json
from cropcare.catalog import CATALOG
from cropcare.condition_audit import (
    condition_metrics,
    development_indices,
    recall_changes,
    support_inventory,
)
from cropcare.external import file_sha256
from cropcare.representation import training_groups
from cropcare.retention_audit import compare_predictions, verify_prediction_cache

from cropcare.data import read_manifest


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    a = ROOT / "cropcare/artifacts"
    out = a / "all-condition-assessment"
    out.mkdir(exist_ok=True)
    parent_path = a / "disease-training.csv"
    manifest = a / "potato-admission/research-training.csv"
    tomato_path = a / "tomato-training.csv"
    teacher_path = a / "adaptation-pilot/confirmation/adapt-dino-9c84e9d6d28c.pt"
    study = a / "supplied-crop-diagnostic"
    comparison = json.loads((study / "comparison.json").read_text())
    verified = json.loads((study / "verification.json").read_text())
    if not verified["verified"] or verified["comparison_sha256"] != file_sha256(
        study / "comparison.json"
    ):
        raise ValueError("Saved comparison must be verified")
    paths = [
        parent_path,
        manifest,
        tomato_path,
        teacher_path,
        a / "plantwild-evaluation.csv",
        a / "cds-reserved.csv",
        study / "comparison.json",
        study / "verification.json",
        a / "potato-conditional-comparison/potato_added.residual.npz",
        a / "potato-admission/admission-index.csv",
    ]
    for name in comparison["protocol"]["arms"]:
        paths.append(study / f"{name}.probabilities.npy")
    for path in paths:
        pin = comparison["protocol"]["inputs"].get(str(path))
        if pin and file_sha256(path) != pin:
            raise ValueError(f"Frozen input changed: {path}")
    pins = {str(p): file_sha256(p) for p in paths}
    checkpoint = torch.load(teacher_path, map_location="cpu", weights_only=True)
    parent, rows, tomato = map(read_manifest, [parent_path, manifest, tomato_path])
    if rows[: len(parent)] != parent or tomato[: len(parent)] != parent:
        raise ValueError("Expanded manifests must preserve parent rows")
    labels = checkpoint["labels"]
    train = training_groups(
        parent, labels, checkpoint["training"]["run"]["max_per_class"]
    )
    if len(train) != checkpoint["training"]["train_groups"]:
        raise ValueError("Teacher training sampler reconstruction differs")
    val = development_indices(rows)
    if val.tolist() != comparison["protocol"]["validation_indices"]:
        raise ValueError("Development cohort changed")
    old = val[val < len(parent)]
    field = old[[rows[i]["source"] != "plantvillage" for i in old]]
    cohorts = {
        "old_field": field,
        "added_potato": val[val >= len(parent)],
        "plantvillage": old[[rows[i]["source"] == "plantvillage" for i in old]],
    }
    for source in sorted({rows[i]["source"] for i in field}):
        cohorts["source/" + source] = field[
            [rows[i]["source"] == source for i in field]
        ]
    values = {
        name: verify_prediction_cache(
            study / f"{name}.probabilities.npy", rows, val, labels
        )
        for name in comparison["protocol"]["arms"]
    }
    # Reuse the original cache as a direct row/label-order check, not its report text.
    original = np.load(teacher_path.with_suffix(".probabilities.npy"), mmap_mode="r")
    cache_delta = float(
        np.max(np.abs(values["automatic_teacher"][old] - original[old]))
    )
    cache_top1_equal = np.array_equal(
        values["automatic_teacher"][old].argmax(1), original[old].argmax(1)
    )
    if cache_delta > 1e-5 or not cache_top1_equal:
        raise ValueError("Teacher cache row alignment differs")
    metrics = {
        arm: {
            name: condition_metrics(rows, indices, probabilities, labels)
            for name, indices in cohorts.items()
        }
        for arm, probabilities in values.items()
    }
    changes = {}
    for before, after in [
        ("automatic_teacher", "automatic_retained"),
        ("supplied_teacher", "supplied_potato"),
    ]:
        changes[after] = {
            "matched_control": before,
            "by_cohort": {
                name: {
                    "per_condition": recall_changes(
                        metrics[before][name], metrics[after][name]
                    ),
                    "paired": compare_predictions(
                        rows, indices, values[before], values[after], labels
                    ),
                }
                for name, indices in cohorts.items()
                if not name.startswith("source/")
            },
        }
    inventories = {
        "teacher_available": support_inventory(parent, train),
        "potato_research_available": support_inventory(rows),
        "mixed_tomato_research_available": support_inventory(tomato),
    }
    guard_rows = read_manifest(a / "potato-admission/admission-index.csv")
    support_rows, metric_rows = [], []
    for inventory, conditions in inventories.items():
        for label, sources in conditions.items():
            for source, roles in sources.items():
                for role, counts in roles.items():
                    guards = {
                        r["capture_guard"]
                        for r in guard_rows
                        if role == r["split"]
                        and rows[int(r["manifest_index"])]["label"] == label
                    }
                    support_rows.append(
                        {
                            "inventory": inventory,
                            "crop": CATALOG[label]["crop"],
                            "condition": label,
                            "source": source,
                            "role": role,
                            **counts,
                            "conservative_capture_guards": len(guards)
                            if source == "irish_potato"
                            else None,
                        }
                    )
    for arm, reports in metrics.items():
        for cohort, report in reports.items():
            for label, item in report["per_condition"].items():
                metric_rows.append(
                    {
                        "arm": arm,
                        "crop_input": "automatic"
                        if arm.startswith("automatic")
                        else "known-crop oracle diagnostic",
                        "cohort": cohort,
                        "crop": CATALOG[label]["crop"],
                        "condition": label,
                        **{k: v for k, v in item.items() if k != "major_confusions"},
                        "major_confusions": json.dumps(item["major_confusions"]),
                    }
                )
    # Read historical reports only: no protected images or new regression predictions.
    historical = {}
    for name in [
        "adaptation-pilot/plantwild-regression.json",
        "adaptation-pilot/reserved-evaluation.json",
        "adaptation-pilot/source-generalization.json",
        "fixed-replay-scaled/campaign-analysis.json",
        "encoder-probe/probe.json",
        "tomato-pilot/data-ablation.json",
    ]:
        path = a / name
        pins[str(path)] = file_sha256(path)
        historical[name] = json.loads(path.read_text())
    tomato_cache_path = (
        a / "reference-adapt-dino-9c84e9d6d28c-dd0fafb11068.probabilities.npy"
    )
    pins[str(tomato_cache_path)] = file_sha256(tomato_cache_path)
    tomato_val = development_indices(tomato)
    tomato_values = verify_prediction_cache(
        tomato_cache_path, tomato, tomato_val, labels
    )
    new_tomato = tomato_val[tomato_val >= len(parent)]
    added_tomato_metrics = condition_metrics(tomato, new_tomato, tomato_values, labels)
    teacher_name = checkpoint["version"]
    regression = historical["adaptation-pilot/plantwild-regression.json"]["models"][
        teacher_name
    ]["test"]["plantwild_v2/all"]["one_image_per_group"]
    summary = []
    for label in sorted(CATALOG):
        available = inventories["teacher_available"][label]
        item = {"crop": CATALOG[label]["crop"], "condition": label}
        for role in ["train", "val"]:
            for quantity in [
                "photograph_records",
                "distinct_decoded_images",
                "duplicate_groups",
            ]:
                item[f"teacher_field_{role}_{quantity}"] = sum(
                    s[role][quantity]
                    for name, s in available.items()
                    if name != "plantvillage"
                )
            item[f"teacher_field_{role}_verified_capture_groups"] = None
        item["teacher_actually_selected_field_train_groups"] = sum(
            s["train"]["selected_teacher_groups"]
            for name, s in available.items()
            if name != "plantvillage"
        )
        item["plantvillage_train_groups"] = (
            available.get("plantvillage", {})
            .get("train", {})
            .get("duplicate_groups", 0)
        )
        for inventory, prefix in [
            ("potato_research_available", "added_potato"),
            ("mixed_tomato_research_available", "added_mixed_tomato"),
        ]:
            for role in ["train", "val"]:
                item[f"{prefix}_{role}_groups"] = (
                    sum(
                        s[role]["duplicate_groups"]
                        for name, s in inventories[inventory][label].items()
                        if name != "plantvillage"
                    )
                    - item[f"teacher_field_{role}_duplicate_groups"]
                )
        field_metric = metrics["automatic_teacher"]["old_field"]["per_condition"][label]
        for key in ["support", "correct", "recall", "precision", "f1"]:
            item["automatic_teacher_old_field_" + key] = field_metric[key]
        item["major_confusions"] = json.dumps(field_metric["major_confusions"])
        rm = regression["per_class"][label]
        item["inspected_plantwild_support"] = rm["support"]
        for source_key, target_key in [
            ("recall", "recall"),
            ("precision", "precision"),
            ("f1-score", "f1"),
        ]:
            item["inspected_plantwild_" + target_key] = (
                rm[source_key] if rm["support"] else None
            )
        item["independent_northern_india_evidence"] = False
        gaps = [
            "Capture/plant/farm identities not verified; no fresh independent final cohort"
        ]
        if not item["teacher_field_train_duplicate_groups"]:
            gaps.append("No accepted field training support")
        if not field_metric["support"]:
            gaps.append("No original field development recall estimate")
        if label == "Tomato___Target_Spot":
            gaps.append(
                "Publisher numeric IDs unresolved; fruit target spot cannot fill leaf condition"
            )
        if label == "Pepper,_bell___healthy":
            gaps.append(
                "Original bell-pepper access/healthy provenance unresolved; neutral leaf folders and chilli excluded"
            )
        if "Spider_mites" in label:
            gaps.append("Only two original field training duplicate groups")
        if label.startswith("Corn"):
            gaps.append(
                "Source-withholding collapse; CD&S reserved photographs share training collection; distinguish common/southern rust and mixed diseases"
            )
        if label.startswith("Tomato"):
            gaps.append(
                "Added mixed-provenance tomato pool is development research, not verified Pakistan captures"
            )
        item["evidence_gaps"] = "; ".join(gaps)
        summary.append(item)
    result = {
        "recipe": "all-condition-evidence-census-v1",
        "inputs": pins,
        "implementation": {
            str(p): file_sha256(p)
            for p in [Path(__file__), ROOT / "cropcare/src/cropcare/condition_audit.py"]
        },
        "teacher_selected_training_groups": len(train),
        "support": inventories,
        "development": metrics,
        "matched_correction_comparisons": changes,
        "additional_mixed_tomato_development_teacher": added_tomato_metrics,
        "historical_reports": historical,
        "capture_evidence": {
            "original_verified_capture_groups": None,
            "original_capture_status": "Not recorded/verified; duplicate groups do not establish plants, sessions or farms",
            "added_potato_guards": "Source/EXIF-day components only; not independently verified capture groups or farms",
            "photograph_records": "Manifest image-file records; include related views/derivatives, not independent captures",
        },
        "evaluation_limits": {
            "crop_inputs": "Automatic teacher is the main comparison. Supplied arms use reference crop metadata as an optimistic oracle; zero actual user crop-input observations.",
            "independence": "Development repeatedly inspected. PlantWild is an inspected web-image regression; CD&S is two maize diseases from the same collection. Neither establishes northern India/farm-independent reliability.",
            "missing_support": "No recall/F1 estimate for absent conditions; high healthy accuracy cannot fill missing healthy bell-pepper support.",
            "uncertainty": "Wilson/bootstrap intervals conditional on duplicate groups, not verified capture/farm clusters or model-selection uncertainty.",
            "calibration": "No fitting or threshold selection here. Separate calibration-fit, policy-selection and final roles remain required; maximize coverage passing existing error/evidence checks with no percentage floor.",
        },
        "new_fits": 0,
        "new_predictions": 0,
        "data_admitted": 0,
        "protected_photographs_opened": 0,
        "candidate_promoted": False,
    }
    save_json(result, out / "assessment.json")
    write_csv(out / "condition-support.csv", support_rows)
    write_csv(out / "condition-metrics.csv", metric_rows)
    write_csv(out / "condition-summary.csv", summary)
    if any(file_sha256(p) != digest for p, digest in pins.items()):
        raise ValueError("An input changed during assessment")
    save_json(
        {
            "verified": True,
            "inputs_unchanged": True,
            "outputs": {
                p.name: file_sha256(p)
                for p in [
                    out / "assessment.json",
                    out / "condition-support.csv",
                    out / "condition-metrics.csv",
                    out / "condition-summary.csv",
                ]
            },
            "teacher_cache_top1_alignment": cache_top1_equal,
            "teacher_cache_max_probability_difference": cache_delta,
            "teacher_cache_probability_tolerance": 1e-5,
            "nonvalidation_predictions_remain_nan": True,
            "protected_photographs_opened": 0,
        },
        out / "verification.json",
    )
    for label in sorted(CATALOG):
        m = metrics["automatic_teacher"]["old_field"]["per_condition"][label]
        fields = inventories["teacher_available"][label]
        groups = {
            role: sum(
                s[role]["duplicate_groups"]
                for name, s in fields.items()
                if name != "plantvillage"
            )
            for role in ["train", "val"]
        }
        print(
            label, groups, {k: m[k] for k in ["support", "recall", "precision", "f1"]}
        )


if __name__ == "__main__":
    main()
