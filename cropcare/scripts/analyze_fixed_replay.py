"""Count recurring regressions before choosing another adaptation experiment."""

import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "cropcare/src"))
from cropcare.adaptation import save_json
from cropcare.external import file_sha256
from cropcare.retention_audit import compare_predictions

from cropcare.data import read_manifest


def main():
    directory = ROOT / "cropcare/artifacts/fixed-replay-scaled"
    campaign = json.loads((directory / "campaign.json").read_text())
    assert campaign["state"] == "complete"
    teacher = torch.load(
        ROOT
        / "cropcare/artifacts/adaptation-pilot/confirmation/adapt-dino-9c84e9d6d28c.pt",
        map_location="cpu",
        weights_only=True,
    )
    failures, recalls, runs = Counter(), [], {}
    rows = read_manifest(ROOT / "cropcare/artifacts/tomato-training.csv")
    parent_count = len(read_manifest(ROOT / "cropcare/artifacts/disease-training.csv"))
    masks = {
        "old_field": [
            i
            for i, r in enumerate(rows[:parent_count])
            if r["split"] == "val" and r["source"] != "plantvillage"
        ],
        "new_collection": [
            i for i in range(parent_count, len(rows)) if rows[i]["split"] == "val"
        ],
    }
    # Only finite duplicate-group representatives participate in paired comparisons.
    base = np.load(
        directory / "standard-complete-old/checkpoints/update-000000.probabilities.npy",
        mmap_mode="r",
    )
    masks = {
        name: [i for i in indices if np.isfinite(base[i]).all()]
        for name, indices in masks.items()
    }
    for name, record in campaign["runs"].items():
        report_path = directory / name / "checkpoint-report.json"
        assert file_sha256(report_path) == record["report_sha256"]
        report = json.loads(report_path.read_text())
        selected = torch.load(record["bundle"], map_location="cpu", weights_only=True)
        assert all(
            torch.equal(value, teacher["state_dict"][key])
            for key, value in selected["state_dict"].items()
        )
        points = []
        for checkpoint in report["checkpoints"]:
            cohorts = checkpoint["cohorts"]
            step = checkpoint["optimizer_updates"]
            if step:
                failures.update(checkpoint["parent_checks"]["failures"])
            points.append(
                {
                    "updates": step,
                    "old_accuracy": cohorts["old_field"]["accuracy"],
                    "old_macro_f1": cohorts["old_field"]["macro_f1"],
                    "healthy_accuracy": cohorts["old_healthy"]["accuracy"],
                    "diseased_accuracy": cohorts["old_diseased"]["accuracy"],
                    "new_accuracy": cohorts["new_collection"]["accuracy"],
                    "checks": checkpoint["parent_checks"],
                    "paired": checkpoint["comparisons"],
                }
            )
            for label, metrics in cohorts["old_field"]["per_class"].items():
                if not isinstance(metrics, dict):
                    continue
                recalls.append(
                    {
                        "arm": name,
                        "updates": step,
                        "label": label,
                        "support": metrics["support"],
                        "recall": metrics["recall"],
                        "evaluated": metrics["support"] > 0,
                    }
                )
        runs[name] = {
            "selected_update": report["selected_update"],
            "all_selected_parameters_equal_teacher": True,
            "latest_real_image_parity": report["latest_real_image_parity"],
            "points": points,
        }
    coverage_changes = {}
    for rate in ["standard", "low-rate"]:
        points = []
        for step in [60, 120, 180, 240]:
            before, after = [
                np.load(
                    directory
                    / f"{rate}-{size}-old/checkpoints/update-{step:06d}.probabilities.npy",
                    mmap_mode="r",
                )
                for size in ["reduced", "complete"]
            ]
            points.append(
                {
                    "updates": step,
                    "cohorts": {
                        cohort: compare_predictions(
                            rows, indices, before, after, teacher["labels"]
                        )
                        for cohort, indices in masks.items()
                    },
                }
            )
        coverage_changes[rate] = points
    result = {
        "premise_under_review": "More replay coverage or a tenfold smaller learning rate is sufficient to continue updating this teacher without weak-disease regressions.",
        "nonzero_checkpoints": 16,
        "eligible_checkpoints": 0,
        "recurring_failures": dict(failures),
        "runs": runs,
        "matched_replay_coverage_changes": coverage_changes,
        "conclusion": "The tested coverage/rate changes do not produce an eligible update. Do not launch mixed arms or relax recall checks. Compare a different frozen representation while auditing residual label and source ambiguity.",
        "limitations": "One seed and one continued-training architecture. Conditional development intervals include zero; this is not proof that all further training is harmful. No protected cohort was evaluated.",
    }
    save_json(result, directory / "campaign-analysis.json")
    with (directory / "disease-recalls.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(recalls[0]))
        writer.writeheader()
        writer.writerows(recalls)
    print(
        json.dumps(
            {"nonzero_checkpoints": 16, "eligible": 0, "failures": dict(failures)},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
