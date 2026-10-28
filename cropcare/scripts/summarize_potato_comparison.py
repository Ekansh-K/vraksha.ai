"""Save every original condition's recall and validation-only residual errors."""

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "cropcare/src"))
from audit_potato_cohort import write_csv
from cropcare.adaptation import save_json
from cropcare.external import file_sha256

from cropcare.data import read_manifest


def main():
    output = ROOT / "cropcare/artifacts/potato-frozen-comparison"
    report = json.loads((output / "comparison.json").read_text())
    rows = read_manifest(
        ROOT / "cropcare/artifacts/potato-admission/research-training.csv"
    )
    teacher = torch.load(
        ROOT
        / "cropcare/artifacts/adaptation-pilot/confirmation/adapt-dino-9c84e9d6d28c.pt",
        map_location="cpu",
        weights_only=True,
    )
    labels = teacher["labels"]
    probabilities = {
        name: np.load(output / f"{name}.probabilities.npy", mmap_mode="r")
        for name in ["teacher", "old_only", "potato_added"]
    }
    conditions = []
    for label in labels:
        entry = {"condition": label, "healthy": label.endswith("___healthy")}
        for name in probabilities:
            metric = report["cohorts"][name]["old_field"]["per_class"][label]
            entry[f"{name}_recall"] = metric["recall"]
            entry["old_field_support"] = int(metric["support"])
        conditions.append(entry)
    write_csv(output / "old-condition-recalls.csv", conditions)
    residual = []
    for i in report["protocol"]["val"]:
        if i >= 31643 or rows[i]["source"] == "plantvillage":
            continue
        predicted = {
            name: labels[value[i].argmax()] for name, value in probabilities.items()
        }
        if predicted["teacher"] != predicted["potato_added"]:
            residual.append(
                {
                    "manifest_index": i,
                    "path": rows[i]["path"],
                    "truth": rows[i]["label"],
                    **predicted,
                    "new_regression": predicted["teacher"] == rows[i]["label"]
                    and predicted["potato_added"] != rows[i]["label"],
                }
            )
    write_csv(output / "old-field-changed-decisions.csv", residual)
    save_json(
        {
            "comparison_sha256": file_sha256(output / "comparison.json"),
            "conditions": len(conditions),
            "changed_old_field_decisions": len(residual),
            "new_regressions": sum(row["new_regression"] for row in residual),
            "failed_conditions": report["checks"]["potato_added"],
            "guardrail": "These are development validation mistakes. Do not move them into training or relabel them to improve scores. Seek additional matching training examples and preserve frozen cohorts.",
        },
        output / "residual-census.json",
    )
    print(
        json.dumps(
            {
                "conditions": len(conditions),
                "changed_old_field_decisions": len(residual),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
