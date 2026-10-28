"""Account for saved potato gains without fitting or opening held-out images."""

import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "cropcare/src"))
from cropcare.adaptation import save_json
from cropcare.external import file_sha256
from cropcare.retention_audit import verify_prediction_cache

from cropcare.data import read_manifest


def main():
    artifacts = ROOT / "cropcare/artifacts"
    conditional = artifacts / "potato-conditional-comparison"
    frozen = artifacts / "potato-frozen-comparison"
    output = artifacts / "potato-gain-census"
    output.mkdir(exist_ok=True)
    report_paths = [conditional / "comparison.json", frozen / "comparison.json"]
    reports = [json.loads(p.read_text()) for p in report_paths]
    for directory, report in zip([conditional, frozen], reports):
        if not json.loads((directory / "verification.json").read_text())["verified"]:
            raise ValueError("Verify each parent comparison first")
        for name, digest in report["artifact_hashes"].items():
            if file_sha256(directory / name) != digest:
                raise ValueError(f"Saved comparison artifact changed: {name}")
    protocol = reports[0]["protocol"]
    for path, digest in protocol["inputs"].items():
        if file_sha256(path) != digest:
            raise ValueError(f"Pinned input changed: {path}")
    manifest = artifacts / "potato-admission/research-training.csv"
    parent_manifest = artifacts / "disease-training.csv"
    rows, parent = read_manifest(manifest), read_manifest(parent_manifest)
    if rows[: len(parent)] != parent:
        raise ValueError("Original manifest prefix differs")
    val = np.asarray(protocol["val"], dtype=int)
    if len(set(val)) != len(val) or any(rows[i]["split"] != "val" for i in val):
        raise ValueError("Require distinct development groups")
    with np.load(conditional / "potato_added.residual.npz") as head:
        labels = head["labels"].tolist()
    potato = np.array(
        [i for i, label in enumerate(labels) if label.startswith("Potato___")]
    )
    if len(potato) != 3:
        raise ValueError("Expected three potato classes")
    paths = {
        "teacher": conditional / "teacher.probabilities.npy",
        "whole_head": frozen / "potato_added.probabilities.npy",
        "retained": conditional / "potato_added.probabilities.npy",
    }
    predictions = {
        name: verify_prediction_cache(path, rows, val, labels)[val].argmax(1)
        for name, path in paths.items()
    }
    truth = np.array([labels.index(rows[i]["label"]) for i in val])
    correct = {name: value == truth for name, value in predictions.items()}
    teacher_potato = np.isin(predictions["teacher"], potato)
    if np.any(
        predictions["retained"][~teacher_potato]
        != predictions["teacher"][~teacher_potato]
    ):
        raise ValueError("Retained adapter changed teacher non-potato decisions")
    new = val >= len(parent)
    old = np.array(
        [i < len(parent) and rows[i]["source"] != "plantvillage" for i in val]
    )
    if new.sum() != 121 or old.sum() != 743:
        raise ValueError("Cohort identity differs")

    def count(mask):
        return int(np.count_nonzero(mask))

    def changes(mask, name):
        return {
            "corrected_teacher_errors": count(
                mask & correct[name] & ~correct["teacher"]
            ),
            "new_errors_against_teacher": count(
                mask & ~correct[name] & correct["teacher"]
            ),
            "net_additional_correct": count(mask & correct[name])
            - count(mask & correct["teacher"]),
        }

    lost = new & correct["whole_head"] & ~correct["retained"]
    spared = new & ~correct["whole_head"] & correct["retained"]
    transitions = Counter(
        tuple(bool(correct[name][j]) for name in paths) for j in np.flatnonzero(new)
    )
    per_class = {}
    for label in labels:
        mask = new & (truth == labels.index(label))
        if not mask.any():
            continue
        per_class[label] = {
            "support": count(mask),
            **{f"{name}_correct": count(mask & c) for name, c in correct.items()},
            "whole_head_correct_retained_wrong": count(mask & lost),
            "of_those_teacher_nonpotato_lock": count(mask & lost & ~teacher_potato),
            "of_those_teacher_potato": count(mask & lost & teacher_potato),
        }
    old_regressions = {
        name: dict(
            Counter(
                labels[truth[j]] for j in np.flatnonzero(old & ~c & correct["teacher"])
            )
        )
        for name, c in correct.items()
        if name != "teacher"
    }
    cases = [
        {
            "manifest_index": int(i),
            "cohort": "new_potato_development" if new[j] else "old_field_development",
            "group": rows[i]["group"],
            "truth": labels[truth[j]],
            **{name: labels[value[j]] for name, value in predictions.items()},
            "teacher_nonpotato_lock": bool(not teacher_potato[j]),
        }
        for j, i in enumerate(val)
        if (new[j] or old[j]) and len({value[j] for value in predictions.values()}) > 1
    ]
    csv_path = output / "changed-decisions.csv"
    with csv_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(cases[0]))
        writer.writeheader()
        writer.writerows(cases)
    identity_paths = [
        Path(__file__),
        manifest,
        parent_manifest,
        *report_paths,
        *paths.values(),
    ]
    identity = {str(path): file_sha256(path) for path in identity_paths}
    result = {
        "recipe": "saved-potato-gain-census-v1",
        "inputs": identity,
        "new_potato_development": {
            "support": count(new),
            "correct": {name: count(new & c) for name, c in correct.items()},
            "changes_against_teacher": {name: changes(new, name) for name in paths},
            "whole_head_correct_retained_wrong": count(lost),
            "of_those_teacher_nonpotato_lock": count(lost & ~teacher_potato),
            "of_those_teacher_potato": count(lost & teacher_potato),
            "retained_correct_whole_head_wrong": count(spared),
            "teacher_nonpotato_predictions": count(new & ~teacher_potato),
            "current_gate_ceiling_correct_if_all_teacher_potato_rows_correct": count(
                new & teacher_potato
            ),
            "per_class": per_class,
            "correctness_transitions_order": list(paths),
            "correctness_transitions": [
                {"correct": list(bits), "count": n}
                for bits, n in sorted(transitions.items())
            ],
        },
        "old_field_development": {
            "support": count(old),
            "correct": {name: count(old & c) for name, c in correct.items()},
            "changes_against_teacher": {name: changes(old, name) for name in paths},
            "new_errors_by_truth": old_regressions,
        },
        "unchanged_teacher_nonpotato_validation_rows": count(~teacher_potato),
        "candidate_promoted": False,
        "new_fits": 0,
        "protected_photographs_opened": 0,
        "data_admitted": 0,
        "interpretation": "Post-hoc accounting on repeatedly inspected development predictions. This is not independent field evidence or a new routing rule. The ceiling assumes perfect within-potato decisions and is not achievable-performance evidence. Keep the existing model and gates; obtain new independent groups before selection.",
        "output_hashes": {str(csv_path): file_sha256(csv_path)},
    }
    if (output / "census.json").exists():
        previous = json.loads((output / "census.json").read_text())
        if previous != result:
            raise ValueError("Census identity or result changed")
    save_json(result, output / "census.json")
    print(
        json.dumps(
            {
                key: result[key]
                for key in ["new_potato_development", "old_field_development"]
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
