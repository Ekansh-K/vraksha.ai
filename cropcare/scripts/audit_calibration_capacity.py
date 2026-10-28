"""Project current unscored candidates into an eligibility audit without assigning roles."""

import csv
import json
import math
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "cropcare/src"))
from cropcare.adaptation import save_json
from cropcare.calibration import THRESHOLDS, audit_calibration_roles
from cropcare.external import file_sha256
from cropcare.intake_reference import candidate_references

from cropcare.data import read_manifest


def main():
    artifacts = ROOT / "cropcare/artifacts"
    output = artifacts / "calibration-readiness"
    output.mkdir(exist_ok=True)
    sources = [
        artifacts / "digigreen-potato-audit/intake/candidates.csv",
        artifacts / "pldd-up-source-audit/intake/candidates.csv",
        artifacts / "next-field-evidence/wb-intake-v2/candidates.csv",
    ]
    references = [
        artifacts / "potato-admission/research-training.csv",
        artifacts / "tomato-training.csv",
        artifacts / "plantwild-evaluation.csv",
        artifacts / "cds-reserved.csv",
    ]
    original = [r for p in sources for r in read_manifest(p)]
    candidate_rows = candidate_references(original)
    # These are an audit projection, not a new allocation of any photograph.
    for row, old in zip(candidate_rows, original):
        row.update(
            sample_id=old["candidate_id"],
            study_role="unassigned",
            capture_group="",
            capture_verified=False,
            label_verified=False,
            license_verified=False,
            crop_input_origin="not_used",
            evidence_reference="Pending source-specific review; see original intake: "
            + old["source"],
        )
    held_source = {r["source"] for r in read_manifest(sources[0])}
    reference_rows = [r for p in references for r in read_manifest(p)]
    audits = {}
    for source in sorted({r["source"] for r in candidate_rows}):
        selected = [r for r in candidate_rows if r["source"] == source]
        audits[source] = audit_calibration_roles(selected, reference_rows, held_source)
    path = output / "unassigned-candidates.csv"
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(candidate_rows[0]))
        writer.writeheader()
        writer.writerows(candidate_rows)
    domains = len(audits)
    tail = 0.05 / (len(THRESHOLDS) * domains)
    required = math.ceil(math.log(tail) / math.log(1 - 0.1))
    input_paths = [
        Path(__file__),
        ROOT / "cropcare/src/cropcare/calibration.py",
        *sources,
        *references,
    ]
    report = {
        "recipe": "unscored-cohort-calibration-capacity-v1",
        "inputs": {str(p): file_sha256(p) for p in input_paths},
        "candidate_files": len(original),
        "distinct_decoded_images": len({r["sha256"] for r in original}),
        "by_source": dict(Counter(r["source"] for r in original)),
        "role_audits": audits,
        "eligible_sources": sum(
            a["eligible_for_calibration_content_check"] for a in audits.values()
        ),
        "audit_projection_csv_sha256": file_sha256(path),
        "independent_capture_units_verified": 0,
        "actual_data_calibration_fitted": False,
        "model_predictions_generated": 0,
        "calibration_or_final_roles_assigned": 0,
        "new_training_images_admitted": 0,
        "research_acceptance_design": {
            "temperature_fitting_role": "calibration_fit",
            "threshold_selection_role": "policy_selection",
            "unopened_final_role": "final_evaluation",
            "minimum_image_and_group_coverage_per_source": 0.2,
            "minimum_accepted_groups_per_source": 30,
            "maximum_any_error_group_risk": 0.1,
            "familywise_alpha": 0.05,
            "fixed_threshold_count": len(THRESHOLDS),
            "example_number_of_sources": domains,
            "zero_error_accepted_groups_needed_per_source_with_simultaneous_bound": required,
            "note": "New experimental design defaults, not agreed product requirements or observed performance. The risk unit is any accepted error within a capture group, not per-image error. The finite-sample bound assumes independent representative groups; metadata checks cannot prove that assumption. Thirty accepted groups alone need not pass the bound. Final evidence and unknown-condition tests remain required.",
        },
        "interpretation": "Current candidates cannot supply three verified disjoint roles. Whole-source holdout protection and existing quarantines remain intact. There is no basis to replace the saved1.01 threshold. Synthetic unit tests exercise the implementation but do not count as crop-disease evidence.",
    }
    save_json(report, output / "capacity.json")
    print(
        json.dumps(
            {
                k: report[k]
                for k in [
                    "candidate_files",
                    "distinct_decoded_images",
                    "eligible_sources",
                    "independent_capture_units_verified",
                    "actual_data_calibration_fitted",
                ]
            }
        )
    )


if __name__ == "__main__":
    main()
