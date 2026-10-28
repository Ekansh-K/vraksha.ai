"""Export aggregate research evidence without images, per-photo records or email data."""

import hashlib
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(4 * 1024 * 1024):
            h.update(block)
    return h.hexdigest()


def main():
    artifacts = ROOT / "cropcare/artifacts"
    source = artifacts / "all-condition-assessment"
    data = json.loads((source / "assessment.json").read_text())
    verification = json.loads((source / "verification.json").read_text())
    for name, digest in verification["outputs"].items():
        if sha(source / name) != digest:
            raise ValueError("Verify the local assessment before export")
    destination = ROOT / "cropcare/reports"
    destination.mkdir(exist_ok=True)
    for name in [
        "condition-summary.csv",
        "condition-support.csv",
        "condition-metrics.csv",
    ]:
        text = (source / name).read_text()
        if any(
            value in text
            for value in ["/home/", "C:\\", "@", "message_id", "thread_id"]
        ):
            raise ValueError(
                "Aggregate CSV unexpectedly contains private/location data"
            )
        shutil.copy2(source / name, destination / name)
    field = data["development"]["automatic_teacher"]["old_field"]
    summary = {
        "recipe": "aggregate-research-export-v1",
        "assessment_sha256": sha(source / "assessment.json"),
        "conditions_supported": 19,
        "crops": ["tomato", "potato", "maize", "pepper"],
        "original_field_conditions_measured": field["represented_conditions"],
        "automatic_teacher_original_field": {
            k: field[k]
            for k in [
                "support",
                "accuracy",
                "macro_f1",
                "crops",
                "healthy",
                "diseased",
                "binary_health_status",
                "wrong_crop",
            ]
        },
        "development_correction_comparisons": data["matched_correction_comparisons"],
        "accepted_diagnosis_coverage": 0,
        "candidate_promoted": False,
        "actual_user_crop_observations": 0,
        "evidence_limits": data["evaluation_limits"],
        "independent_northern_india_performance_established": False,
        "data_missing_or_unverified": [
            "healthy bell-pepper field provenance",
            "tomato target-spot numeric mapping",
            "tomato spider-mite field support",
            "independent capture identities",
            "separate reviewed calibration and final cohorts",
        ],
        "protected_cohorts": [
            {
                "name": "PlantWild",
                "sha256": sha(artifacts / "plantwild-evaluation.csv"),
                "role": "Inspected regression only, excluded from training/selection",
            },
            {
                "name": "CD&S reserved",
                "sha256": sha(artifacts / "cds-reserved.csv"),
                "role": "Two maize diseases from an existing collection; excluded from training/selection",
            },
        ],
        "new_four_crop_source_audits": {},
    }
    audit = json.loads(
        (artifacts / "four-crop-source-audit/verification.json").read_text()
    )
    for name, item in audit["sources"].items():
        summary["new_four_crop_source_audits"][name] = {
            k: item[k]
            for k in [
                "actual_files_rehashed",
                "verified_capture_groups",
                "original_timestamp_files",
                "observed_original_days",
                "conflicting_label_duplicate_components",
                "exact_decoded_cross_label_conflicts",
            ]
        }
    entries = []
    for name, path, role in [
        (
            "teacher",
            "adaptation-pilot/confirmation/adapt-dino-9c84e9d6d28c.pt",
            "Automatic joint research reference",
        ),
        (
            "potato-correction",
            "potato-conditional-comparison/potato_added.residual.npz",
            "Conditional potato correction; late-blight development regression remains",
        ),
        (
            "supplied-crop-head",
            "supplied-crop-diagnostic/supplied_potato.head.npz",
            "Known-crop development diagnostic; not observed user performance",
        ),
        (
            "supplied-crop-specification",
            "supplied-crop-calibration/model.json",
            "Machine-bound local calibration specification; not a portable deployment bundle",
        ),
    ]:
        entries.append(
            {
                "name": name,
                "path": "cropcare/artifacts/" + path,
                "sha256": sha(artifacts / path),
                "role": role,
                "included_in_git": False,
                "promoted": False,
            }
        )
    published = False
    registry = ROOT / "cropcare/public-assets.json"
    if registry.exists():
        for asset in json.loads(registry.read_text()).get("packages", []):
            if asset.get("kind") != "models" or asset.get("status") != "verified":
                continue
            for entry in entries:
                filename = {"teacher": "teacher.pt", "potato-correction": "potato-correction.npz", "supplied-crop-head": "supplied-crop-head.npz"}.get(entry["name"])
                if filename and asset["files"].get(filename, {}).get("sha256") == entry["sha256"]:
                    entry["public_download"] = {"dataset": asset["dataset"], "version": asset["version"], "file": filename, "url": asset["url"]}
                    published |= entry["name"] == "teacher"
    (ROOT / "cropcare/models.json").write_text(
        json.dumps(
            {"models": entries, "accepted_coverage": 0, "weights_published": published},
            indent=2,
        )
        + "\n"
    )
    (destination / "evidence-summary.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    (destination / "export.json").write_text(
        json.dumps(
            {
                "recipe": summary["recipe"],
                "source_assessment_sha256": summary["assessment_sha256"],
                "exports": {
                    p.name: sha(p)
                    for p in sorted(destination.iterdir())
                    if p.is_file() and p.name != "export.json"
                },
            },
            indent=2,
        )
        + "\n"
    )
    print(
        json.dumps(
            {
                "aggregate_files": len(list(destination.iterdir())),
                "images_exported": 0,
                "weights_exported": 0,
                "email_records_exported": 0,
            }
        )
    )


if __name__ == "__main__":
    main()
