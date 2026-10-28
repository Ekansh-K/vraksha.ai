"""Audit eight preselected high-resolution JPEGs from the publisher-linked SFLD tree."""

import json
import sys
from collections import Counter
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "cropcare/src"))
from audit_potato_cohort import write_csv
from cropcare.adaptation import save_json
from cropcare.cohort_audit import capture_metadata
from cropcare.external import file_sha256
from cropcare.field_intake import audit_intake
from cropcare.intake_reference import candidate_references

from cropcare.data import read_manifest


def main():
    artifacts = ROOT / "cropcare/artifacts"
    cache = ROOT / "scratch/cropcare/research/sfld-potato"
    output = artifacts / "original-potato-intake/sfld"
    output.mkdir(exist_ok=True)
    selection = artifacts / "original-potato-intake/sfld-selection.json"
    selected = json.loads(selection.read_text())["selected"]
    references = [
        artifacts / p
        for p in [
            "potato-admission/research-training.csv",
            "tomato-training.csv",
            "plantwild-evaluation.csv",
            "cds-reserved.csv",
        ]
    ]
    prior = artifacts / "original-potato-intake/recovered/intake/candidates.csv"
    fixed = [
        Path(__file__),
        selection,
        cache / "dataset.json",
        cache / "SFLD_Dataset.txt",
        cache / "drive-listings-with-late.json",
        *references,
        prior,
    ]
    images = [cache / "sample" / r["condition"] / r["name"] for r in selected]
    spec = {
        "recipe": "sfld-original-branch-sample-v1",
        "inputs": {str(p): file_sha256(p) for p in [*fixed, *images]},
        "same_author_bari_collection_is_not_assumed_independent": True,
        "publisher_url": "https://data.mendeley.com/datasets/sd5m3mgvvx/1",
        "selection_before_pixels": True,
        "late_folder_inventory_complete": False,
        "class_mapping": {
            "Healthy": "Potato___healthy",
            "Late Blight": "Potato___Late_blight",
        },
    }
    protocol = output / "protocol.json"
    if protocol.exists() and json.loads(protocol.read_text()) != spec:
        raise ValueError("Keep the source sample identity")
    save_json(spec, protocol)
    rows, metadata = [], []
    for record, path in zip(selected, images):
        candidate_id = "sfld:" + record["id"]
        rows.append(
            {
                "candidate_id": candidate_id,
                "path": str(path.resolve()),
                "source": "candidate_sfld_potato",
                "source_label": record["condition"],
                "proposed_label": spec["class_mapping"][record["condition"]],
                "source_split": "",
                "is_original": False,
                "original_id": "",
                "label_status": "publisher_named",
                "capture_status": "unverified",
                "file_sha256": file_sha256(path),
            }
        )
        metadata.append({"candidate_id": candidate_id, **capture_metadata(path)})
    publisher = json.loads((cache / "dataset.json").read_text())
    package = output / "package.json"
    save_json(
        {
            "sources": {
                "candidate_sfld_potato": {
                    "url": spec["publisher_url"],
                    "license": publisher["data_licence"]["short_name"],
                    "license_evidence": publisher["data_licence"]["url"],
                    "label_evidence": "Publisher-linked Original Leaf Image Dataset/Potato branch, retaining literal Healthy and Late Blight folder names.",
                    "capture_evidence": "Original JPEGs coexist with explicitly named transformation PNGs. Capture IDs and independent farm provenance not verified.",
                    "evidence_files": {
                        str(cache / "dataset.json"): file_sha256(
                            cache / "dataset.json"
                        ),
                        str(cache / "SFLD_Dataset.txt"): file_sha256(
                            cache / "SFLD_Dataset.txt"
                        ),
                    },
                }
            },
            "images": rows,
        },
        package,
    )
    prior_reference = output / "prior-reference.csv"
    write_csv(prior_reference, candidate_references(read_manifest(prior)))
    audit_intake(
        package, references[0], [*references[1:], prior_reference], output / "intake"
    )
    audited = read_manifest(output / "intake/candidates.csv")
    # Preserve a shared unresolved collection family for both related releases.
    family_rows = [
        {
            "candidate_id": r["candidate_id"],
            "collection_family": "bari_sfld_unresolved",
            "study_role": "unassigned",
            "capture_group": "",
            "crop_input_origin": "not_recorded",
            "supplied_crop": "",
            "label_verified": False,
            "capture_verified": False,
            "note": "Same-author releases must not be allocated independently without collection provenance; no crop observation inferred from reference label.",
        }
        for r in [*read_manifest(prior), *audited]
        if r["source"] != "candidate_holeta_potato"
    ]
    write_csv(output / "related-collection-review.csv", family_rows)
    montage = Image.new("RGB", (4 * 320, 2 * 360), "white")
    draw = ImageDraw.Draw(montage)
    for i, (row, path) in enumerate(zip(rows, images)):
        with Image.open(path) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            im.thumbnail((310, 310))
            x, y = i % 4 * 320, i // 4 * 360
            montage.paste(im, (x, y))
            draw.text(
                (x + 2, y + 315),
                f"{i}: {row['source_label']} {path.name}",
                fill="black",
            )
    montage.save(cache / "original-scene-review.jpg")
    if any(file_sha256(p) != d for p, d in spec["inputs"].items()):
        raise ValueError("Input evidence changed")
    report = {
        "protocol_sha256": file_sha256(protocol),
        "images_checked": len(audited),
        "distinct_decoded": len({r["sha256"] for r in audited}),
        "dimensions": dict(Counter(f"{m['width']}x{m['height']}" for m in metadata)),
        "timestamp_kinds": dict(Counter(m["timestamp_kind"] for m in metadata)),
        "overlap_flagged": sum("overlap" in r["blockers"] for r in audited),
        "raw_metadata": metadata,
        "all_quarantined": all(r["split"] == "quarantine" for r in audited),
        "images_exceeding_current_model_decode_pixel_limit": sum(
            m["width"] * m["height"] > 16_000_000 for m in metadata
        ),
        "related_release_guard_rows": len(family_rows),
        "verified_independent_capture_groups": 0,
        "model_predictions": 0,
        "training_admissions": 0,
        "roles_assigned": 0,
        "note": "No model scoring. High-resolution originals do not supply capture/session identities by themselves. Related releases are one unresolved collection family; no diagnosis, label correction or actual user crop input is inferred from AI scene review.",
    }
    save_json(report, output / "audit.json")
    print(
        json.dumps(
            {
                k: report[k]
                for k in [
                    "images_checked",
                    "distinct_decoded",
                    "dimensions",
                    "timestamp_kinds",
                    "overlap_flagged",
                    "all_quarantined",
                ]
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
