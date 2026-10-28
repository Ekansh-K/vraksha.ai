"""Stage original Indian farmer photos as a whole-source audit holdout."""

import fcntl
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
from cropcare.expert_labels import consolidate_potato_reviews
from cropcare.external import file_sha256
from cropcare.field_intake import audit_intake
from cropcare.intake_reference import candidate_references
from cropcare.paced_requests import PacedSession, RequestPacer

from cropcare.data import read_manifest


def main():
    research = ROOT / "scratch/cropcare/research/digigreen"
    artifacts = ROOT / "cropcare/artifacts"
    output = artifacts / "digigreen-potato-audit"
    output.mkdir(exist_ok=True)
    lock = (output / "worker.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    revision = json.loads((research / "repository.json").read_text())["sha"]
    annotations = read_manifest(research / "annotations.csv")
    notes = json.loads((research / "detail-holds.json").read_text())
    consolidated = consolidate_potato_reviews(annotations, notes["holds"])
    selected = [row for row in consolidated if row["proposed_label"]]
    tree = {
        row["path"]: row
        for row in json.loads((research / "image-tree.json").read_text())
    }
    references = [
        artifacts / "potato-admission/research-training.csv",
        artifacts / "plantwild-evaluation.csv",
        artifacts / "cds-reserved.csv",
    ]
    candidates = [
        artifacts / "pldd-up-source-audit/intake/candidates.csv",
        artifacts / "potato-2025-source-audit-recovered/intake/candidates.csv",
    ]
    teacher = artifacts / "adaptation-pilot/confirmation/adapt-dino-9c84e9d6d28c.pt"
    inputs = [
        Path(__file__),
        *[
            research / name
            for name in [
                "annotations.csv",
                "repository.json",
                "pinned-card.txt",
                "image-tree.json",
                "detail-holds.json",
            ]
        ],
        *references,
        *candidates,
        *[
            ROOT / "cropcare/src/cropcare" / name
            for name in [
                "expert_labels.py",
                "field_intake.py",
                "data.py",
                "external.py",
                "intake_reference.py",
            ]
        ],
    ]
    identity = {
        "recipe": "digigreen-whole-source-potato-holdout-v1",
        "revision": revision,
        "inputs": {str(p): file_sha256(p) for p in inputs},
        "teacher_sha256": file_sha256(teacher),
        "selected_images": [row["image_file"] for row in selected],
        "research_role": "future_source_holdout_pending_QC",
        "training_allowed": False,
        "same_collection_group": "DigiGreen:withheld-capture-identities",
        "selection": "Unanimous exact single condition, metadata consistency holds frozen before image retrieval. No model predictions or validation errors used.",
        "grouping_limit": "No farm, plant, session, original filename or per-image date is published. Keep the entire source together; do not infer 33 independent farms or split images randomly.",
    }
    protocol = output / "protocol.json"
    if protocol.exists() and json.loads(protocol.read_text()) != identity:
        raise ValueError("Whole-source holdout identity changed")
    save_json(identity, protocol)
    save_json(consolidated, output / "all-potato-review-decisions.json")
    cache = research / "sample"
    cache.mkdir(exist_ok=True)
    images, receipts, captures = [], [], []
    with PacedSession(RequestPacer(0.25)) as session:
        for j, row in enumerate(selected):
            metadata = tree[row["image_file"]]
            digest = metadata["lfs"]["oid"]
            if metadata["size"] > 5 * 1024 * 1024:
                raise ValueError("Oversized public sample")
            path = cache / Path(row["image_file"]).name
            url = f"https://huggingface.co/datasets/DigiGreen/Crop_Disease_Images/resolve/{revision}/{row['image_file']}"
            if not path.exists():
                response = session.get(url, timeout=(20, 40))
                response.raise_for_status()
                if len(response.content) != metadata["size"]:
                    raise ValueError("Publisher photo length changed")
                path.write_bytes(response.content)
            if file_sha256(path) != digest:
                raise ValueError("Pinned image SHA256 changed")
            identifier = "digigreen:" + revision + ":" + row["image_file"]
            # source_split=test is a local, precommitted whole-source protection.
            # It is not claimed to be an original publisher test partition.
            images.append(
                {
                    "candidate_id": identifier,
                    "path": str(path),
                    "source": "candidate_digigreen",
                    "source_label": row["publisher_diagnoses"][0][0],
                    "proposed_label": row["proposed_label"],
                    "source_split": "test",
                    "is_original": True,
                    "original_id": "",
                    "label_status": "publisher_named",
                    "capture_status": "natural_scene",
                    "file_sha256": digest,
                }
            )
            receipts.append(
                {
                    "image_file": row["image_file"],
                    "url": url,
                    "path": str(path),
                    "file_sha256": digest,
                    "size": metadata["size"],
                }
            )
            captures.append({"candidate_id": identifier, **capture_metadata(path)})
            save_json(
                {"stage": "retrieving", "completed": j + 1, "total": len(selected)},
                output / "progress.json",
            )
    package = research / "package.json"
    save_json(
        {
            "sources": {
                "candidate_digigreen": {
                    "url": "https://huggingface.co/datasets/DigiGreen/Crop_Disease_Images",
                    "revision": revision,
                    "license": "CC BY 4.0",
                    "license_evidence": "Pinned Digital Green dataset card explicitly licenses data CC-BY-4.0",
                    "label_evidence": "Publisher reports agronomist review; exact single diagnosis with unanimous supplied reviews and frozen text-consistency holds. No independent pathology confirmation.",
                    "capture_evidence": "Publisher states original farmer photographs from their plots. Dates and state-level registered farmer location reported only at collection level.",
                    "role": "Locally protected whole-source audit holdout, not publisher split or confirmed independent farms",
                    "evidence_files": {
                        str(research / "pinned-card.txt"): file_sha256(
                            research / "pinned-card.txt"
                        ),
                        str(research / "annotations.csv"): file_sha256(
                            research / "annotations.csv"
                        ),
                        str(research / "detail-holds.json"): file_sha256(
                            research / "detail-holds.json"
                        ),
                    },
                }
            },
            "images": images,
        },
        package,
    )
    normalized = output / "candidate-reference.csv"
    write_csv(
        normalized,
        candidate_references([row for p in candidates for row in read_manifest(p)]),
    )
    intake = audit_intake(
        package, references[0], [*references[1:], normalized], output / "intake"
    )
    rows = read_manifest(output / "intake/candidates.csv")
    write_csv(
        output / "source-role-guards.csv",
        [
            {
                "candidate_id": row["candidate_id"],
                "duplicate_group": row["group"],
                "capture_guard": identity["same_collection_group"],
                "research_role": identity["research_role"],
                "training_allowed": False,
                "publisher_holdout": False,
                "local_source_holdout": True,
                "farm_identity_verified": False,
            }
            for row in rows
        ],
    )
    save_json(receipts, output / "image-receipts.json")
    save_json(captures, output / "capture-metadata.json")
    # Prediction-blind visual QC inventory, disease labels omitted from the sheets.
    inventory = []
    for page in range((len(images) + 19) // 20):
        sheet = Image.new("RGB", (5 * 260, 4 * 215), "white")
        draw = ImageDraw.Draw(sheet)
        for j, row in enumerate(images[page * 20 : (page + 1) * 20]):
            case = f"d{page * 20 + j:03d}"
            with Image.open(row["path"]) as image:
                tile = ImageOps.contain(image.convert("RGB"), (255, 185))
                x, y = j % 5 * 260, j // 5 * 215
                sheet.paste(tile, (x, y))
                draw.text((x + 3, y + 190), case, fill="black")
            inventory.append(
                {
                    "case_id": case,
                    "candidate_id": row["candidate_id"],
                    "path": row["path"],
                }
            )
        sheet.save(research / f"review-page-{page:02d}.jpg")
    save_json(inventory, output / "review-inventory.json")
    if (
        any(file_sha256(path) != digest for path, digest in identity["inputs"].items())
        or file_sha256(teacher) != identity["teacher_sha256"]
    ):
        raise ValueError("Original data or teacher changed")
    report = {
        "state": "complete",
        "potato_review_rows": sum(row["crop"] == "Potato" for row in annotations),
        "distinct_potato_images": len(consolidated),
        "label_candidates_downloaded": len(images),
        "candidate_condition_counts": dict(
            Counter(row["proposed_label"] for row in selected)
        ),
        "metadata_holds": dict(
            Counter(reason for row in consolidated for reason in row["hold_reasons"])
        ),
        "intake": intake,
        "new_training_images": 0,
        "new_evaluation_predictions": 0,
        "verified_independent_capture_groups": 0,
        "local_source_holdout_groups": 1,
        "registered_farmer_states": dict(
            Counter(
                state for row in selected for state in row["registered_farmer_states"]
            )
        ),
        "original_exif_timestamps": sum(
            row["timestamp_kind"] == "exif_original" for row in captures
        ),
        "pepper_status": "One image is labelled only Pepper Healthy. Not mapped to bell pepper or downloaded.",
        "teacher_parent_protected_hashes_unchanged": True,
        "protected_photographs_opened": 0,
        "decision": "Retain as a prospective whole-source audit holdout pending visual QC and label clarification. All rows remain quarantined; no scoring or training. State and distinct image counts do not identify independent farms/capture groups.",
    }
    save_json(report, output / "source-audit.json")
    save_json(
        {"stage": "complete", "downloaded": len(images), "admitted": 0},
        output / "progress.json",
    )
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
