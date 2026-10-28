"""Verify new source bytes, frozen evidence and source-level research roles."""

import json
import sys
import zlib
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "cropcare/src"))
from cropcare.adaptation import save_json
from cropcare.capture_source import capture_window_status
from cropcare.cohort_audit import capture_metadata
from cropcare.expert_labels import consolidate_potato_reviews
from cropcare.external import file_sha256

from cropcare.data import read_manifest


def main():
    artifacts = ROOT / "cropcare/artifacts"
    research = ROOT / "scratch/cropcare/research"
    teacher = artifacts / "adaptation-pilot/confirmation/adapt-dino-9c84e9d6d28c.pt"
    output = artifacts / "targeted-field-expansion"
    output.mkdir(exist_ok=True)
    verified = {}
    for name in ["pldd-up-source-audit", "digigreen-potato-audit"]:
        folder = artifacts / name
        protocol = json.loads((folder / "protocol.json").read_text())
        for path, digest in protocol["inputs"].items():
            if file_sha256(path) != digest:
                raise ValueError(f"Source protocol changed: {path}")
        if file_sha256(teacher) != protocol["teacher_sha256"]:
            raise ValueError("Original teacher changed")
        rows = read_manifest(folder / "intake/candidates.csv")
        meta = {
            row["candidate_id"]: row
            for row in json.loads((folder / "capture-metadata.json").read_text())
        }
        for row in rows:
            if (
                row["split"] != "quarantine"
                or file_sha256(row["path"]) != row["file_sha256"]
            ):
                raise ValueError("Source image admitted or bytes changed")
            actual = capture_metadata(row["path"])
            if any(
                meta[row["candidate_id"]][key] != value for key, value in actual.items()
            ):
                raise ValueError("Observed capture metadata differs from real image")
            if name == "pldd-up-source-audit":
                archive, member = row["candidate_id"].split(":", 2)[1:]
                records = json.loads(
                    (research / "pldd-up" / (archive + "-inventory.json")).read_text()
                )["records"]
                item = next(x for x in records if x["name"] == member)
                data = Path(row["path"]).read_bytes()
                if len(data) != item["size"] or zlib.crc32(data) != item["crc32"]:
                    raise ValueError("Published ZIP sample CRC differs")
                if (
                    capture_window_status(
                        actual, *protocol["publisher_capture_interval"]
                    )
                    != meta[row["candidate_id"]]["capture_window_status"]
                ):
                    raise ValueError("Capture-window classification differs")
        review = json.loads((folder / "visual-review.json").read_text())
        inventory = json.loads((folder / "review-inventory.json").read_text())
        if review["inventory_sha256"] != file_sha256(
            folder / "review-inventory.json"
        ) or sorted(review["cases_reviewed"]) != sorted(
            row["case_id"] for row in inventory
        ):
            raise ValueError("Visual review coverage differs")
        if name == "digigreen-potato-audit":
            annotations = read_manifest(research / "digigreen/annotations.csv")
            holds = json.loads((research / "digigreen/detail-holds.json").read_text())[
                "holds"
            ]
            actual_reviews = consolidate_potato_reviews(annotations, holds)
            if actual_reviews != json.loads(
                (folder / "all-potato-review-decisions.json").read_text()
            ):
                raise ValueError("Expert review consolidation differs")
            if protocol["training_allowed"] or len(rows) != len(
                [x for x in actual_reviews if x["proposed_label"]]
            ):
                raise ValueError("Source role or selection changed")
            tree = {
                x["path"]: x
                for x in json.loads(
                    (research / "digigreen/image-tree.json").read_text()
                )
            }
            for row in rows:
                image = row["candidate_id"].split(":", 2)[2]
                if row["file_sha256"] != tree[image]["lfs"]["oid"]:
                    raise ValueError("Pinned repository photo differs")
            guards = read_manifest(folder / "source-role-guards.csv")
            if (
                len(guards) != len(rows)
                or len({x["capture_guard"] for x in guards}) != 1
                or any(x["training_allowed"] != "False" for x in guards)
            ):
                raise ValueError("Whole-source holdout was split or admitted")
        verified[name] = {
            "image_byte_hashes_checked": len(rows),
            "distinct_decoded_images": len({row["sha256"] for row in rows}),
            "duplicate_groups": len({row["group"] for row in rows}),
            "visual_review_cases": len(inventory),
            "all_quarantined": True,
            "source_report_sha256": file_sha256(folder / "source-audit.json"),
        }
    pldd = json.loads(
        (artifacts / "pldd-up-source-audit/source-audit.json").read_text()
    )
    digital = json.loads(
        (artifacts / "digigreen-potato-audit/source-audit.json").read_text()
    )
    pota = json.loads((research / "pota-toma/zip-inventory.json").read_text())[
        "records"
    ]
    raw = [
        row
        for row in pota
        if "/Raw_Dataset/" in row["name"]
        and Path(row["name"]).suffix.lower() in {".jpg", ".jpeg", ".png"}
    ]
    pepper = json.loads(
        (research / "pepper-fresh/images-zip-inventory.json").read_text()
    )["records"]
    names = {
        Path(row["path"]).name
        for row in read_manifest(artifacts / "disease-training.csv")
    }
    pepper_images = [
        row
        for row in pepper
        if Path(row["name"]).suffix.lower() in {".jpg", ".jpeg", ".png"}
    ]
    report = {
        "verified": True,
        "sources": verified,
        "new_training_images": 0,
        "new_model_predictions": 0,
        "new_verified_independent_capture_groups": 0,
        "pldd_up": {
            "counts_match_publisher": pldd["publisher_image_count"] == 15519,
            "sample_original_date_status": dict(
                Counter(
                    row["capture_window_status"]
                    for row in json.loads(
                        (
                            artifacts / "pldd-up-source-audit/capture-metadata.json"
                        ).read_text()
                    )
                )
            ),
            "decision": "Hold. Dates contradict the claimed season or are absent. A camera clock explanation and per-image capture linkage are needed, not an assumed timestamp correction.",
        },
        "digigreen": {
            "candidate_counts": digital["candidate_condition_counts"],
            "local_research_role": "Whole-source audit holdout pending QC, training forbidden",
            "independent_farm_ids_published": False,
            "note": "The intake engine's inherited publisher_holdout counter refers to the locally imposed source_split=test protection for this source only. The original publisher's top-level train table is not a field train/test allocation. Metadata does not provide verified per-image date/farm/session. Duplicate photographs and multiple reviews are not independent observations.",
        },
        "pota_toma": {
            "raw_images_in_archive": len(raw),
            "google_search_named_directories": all(
                "Google Search" in row["name"] for row in raw
            ),
            "decision": "Do not use as new capture evidence. Archive description says aggregated from public repositories, and branch names indicate Google Search. No images retrieved.",
        },
        "pepper_followup": {
            "paper_claimed_images": 8046,
            "public_images_zip_images": len(pepper_images),
            "basenames_already_in_parent_metadata": sum(
                Path(row["name"]).name in names for row in pepper_images
            ),
            "publisher_test_zip_images": 100,
            "publisher_test_photographs_opened": 0,
            "uninspected_original_rar": True,
            "exact_bell_pepper_and_healthy_mapping_verified": False,
            "decision": "Hold. The images.zip archive has no annotation map, includes existing dataset basenames, and does not by itself identify the paper's described 8046-image greenhouse collection. Original RAR uninspected; no claim it lacks the missing labels. Generic Pepper Healthy in Digital Green is not mapped to bell pepper.",
        },
        "tomato_mapping": {
            "verified": False,
            "additional_search": "Connected GitHub search for tomato-leaf-multi-disease data.yaml returned no matches in its scope. No inference about all public repositories.",
            "required": "Original publisher export or author-confirmed numeric mapping for exact Mendeley release, then match all689 split/name/byte hashes; black spot pathogen definition and multi-condition policy also remain required.",
        },
        "teacher_parent_protected_hashes_unchanged": True,
        "protected_photographs_opened": 0,
    }
    snapshots = [
        research / "pepper-fresh/root.json",
        research / "pepper-fresh/images-zip-inventory.json",
        research / "pepper-fresh/test-zip-inventory.json",
        research / "pepper-fresh/paper.json",
        research / "pepper-fresh/publisher-page.html",
        research / "pota-toma/root.json",
        research / "pota-toma/zip-inventory.json",
        research / "pota-toma/data_description.md",
        research / "tomato-mapping-code-search.json",
        Path(__file__),
    ]
    report["additional_evidence_hashes"] = {str(p): file_sha256(p) for p in snapshots}
    save_json(report, output / "verification.json")
    requests = {
        "pldd_up": {
            "source": "https://data.mendeley.com/datasets/3j4nfkvp2n/1",
            "questions": [
                "How do sampled original EXIF dates 2099-03-09,2024-12-18,2024-12-19 relate to the declared Oct2025-Mar2026 collection? Please supply camera-clock corrections only with collector evidence.",
                "Provide per-image original/derivative identity and anonymized field/plant/capture-session groups.",
                "Describe who verified early versus late blight and how uncertain or coexisting conditions were handled.",
            ],
        },
        "digigreen": {
            "source": "https://huggingface.co/datasets/DigiGreen/Crop_Disease_Images",
            "questions": [
                "Clarify the four disagreeing potato reviews and category/detail conflicts in the saved detail-holds.json, without automatically accepting either text as truth.",
                "Can privacy-preserving capture/plant group IDs be published without farmer identifiers, precise locations or message IDs?",
                "Does the generic Pepper crop identify bell pepper, another Capsicum cultivar, or Piper?",
            ],
        },
        "tomato": {
            "source": "https://data.mendeley.com/datasets/bpfd9cns5g/2",
            "questions": [
                "Supply data.yaml or explicit IDs0..6 for the exact689-annotation/2278-box release, with original export identity.",
                "Define black spot's exact disease/pathogen and clarify multiple diagnoses per image.",
                "Supply original capture-family/session links for augmented export relatives.",
            ],
        },
        "pepper": {
            "source": "https://doi.org/10.1109/IECON55916.2024.10905325",
            "questions": [
                "Provide an authorized original BellCrop image release with dataset-image usage terms.",
                "Include healthy-label basis and anonymized plant/capture groups. Keep pathogen and nutrient-deficiency conditions distinct.",
            ],
        },
        "outreach_sent": False,
    }
    save_json(requests, output / "evidence-requests.json")
    print(
        json.dumps(
            {
                key: report[key]
                for key in [
                    "verified",
                    "sources",
                    "new_training_images",
                    "new_verified_independent_capture_groups",
                    "pldd_up",
                    "digigreen",
                    "pepper_followup",
                    "tomato_mapping",
                ]
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
