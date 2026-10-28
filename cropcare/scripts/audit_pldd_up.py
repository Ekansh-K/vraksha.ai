"""Audit a fixed stratified PLDD-UP sample without fitting or scoring a model."""

import fcntl
import hashlib
import json
import os
import sys
import time
import zipfile
import zlib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "cropcare/src"))
from audit_potato_cohort import write_csv
from cropcare.adaptation import save_json
from cropcare.capture_source import capture_window_status, sample_member_strata
from cropcare.cohort_audit import capture_metadata, decode_zip_member, partition_guards
from cropcare.external import file_sha256
from cropcare.field_intake import audit_intake
from cropcare.intake_reference import candidate_references
from cropcare.paced_requests import PacedSession, RequestPacer
from cropcare.range_archive import RangeArchive

from cropcare.data import read_manifest

LABELS = {
    "EB.zip": "Potato___Early_blight",
    "LB.zip": "Potato___Late_blight",
    "Healthy.zip": "Potato___healthy",
}


def main():
    research = ROOT / "scratch/cropcare/research/pldd-up"
    artifacts = ROOT / "cropcare/artifacts"
    output = artifacts / "pldd-up-source-audit"
    output.mkdir(exist_ok=True)
    lock = (output / "worker.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    files = json.loads((research / "root.json").read_text())
    selections = {
        file["filename"]: sample_member_strata(
            json.loads((research / (file["filename"] + "-inventory.json")).read_text())[
                "records"
            ],
            8,
        )
        for file in files
    }
    references = [
        artifacts / "potato-admission/research-training.csv",
        artifacts / "plantwild-evaluation.csv",
        artifacts / "cds-reserved.csv",
    ]
    previous_candidates = (
        artifacts / "potato-2025-source-audit-recovered/intake/candidates.csv"
    )
    inputs = [
        Path(__file__),
        research / "root.json",
        research / "folders.json",
        research / "publisher-page.json",
        *sorted(research.glob("*-inventory.json")),
        previous_candidates,
        *references,
        *[
            ROOT / "cropcare/src/cropcare" / name
            for name in [
                "capture_source.py",
                "cohort_audit.py",
                "field_intake.py",
                "intake_reference.py",
                "data.py",
                "external.py",
                "range_archive.py",
                "paced_requests.py",
            ]
        ],
    ]
    teacher = artifacts / "adaptation-pilot/confirmation/adapt-dino-9c84e9d6d28c.pt"
    identity = {
        "recipe": "pldd-up-source-audit-v1",
        "inputs": {str(p): file_sha256(p) for p in inputs},
        "teacher_sha256": file_sha256(teacher),
        "source": "https://data.mendeley.com/datasets/3j4nfkvp2n/1",
        "per_extension_size_quantiles": 8,
        "selected": selections,
        "publisher_capture_interval": ["2025-10-01", "2026-03-31"],
        "image_admission": False,
        "model_predictions": False,
        "strata_are_not_capture_groups": True,
    }
    protocol = output / "protocol.json"
    if protocol.exists() and json.loads(protocol.read_text()) != identity:
        raise ValueError("Preserve the original source audit identity")
    save_json(identity, protocol)

    def progress(stage, **details):
        save_json(
            {
                "stage": stage,
                "pid": os.getpid(),
                "updated_unix": time.time(),
                **details,
            },
            output / "progress.json",
        )

    def unchanged():
        if (
            any(
                file_sha256(path) != digest
                for path, digest in identity["inputs"].items()
            )
            or file_sha256(teacher) != identity["teacher_sha256"]
        ):
            raise ValueError("Frozen data, teacher or source evidence changed")

    unchanged()
    progress("sampling", total=sum(map(len, selections.values())))
    pacer = RequestPacer(0.5)
    cache = research / "sample"
    cache.mkdir(exist_ok=True)

    def sample(file):
        name = file["filename"]
        images, metadata = [], []
        stream = RangeArchive(
            file["content_details"]["download_url"],
            file["size"],
            max_bytes=96 * 1024 * 1024,
        )
        stream.session.close()
        stream.session = PacedSession(pacer)
        with stream, zipfile.ZipFile(stream) as z:
            infos = sorted(z.infolist(), key=lambda info: info.header_offset)
            ends = {
                info.header_offset: infos[j + 1].header_offset
                if j + 1 < len(infos)
                else z.start_dir
                for j, info in enumerate(infos)
            }
            for selected in selections[name]:
                info = z.getinfo(selected["name"])
                if (info.file_size, info.CRC, info.header_offset) != (
                    selected["size"],
                    selected["crc32"],
                    selected["offset"],
                ):
                    raise ValueError("Publisher ZIP member changed")
                token = hashlib.sha256(
                    (name + ":" + info.filename).encode()
                ).hexdigest()[:16]
                target = cache / (token + Path(info.filename).suffix)
                if not target.exists():
                    span = ends[info.header_offset] - info.header_offset
                    if span > 12 * 1024 * 1024 or info.file_size > 12 * 1024 * 1024:
                        raise ValueError("Sampled member exceeds bounded size")
                    stream.seek(info.header_offset)
                    content = decode_zip_member(stream.read(span), info)
                    target.write_bytes(content)
                content = target.read_bytes()
                if len(content) != info.file_size or zlib.crc32(content) != info.CRC:
                    raise ValueError("Source member CRC or length differs")
                candidate_id = "pldd-up:" + name + ":" + info.filename
                meta = {
                    "candidate_id": candidate_id,
                    **capture_metadata(target),
                    "sampling_stratum": selected["sampling_stratum"],
                    "archive_member": info.filename,
                }
                meta["capture_window_status"] = capture_window_status(
                    meta, *identity["publisher_capture_interval"]
                )
                metadata.append(meta)
                images.append(
                    {
                        "candidate_id": candidate_id,
                        "path": str(target),
                        "source": "candidate_pldd_up",
                        "source_label": name[:-4],
                        "proposed_label": LABELS[name],
                        "source_split": "",
                        "is_original": False,
                        "original_id": "",
                        "label_status": "publisher_named",
                        "capture_status": "unverified",
                        "file_sha256": file_sha256(target),
                    }
                )
                save_json(
                    {
                        "images_completed": len(images),
                        "images_selected": len(selections[name]),
                    },
                    output / (name + "-progress.json"),
                )
        receipt_path = output / (name + "-receipt.json")
        if not receipt_path.exists():
            save_json(
                {
                    "archive": name,
                    "advertised_sha256": file["content_details"]["sha256_hash"],
                    "full_archive_hash_verified": False,
                    "members_crc_verified": len(images),
                    "bytes_this_run": stream.transferred,
                    "range_requests": stream.requests,
                },
                receipt_path,
            )
        return images, metadata

    with ThreadPoolExecutor(max_workers=3) as pool:
        parts = list(pool.map(sample, files))
    images = [row for part, _ in parts for row in part]
    metadata = [row for _, part in parts for row in part]
    progress("decontaminating", sampled=len(images))
    package = research / "package.json"
    save_json(
        {
            "sources": {
                "candidate_pldd_up": {
                    "url": identity["source"],
                    "license": "CC BY 4.0",
                    "license_evidence": "Pinned publisher landing page DOI10.17632/3j4nfkvp2n.1",
                    "label_evidence": "Publisher EB, LB and Healthy folders; per-image diagnosis protocol not supplied",
                    "capture_evidence": "Publisher reports fields in three Uttar Pradesh localities, Oct2025-Mar2026; per-image linkage remains unverified",
                    "evidence_files": {
                        str(research / "publisher-page.json"): file_sha256(
                            research / "publisher-page.json"
                        ),
                        str(research / "root.json"): file_sha256(
                            research / "root.json"
                        ),
                    },
                }
            },
            "images": images,
        },
        package,
    )
    normalized = output / "previous-candidate-reference.csv"
    write_csv(normalized, candidate_references(read_manifest(previous_candidates)))
    intake = audit_intake(
        package, references[0], [*references[1:], normalized], output / "intake"
    )
    rows = read_manifest(output / "intake/candidates.csv")
    by_id = {row["candidate_id"]: row for row in metadata}
    aligned = [by_id[row["candidate_id"]] for row in rows]
    # A contradictory timestamp cannot establish a prospective capture partition.
    grouping_rows = [
        {
            **row,
            "intake_status": "held"
            if meta["capture_window_status"] != "inside_publisher_interval"
            else row["intake_status"],
        }
        for row, meta in zip(rows, aligned)
    ]
    guards, group_report = partition_guards(grouping_rows, aligned)
    write_csv(output / "partition-guards.csv", guards)
    save_json(group_report, output / "grouping.json")
    save_json(metadata, output / "capture-metadata.json")
    # Prediction-blind source review. Case IDs reveal no source label.
    inventory = []
    ordered = sorted(
        images, key=lambda row: hashlib.sha256(row["candidate_id"].encode()).hexdigest()
    )
    for page in range((len(ordered) + 23) // 24):
        sheet = Image.new("RGB", (6 * 240, 4 * 205), "white")
        draw = ImageDraw.Draw(sheet)
        for j, row in enumerate(ordered[page * 24 : (page + 1) * 24]):
            case = f"u{page * 24 + j:03d}"
            with Image.open(row["path"]) as image:
                tile = ImageOps.contain(image.convert("RGB"), (235, 175))
                x, y = j % 6 * 240, j // 6 * 205
                sheet.paste(tile, (x, y))
                draw.text((x + 3, y + 180), case, fill="black")
            inventory.append(
                {
                    "case_id": case,
                    "candidate_id": row["candidate_id"],
                    "path": row["path"],
                }
            )
        sheet.save(research / f"review-page-{page:02d}.jpg")
    save_json(inventory, output / "review-inventory.json")
    classes = {}
    for label in sorted(set(LABELS.values())):
        ids = {row["candidate_id"] for row in images if row["proposed_label"] == label}
        selected_meta = [row for row in metadata if row["candidate_id"] in ids]
        classes[label] = {
            "sampled": len(ids),
            "capture_window_status": dict(
                Counter(row["capture_window_status"] for row in selected_meta)
            ),
            "original_days": sorted(
                {
                    row["observed_day"]
                    for row in selected_meta
                    if row["timestamp_kind"] == "exif_original"
                }
            ),
            "device_models": dict(
                Counter(row["device_model"] for row in selected_meta)
            ),
            "dimensions": dict(
                Counter(f"{row['width']}x{row['height']}" for row in selected_meta)
            ),
        }
    unchanged()
    report = {
        "state": "complete",
        "sampled": len(images),
        "publisher_image_count": sum(
            len(
                [
                    row
                    for row in json.loads(
                        (research / (file["filename"] + "-inventory.json")).read_text()
                    )["records"]
                    if Path(row["name"]).suffix.lower() in {".jpg", ".jpeg", ".png"}
                ]
            )
            for file in files
        ),
        "classes": classes,
        "intake": intake,
        "grouping": group_report,
        "independent_farms_verified": False,
        "new_training_images": 0,
        "new_validation_images": 0,
        "model_predictions_created": 0,
        "protected_photographs_opened": 0,
        "teacher_parent_protected_hashes_unchanged": True,
        "decision": "Quarantine pending per-image provenance, capture contradictions, overlap and label review. ZIP dates, extension branches and new file names do not establish independent captures.",
    }
    save_json(report, output / "source-audit.json")
    progress("complete", sampled=len(images), admitted=0)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
