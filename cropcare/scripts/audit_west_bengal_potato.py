"""Inventory a new publisher release and audit twelve healthy candidates, without scores."""

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "cropcare/src"))
from audit_potato_cohort import write_csv
from cropcare.adaptation import save_json
from cropcare.cohort_audit import capture_metadata
from cropcare.external import file_sha256
from cropcare.field_intake import audit_intake
from cropcare.intake_reference import candidate_references
from cropcare.paced_requests import PacedSession, RequestPacer

from cropcare.data import read_manifest


def main():
    artifacts = ROOT / "cropcare/artifacts"
    cache = ROOT / "scratch/cropcare/research/next-field-evidence"
    output = artifacts / "next-field-evidence"
    output.mkdir(exist_ok=True)
    folders = json.loads((cache / "wb-folders.json").read_text())
    listing = {}
    with PacedSession(RequestPacer(0.4)) as session:
        session.headers["Accept"] = "application/vnd.mendeley-public-dataset.1+json"
        for folder in folders:
            records = []
            for page in range(16):
                path = cache / f"wb-{folder['id']}-page{page}.json"
                if not path.exists():
                    response = session.get(
                        "https://data.mendeley.com/public-api/datasets/mwbwbdzz7z/files",
                        params={
                            "folder_id": folder["id"],
                            "version": 1,
                            "$limit": 1000,
                            "$start": page * 1000,
                        },
                        timeout=(20, 40),
                    )
                    response.raise_for_status()
                    save_json(response.json(), path)
                batch = json.loads(path.read_text())
                records.extend(batch)
                if len(batch) < 1000:
                    break
            else:
                raise ValueError("Release exceeds bounded metadata inventory")
            if len({r["id"] for r in records}) != len(records):
                raise ValueError("Repeated publisher record")
            listing[folder["name"]] = records
            print(f"Inventory {folder['name']}: {len(records)} records", flush=True)
        healthy = sorted(listing["HEALTHY"], key=lambda r: (r["size"], r["filename"]))
        chosen = [
            healthy[int(i)] for i in np.linspace(0, len(healthy) - 1, 12, dtype=int)
        ]
        references = [
            artifacts / "potato-admission/research-training.csv",
            artifacts / "plantwild-evaluation.csv",
            artifacts / "cds-reserved.csv",
        ]
        prior_paths = [
            artifacts / directory / "intake/candidates.csv"
            for directory in [
                "pldd-up-source-audit",
                "digigreen-potato-audit",
                "potato-2025-source-audit-recovered",
            ]
        ]
        inputs = [
            Path(__file__),
            cache / "wb-folders.json",
            *sorted(cache.glob("wb-*-page*.json")),
            *references,
            *prior_paths,
        ]
        protocol = {
            "recipe": "west-bengal-potato-metadata-and-healthy-audit-v2",
            "source": "https://data.mendeley.com/datasets/mwbwbdzz7z/1",
            "inputs": {str(p): file_sha256(p) for p in inputs},
            "release_counts": {name: len(records) for name, records in listing.items()},
            "selected_healthy_ids": [r["id"] for r in chosen],
            "selection": "Twelve fixed size quantiles of all healthy records, chosen before pixels and inference.",
            "label_policy": "Only HEALTHY gets a proposed healthy label; early/late leaf spot are not assumed to mean early/late blight. No training admission or evaluation role assigned.",
            "model_scoring": False,
        }
        failed_protocol = output / "wb-protocol.json"
        if failed_protocol.exists():
            failed = json.loads(failed_protocol.read_text())
            if (
                failed["selected_healthy_ids"] != protocol["selected_healthy_ids"]
                or failed["release_counts"] != protocol["release_counts"]
            ):
                raise ValueError("Keep the first audit's pre-pixel sample identity")
            protocol["recovered_failed_v1_protocol_sha256"] = file_sha256(
                failed_protocol
            )
            protocol["repair"] = (
                "Reuse all selected bytes. Pass prior candidate fingerprints through the intake engine's existing protected-manifest argument, rather than an unsupported keyword. No sample or label change."
            )
        path = output / "wb-protocol-v2.json"
        if path.exists() and json.loads(path.read_text()) != protocol:
            raise ValueError("Preserve the original source audit identity")
        save_json(protocol, path)
        images, metadata = [], []
        for record in chosen:
            details = record["content_details"]
            path = cache / "wb-healthy" / record["filename"]
            path.parent.mkdir(exist_ok=True)
            if not path.exists():
                response = session.get(details["download_url"], timeout=(20, 40))
                response.raise_for_status()
                if (
                    len(response.content) != details["size"]
                    or len(response.content) > 5 * 1024 * 1024
                ):
                    raise ValueError("Unexpected image size")
                path.write_bytes(response.content)
            if file_sha256(path) != details["sha256_hash"]:
                raise ValueError("Publisher image checksum differs")
            entry = {
                "candidate_id": "wb-potato:" + record["id"],
                "path": str(path),
                "source": "candidate_wb_potato",
                "source_label": "HEALTHY",
                "proposed_label": "Potato___healthy",
                "source_split": "",
                "is_original": False,
                "original_id": "",
                "label_status": "publisher_named",
                "capture_status": "unverified",
                "file_sha256": details["sha256_hash"],
            }
            images.append(entry)
            metadata.append(
                {"candidate_id": entry["candidate_id"], **capture_metadata(path)}
            )
    source = {
        "url": protocol["source"],
        "license": "CC BY 4.0",
        "license_evidence": "Publisher public dataset page lists CC BY4.0",
        "label_evidence": "Publisher names HEALTHY; disease labels early/late leaf spot are not mapped to blight.",
        "capture_evidence": "Publisher claims collection from Paikarapur, West Bengal; per-image original/capture identity not verified.",
        "evidence_files": {
            str(cache / "wb-folders.json"): file_sha256(cache / "wb-folders.json")
        },
    }
    package = {"sources": {"candidate_wb_potato": source}, "images": images}
    save_json(package, cache / "wb-package.json")
    all_prior = [r for path in prior_paths for r in read_manifest(path)]
    normalized = output / "wb-prior-candidate-reference.csv"
    write_csv(normalized, candidate_references(all_prior))
    audit_intake(
        cache / "wb-package.json",
        references[0],
        [*references[1:], normalized],
        output / "wb-intake-v2",
    )
    candidates = read_manifest(output / "wb-intake-v2/candidates.csv")
    montage = Image.new("RGB", (4 * 260, 3 * 290), "white")
    draw = ImageDraw.Draw(montage)
    for n, row in enumerate(images):
        with Image.open(row["path"]) as image:
            image = ImageOps.exif_transpose(image).convert("RGB")
            image.thumbnail((250, 250))
            x, y = (n % 4) * 260, (n // 4) * 290
            montage.paste(image, (x, y))
            draw.text(
                (x + 3, y + 252), f"{n:02}: {Path(row['path']).name}", fill="black"
            )
    montage.save(cache / "wb-healthy-review.jpg")
    for path, digest in protocol["inputs"].items():
        if file_sha256(path) != digest:
            raise ValueError("Source audit input changed")
    report = {
        "recipe": protocol["recipe"],
        "protocol_sha256": file_sha256(output / "wb-protocol-v2.json"),
        "release_counts": protocol["release_counts"],
        "healthy_files_checked": len(images),
        "distinct_decoded_images": len({r["sha256"] for r in candidates}),
        "capture_metadata": metadata,
        "image_dimensions": dict(Counter(str(m.get("dimensions")) for m in metadata)),
        "all_rows_quarantined": all(r["split"] == "quarantine" for r in candidates),
        "verified_new_capture_groups": 0,
        "training_images_admitted": 0,
        "model_predictions": 0,
        "disease_mapping_verified": False,
        "new_farm_or_regional_reliability_established": False,
        "note": "Published filenames and capture claims do not verify original photographs, diagnosis labels or independent groups. Visual scene QC remains separate from pathology verification. No known publisher holdout is used for training.",
    }
    save_json(report, output / "wb-audit.json")
    print(
        json.dumps(
            {
                k: report[k]
                for k in [
                    "release_counts",
                    "healthy_files_checked",
                    "distinct_decoded_images",
                    "all_rows_quarantined",
                ]
            }
        )
    )


if __name__ == "__main__":
    main()
