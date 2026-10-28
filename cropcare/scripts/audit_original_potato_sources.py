"""Audit complete Holeta decoding and the BARI orig_ branch without model inference."""

import json
import sys
import zipfile
import zlib
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath

from PIL import Image, ImageDraw, ImageOps

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "cropcare/src"), str(ROOT / "scratch/cropcare/tools")]
from audit_potato_cohort import write_csv
from cropcare.adaptation import save_json
from cropcare.cohort_audit import capture_metadata, partition_guards
from cropcare.external import file_sha256
from cropcare.field_intake import audit_intake
from cropcare.intake_reference import candidate_references

from cropcare.data import read_manifest

LABELS = {
    "holeta-potato": {
        "Healthy": "Potato___healthy",
        "Late Blight": "Potato___Late_blight",
    },
    "bari-potato": {
        "Healthy": "Potato___healthy",
        "Fungal Late Blight": "Potato___Late_blight",
    },
}


def main():
    cache = ROOT / "scratch/cropcare/research"
    artifacts = ROOT / "cropcare/artifacts"
    output = artifacts / "original-potato-intake/complete"
    output.mkdir(exist_ok=True)
    references = [
        artifacts / p
        for p in [
            "potato-admission/research-training.csv",
            "tomato-training.csv",
            "plantwild-evaluation.csv",
            "cds-reserved.csv",
        ]
    ]
    priors = sorted(
        p
        for p in artifacts.glob("*/intake/candidates.csv")
        if not p.is_relative_to(artifacts / "original-potato-intake")
    )
    priors += [artifacts / "next-field-evidence/wb-intake-v2/candidates.csv"]
    metadata_paths = [cache / name / "dataset.json" for name in LABELS]
    archives = [cache / "holeta-potato/release.rar", cache / "bari-potato/release.zip"]
    inventories = [cache / name / "inventory.json" for name in LABELS]
    teacher = artifacts / "adaptation-pilot/confirmation/adapt-dino-9c84e9d6d28c.pt"
    spec = {
        "recipe": "original-potato-intake-audit-v3",
        "inputs": {
            str(p): file_sha256(p)
            for p in [
                Path(__file__),
                *references,
                *priors,
                *metadata_paths,
                *archives,
                *inventories,
                cache / "holeta-potato/libarchive-extraction-receipt.json",
            ]
        },
        "teacher_sha256": file_sha256(teacher),
        "selection": "Every CRC-valid decoded Holeta JPEG and every BARI orig_ JPEG; all aug_ files inventoried but excluded before any pixel/model inspection.",
        "capture_policy": "Missing capture identities cannot be replaced by one ID per photo. Keep each entire source intact and unresolved; no split inferred from filename numbers.",
        "model_inference": False,
        "training_admission": False,
    }
    protocol_path = output / "protocol.json"
    if protocol_path.exists() and json.loads(protocol_path.read_text()) != spec:
        raise ValueError("Preserve the original source audit identity")
    save_json(spec, protocol_path)
    sources, images, captures, failures, archive_counts = {}, [], [], [], {}
    for name, source_labels in LABELS.items():
        directory = cache / name
        data = json.loads((directory / "dataset.json").read_text())
        inventory = json.loads((directory / "inventory.json").read_text())
        counts = Counter(
            PurePosixPath(r["name"]).parent.name
            for r in inventory
            if not r["is_directory"]
        )
        archive_counts[name] = dict(counts)
        source = "candidate_" + name.replace("-", "_")
        sources[source] = {
            "url": "https://data.mendeley.com/datasets/"
            + data["id"]
            + "/"
            + str(data["version"]),
            "license": data["data_licence"]["short_name"],
            "license_evidence": "Publisher metadata data_licence.url: "
            + data["data_licence"]["url"],
            "label_evidence": data["description"],
            "capture_evidence": data["description"],
            "evidence_files": {
                str(directory / "dataset.json"): file_sha256(directory / "dataset.json")
            },
        }
        archive = (
            zipfile.ZipFile(directory / "release.zip")
            if name == "bari-potato"
            else None
        )
        try:
            for record in inventory:
                member = PurePosixPath(record["name"])
                if record["is_directory"] or member.suffix.lower() != ".jpg":
                    continue
                if name == "bari-potato" and not member.name.startswith("orig_"):
                    continue
                if name == "bari-potato":
                    path = (
                        directory / "original-branch" / member.parent.name / member.name
                    )
                    path.parent.mkdir(parents=True, exist_ok=True)
                    if not path.exists():
                        path.write_bytes(archive.read(record["name"]))
                else:
                    path = directory / "libarchive-extracted" / record["name"]
                if (
                    not path.exists()
                    or path.stat().st_size != record["size"]
                    or zlib.crc32(path.read_bytes()) != record["crc32"]
                ):
                    failures.append(
                        {
                            "source": name,
                            "member": record["name"],
                            "reason": "no_complete_crc_matching_extracted_file",
                        }
                    )
                    continue
                candidate_id = source + ":" + record["name"]
                label = source_labels.get(member.parent.name, "")
                images.append(
                    {
                        "candidate_id": candidate_id,
                        "path": str(path.resolve()),
                        "source": source,
                        "source_label": member.parent.name,
                        "proposed_label": label,
                        "source_split": "",
                        "is_original": False,
                        "original_id": "",
                        "label_status": "publisher_named",
                        "capture_status": "unverified",
                        "file_sha256": file_sha256(path),
                    }
                )
                captures.append(
                    {"candidate_id": candidate_id, **capture_metadata(path)}
                )
        finally:
            if archive:
                archive.close()
    package = output / "package.json"
    save_json({"sources": sources, "images": images}, package)
    prior_path = output / "prior-reference.csv"
    write_csv(
        prior_path, candidate_references([r for p in priors for r in read_manifest(p)])
    )
    audit_intake(
        package, references[0], [*references[1:], prior_path], output / "intake"
    )
    rows = read_manifest(output / "intake/candidates.csv")
    guards, guard_report = partition_guards(rows, captures)
    write_csv(output / "capture-guards.csv", guards)
    save_json(captures, output / "capture-metadata.json")
    by_source = {}
    for source in sources:
        selected = [r for r in rows if r["source"] == source]
        meta = [m for m, r in zip(captures, rows) if r["source"] == source]
        duplicates = defaultdict(list)
        for row in selected:
            duplicates[row["sha256"]].append(row["candidate_id"])
        by_source[source] = {
            "files_checked": len(selected),
            "distinct_decoded": len(duplicates),
            "class_files": dict(Counter(r["source_label"] for r in selected)),
            "class_distinct_decoded": {
                label: len(
                    {r["sha256"] for r in selected if r["source_label"] == label}
                )
                for label in sorted({r["source_label"] for r in selected})
            },
            "dimensions": dict(Counter(f"{m['width']}x{m['height']}" for m in meta)),
            "timestamp_kinds": dict(Counter(m["timestamp_kind"] for m in meta)),
            "device_models": dict(
                Counter(m["device_model"] or "missing" for m in meta)
            ),
            "duplicate_image_sets": [v for v in duplicates.values() if len(v) > 1],
            "overlap_flagged": sum("overlap" in r["blockers"] for r in selected),
        }
        # Size-ordered quantiles provide scene QC only, not diagnosis confirmation.
        ranked = sorted(
            selected, key=lambda r: (Path(r["path"]).stat().st_size, r["candidate_id"])
        )
        chosen = [
            ranked[int(i * (len(ranked) - 1) / 23)] for i in range(min(24, len(ranked)))
        ]
        montage = Image.new("RGB", (6 * 210, 4 * 235), "white")
        draw = ImageDraw.Draw(montage)
        for i, row in enumerate(chosen):
            with Image.open(row["path"]) as im:
                im = ImageOps.exif_transpose(im).convert("RGB")
                im.thumbnail((200, 200))
                x, y = i % 6 * 210, i // 6 * 235
                montage.paste(im, (x, y))
                draw.text(
                    (x + 2, y + 202), f"{i}: {row['source_label'][:20]}", fill="black"
                )
        montage.save(cache / (source + "-scene-review.jpg"))
    if (
        any(file_sha256(p) != d for p, d in spec["inputs"].items())
        or file_sha256(teacher) != spec["teacher_sha256"]
    ):
        raise ValueError("Frozen inputs changed during audit")
    report = {
        "protocol_sha256": file_sha256(protocol_path),
        "archive_class_counts": archive_counts,
        "sources": by_source,
        "extraction_failures": failures,
        "capture_guards": guard_report,
        "bari_augmented_files_excluded": sum(
            Path(r["name"]).name.startswith("aug_")
            for r in json.loads(inventories[1].read_text())
        ),
        "images_checked": len(rows),
        "verified_independent_capture_groups": 0,
        "new_early_blight_images": 0,
        "training_admissions": 0,
        "model_predictions": 0,
        "all_rows_quarantined": all(r["split"] == "quarantine" for r in rows),
        "roles_assigned": 0,
        "note": "Publisher labels and collection claims remain separate from independent pathology/capture review. orig_ is a filename branch, not verified unique originals. No unrelated potato disease is mapped to early/late blight. Source groups cannot be split into training, selection and final cohorts using arbitrary per-file IDs.",
    }
    save_json(report, output / "audit.json")
    print(
        json.dumps(
            {
                "sources": {
                    k: {
                        key: v[key]
                        for key in [
                            "files_checked",
                            "distinct_decoded",
                            "overlap_flagged",
                            "class_distinct_decoded",
                        ]
                    }
                    for k, v in by_source.items()
                },
                "extraction_failures": len(failures),
                "all_quarantined": report["all_rows_quarantined"],
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
