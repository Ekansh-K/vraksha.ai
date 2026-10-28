"""Check a paper-linked partial Drive inventory against known source collections.

Drive metadata and twelve files are materialized with the connected Drive tools.
This runner makes no Drive calls and never opens protected photographs or models.
"""

import json
import sys
import zipfile
import zlib
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "cropcare/src"))
from audit_potato_cohort import write_csv
from cropcare.adaptation import save_json
from cropcare.cohort_audit import capture_metadata
from cropcare.external import file_sha256
from cropcare.field_intake import audit_intake
from cropcare.intake_reference import candidate_references
from cropcare.range_archive import RangeArchive

from cropcare.data import read_manifest


def main():
    artifacts = ROOT / "cropcare/artifacts"
    cache = ROOT / "scratch/cropcare/research/next-field-evidence"
    output = artifacts / "linked-potato-release-audit"
    output.mkdir(exist_ok=True)
    selection_path = artifacts / "next-field-evidence/efssd-selection.json"
    selection = json.loads(selection_path.read_text())
    folders = {
        "EarlyBight": "Potato___Early_blight",
        "LateBight": "Potato___Late_blight",
        "Healthy": "Potato___healthy",
    }
    inventories = {
        "irish_early": cache.parent / "irish-potato-sample/earlyblt-inventory.json",
        "irish_late": cache.parent / "irish-potato-sample/lateblt-inventory.json",
        "irish_healthy": cache.parent / "irish-potato-sample/healthy-inventory.json",
        "pldd_early": cache.parent / "pldd-up/EB.zip-inventory.json",
        "pldd_late": cache.parent / "pldd-up/LB.zip-inventory.json",
        "pldd_healthy": cache.parent / "pldd-up/Healthy.zip-inventory.json",
    }
    references = [
        artifacts / name
        for name in [
            "potato-admission/research-training.csv",
            "tomato-training.csv",
            "plantwild-evaluation.csv",
            "cds-reserved.csv",
        ]
    ]
    priors = [
        artifacts / name
        for name in [
            "pldd-up-source-audit/intake/candidates.csv",
            "digigreen-potato-audit/intake/candidates.csv",
            "potato-2025-source-audit-recovered/intake/candidates.csv",
            "next-field-evidence/wb-intake-v2/candidates.csv",
        ]
    ]
    images = [
        cache / "efssd-sample" / folder / row["name"]
        for folder, rows in selection["folders"].items()
        for row in rows
    ]
    inputs = [
        Path(__file__),
        selection_path,
        *inventories.values(),
        *references,
        *priors,
        *images,
        cache.parent / "irish-zenodo.json",
        cache / "india-potato-efssd-publisher.md",
        *[cache / f"efssd-{f}-first100.json" for f in folders],
        *[
            ROOT / "cropcare/src/cropcare" / f
            for f in [
                "field_intake.py",
                "data.py",
                "external.py",
                "cohort_audit.py",
                "intake_reference.py",
                "range_archive.py",
            ]
        ],
    ]
    teacher = artifacts / "adaptation-pilot/confirmation/adapt-dino-9c84e9d6d28c.pt"
    identity = {
        "recipe": "linked-potato-partial-ancestry-audit-v1",
        "inputs": {str(p): file_sha256(p) for p in inputs},
        "teacher_sha256": file_sha256(teacher),
        "paper": "https://www.nature.com/articles/s41598-025-33423-7",
        "linked_folder": "https://drive.google.com/drive/folders/1Yin9zp0gQKwqJ0LD3GWdLq_V_idLO2bG",
        "listing_is_complete": False,
        "selected_before_pixels": True,
        "selection_sha256": file_sha256(selection_path),
        "training_admission": False,
        "model_scoring": False,
    }
    protocol = output / "protocol.json"
    if protocol.exists() and json.loads(protocol.read_text()) != identity:
        raise ValueError("Keep previous audit identity; use a new output directory")
    save_json(identity, protocol)
    indexes = defaultdict(list)
    for source, path in inventories.items():
        data = json.loads(path.read_text())
        for row in data["records"] if isinstance(data, dict) else data:
            key = (Path(row["name"]).name, row.get("size", row.get("bytes")))
            indexes[key].append(
                {
                    "source": source,
                    "member": row["name"],
                    "size": key[1],
                    "crc32": row["crc32"],
                }
            )
    ancestry, candidates, captures = [], [], []
    for folder, label in folders.items():
        listing = json.loads((cache / f"efssd-{folder}-first100.json").read_text())
        for row in listing["files"]:
            matches = indexes.get((row["name"], row["size"]), [])
            ancestry.append(
                {
                    "folder": folder,
                    "id": row["id"],
                    "name": row["name"],
                    "size": row["size"],
                    "metadata_matches": matches,
                }
            )
        for row in selection["folders"][folder]:
            path = cache / "efssd-sample" / folder / row["name"]
            if path.stat().st_size != row["size"]:
                raise ValueError("Materialized Drive file length differs")
            content = path.read_bytes()
            crc_matches = [
                m
                for m in indexes.get((row["name"], len(content)), [])
                if m["crc32"] == zlib.crc32(content)
            ]
            item = {
                "candidate_id": "efssd:" + row["id"],
                "path": str(path),
                "source": "candidate_efssd_linked",
                "source_label": folder,
                "proposed_label": label,
                "source_split": "",
                "is_original": False,
                "original_id": "",
                "label_status": "publisher_named",
                "capture_status": "unverified",
                "file_sha256": file_sha256(path),
            }
            candidates.append(item)
            captures.append(
                {
                    "candidate_id": item["candidate_id"],
                    **capture_metadata(path),
                    "crc32_matches": crc_matches,
                }
            )

    # Verify full SHA256 byte identity, rather than calling name/size or CRC proof.
    zenodo = json.loads((cache.parent / "irish-zenodo.json").read_text())
    early = next(f for f in zenodo["files"] if f["key"] == "earlyblt.zip")
    canonical = cache / "efssd-irish-controls"
    canonical.mkdir(exist_ok=True)
    checks = []
    needed = selection["folders"]["EarlyBight"]
    missing = [r for r in needed if not (canonical / r["name"]).exists()]
    if missing:
        with (
            RangeArchive(
                early["links"]["self"], early["size"], max_bytes=16 * 1024 * 1024
            ) as remote,
            zipfile.ZipFile(remote) as archive,
        ):
            for row in missing:
                name = "earlyblt/" + row["name"]
                info = archive.getinfo(name)
                if info.file_size != row["size"] or info.file_size > 1024 * 1024:
                    raise ValueError("Known collection member identity differs")
                (canonical / row["name"]).write_bytes(archive.read(name))
    for row in needed:
        a = cache / "efssd-sample/EarlyBight" / row["name"]
        b = canonical / row["name"]
        expected = next(
            m
            for m in indexes[(row["name"], row["size"])]
            if m["source"] == "irish_early"
        )
        if (
            b.stat().st_size != row["size"]
            or zlib.crc32(b.read_bytes()) != expected["crc32"]
        ):
            raise ValueError("Canonical ZIP control fails CRC/size identity")
        checks.append(
            {
                "name": row["name"],
                "drive_sha256": file_sha256(a),
                "irish_sha256": file_sha256(b),
                "exact_bytes_equal": a.read_bytes() == b.read_bytes(),
            }
        )
    package = {
        "sources": {
            "candidate_efssd_linked": {
                "url": identity["linked_folder"],
                "license": "",
                "license_evidence": "No separate image-release terms verified; article license is not substituted.",
                "label_evidence": "Paper names three potato conditions, linked class folders retained literally.",
                "capture_evidence": "Paper claims India 2023-2024 DSLR captures; four early files checked against Tanzania source bytes.",
                "evidence_files": {
                    str(cache / "india-potato-efssd-publisher.md"): file_sha256(
                        cache / "india-potato-efssd-publisher.md"
                    )
                },
            }
        },
        "images": candidates,
    }
    package_path = output / "package.json"
    save_json(package, package_path)
    prior_path = output / "prior-candidates.csv"
    write_csv(
        prior_path, candidate_references([r for p in priors for r in read_manifest(p)])
    )
    audit_intake(
        package_path, references[0], [*references[1:], prior_path], output / "intake"
    )
    audited = read_manifest(output / "intake/candidates.csv")
    counts = {}
    for folder in folders:
        rows = [r for r in ancestry if r["folder"] == folder]
        counts[folder] = {
            "listed_partial": len(rows),
            "name_size_match_to_known_collection": sum(
                bool(r["metadata_matches"]) for r in rows
            ),
            "matched_collections": dict(
                Counter(m["source"] for r in rows for m in r["metadata_matches"])
            ),
        }
    if (
        any(file_sha256(p) != d for p, d in identity["inputs"].items())
        or file_sha256(teacher) != identity["teacher_sha256"]
    ):
        raise ValueError("Pinned data or classifier changed")
    report = {
        "protocol_sha256": file_sha256(protocol),
        "metadata_counts": counts,
        "metadata_ancestry": ancestry,
        "sample_capture_metadata": captures,
        "early_exact_byte_comparisons": checks,
        "sample_images": len(audited),
        "all_quarantined": all(r["split"] == "quarantine" for r in audited),
        "training_admissions": 0,
        "verified_new_capture_groups": 0,
        "model_predictions": 0,
        "protected_photographs_opened": 0,
        "conclusion": "Partial inventory only. Name/size and CRC matches are ancestry leads, not full byte identity. Exact SHA256 comparisons apply only to the four selected early files. Their Tanzania source identity conflicts with a blanket original India-capture interpretation. No whole-release identity or disease correction is inferred. Keep the linked source quarantined; upload dates are not capture dates.",
        "outputs": {
            str(output / "intake/candidates.csv"): file_sha256(
                output / "intake/candidates.csv"
            )
        },
    }
    save_json(report, output / "audit.json")
    print(
        json.dumps(
            {
                "counts": counts,
                "early_exact_byte_matches": sum(r["exact_bytes_equal"] for r in checks),
                "all_quarantined": report["all_quarantined"],
                "admitted": 0,
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
