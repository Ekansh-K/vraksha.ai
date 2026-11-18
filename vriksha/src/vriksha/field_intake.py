"""Audit field-data candidates without changing training or protected cohorts."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath

from .adaptation import save_json
from .catalog import CATALOG
from .data import image_hashes, manifest_digest, read_manifest
from .external import decontaminate, file_sha256

TAIWAN_LABELS = {
    "Bacterial spot": "Tomato___Bacterial_spot",
    "Late blight": "Tomato___Late_blight",
    "health": "Tomato___healthy",
}
REVIEW_FIELDS = (
    "review_status",
    "reviewer",
    "label_evidence",
    "capture_evidence",
    "review_note",
)


def taiwan_member(name):
    """Select only the publisher's unaugmented branch, keeping its test identity."""
    path = PurePosixPath(name)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError("Unsafe archive member")
    if path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
        return None
    if len(path.parts) != 5 or path.parts[:2] != ("taiwan", "Preprocessed data"):
        return None
    if path.parts[2] not in {"Train", "Test"}:
        raise ValueError("Unknown Taiwan publisher split")
    return {
        "source_label": path.parts[3],
        "proposed_label": TAIWAN_LABELS.get(path.parts[3], ""),
        "source_split": path.parts[2].lower(),
    }


def blockers(row, source, overlap):
    reasons = []
    if row["proposed_label"] not in CATALOG:
        reasons.append("unsupported_or_unverified_disease_mapping")
    if row["source_split"] not in {"train", ""}:
        reasons.append("publisher_holdout")
    if row["is_original"] is not True:
        reasons.append("augmented_or_original_identity_unverified")
    if row["label_status"] != "publisher_named" or not source.get("label_evidence"):
        reasons.append("exact_label_evidence_missing")
    if row["capture_status"] != "natural_scene" or not source.get("capture_evidence"):
        reasons.append("natural_scene_capture_unverified")
    if not source.get("license") or not source.get("license_evidence"):
        reasons.append("license_evidence_missing")
    if overlap:
        reasons.append(overlap)
    return reasons


def audit_intake(package, reference_manifest, protected_manifests, output):
    """All candidate rows stay quarantined, even when technically ready for review."""
    package, output = Path(package), Path(output)
    spec = json.loads(package.read_text())
    sources = spec["sources"]
    if not protected_manifests:
        raise ValueError("Declare protected manifests before any candidate intake")
    pins = {
        str(Path(path).resolve()): manifest_digest(path)
        for path in [reference_manifest, *protected_manifests]
    }
    reference = [row for path in pins for row in read_manifest(path)]
    evidence = {}
    for source in sources.values():
        for path, digest in source["evidence_files"].items():
            if file_sha256(path) != digest:
                raise ValueError("Source evidence file changed")
            evidence[str(Path(path).resolve())] = digest
    records = spec["images"]
    if not records:
        raise ValueError("Intake package has no candidate images")
    ids = [record["candidate_id"] for record in records]
    if len(ids) != len(set(ids)):
        raise ValueError("Candidate IDs must be unique")
    paths = [str(Path(record["path"]).resolve()) for record in records]
    if len(paths) != len(set(paths)):
        raise ValueError("The same candidate file is listed twice")
    identity = {
        "recipe": "field-intake-audit-v1",
        "package_sha256": file_sha256(package),
        "references": pins,
        "source_evidence": evidence,
        "code": {
            name: file_sha256(Path(__file__).with_name(name))
            for name in ["field_intake.py", "data.py", "external.py"]
        },
    }
    output.mkdir(parents=True, exist_ok=True)
    protocol = output / "protocol.json"
    if protocol.exists() and json.loads(protocol.read_text()) != identity:
        raise ValueError(
            "Intake identity changed; preserve the old audit and use a new directory"
        )
    save_json(identity, protocol)

    def inspect(record):
        source = sources[record["source"]]
        if file_sha256(record["path"]) != record["file_sha256"]:
            raise ValueError("Candidate image bytes changed")
        sha, dhash = image_hashes(record["path"])
        # Unsupported labels remain distinct; they cannot become supported diagnoses.
        label = (
            record["proposed_label"]
            or f"unmapped:{record['source']}:{record['source_label']}"
        )
        return {
            **record,
            "path": str(Path(record["path"]).resolve()),
            "label": label,
            "crop": CATALOG.get(label, {}).get("crop", ""),
            "official_split": "",
            "sha256": sha,
            "dhash": f"{dhash:016x}",
            "leaf": f"{record['source']}:{record['original_id']}"
            if record.get("original_id")
            else "",
            "group": "",
            "split": "quarantine",
            "license": source.get("license", ""),
        }

    with ThreadPoolExecutor(max_workers=6) as pool:
        inspected = list(pool.map(inspect, records))
    audited, exclusions = decontaminate(reference, inspected)
    previous = {}
    review_path = output / "candidates.csv"
    if review_path.exists():
        with review_path.open(newline="") as stream:
            previous = {row["candidate_id"]: row for row in csv.DictReader(stream)}
    held_groups = {
        row["group"] for row in audited if row["source_split"] not in {"train", ""}
    }
    counters, reasons, mapped = defaultdict(Counter), Counter(), Counter()
    result_rows = []
    for row in audited:
        overlap = None
        # decontaminate marks both overlap and candidate label conflicts quarantine.
        if row["split"] == "quarantine":
            overlap = "overlap_or_conflicting_candidate_labels"
        rejected = blockers(row, sources[row["source"]], overlap)
        if row["group"] in held_groups and "publisher_holdout" not in rejected:
            rejected.append("shares_publisher_holdout_group")
        counters[row["source"]]["images"] += 1
        counters[row["source"]]["publisher_holdout"] += row["source_split"] not in {
            "train",
            "",
        }
        counters[row["source"]]["technically_ready"] += not rejected
        counters[row["source"]]["mapped_images"] += row["proposed_label"] in CATALOG
        mapped[row["proposed_label"] or "unmapped"] += 1
        reasons.update(rejected)
        entry = {
            "candidate_id": row["candidate_id"],
            "path": row["path"],
            "source": row["source"],
            "source_label": row["source_label"],
            "proposed_label": row["proposed_label"],
            "source_split": row["source_split"],
            "is_original": row["is_original"],
            "original_id": row.get("original_id", ""),
            "label_status": row["label_status"],
            "capture_status": row["capture_status"],
            "file_sha256": row["file_sha256"],
            "sha256": row["sha256"],
            "dhash": row["dhash"],
            "group": row["group"],
            "split": "quarantine",
            "intake_status": "ready_for_review" if not rejected else "held",
            "blockers": ";".join(rejected),
        }
        for field in REVIEW_FIELDS:
            entry[field] = previous.get(row["candidate_id"], {}).get(
                field, "unreviewed" if field == "review_status" else ""
            )
        result_rows.append(entry)
    with review_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(result_rows[0]))
        writer.writeheader()
        writer.writerows(result_rows)
    report = {
        "sources": {key: dict(value) for key, value in counters.items()},
        "proposed_class_counts": dict(mapped),
        "blocker_counts": dict(reasons),
        "overlap_exclusions": exclusions,
        "images_audited": len(result_rows),
        "images_admitted": 0,
        "labels_changed": 0,
        "all_candidate_rows_quarantined": True,
        "candidate_inventory_sha256": file_sha256(review_path),
        "protected_images_opened": 0,
        "limitation": "This audit verifies bytes, supplied publisher evidence and conservative decoded-hash/dHash overlap. It does not verify pathogen identity, independent farms or every transformed duplicate. Review notes never approve an image automatically. Publisher test groups remain excluded even if copied into a training folder.",
    }
    save_json(report, output / "audit.json")
    if any(manifest_digest(path) != digest for path, digest in pins.items()) or any(
        file_sha256(path) != digest for path, digest in evidence.items()
    ):
        raise ValueError("References or evidence changed during intake")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", required=True)
    parser.add_argument("--reference-manifest", required=True)
    parser.add_argument("--protected-manifests", required=True, nargs="+")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    print(
        json.dumps(
            audit_intake(
                args.package,
                args.reference_manifest,
                args.protected_manifests,
                args.output,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
