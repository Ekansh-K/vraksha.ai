"""Prepare and run the PlantDoc holdout with a reviewed TLID training addition."""

import argparse
import csv
import json
import shutil
from collections import Counter
from pathlib import Path

from vriksha.data import check_manifest, manifest_digest, read_manifest
from vriksha.external import decontaminate, file_sha256
from vriksha.generalization import source_generalization
from vriksha.training import extract

SOURCE = "tlid_v2"
LABEL = "Tomato___Bacterial_spot"


def screen(development, candidates, protected, decisions):
    """Keep all candidate relatives in the hash screen, including excluded labels."""
    audited, exclusions = decontaminate(development + protected, candidates)
    selected, counts = [], Counter()
    for row in audited:
        if row["label"] != LABEL:
            continue
        if row["split"] == "quarantine" or row["training_status"] == "excluded_hash_flag":
            status = "excluded_hash_flag"
        elif row["sha256"] not in decisions:
            status = "pending_label_review"
        elif decisions[row["sha256"]]["decision"] == "exclude":
            status = "excluded_by_review"
        else:
            status = "selected"
            selected.append(row)
        counts[status] += 1
    return selected, dict(counts), exclusions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--plantwild", type=Path, required=True)
    parser.add_argument("--cds", type=Path, required=True)
    parser.add_argument("--additional-reference", type=Path, action="append", default=[])
    parser.add_argument("--decisions", type=Path)
    parser.add_argument("--preflight-only", action="store_true", help="Check reviewed files without fitting.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    base = args.baseline / "development.csv"
    check_manifest(base, development_only=True)
    development = read_manifest(base)
    if any(row["source"] == SOURCE for row in development):
        raise ValueError("Start from the baseline without TLID")
    candidates = read_manifest(args.candidates)
    labels = {LABEL, "Tomato___healthy"}
    if {row["label"] for row in candidates} != labels or any(
        row["source"] != SOURCE or row["split"] != "quarantine" for row in candidates
    ):
        raise ValueError("Supply both quarantined TLID review classes")
    eligible_hashes = {row["sha256"] for row in candidates if row["label"] == LABEL}
    decisions = {}
    if args.decisions is not None:
        for row in read_manifest(args.decisions):
            sha = row["sha256"]
            if (
                sha in decisions
                or sha not in eligible_hashes
                or row["decision"] not in {"include", "exclude"}
                or not row["reason"].strip()
            ):
                raise ValueError("Use a unique reviewed bacterial-spot hash, decision, and reason")
            decisions[sha] = row

    references = [args.plantwild, args.cds, *args.additional_reference]
    expected_sources = {args.plantwild: "plantwild_v2", args.cds: "field_cds_us"}
    if len({path.resolve() for path in references}) != len(references):
        raise ValueError("Supply distinct protected references")
    missing = [str(path) for path in references if not path.is_file()]
    protected = []
    for path in references:
        if path.is_file():
            rows = read_manifest(path)
            if not rows:
                raise ValueError(f"Empty reference manifest: {path}")
            source = expected_sources.get(path)
            if source is not None and {row["source"] for row in rows} != {source}:
                raise ValueError(f"Expected only {source} fingerprints in {path}")
            if path == args.cds and {row["official_split"] for row in rows} != {"test"}:
                raise ValueError("The CD&S reference must contain only publisher test rows")
            sidecar = path.with_suffix(".provenance.json")
            if sidecar.is_file():
                provenance = json.loads(sidecar.read_text(encoding="utf-8"))
                pinned = provenance.get("manifest_sha256") or provenance.get("external_manifest")
                if pinned and pinned != manifest_digest(path):
                    raise ValueError(f"Reference fingerprint digest differs from provenance: {path}")
            protected.extend(rows)
    selected, counts, exclusions = screen(development, candidates, protected, decisions)
    if missing:
        status = "missing_reference_manifests"
    elif not selected:
        status = "no_eligible_reviewed_images"
    else:
        for row in selected:
            if file_sha256(row["path"]) != row["file_sha256"]:
                raise ValueError(f"Candidate file changed: {row['candidate_id']}")
        status = "ready"
    args.output.mkdir(parents=True)
    audit = {
        "status": status,
        "missing_reference_manifests": missing,
        "input_fingerprints": {
            str(path): manifest_digest(path)
            for path in [base, args.candidates, *references, args.decisions]
            if path is not None and path.is_file()
        },
        "screened_bacterial_spot_records": counts,
        "selected_duplicate_groups": len({row["group"] for row in selected}) if status == "ready" else 0,
        "overlap_screen_exclusions_both_tlid_labels": exclusions,
    }
    (args.output / "preflight.json").write_text(json.dumps(audit, indent=2))
    print(json.dumps(audit, indent=2), flush=True)
    if status != "ready":
        return 2
    if args.preflight_only:
        return 0

    fields = list(development[0])
    additions = []
    for row in selected:
        addition = {key: row.get(key, "") for key in fields}
        addition.update(crop="tomato", split="train", capture_guard=SOURCE)
        additions.append(addition)
    manifest = args.output / "development.csv"
    with manifest.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(development + additions)

    digest = manifest_digest(base)
    original_features = args.baseline / f"dinov2-{digest[:12]}.npy"
    original_report = json.loads((args.baseline / "results.json").read_text())
    if (
        original_report["manifest"] != digest
        or file_sha256(original_features) != original_report["features_sha256"]
    ):
        raise ValueError("Baseline manifest or feature cache changed")
    for path in (original_features, original_features.with_suffix(".json")):
        shutil.copyfile(path, args.output / path.name)
    manifest.with_suffix(".provenance.json").write_text(json.dumps({
        "parent_manifest": str(base.resolve()), "parent_digest": digest,
    }))
    features = extract(manifest, args.output, kind="dinov2", development_only=True)
    source_generalization(
        manifest, features, args.output / "results.json", ["plantdoc"],
        development_only=True, training_addition=(SOURCE, "tomato"),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
