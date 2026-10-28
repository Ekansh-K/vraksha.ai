"""Freeze the reviewed potato manifest and preserve every original parent row."""

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "cropcare/src"))
from audit_potato_cohort import write_csv
from cropcare.adaptation import save_json
from cropcare.admission import research_admission
from cropcare.catalog import CATALOG
from cropcare.external import file_sha256
from cropcare.training import partition

from cropcare.data import check_manifest, manifest_digest, read_manifest


def main():
    output = ROOT / "cropcare/artifacts/potato-admission"
    discovery = ROOT / "cropcare/artifacts/potato-capture-discovery"
    proposal = (
        ROOT / "cropcare/artifacts/potato-capture-partition/proposed-partitions.csv"
    )
    parent_path = ROOT / "cropcare/artifacts/disease-training.csv"
    package = ROOT / "scratch/cropcare/research/potato-capture-discovery/package.json"
    parent, candidates = (
        read_manifest(parent_path),
        read_manifest(discovery / "intake/candidates.csv"),
    )
    review = json.loads((output / "visual-decisions.json").read_text())
    if (
        not review["all_807_distinct_cases_viewed_in_montages"]
        or review["model_predictions_seen"]
        or file_sha256(output / "review-inventory.json") != review["inventory_sha256"]
    ):
        raise ValueError("Complete and freeze the prediction-blind review")
    for path, digest in json.loads((output / "review-protocol.json").read_text())[
        "inputs"
    ].items():
        if file_sha256(path) != digest:
            raise ValueError("Review input changed")
    verification = json.loads((discovery / "verification.json").read_text())
    for name, digest in verification["artifact_hashes"].items():
        if file_sha256(discovery / name) != digest:
            raise ValueError("Verified candidate input changed")
    contents = json.loads(package.read_text())
    for source in contents["sources"].values():
        if not source.get("pathology_evidence"):
            raise ValueError(
                "Publisher pathology evidence is required for research labels"
            )
        for path, digest in source["evidence_files"].items():
            if file_sha256(path) != digest:
                raise ValueError("Publisher evidence changed")
    for row in candidates:
        if file_sha256(row["path"]) != row["file_sha256"]:
            raise ValueError("Reviewed candidate image changed")
    pins = [
        Path(__file__),
        parent_path,
        proposal,
        package,
        discovery / "intake/candidates.csv",
        output / "review-protocol.json",
        output / "visual-decisions.json",
        ROOT / "cropcare/src/cropcare/admission.py",
    ]
    identity = {
        "recipe": "publisher-labelled-research-potato-admission-v1",
        "inputs": {str(p): file_sha256(p) for p in pins},
        "scope": "Research training/development only, publisher-reported pathology labels with one AI QC pass. No verified farm independence or independent local diagnosis.",
    }
    protocol = output / "admission-protocol.json"
    if protocol.exists() and json.loads(protocol.read_text()) != identity:
        raise ValueError("Admission identity changed")
    save_json(identity, protocol)
    rows, index = research_admission(
        parent, candidates, read_manifest(proposal), review["decisions"]
    )
    target = output / "research-training.csv"
    write_csv(target, rows)
    write_csv(output / "admission-index.csv", index)
    check_manifest(target)
    if read_manifest(target)[: len(parent)] != parent:
        raise ValueError("Parent rows changed")
    support = {}
    for split in ["train", "val"]:
        selected = partition(rows, split, {"irish_potato"})
        counts = Counter(rows[i]["label"] for i in selected)
        if any(
            counts[label] < 30 for label in CATALOG if label.startswith("Potato___")
        ):
            raise ValueError(
                "Reviewed cohort lacks 30 duplicate groups per condition and side"
            )
        support[split] = dict(counts)
    guards = defaultdict(set)
    for row in index:
        if row["split"] in {"train", "val"}:
            guards[row["capture_guard"]].add(row["split"])
    if any(len(roles) != 1 for roles in guards.values()):
        raise ValueError("Capture partition crossing")
    report = {
        "parent_rows_unchanged": len(parent),
        "candidate_rows": len(candidates),
        "candidate_roles": dict(Counter(row["split"] for row in index)),
        "distinct_training_and_validation_duplicate_groups": support,
        "capture_partition_crossings": 0,
        "manifest_sha256": manifest_digest(target),
        "review_sha256": file_sha256(output / "visual-decisions.json"),
        "labels_changed": 0,
        "independent_pathology_review": False,
        "farm_identity_verified": False,
        "research_only": True,
        "deployment_model_promoted": False,
    }
    save_json(report, output / "admission.json")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
