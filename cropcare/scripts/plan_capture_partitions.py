"""Create a data-only joint partition proposal from verified capture discovery."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "cropcare/src"))
from audit_potato_cohort import write_csv
from cropcare.adaptation import save_json
from cropcare.capture_partition import propose_capture_split
from cropcare.cohort_audit import partition_guards
from cropcare.external import file_sha256

from cropcare.data import read_manifest


def main():
    parent = ROOT / "cropcare/artifacts/potato-capture-discovery"
    output = ROOT / "cropcare/artifacts/potato-capture-partition"
    verification = json.loads((parent / "verification.json").read_text())
    if not verification["verified"]:
        raise ValueError("Verify discovery before proposing partitions")
    for name, digest in verification["artifact_hashes"].items():
        if file_sha256(parent / name) != digest:
            raise ValueError("Verified discovery changed")
    inputs = [
        parent / "verification.json",
        parent / "intake/candidates.csv",
        parent / "capture-metadata.csv",
        parent / "partition-guards.csv",
        Path(__file__),
        *[
            ROOT / "cropcare/src/cropcare" / name
            for name in [
                "capture_partition.py",
                "capture_support.py",
                "cohort_audit.py",
            ]
        ],
    ]
    identity = {
        "recipe": "metadata-only-capture-partition-v1",
        "inputs": {str(p): file_sha256(p) for p in inputs},
        "seed": 2026,
        "trials": 10000,
        "validation_fraction": 0.2,
        "minimum_unique": 30,
        "minimum_capture_guards": 2,
    }
    output.mkdir(exist_ok=True)
    protocol = output / "protocol.json"
    if protocol.exists() and json.loads(protocol.read_text()) != identity:
        raise ValueError("Partition identity changed; preserve proposal")
    save_json(identity, protocol)
    rows = read_manifest(parent / "intake/candidates.csv")
    guards = read_manifest(parent / "partition-guards.csv")
    report, proposal = propose_capture_split(rows, guards)
    if proposal:
        assignment = {row["candidate_id"]: row["proposal_role"] for row in proposal}
        _, check = partition_guards(
            rows, read_manifest(parent / "capture-metadata.csv"), assignment
        )
        if check["proposed_split_crossings"]:
            raise ValueError("Proposal crosses capture components")
        if any(row["split"] != "quarantine" for row in rows):
            raise ValueError("Candidate manifest was admitted")
        write_csv(output / "proposed-partitions.csv", proposal)
        report["capture_component_crossings"] = 0
        report["proposal_sha256"] = file_sha256(output / "proposed-partitions.csv")
        report["intake_manifest_unchanged"] = True
    save_json(report, output / "partition-report.json")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
