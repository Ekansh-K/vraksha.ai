"""Reproduce capture-support bounds without fitting or changing a cohort split."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "cropcare/src"))
from cropcare.adaptation import save_json
from cropcare.capture_support import audit_split_support
from cropcare.external import file_sha256

from cropcare.data import manifest_digest, read_manifest


def main():
    cohort = ROOT / "cropcare/artifacts/potato-cohort-200-capture"
    output = ROOT / "cropcare/artifacts/potato-cohort-200-support"
    verification = json.loads((cohort / "verification.json").read_text())
    protocol = json.loads((cohort / "protocol.json").read_text())
    if verification["state"] != "complete":
        raise ValueError("Complete the real-image verification first")
    for name, digest in verification["artifacts_sha256"].items():
        if file_sha256(cohort / name) != digest:
            raise ValueError("Verified cohort artifact changed")
    for path, digest in protocol["references"].items():
        if manifest_digest(path) != digest:
            raise ValueError("Reference manifest changed")
    inputs = [
        cohort / "verification.json",
        cohort / "protocol.json",
        cohort / "intake/candidates.csv",
        cohort / "partition-guards.csv",
        Path(__file__).resolve(),
        ROOT / "cropcare/src/cropcare/capture_support.py",
    ]
    identity = {
        "recipe": "capture-support-bounds-v1",
        "inputs": {str(path): file_sha256(path) for path in inputs},
        "minimum_unique": 30,
        "minimum_groups": 2,
    }
    output.mkdir(parents=True, exist_ok=True)
    target = output / "protocol.json"
    if target.exists() and json.loads(target.read_text()) != identity:
        raise ValueError("Support audit identity changed; use a new output")
    save_json(identity, target)
    report = audit_split_support(
        read_manifest(cohort / "intake/candidates.csv"),
        read_manifest(cohort / "partition-guards.csv"),
        minimum_unique=30,
        minimum_groups=2,
    )
    save_json(report, output / "support-audit.json")
    print(json.dumps({k: v for k, v in report.items() if k != "groups"}, indent=2))


if __name__ == "__main__":
    main()
