"""Run the pinned local replay comparison, with old-data controls first."""

import fcntl
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "vriksha/src"))

from vriksha.adaptation import save_json
from vriksha.data import manifest_digest, read_manifest
from vriksha.external import file_sha256
from vriksha.replay import replay_report


def main():
    folder = ROOT / "cropcare/artifacts/fixed-replay-scaled"
    folder.mkdir(parents=True, exist_ok=True)
    lock = (folder / "campaign.lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit("Preserving the active fixed-replay supervisor") from None
    artifacts = ROOT / "cropcare/artifacts"
    teacher = artifacts / "adaptation-pilot/confirmation/adapt-dino-9c84e9d6d28c.pt"
    features = artifacts / "balance-pilot/adapted/fixed-features-03546b691515a380.npy"
    manifest, parent = (
        artifacts / "tomato-training.csv",
        artifacts / "disease-training.csv",
    )
    identity = {
        "recipe": "fixed-update-coverage-controls-v2",
        "seed": 42,
        "max_updates": 240,
        "eval_every": 60,
        "batch_size": 4,
        "accumulation": 8,
        "blocks": 1,
        "resolution": 336,
        "views": "full_leaf",
        "profile": "resolution",
        "caps": {"reduced": 100, "complete": 500},
        "additional_weight": 0.25,
        "teacher_sha256": file_sha256(teacher),
        "feature_sha256": file_sha256(features),
        "manifest": manifest_digest(manifest),
        "parent": manifest_digest(parent),
        "code": {
            name: file_sha256(ROOT / "vriksha/src/vriksha" / name)
            for name in [
                "adaptation.py",
                "replay.py",
                "models.py",
                "balancing.py",
                "representation.py",
                "augmentation.py",
            ]
        },
        "supervisor_sha256": file_sha256(__file__),
        "protected": {
            name: manifest_digest(artifacts / name)
            for name in ["plantwild-evaluation.csv", "cds-reserved.csv"]
        },
        "branch_rule": "Run both old-only controls. If complete replay has no nonzero eligible checkpoint, repeat both controls at 0.1x learning rates. Run mixed arms only at a rate with a stable complete-replay control. Otherwise stop and inspect.",
    }
    if "--dry-run" in sys.argv:
        print(json.dumps(identity, indent=2))
        return
    path = folder / "campaign.json"
    previous = json.loads(path.read_text()) if path.exists() else {}
    if previous and previous["identity"] != identity:
        raise SystemExit("Campaign inputs or code changed; use an explicitly new study")
    if previous.get("state") == "complete":
        print("Campaign already complete")
        return
    for name, record in previous.get("runs", {}).items():
        if record.get("state") == "running":
            proc = Path(f"/proc/{record['pid']}/cmdline")
            try:
                arguments = proc.read_bytes().decode().split("\0")
            except FileNotFoundError:
                arguments = []
            if {"vriksha.cli", "cropcare.cli"}.intersection(arguments) and str(folder / name) in arguments:
                raise SystemExit(f"Preserving active child {record['pid']}")
    status = {
        "identity": identity,
        "state": "running",
        "supervisor_pid": os.getpid(),
        "started_unix": previous.get("started_unix", time.time()),
        "runs": previous.get("runs", {}),
        "candidate_promoted": False,
        "external_evaluated": False,
    }

    def save():
        status["updated_unix"] = time.time()
        save_json(status, path)

    def unchanged():
        assert file_sha256(teacher) == identity["teacher_sha256"], "Teacher changed"
        assert manifest_digest(manifest) == identity["manifest"], "Manifest changed"
        assert manifest_digest(parent) == identity["parent"], "Parent changed"
        for name, digest in identity["protected"].items():
            assert manifest_digest(artifacts / name) == digest, (
                "Protected cohort changed"
            )
        for name, digest in identity["code"].items():
            assert file_sha256(ROOT / "vriksha/src/vriksha" / name) == digest, (
                "Pinned trainer code changed"
            )

    def run(name, cap, alpha, rate, control=None):
        unchanged()
        directory = folder / name
        if status["runs"].get(name, {}).get("state") == "complete":
            report_path = directory / "checkpoint-report.json"
            return json.loads(report_path.read_text())
        command = [
            sys.executable,
            "-u",
            "-m",
            "vriksha.cli",
            "adapt-dino",
            "--manifest",
            str(manifest),
            "--parent-manifest",
            str(parent),
            "--initialization",
            str(teacher),
            "--output",
            str(directory),
            "--head-initialization",
            "retain",
            "--blocks",
            "1",
            "--resolution",
            "336",
            "--views",
            "full_leaf",
            "--profile",
            "resolution",
            "--new-data-weight",
            str(alpha),
            "--features",
            str(features),
            "--max-updates",
            "240",
            "--eval-every",
            "60",
            "--batch-size",
            "4",
            "--accumulation",
            "8",
            "--max-per-class",
            str(cap),
            "--seed",
            "42",
            "--encoder-lr",
            str(1e-5 * rate),
            "--head-lr",
            str(1e-4 * rate),
        ]
        with (ROOT / "scratch/cropcare" / f"fixed-{name}.log").open("a") as log:
            child = subprocess.Popen(
                command, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=log
            )
            record = {
                "state": "running",
                "pid": child.pid,
                "started_unix": time.time(),
                "command": command,
            }
            status["current_run"], status["runs"][name] = name, record
            save()
            code = child.wait()
            record.update(returncode=code, training_finished_unix=time.time())
            if code:
                record["state"] = "failed"
                raise RuntimeError(
                    f"{name} exited {code}; inspect its log before resuming"
                )
            progress = json.loads((directory / "progress.json").read_text())
            bundle = progress["bundle"]
            record.update(state="verifying", bundle=bundle)
            save()
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "vriksha.cli",
                    "verify-export",
                    "--manifest",
                    str(manifest),
                    "--bundle",
                    bundle,
                    "--output",
                    str(directory / "export-verification.json"),
                ],
                cwd=ROOT,
                stdout=log,
                stderr=log,
                check=True,
            )
            verification = json.loads(
                (directory / "export-verification.json").read_text()
            )
            if not verification["pass"]:
                raise RuntimeError("Selected export parity failed")
            report = replay_report(
                manifest, parent, bundle, directory / "checkpoint-report.json", control
            )
            coverage = json.loads((directory / "replay-coverage.json").read_text())
            pool = json.loads((directory / "replay-pool.json").read_text())
            training_rows = read_manifest(manifest)
            if any(
                training_rows[i]["split"] != "train" for i in pool["training_indices"]
            ):
                raise RuntimeError("Non-training row entered replay")
            if (
                coverage["optimizer_updates"] != 240
                or coverage["seen_groups"] != coverage["available_groups"]
            ):
                raise RuntimeError("Update budget or full first-cycle coverage failed")
            unchanged()
            record.update(
                state="complete",
                finished_unix=time.time(),
                best_update=report["selected_update"],
                eligible_updates=report["eligible_updates"],
                coverage=coverage["seen_groups"],
                export=verification,
                bundle_sha256=file_sha256(bundle),
                report_sha256=file_sha256(directory / "checkpoint-report.json"),
            )
            save()
            return report

    save()
    try:
        rate, prefix = 1.0, "standard"
        run("standard-reduced-old", 100, 0.0, rate)
        full = run("standard-complete-old", 500, 0.0, rate)
        if not full["eligible_updates"]:
            rate, prefix = 0.1, "low-rate"
            run("low-rate-reduced-old", 100, 0.0, rate)
            full = run("low-rate-complete-old", 500, 0.0, rate)
        if full["eligible_updates"]:
            for name, cap in [("reduced", 100), ("complete", 500)]:
                run(
                    f"{prefix}-{name}-mixed",
                    cap,
                    0.25,
                    rate,
                    folder / f"{prefix}-{name}-old",
                )
            status["conclusion"] = (
                "Matched mixed-data arms complete; interpret paired development changes before any confirmation or external evaluation"
            )
        else:
            status["conclusion"] = (
                "No nonzero stable complete-replay checkpoint at either rate; mixed-data arms deferred pending diagnosis"
            )
        status.update(state="complete", finished_unix=time.time())
    except Exception as error:
        status.update(state="failed", error=str(error), finished_unix=time.time())
        save()
        raise
    save()


if __name__ == "__main__":
    main()
