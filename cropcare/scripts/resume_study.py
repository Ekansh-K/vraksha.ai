"""Run the existing study independently of the interactive command session."""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

root = Path(__file__).resolve().parents[2]
status = root / "scratch/cropcare/study-process.json"
started = time.time()


def save(**values):
    temporary = status.with_suffix(".partial.json")
    temporary.write_text(json.dumps({"supervisor_pid": os.getpid(), "started_unix": started,
                                     **values}, indent=2))
    temporary.replace(status)


command = [
    sys.executable, "-u", "-m", "cropcare.cli", "field-study",
    "--manifest", "cropcare/artifacts/disease-training.csv",
    "--initialization", "cropcare/artifacts/representation-dinov2-b6de09f4f9-458a13.pt",
    "--external-manifest", "cropcare/artifacts/plantwild-evaluation.csv",
    "--reserved-manifest", "cropcare/artifacts/cds-reserved.csv",
    "--regression-bundles", "cropcare/artifacts/representation-fusion-b6de09f4f9-85bc3c.pt",
    "--output", "cropcare/artifacts/adaptation-pilot",
    "--epochs", "3", "--batch-size", "8", "--seeds", "42", "43", "44",
]
with subprocess.Popen(command, cwd=root, stdin=subprocess.DEVNULL) as child:
    save(state="running", pid=child.pid)
    result = child.wait()
save(state="exited", pid=child.pid, returncode=result, finished_unix=time.time())
sys.exit(result)
