"""Inspect the actual prospective Git snapshot without committing or uploading it."""

import argparse
import csv
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MAX_FILE_BYTES = 5 * 1024 * 1024
PRIVATE_ROOTS = {
    "scratch",
    "PlantVillage-Dataset",
    "gpu-svm",
    "thundersvm",
    "tomato_svm_project",
    ".vscode",
    ".venv",
}
PRIVATE_SUFFIXES = {
    ".pt",
    ".pth",
    ".npy",
    ".npz",
    ".pkl",
    ".pickle",
    ".joblib",
    ".onnx",
    ".tflite",
    ".zip",
    ".7z",
    ".rar",
    ".eml",
    ".pem",
    ".key",
    ".jpg",
    ".jpeg",
    ".webp",
    ".bmp",
    ".tif",
    ".tiff",
}
# Allow the synthetic leaf guide and generated crop cards by exact hash.
# Dataset photos stay excluded.
REVIEWED_IMAGE_ASSETS = {
    "android/app/src/main/res/drawable-nodpi/leaf_guide.jpg":
        "7fb3fb5c425f868b7c60b89dcdbd7528ffac7873aa7e8bb3ffc86a8c6c550637",
    "android/app/src/main/res/drawable-nodpi/crop_tomato.webp":
        "56668858fbe2efcbb715f87d224b3f086b1b3c4f02f3f86c1f055c03b779c200",
    "android/app/src/main/res/drawable-nodpi/crop_potato.webp":
        "4c466c5a00eb913f0339559d160a306d698e93a96f43c9b13d3ff2fd49e30a42",
    "android/app/src/main/res/drawable-nodpi/crop_maize.webp":
        "74cf55fa248546e6c1f8fa0d366d1b1077fa4166e905cb407c7eb20e3080eb22",
    "android/app/src/main/res/drawable-nodpi/crop_pepper.webp":
        "b8ab257c5a60c9c8e7e97ed4304b02398248000a9f5f0682f185f9382a5f9fd9",
    "android/app/src/main/res/drawable-nodpi/crop_rice.webp":
        "282e5c88e6778ab458a7b6707f3608c71ddf01bba9c8c9669b9d40da9536a2dd",
    "android/app/src/main/res/drawable-nodpi/crop_chilli.webp":
        "4cb2a893393f626d5eae78e97e079bc2beace2f69ddbd46da964f8581db6ec38",
    "android/app/src/main/res/drawable-nodpi/crop_cassava.webp":
        "8e22badd2e7d3c7eb3537684712180df760986abb33dec447a30f382b6110366",
}
SECRETS = [
    re.compile(rb"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b"),
    re.compile(rb"\bgh[pousr]_[A-Za-z0-9]{30,}\b"),
    re.compile(rb"\bsk-(?:proj-)?[A-Za-z0-9_-]{32,}\b"),
    re.compile(rb"\bKGAT_[A-Za-z0-9_-]{20,}\b"),
    re.compile(rb"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
]


def command(*args, env=None):
    return subprocess.check_output(["git", *args], cwd=ROOT, env=env)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=ROOT / "scratch/cleanup/git-readiness.json"
    )
    parser.add_argument(
        "--export",
        type=Path,
        help="Write an isolated copy of the prospective Git files",
    )
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    index = ROOT / ".git/index"
    before = hashlib.sha256(index.read_bytes()).hexdigest()
    # Inspect candidates before even writing their content into Git's local object store.
    names = set(
        command("ls-files", "--cached", "--others", "--exclude-standard", "-z")
        .decode()
        .split("\0")
    ) - {""}
    failures = []
    total = 0
    existing = []
    for name in sorted(names):
        path, relative = ROOT / name, Path(name)
        if not path.exists() and not path.is_symlink():
            continue  # Tracked files removed during cleanup are prospective deletions.
        reasons = []
        if relative.parts[0] in PRIVATE_ROOTS or relative.parts[:2] in {
            ("cropcare", "data"),
            ("cropcare", "artifacts"),
            ("vriksha", "data"),
            ("vriksha", "artifacts"),
        }:
            reasons.append("local data/history/editor path")
        if any(
            part
            in {
                "__pycache__",
                ".pytest_cache",
                ".ruff_cache",
                ".git",
                ".ipynb_checkpoints",
            }
            for part in relative.parts
        ):
            reasons.append("cache or nested repository")
        if path.is_symlink() or not path.is_file():
            reasons.append("symlink, nested repository or non-file")
        asset_hash = REVIEWED_IMAGE_ASSETS.get(relative.as_posix())
        reviewed_asset = (
            asset_hash and path.is_file() and not path.is_symlink() and path.stat().st_size <= MAX_FILE_BYTES
            and hashlib.sha256(path.read_bytes()).hexdigest() == asset_hash
        )
        if (
            path.suffix.lower() in PRIVATE_SUFFIXES and not reviewed_asset
            or path.name.startswith(".env")
            and path.name != ".env.example"
        ):
            reasons.append("model/archive/credential/correspondence file")
        if path.is_file() and not path.is_symlink():
            size = path.stat().st_size
            total += size
            if size > MAX_FILE_BYTES:
                reasons.append("file exceeds the 5 MiB source-review limit")
            else:
                content = path.read_bytes()
                if any(pattern.search(content) for pattern in SECRETS):
                    reasons.append("possible credential material")
                if path.suffix == ".csv":
                    columns = set(
                        next(csv.reader(io.StringIO(content.decode("utf-8"))), [])
                    )
                    if columns & {
                        "path",
                        "sha256",
                        "dhash",
                        "candidate_id",
                        "farmer_id",
                        "message_id",
                        "thread_id",
                    }:
                        reasons.append("per-photo or participant record columns")
                if path.suffix == ".ipynb":
                    notebook = json.loads(content)
                    if any(
                        c.get("outputs") or c.get("execution_count") is not None
                        for c in notebook["cells"]
                        if c["cell_type"] == "code"
                    ):
                        reasons.append("saved notebook outputs or execution counts")
        if reasons:
            failures.append({"path": name, "reasons": reasons})
        existing.append(name)
    if failures:
        report = {"ready": False, "failures": failures, "uploaded": False}
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        raise SystemExit(json.dumps(report, indent=2))
    with tempfile.TemporaryDirectory(
        prefix="git-index-", dir=args.output.parent
    ) as temporary:
        temporary_index = Path(temporary) / "index"
        shutil.copy2(index, temporary_index)
        env = {**os.environ, "GIT_INDEX_FILE": str(temporary_index)}
        command("add", "--all", env=env)
        entries = command("ls-files", "--stage", "-z", env=env).decode().split("\0")
        paths = []
        for entry in entries:
            if not entry:
                continue
            header, name = entry.split("\t", 1)
            mode, _, stage = header.split()
            if mode not in {"100644", "100755"} or stage != "0":
                raise ValueError(
                    "Prospective Git snapshot contains a symlink/submodule/conflict"
                )
            paths.append(name)
        if sorted(paths) != sorted(existing):
            raise ValueError("Git snapshot differs from the reviewed file inventory")
        if args.export:
            destination = args.export.resolve()
            if destination.exists():
                raise ValueError("Use a new snapshot directory; preserve existing work")
            destination.mkdir(parents=True)
            command(
                "checkout-index", "--all", "--prefix=" + str(destination) + "/", env=env
            )
        diff = command("diff", "--cached", "--stat", env=env).decode()
    if hashlib.sha256(index.read_bytes()).hexdigest() != before:
        raise ValueError("The real Git index changed during inspection")
    report = {
        "ready": True,
        "files": len(existing),
        "working_tree_bytes": total,
        "largest_files": sorted(
            [{"path": p, "bytes": (ROOT / p).stat().st_size} for p in existing],
            key=lambda p: p["bytes"],
            reverse=True,
        )[:10],
        "paths": sorted(existing),
        "prospective_diff": diff,
        "real_index_unchanged_by_check": True,
        "uploaded": False,
        "limitations": "Pattern checks detect common credential formats, not every possible secret. This checks current prospective files, not unreachable historical Git objects.",
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            {
                k: report[k]
                for k in [
                    "ready",
                    "files",
                    "working_tree_bytes",
                    "real_index_unchanged_by_check",
                    "uploaded",
                ]
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
