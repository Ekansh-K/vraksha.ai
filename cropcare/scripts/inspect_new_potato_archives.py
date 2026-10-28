"""Download two bounded publisher archives, verify hashes, inventory without scores."""

import json
import sys
import zipfile
from collections import Counter
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "cropcare/src"), str(ROOT / "scratch/cropcare/tools")]
import rarfile
from cropcare.adaptation import save_json
from cropcare.external import file_sha256
from cropcare.paced_requests import PacedSession, RequestPacer


def main():
    cache = ROOT / "scratch/cropcare/research"
    output = ROOT / "cropcare/artifacts/original-potato-intake"
    output.mkdir(exist_ok=True)
    sources = {}
    for name, version, limit in [
        ("holeta-potato", 2, 8 * 1024**2),
        ("bari-potato", 1, 40 * 1024**2),
    ]:
        directory = cache / name
        metadata = directory / "dataset.json"
        data = json.loads(metadata.read_text())
        if data["version"] != version or len(data["files"]) != 1:
            raise ValueError("Publisher version or archive identity changed")
        record = data["files"][0]
        details = record["content_details"]
        if details["size"] > limit:
            raise ValueError("Archive exceeds transfer budget")
        path = directory / ("release.rar" if name == "holeta-potato" else "release.zip")
        if not path.exists():
            partial = path.with_suffix(".partial")
            total = 0
            with (
                PacedSession(RequestPacer(0.5)) as session,
                session.get(
                    details["download_url"], stream=True, timeout=(20, 40)
                ) as response,
            ):
                response.raise_for_status()
                with partial.open("wb") as target:
                    for chunk in response.iter_content(128 * 1024):
                        total += len(chunk)
                        if total > details["size"]:
                            raise ValueError("Publisher sent more bytes than declared")
                        target.write(chunk)
            if (
                total != details["size"]
                or file_sha256(partial) != details["sha256_hash"]
            ):
                raise ValueError("Publisher archive checksum/length mismatch")
            partial.replace(path)
        if (
            path.stat().st_size != details["size"]
            or file_sha256(path) != details["sha256_hash"]
        ):
            raise ValueError("Cached archive changed")
        archive = (
            rarfile.RarFile(path) if path.suffix == ".rar" else zipfile.ZipFile(path)
        )
        rows = []
        with archive:
            infos = archive.infolist()
            if len(infos) > 10000:
                raise ValueError("Archive inventory exceeds bound")
            for info in infos:
                name_in_archive = PurePosixPath(info.filename)
                if name_in_archive.is_absolute() or ".." in name_in_archive.parts:
                    raise ValueError("Unsafe archive member")
                rows.append(
                    {
                        "name": info.filename,
                        "size": info.file_size,
                        "crc32": info.CRC,
                        "is_directory": info.is_dir(),
                    }
                )
        sources[name] = {
            "version": version,
            "publisher_file": record["filename"],
            "metadata_sha256": file_sha256(metadata),
            "archive_sha256": file_sha256(path),
            "archive_bytes": path.stat().st_size,
            "complete_inventory": True,
            "entries": len(rows),
            "suffix_counts": dict(
                Counter(PurePosixPath(r["name"]).suffix.lower() for r in rows)
            ),
            "folder_counts": dict(
                Counter(
                    str(PurePosixPath(r["name"]).parent)
                    for r in rows
                    if not r["is_directory"]
                )
            ),
        }
        save_json(rows, directory / "inventory.json")
        print(json.dumps({"source": name, **sources[name]}), flush=True)
    save_json(
        {
            "recipe": "two-original-potato-archive-inventory-v1",
            "script_sha256": file_sha256(Path(__file__)),
            "sources": sources,
            "images_scored": 0,
            "training_admissions": 0,
        },
        output / "archive-inventory-current.json",
    )


if __name__ == "__main__":
    main()
