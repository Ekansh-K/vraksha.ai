"""Bounded RAR header inspection; never extract or classify a photograph."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "cropcare/src"), str(ROOT / "scratch/cropcare/tools")]
import rarfile
from cropcare.adaptation import save_json
from cropcare.external import file_sha256
from cropcare.range_archive import RangeArchive


class HeaderLimit(Exception):
    pass


def main():
    cache = ROOT / "scratch/cropcare/research/next-field-evidence"
    output = cache / "pepper-rar-header-audit.json"
    if output.exists():
        print(json.dumps({"reused": True, "path": str(output)}))
        return
    root_path = ROOT / "scratch/cropcare/research/pepper-fresh/root.json"
    record = next(
        r for r in json.loads(root_path.read_text()) if r["filename"] == "original.rar"
    )
    details = record["content_details"]
    members = []

    def found(info):
        members.append(
            {
                "name": info.filename,
                "size": info.file_size,
                "compressed_size": info.compress_size,
                "crc": info.CRC,
                "directory": info.isdir(),
                "compression": info.compress_type,
            }
        )
        if len(members) >= 128:
            raise HeaderLimit()

    complete = False
    with RangeArchive(
        details["download_url"], details["size"], max_bytes=24 * 1024 * 1024
    ) as remote:
        try:
            with rarfile.RarFile(remote, info_callback=found, errors="strict"):
                complete = True
        except HeaderLimit:
            pass
        except Exception as error:
            save_json(
                {
                    "members_seen": members,
                    "error": f"{type(error).__name__}: {error}",
                    "metadata_bytes_transferred": remote.transferred,
                    "complete": False,
                },
                cache / "pepper-rar-partial-error.json",
            )
            raise
        report = {
            "recipe": "bounded-pepper-rar-header-audit-v1",
            "inputs": {
                str(Path(__file__)): file_sha256(Path(__file__)),
                str(root_path): file_sha256(root_path),
            },
            "source_url": "https://data.mendeley.com/datasets/tg3z7xxkdb/1",
            "published_archive_sha256_not_verified": details["sha256_hash"],
            "rarfile_version": rarfile.__version__,
            "member_budget": 128,
            "complete_archive_inventory": complete,
            "members": members,
            "metadata_bytes_transferred": remote.transferred,
            "image_files_decoded": 0,
            "image_predictions": 0,
            "training_images_admitted": 0,
            "limitation": "Only up to128 sequential member headers. No full archive hash, image contents, label authority, capture identity or image license is verified. Header paths alone cannot establish diagnosis labels or healthy bell-pepper provenance.",
        }
    save_json(report, output)
    print(
        json.dumps(
            {"members": len(members), "complete": complete, "sample": members[:5]}
        )
    )


if __name__ == "__main__":
    main()
