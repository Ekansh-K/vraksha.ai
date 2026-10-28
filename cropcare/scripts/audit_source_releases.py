"""Inspect publisher file trees for missing label maps without opening images."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "cropcare/src"))
from cropcare.adaptation import save_json
from cropcare.external import file_sha256
from cropcare.paced_requests import PacedSession, RequestPacer


def main():
    cache = ROOT / "scratch/cropcare/research/publisher-release-trees"
    cache.mkdir(exist_ok=True)
    output = ROOT / "cropcare/artifacts/source-release-audit"
    output.mkdir(exist_ok=True)
    receipts = []
    with PacedSession(RequestPacer(0.4)) as session:
        session.headers["Accept"] = "application/vnd.mendeley-public-dataset.1+json"

        def get(url, name):
            path = cache / name
            if not path.exists():
                response = session.get(url, timeout=(20, 40))
                response.raise_for_status()
                if len(response.content) > 3 * 1024 * 1024:
                    raise ValueError("Oversized publisher metadata page")
                data = response.json()
                if not isinstance(data, list):
                    raise ValueError("Unexpected publisher file listing")
                save_json(data, path)
            data = json.loads(path.read_text())
            receipts.append(
                {"url": url, "path": str(path), "sha256": file_sha256(path)}
            )
            return data

        results = []
        for dataset, version in [
            ("bpfd9cns5g", 1),
            ("bpfd9cns5g", 2),
            ("w9drvtxg9g", 1),
        ]:
            base = f"https://data.mendeley.com/public-api/datasets/{dataset}"
            folders = get(
                f"{base}/folders/{version}", f"{dataset}-v{version}-folders.json"
            )
            # Tomato needs every folder to establish whether a class-map file exists.
            # Pepper only needs its explicit healthy branch and enclosing folders.
            selected = (
                folders
                if dataset == "bpfd9cns5g"
                else [
                    row
                    for row in folders
                    if row["name"] in {"PepperBell_Healthy", "PEPPER BELL DATASET"}
                ]
            )
            records = []
            for folder in ["root", *[row["id"] for row in selected]]:
                for page in range(20):
                    url = f"{base}/files?folder_id={folder}&version={version}&$start={1000 * page}&$limit=1000"
                    files = get(url, f"{dataset}-v{version}-{folder}-page{page}.json")
                    records.extend(files)
                    if len(files) < 1000:
                        break
                else:
                    raise ValueError("Publisher listing exceeds bounded page budget")
            names = [row["filename"] for row in records]
            maps = [
                row
                for row in records
                if Path(row["filename"]).suffix.lower()
                in {".yaml", ".yml", ".json", ".names", ".csv"}
                or Path(row["filename"]).name.lower()
                in {"classes.txt", "obj.names", "readme.txt", "readme.md"}
            ]
            snapshots = []
            for record in maps:
                details = record["content_details"]
                if details["size"] > 1024 * 1024:
                    continue
                path = (
                    cache
                    / f"{dataset}-v{version}-{record['id']}-{Path(record['filename']).name}"
                )
                if not path.exists():
                    response = session.get(details["download_url"], timeout=(20, 40))
                    response.raise_for_status()
                    path.write_bytes(response.content)
                if file_sha256(path) != details["sha256_hash"]:
                    raise ValueError("Publisher document checksum differs")
                snapshots.append(
                    {
                        "filename": record["filename"],
                        "path": str(path),
                        "sha256": file_sha256(path),
                    }
                )
            save_json(records, output / f"{dataset}-v{version}-files.json")
            results.append(
                {
                    "dataset": dataset,
                    "version": version,
                    "folders_checked": len(selected) + 1,
                    "file_records": len(records),
                    "class_map_or_document_candidates": snapshots,
                    "numeric_to_disease_mapping_verified": False,
                    "image_files_opened": 0,
                    "note": "Publisher descriptions list disease names but do not explicitly map annotation IDs. File candidates require content verification and release matching before any mapping is accepted."
                    if dataset == "bpfd9cns5g"
                    else "Explicit healthy folder exists. Original capture conditions, plant identity and independence are not established by the name.",
                }
            )
    identity = {
        "recipe": "publisher-label-document-search-v1",
        "code_sha256": file_sha256(__file__),
        "snapshots": receipts,
    }
    protocol = output / "protocol.json"
    if protocol.exists() and json.loads(protocol.read_text()) != identity:
        raise ValueError("Publisher search inputs changed; preserve old report")
    save_json(identity, protocol)
    save_json(
        {"releases": results, "training_images_admitted": 0},
        output / "release-audit.json",
    )
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
