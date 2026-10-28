"""Audit target-spot numeric annotation evidence and the healthy-pepper source lead."""

import hashlib
import json
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "cropcare/src"))
from cropcare.adaptation import save_json
from cropcare.external import file_sha256
from cropcare.paced_requests import PacedSession, RequestPacer
from cropcare.source_labels import inspect_yolo


def main():
    research = ROOT / "scratch/cropcare/research"
    output = ROOT / "cropcare/artifacts/field-intake/source-followup"
    output.mkdir(exist_ok=True)
    folders = {
        "train": "02f5e6e9-464e-4c35-beb2-a6ba526142e6",
        "valid": "d2169457-9226-4c9c-91d3-b101d206d214",
        "test": "8c84bab5-b6e4-4545-a546-a2fb7f0652af",
    }
    records = []
    metadata_pins = {}
    for split, folder in folders.items():
        path = research / f"bpfd-labels-{folder}.json"
        metadata_pins[str(path)] = file_sha256(path)
        for row in json.loads(path.read_text()):
            records.append((split, row))
    identity = {
        "recipe": "numeric-annotation-evidence-v1",
        "metadata": metadata_pins,
        "classes_by_numeric_id": None,
        "code": {
            str(p): file_sha256(p)
            for p in [
                Path(__file__),
                ROOT / "cropcare/src/cropcare/source_labels.py",
                ROOT / "cropcare/src/cropcare/paced_requests.py",
            ]
        },
    }
    protocol = output / "protocol.json"
    if protocol.exists() and json.loads(protocol.read_text()) != identity:
        raise ValueError("Source annotation audit changed; preserve old run")
    save_json(identity, protocol)
    cache = research / "targetspot-annotation-text"
    cache.mkdir(exist_ok=True)
    pacer = RequestPacer(0.25)

    def one(item):
        split, record = item
        details = record["content_details"]
        target = cache / split / record["filename"]
        target.parent.mkdir(exist_ok=True)
        if target.exists():
            content = target.read_bytes()
        else:
            with PacedSession(pacer) as session:
                response = session.get(details["download_url"], timeout=(20, 40))
                response.raise_for_status()
                content = response.content
            if len(content) > 100000:
                raise ValueError("Unexpected annotation size")
        if hashlib.sha256(content).hexdigest() != details["sha256_hash"]:
            raise ValueError("Publisher annotation checksum mismatch")
        if not target.exists():
            target.write_bytes(content)
        try:
            result = inspect_yolo(content.decode("utf-8"))
            error = None
        except ValueError as problem:
            result = None
            error = str(problem)
        return {
            "publisher_split": split,
            "filename": record["filename"],
            "file_sha256": details["sha256_hash"],
            "annotation": result,
            "error": error,
        }

    start = time.monotonic()
    rows = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        for row in pool.map(one, records):
            rows.append(row)
            if len(rows) % 25 == 0:
                save_json(
                    {
                        "pid": __import__("os").getpid(),
                        "completed": len(rows),
                        "total": len(records),
                        "elapsed_seconds": time.monotonic() - start,
                    },
                    output / "progress.json",
                )
    valid = [row for row in rows if row["annotation"] is not None]
    counts = Counter()
    for row in valid:
        counts.update(row["annotation"]["boxes_by_id"])
    save_json(rows, output / "annotation-inventory.json")
    pepper_path = research / "pepper-greenhouse-paper.xml"
    pepper = BeautifulSoup(pepper_path.read_text(), "xml")
    datasets = []
    for section in pepper.find_all("sec"):
        title = section.find("title", recursive=False)
        if title and title.get_text().strip().lower() in {
            "dataset",
            "data availability statement",
        }:
            datasets.append(section.get_text(" ", strip=True))
    report = {
        "target_spot": {
            "source": "https://data.mendeley.com/datasets/bpfd9cns5g/2",
            "files_checked": len(rows),
            "publisher_split_counts": dict(
                Counter(row["publisher_split"] for row in rows)
            ),
            "valid_numeric_annotations": len(valid),
            "invalid_annotations": len(rows) - len(valid),
            "empty_annotations": sum(
                row["annotation"]["empty_annotation"] for row in valid
            ),
            "multiple_class_images": sum(
                row["annotation"]["multiple_class_image"] for row in valid
            ),
            "box_counts_by_unmapped_id": dict(counts),
            "numeric_to_disease_mapping_verified": False,
            "training_images_admitted": 0,
            "blocker": "Need publisher release data.yaml or author-confirmed class IDs; independent repository display lists and paper row order do not establish the numeric mapping. Multi-class scenes also need an explicit target-label policy. No data image was imported or publisher test image opened.",
        },
        "healthy_bell_pepper": {
            "paper_evidence_sha256": file_sha256(pepper_path),
            "paper_url": "https://pmc.ncbi.nlm.nih.gov/articles/PMC13415763/",
            "primary_source_findings": {
                "uses_public_datasets_and_Google_Bing_images": any(
                    "Google" in text and "Bing" in text for text in datasets
                ),
                "availability_is_author_request": any(
                    "made available by the authors" in text for text in datasets
                ),
                "recorded_healthy_pepper_images_in_paper": 1309,
            },
            "decision": "Not a verified original-capture pepper dataset. No public raw archive linked; author-request availability does not establish dataset-image licensing. No images admitted and no message sent.",
        },
        "teacher_and_training_unchanged": True,
        "annotation_inventory_sha256": file_sha256(
            output / "annotation-inventory.json"
        ),
    }
    save_json(report, output / "source-status.json")
    save_json(
        {
            "state": "complete",
            "completed": len(rows),
            "total": len(records),
            "elapsed_seconds": time.monotonic() - start,
        },
        output / "progress.json",
    )
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
