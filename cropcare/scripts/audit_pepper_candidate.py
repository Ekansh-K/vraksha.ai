"""Check a bounded sample of the named healthy-pepper release for overlap."""

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "cropcare/src"))
from cropcare.adaptation import save_json
from cropcare.cohort_audit import capture_metadata
from cropcare.external import file_sha256
from cropcare.field_intake import audit_intake
from cropcare.paced_requests import PacedSession, RequestPacer


def main():
    research = ROOT / "scratch/cropcare/research"
    metadata = ROOT / "cropcare/artifacts/source-release-audit/w9drvtxg9g-v1-files.json"
    rows = json.loads(metadata.read_text())
    selected = sorted(
        rows, key=lambda row: hashlib.sha256(("2026:" + row["id"]).encode()).hexdigest()
    )[:32]
    cache = research / "pepper-w9-sample"
    output = ROOT / "cropcare/artifacts/pepper-source-audit"
    cache.mkdir(exist_ok=True)
    output.mkdir(exist_ok=True)
    page = cache / "publisher-page.html"
    with PacedSession(RequestPacer(0.5)) as session:
        if not page.exists():
            response = session.get(
                "https://data.mendeley.com/datasets/w9drvtxg9g/1", timeout=(20, 40)
            )
            response.raise_for_status()
            page.write_bytes(response.content)
        identity = {
            "recipe": "healthy-pepper-source-sample-v1",
            "code_sha256": file_sha256(__file__),
            "metadata_sha256": file_sha256(metadata),
            "publisher_page_sha256": file_sha256(page),
            "selected_publisher_ids": [row["id"] for row in selected],
        }
        protocol = output / "protocol.json"
        if protocol.exists() and json.loads(protocol.read_text()) != identity:
            raise ValueError("Pepper audit identity changed")
        save_json(identity, protocol)
        images = []
        for row in selected:
            details = row["content_details"]
            if details["size"] > 3 * 1024 * 1024:
                raise ValueError("Oversized candidate image")
            target = cache / (row["id"] + ".jpg")
            if not target.exists():
                response = session.get(details["download_url"], timeout=(20, 40))
                response.raise_for_status()
                target.write_bytes(response.content)
            if file_sha256(target) != details["sha256_hash"]:
                raise ValueError("Publisher image checksum mismatch")
            images.append(
                {
                    "candidate_id": "pepper-w9:" + row["id"],
                    "path": str(target),
                    "source": "candidate_pepper_w9",
                    "source_label": "PepperBell_Healthy",
                    "proposed_label": "Pepper,_bell___healthy",
                    "source_split": "",
                    "is_original": False,
                    "original_id": "",
                    "label_status": "publisher_named",
                    "capture_status": "unverified",
                    "file_sha256": details["sha256_hash"],
                }
            )
    package = cache / "package.json"
    save_json(
        {
            "sources": {
                "candidate_pepper_w9": {
                    "url": "https://data.mendeley.com/datasets/w9drvtxg9g/1",
                    "license": "CC BY 4.0",
                    "license_evidence": "Publisher landing page, DOI10.17632/w9drvtxg9g.1",
                    "label_evidence": "Publisher file folder PepperBell_Healthy and landing page's Healthy class",
                    "capture_evidence": "",
                    "evidence_files": {
                        str(metadata): file_sha256(metadata),
                        str(page): file_sha256(page),
                    },
                }
            },
            "images": images,
        },
        package,
    )
    parent = ROOT / "cropcare/artifacts/potato-cohort-200-capture/protocol.json"
    references = list(json.loads(parent.read_text())["references"])
    intake = audit_intake(package, references[0], references[1:], output / "intake")
    capture = [
        {"candidate_id": row["candidate_id"], **capture_metadata(row["path"])}
        for row in images
    ]
    save_json(capture, output / "capture-metadata.json")
    from PIL import Image, ImageDraw, ImageOps

    sheet = Image.new("RGB", (8 * 180, 4 * 160), "white")
    draw = ImageDraw.Draw(sheet)
    for index, row in enumerate(images):
        with Image.open(row["path"]) as image:
            tile = ImageOps.contain(image.convert("RGB"), (175, 135))
            x, y = index % 8 * 180, index // 8 * 160
            sheet.paste(tile, (x, y))
            draw.text((x + 2, y + 138), f"sample-{index:02d}", fill="black")
    sheet.save(cache / "contact-sheet.jpg")
    report = {
        "images_sampled": len(images),
        "publisher_healthy_files": len(rows),
        "intake": intake,
        "original_timestamps": sum(
            row["timestamp_kind"] == "exif_original" for row in capture
        ),
        "training_images_admitted": 0,
        "decision": "Quarantine. Named healthy class and CC BY4.0 verified. Original per-image capture, natural-scene conditions and plant/farm identity remain unverified; is_original=False encodes unverified status, not a claim all images are augmented.",
    }
    save_json(report, output / "source-audit.json")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
