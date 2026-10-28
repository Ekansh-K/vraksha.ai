"""Audit 12 deterministic images per class from pinned public potato archives."""

import json
import sys
import zipfile
import zlib
from pathlib import Path, PurePosixPath

import numpy as np
from PIL import Image, ImageDraw, ImageOps

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "cropcare/src"))
from cropcare.adaptation import save_json
from cropcare.external import file_sha256
from cropcare.field_intake import audit_intake
from cropcare.range_archive import RangeArchive

PINS = {
    "earlyblt.zip": (
        2002133904,
        "md5:b548e41ecf600700d75ec51ac5bdd293",
        "earlyblt",
        "Potato___Early_blight",
        17772,
    ),
    "lateblt.zip": (
        2439344884,
        "md5:59f0e1dbe4a223bc7921e1766edd4f23",
        "lateblt",
        "Potato___Late_blight",
        20499,
    ),
    "healthy.zip": (
        2725288552,
        "md5:06d7c7f1c0ef778bb8dd0dd4786ef57f",
        "healthy",
        "Potato___healthy",
        20438,
    ),
}


def main():
    research = ROOT / "scratch/cropcare/research"
    metadata_path = research / "irish-zenodo.json"
    metadata = json.loads(metadata_path.read_text())
    assert (
        metadata["id"] == 8286529
        and metadata["metadata"]["license"]["id"] == "cc-by-4.0"
    )
    output = research / "irish-potato-sample"
    output.mkdir(exist_ok=True)
    images, receipts = [], {}
    rng = np.random.default_rng(2026)
    for file in sorted(metadata["files"], key=lambda f: f["key"]):
        size, checksum, folder, label, count = PINS[file["key"]]
        assert (file["size"], file["checksum"]) == (size, checksum)
        with RangeArchive(
            file["links"]["self"], size, max_bytes=16 * 1024 * 1024
        ) as stream:
            with zipfile.ZipFile(stream) as zipped:
                members = []
                for item in zipped.infolist():
                    path = PurePosixPath(item.filename)
                    if path.is_absolute() or ".." in path.parts:
                        raise ValueError("Unsafe remote archive member")
                    if (
                        len(path.parts) == 2
                        and path.parts[0] == folder
                        and path.suffix.lower() in {".jpg", ".jpeg", ".png"}
                    ):
                        if item.file_size > 3 * 1024 * 1024:
                            raise ValueError("Unexpected per-image size")
                        members.append(item)
                assert len(members) == count
                members.sort(key=lambda x: x.filename)
                inventory = [
                    {
                        "name": item.filename,
                        "bytes": item.file_size,
                        "compressed_bytes": item.compress_size,
                        "crc32": item.CRC,
                    }
                    for item in members
                ]
                inventory_path = output / f"{folder}-inventory.json"
                if inventory_path.exists():
                    assert json.loads(inventory_path.read_text()) == inventory
                else:
                    save_json(inventory, inventory_path)
                for j in sorted(rng.choice(len(members), 12, replace=False)):
                    item = members[int(j)]
                    target = output / item.filename
                    target.parent.mkdir(exist_ok=True)
                    content = (
                        target.read_bytes() if target.exists() else zipped.read(item)
                    )
                    assert (
                        len(content) == item.file_size
                        and zlib.crc32(content) == item.CRC
                    )
                    if not target.exists():
                        target.write_bytes(content)
                    images.append(
                        {
                            "candidate_id": "irish:" + item.filename,
                            "path": str(target),
                            "source": "candidate_irish_potato",
                            "source_label": folder,
                            "proposed_label": label,
                            "source_split": "",
                            "is_original": True,
                            "original_id": "",
                            "label_status": "publisher_named",
                            "capture_status": "natural_scene",
                            "file_sha256": file_sha256(target),
                        }
                    )
            receipts[file["key"]] = {
                "published_archive_md5": checksum,
                "full_archive_hash_verified": False,
                "published_bytes": size,
                "sample_members_crc_verified": 12,
                "bytes_transferred_this_invocation": stream.transferred,
                "range_requests": stream.requests,
            }
        print(
            json.dumps(
                {
                    "archive": file["key"],
                    "sampled": 12,
                    "bytes_transferred": stream.transferred,
                }
            ),
            flush=True,
        )
    package = output / "package.json"
    sources = {
        "candidate_irish_potato": {
            "url": "https://zenodo.org/records/8286529",
            "license": "CC BY 4.0",
            "license_evidence": "Zenodo record metadata.license cc-by-4.0",
            "label_evidence": "Original collector maps earlyblt.zip and lateblt.zip to early and late blight; healthy.zip healthy. No broader fungi/bacteria categories used.",
            "capture_evidence": "Original collector states smallholder farms, Mbeya Tanzania, 2022-11-22 through 2023-04-08, Samsung Galaxy A03 Core and ODK.",
            "evidence_files": {
                str(metadata_path): file_sha256(metadata_path),
                **{
                    str(output / f"{x}-inventory.json"): file_sha256(
                        output / f"{x}-inventory.json"
                    )
                    for x in ["earlyblt", "lateblt", "healthy"]
                },
            },
            "limitations": [
                "Sample only; full archives not downloaded or cryptographically verified.",
                "Publisher labels are not independent local pathology confirmation.",
                "No per-image farm, plant or session IDs in the three image ZIP inventories.",
                "Do not split nearby frames at random and claim farm independence.",
                "Does not establish northern India reliability.",
            ],
        }
    }
    contents = {"sources": sources, "images": images}
    if package.exists():
        assert json.loads(package.read_text()) == contents
    else:
        save_json(contents, package)
    save_json(receipts, output / "transfer-receipts.json")
    report = audit_intake(
        package,
        ROOT / "cropcare/artifacts/tomato-training.csv",
        [
            ROOT / "cropcare/artifacts/plantwild-evaluation.csv",
            ROOT / "cropcare/artifacts/cds-reserved.csv",
        ],
        ROOT / "cropcare/artifacts/field-intake-irish",
    )
    sheet = Image.new("RGB", (6 * 180, 6 * 170), "white")
    draw = ImageDraw.Draw(sheet)
    for j, entry in enumerate(images):
        photo = ImageOps.exif_transpose(Image.open(entry["path"])).convert("RGB")
        photo.thumbnail((174, 140))
        x, y = j % 6 * 180, j // 6 * 170
        sheet.paste(photo, (x, y + 26))
        draw.text((x + 2, y + 2), Path(entry["path"]).stem, fill="black")
    sheet.save(output / "sample-sheet.jpg")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
