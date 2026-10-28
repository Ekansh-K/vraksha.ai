"""Prepare a prediction-blind visual and integrity review of candidate photos."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "cropcare/src"))
from cropcare.adaptation import save_json
from cropcare.external import file_sha256
from cropcare.models import quality_issue

from cropcare.data import image_hashes, read_manifest


def main():
    parent = ROOT / "cropcare/artifacts/potato-capture-discovery"
    partition = ROOT / "cropcare/artifacts/potato-capture-partition"
    output = ROOT / "cropcare/artifacts/potato-admission"
    sheets = ROOT / "scratch/cropcare/potato-admission-review"
    output.mkdir(exist_ok=True)
    sheets.mkdir(exist_ok=True)
    paths = [
        parent / "intake/candidates.csv",
        parent / "capture-metadata.csv",
        parent / "partition-guards.csv",
        partition / "proposed-partitions.csv",
        Path(__file__),
        ROOT / "cropcare/src/cropcare/models.py",
        ROOT / "cropcare/src/cropcare/data.py",
    ]
    identity = {
        "recipe": "prediction-blind-potato-review-v1",
        "inputs": {str(p): file_sha256(p) for p in paths},
        "review_basis": "Single AI visual QC plus published pathologist-validated source labels. No independent pathology or farm identity is claimed. No model predictions are viewed before freezing decisions.",
        "maximum_cross_guard_dhash_review_distance": 8,
    }
    protocol = output / "review-protocol.json"
    if protocol.exists() and json.loads(protocol.read_text()) != identity:
        raise ValueError("Review identity changed")
    save_json(identity, protocol)
    rows = read_manifest(parent / "intake/candidates.csv")
    roles = {
        row["candidate_id"]: row
        for row in read_manifest(partition / "proposed-partitions.csv")
    }
    by_hash = {}
    for row in sorted(rows, key=lambda row: row["candidate_id"]):
        by_hash.setdefault(row["sha256"], row)
    representatives = sorted(
        by_hash.values(),
        key=lambda row: hashlib.sha256(("2026:" + row["sha256"]).encode()).hexdigest(),
    )
    inventory = []
    for i, row in enumerate(representatives):
        if (
            file_sha256(row["path"]) != row["file_sha256"]
            or image_hashes(row["path"])[0] != row["sha256"]
        ):
            raise ValueError("Candidate bytes or fingerprint changed")
        with Image.open(row["path"]) as original:
            image = ImageOps.exif_transpose(original).convert("RGB")
            issue = quality_issue(image)
            if min(image.size) < 100:
                issue = "Image below existing inference minimum dimensions"
            gray = np.asarray(image.convert("L").resize((224, 224)), dtype=np.float32)
            inventory.append(
                {
                    "review_id": f"p{i:04d}",
                    "candidate_id": row["candidate_id"],
                    "sha256": row["sha256"],
                    "file_sha256": row["file_sha256"],
                    "width": image.width,
                    "height": image.height,
                    "brightness": float(gray.mean()),
                    "contrast": float(gray.std()),
                    "existing_quality_issue": issue,
                    "review_status": "pending",
                    "path": row["path"],
                }
            )
    save_json(inventory, output / "review-inventory.json")
    for start in range(0, len(inventory), 64):
        sheet = Image.new("RGB", (8 * 180, 8 * 180), "white")
        draw = ImageDraw.Draw(sheet)
        for j, row in enumerate(inventory[start : start + 64]):
            with Image.open(row["path"]) as original:
                tile = ImageOps.contain(
                    ImageOps.exif_transpose(original).convert("RGB"), (176, 155)
                )
                x, y = j % 8 * 180, j // 8 * 180
                sheet.paste(tile, (x, y))
                draw.text((x + 2, y + 158), row["review_id"], fill="black")
        sheet.save(sheets / f"page-{start // 64:02d}.jpg", quality=92)
    pairs = []
    for i, a in enumerate(representatives):
        for b in representatives[i + 1 :]:
            if (
                roles[a["candidate_id"]]["partition_guard"]
                == roles[b["candidate_id"]]["partition_guard"]
            ):
                continue
            distance = (int(a["dhash"], 16) ^ int(b["dhash"], 16)).bit_count()
            if distance <= 8:
                pairs.append(
                    {
                        "a": a["candidate_id"],
                        "b": b["candidate_id"],
                        "distance": distance,
                        "cross_proposed_roles": roles[a["candidate_id"]][
                            "proposal_role"
                        ]
                        != roles[b["candidate_id"]]["proposal_role"],
                    }
                )
    save_json(pairs, output / "cross-guard-review-pairs.json")
    print(
        json.dumps(
            {
                "unique_decoded_review_cases": len(inventory),
                "pages": (len(inventory) + 63) // 64,
                "existing_quality_flags": sum(
                    row["existing_quality_issue"] is not None for row in inventory
                ),
                "cross_guard_pairs": len(pairs),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
