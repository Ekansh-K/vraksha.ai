"""Reproduce the bounded Taiwan and omitted-PlantDoc candidate intake audit."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "cropcare/src"))
from cropcare.adaptation import save_json
from cropcare.external import file_sha256
from cropcare.field import download_file
from cropcare.field_intake import audit_intake, taiwan_member


def main():
    research = ROOT / "scratch/cropcare/research"
    archive = research / "taiwan-v1.7z"
    metadata = research / "ngdgg79rzb-v1-root.json"
    records = json.loads(metadata.read_text())
    record = next(row for row in records if row["filename"] == "taiwan.7z")
    pin = "f623d13a7f0388dada08ca5b5f22716557defce3832f50ff6af7153e0eab676d"
    assert record["content_details"]["sha256_hash"] == pin
    download_file(record["content_details"]["download_url"], archive, pin)
    listing = subprocess.run(
        ["7z", "l", "-slt", str(archive)], capture_output=True, text=True, check=True
    ).stdout
    names = [line[7:] for line in listing.splitlines() if line.startswith("Path = ")][
        1:
    ]
    selected = [(name, taiwan_member(name)) for name in names]
    selected = [(name, info) for name, info in selected if info]
    assert len(selected) == 622
    # Validation precedes extraction; never extract an untrusted path or augmented branch.
    extracted = research / "taiwan-extracted"
    subprocess.run(
        [
            "7z",
            "x",
            "-y",
            "-o" + str(extracted),
            str(archive),
            "taiwan/Preprocessed data/*",
        ],
        capture_output=True,
        check=True,
    )
    sources = {
        "candidate_taiwan_v1": {
            "url": "https://data.mendeley.com/datasets/ngdgg79rzb/1",
            "license": "CC BY 4.0",
            "license_evidence": "Publisher dataset page",
            "label_evidence": "Publisher page names Bacterial spot, Healthy and Late blight for Taiwan; not the PlantVillage subset.",
            "capture_evidence": "",
            "capture_limitation": "Publisher describes both single/complex backgrounds without per-photo origin metadata; sample includes detached leaves on plain backgrounds.",
            "evidence_files": {str(metadata): file_sha256(metadata), str(archive): pin},
        },
        "candidate_plantdoc_pepper": {
            "url": "https://github.com/pratikkayal/PlantDoc-Dataset",
            "revision": "5467f6012d78d1c446145d5f582da6096f852ae8",
            "license": "CC BY 4.0",
            "license_evidence": "Existing pinned upstream PlantDoc license",
            "label_evidence": "",
            "capture_evidence": "",
            "capture_limitation": "Omitted Bell_pepper leaf class is web-scraped. A neutral leaf label does not certify disease-free leaves.",
            "evidence_files": {
                str(research / "plantdoc-tree.json"): file_sha256(
                    research / "plantdoc-tree.json"
                ),
                str(ROOT / "cropcare/data/plantdoc/LICENSE.txt"): file_sha256(
                    ROOT / "cropcare/data/plantdoc/LICENSE.txt"
                ),
            },
        },
    }
    images = []
    for name, info in selected:
        path = extracted / name
        images.append(
            {
                "candidate_id": "taiwan:" + name,
                "path": str(path),
                "source": "candidate_taiwan_v1",
                **info,
                "is_original": True,
                "original_id": Path(name).parent.name + ":" + Path(name).stem.lower(),
                "label_status": "publisher_named"
                if info["proposed_label"]
                else "different_or_ambiguous_diagnosis",
                "capture_status": "mixed_unverified",
                "file_sha256": file_sha256(path),
            }
        )
    tree = json.loads((research / "plantdoc-tree.json").read_text())
    pepper = [item for item in tree["tree"] if "/Bell_pepper leaf/" in item["path"]]
    assert len(pepper) == 61
    for item in pepper:
        path = research / "plantdoc-pepper" / item["path"]
        content = path.read_bytes()
        assert (
            hashlib.sha1(f"blob {len(content)}\0".encode() + content).hexdigest()
            == item["sha"]
        )
        images.append(
            {
                "candidate_id": "plantdoc-pepper:" + item["path"],
                "path": str(path),
                "source": "candidate_plantdoc_pepper",
                "source_label": "Bell_pepper leaf",
                "proposed_label": "Pepper,_bell___healthy",
                "source_split": Path(item["path"]).parts[0],
                "is_original": True,
                "original_id": "",
                "label_status": "folder_does_not_establish_healthy",
                "capture_status": "web_origin_unverified",
                "file_sha256": file_sha256(path),
            }
        )
    package = research / "field-intake-package.json"
    contents = {"sources": sources, "images": images}
    if package.exists():
        assert json.loads(package.read_text()) == contents
    else:
        save_json(contents, package)
    output = ROOT / "cropcare/artifacts/field-intake"
    report = audit_intake(
        package,
        ROOT / "cropcare/artifacts/tomato-training.csv",
        [
            ROOT / "cropcare/artifacts/plantwild-evaluation.csv",
            ROOT / "cropcare/artifacts/cds-reserved.csv",
        ],
        output,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
