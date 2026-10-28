"""Record source evidence and remaining admission work for the current data pass."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "cropcare/src"))
from cropcare.adaptation import save_json
from cropcare.external import file_sha256


def main():
    research = ROOT / "scratch/cropcare/research"
    output = ROOT / "cropcare/artifacts/field-intake"
    candidates = [
        {
            "source": "Taiwan tomato v1",
            "url": "https://data.mendeley.com/datasets/ngdgg79rzb/1",
            "priority_classes": ["Tomato___Bacterial_spot", "Tomato___Late_blight"],
            "finding": "Verified 622 unaugmented preprocessed images and 4976 augmented images in pinned archive. Only 314 original photos have supported exact class names; black mold and gray spot are not silently mapped. Mixed capture backgrounds and existing-data overlap remain.",
            "decision": "quarantine; per-image source and label review before any admission",
            "evidence": ["ngdgg79rzb-v1-root.json", "taiwan-inventory.txt"],
        },
        {
            "source": "PlantDoc omitted bell-pepper leaf folder",
            "url": "https://github.com/pratikkayal/PlantDoc-Dataset/tree/5467f6012d78d1c446145d5f582da6096f852ae8",
            "priority_classes": ["Pepper,_bell___healthy"],
            "finding": "61 files verified against upstream Git object hashes. Neutral Bell_pepper leaf label does not certify healthy leaves. Original publisher test partition is retained.",
            "decision": "quarantine; do not treat as verified healthy field data",
            "evidence": ["plantdoc-tree.json"],
        },
        {
            "source": "TomatoLeafMulticlass Bangladesh",
            "url": "https://data.mendeley.com/datasets/bpfd9cns5g/2",
            "priority_classes": ["Tomato___Target_Spot", "Tomato___Bacterial_spot"],
            "finding": "Paper names target spot and describes 731 photos, but downloaded annotation inventory contains 597 train, 61 valid and 31 test TXT files. Number-to-name mapping remains absent. A similarly named author Roboflow version has 731 outputs but only307 base images and training augmentation; count equality does not prove release identity.",
            "decision": "hold numeric annotations; require exact release data.yaml or explicit author mapping, then pair and audit original-image/annotation groups. Never infer class IDs from paper row order.",
            "evidence": [
                "targetspot-article.txt",
                "bpfd9cns5g-folders.json",
                "bpfd-labels-02f5e6e9-464e-4c35-beb2-a6ba526142e6.json",
                "bpfd-labels-d2169457-9226-4c9c-91d3-b101d206d214.json",
                "bpfd-labels-8c84bab5-b6e4-4545-a546-a2fb7f0652af.json",
            ],
        },
        {
            "source": "Tomato Leaf and Fruit Image Dataset v1",
            "url": "https://data.mendeley.com/datasets/swtt5wy2pr/1",
            "priority_classes": ["Tomato___Early_blight", "Tomato___Late_blight"],
            "finding": "Metadata lists3500 images, all White (A4 paper) backgrounds. Object IDs are unique per row rather than proven plant identities. Location only says Outdoor despite README GPS claims. Target Spot Fruits is not a target-spot leaf class. Leaf Curl Virus is not automatically exact TYLCV. README and metadata say V2 inside repository version1.",
            "decision": "controlled-background candidate only; no target-spot leaf import or natural-scene field claim",
            "evidence": [
                "swtt5wy2pr-v1-root.json",
                "swtt-MetaData (Raw Dataset).csv",
                "swtt-README.pdf",
            ],
        },
        {
            "source": "TCP Rajasthan v4",
            "url": "https://data.mendeley.com/datasets/m4m6j2tjfj/4",
            "priority_classes": ["Tomato___Septoria_leaf_spot"],
            "finding": "Regional and domain-expert claims are useful leads, but publisher reproduction notes include field, internet and other datasets with preprocessing. Chilli is not automatically bell pepper. Per-image original capture and release identity unverified.",
            "decision": "candidate; reconcile both archives and original-source mapping before regional or pathology claims",
            "evidence": ["rajasthan-v4-files.json", "rajasthan-source.txt"],
        },
        {
            "source": "Irish potato smallholder dataset",
            "url": "https://zenodo.org/records/8286529",
            "priority_classes": ["Potato___Early_blight", "Potato___Late_blight"],
            "finding": "Original collector identifies natural smallholder farms in Mbeya Tanzania, capture interval, phone and disease-specific ZIP files. License cc-by-4.0 confirmed by Zenodo API. Inventoried 58709 JPEGs and audited a deterministic 36-photo sample, with no current hash-rule overlap. Some EXIF metadata is present. Full archives and the rest of the images are not downloaded or audited.",
            "decision": "highest priority for potato; sample remains quarantined. Audit the whole admitted cohort, verify label evidence and use capture/session hints conservatively before training. No regional reliability claim.",
            "evidence": ["irish-zenodo.json"],
        },
        {
            "source": "BellCrop",
            "url": "https://doi.org/10.1109/IECON55916.2024.10905325",
            "priority_classes": ["Pepper,_bell___healthy"],
            "finding": "Author paper describes greenhouse capture and healthy peppers. No author-verified public archive and image-use license located in this pass.",
            "decision": "unresolved access; do not use unrelated GitHub projects with the same name or assume paper availability licenses images",
            "evidence": [],
        },
    ]
    for candidate in candidates:
        candidate["saved_evidence_sha256"] = {
            str(research / name): file_sha256(research / name)
            for name in candidate.pop("evidence")
        }
    save_json(
        {
            "sources": candidates,
            "new_training_images": 0,
            "new_labels": 0,
            "scope": "Data intake and source verification only; training and protected cohorts unchanged. Publisher evidence is distinct from independent pathology verification.",
        },
        output / "source-ledger.json",
    )
    print(
        json.dumps(
            {"sources": len(candidates), "output": str(output / "source-ledger.json")}
        )
    )


if __name__ == "__main__":
    main()
