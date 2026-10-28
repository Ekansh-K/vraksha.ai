"""Import original CD&S disease images while reserving the publisher's test set."""

import csv
import hashlib
import io
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .catalog import CATALOG
from .data import FIELDS, image_hashes, manifest_digest, read_manifest
from .external import decontaminate
from .field import append_training, download_file, public_json

CDS_FOLDERS = {
    "train": {"gls": "60be29b19096b7050463f1b6", "nlb": "60be29c4cb2a5e04f868b834"},
    "test": {"gls": "60be2964cb2a5e0501690f5e", "nlb": "60be297e9096b705086437f4"},
}
CDS_LABELS = {
    "gls": "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
    "nlb": "Corn_(maize)___Northern_Leaf_Blight",
}

TOMATO_PK_SHA256 = "2a2b36a8f972337f6d0e95e436835e55ffee5291fa07277157b40f0441f42f50"
TOMATO_PK_LABELS = {
    "Tomato_Early_blight_leaf": "Tomato___Early_blight",
    "Tomato_Healthy_leaf": "Tomato___healthy",
    "Tomato_Septoria_leaf_spot": "Tomato___Septoria_leaf_spot",
    "Tomato_leaf_late_blight": "Tomato___Late_blight",
    "Tomato_leaf_yellow_curl_virus": "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato_mold_leaf": "Tomato___Leaf_Mold",
}


def original_tomato_members(names):
    """The publisher's augmented train/val/test copies are never independent originals."""
    selected = []
    for name in names:
        path = Path(name)
        if path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        if len(path.parts) != 4 or path.parts[:2] != (
            "Tomato Dataset",
            "Dataset (raw)",
        ):
            continue
        if path.parent.name not in TOMATO_PK_LABELS:
            raise ValueError("Unmapped original tomato class")
        selected.append((name, TOMATO_PK_LABELS[path.parent.name]))
    return sorted(selected)


def expand_tomato_originals(
    manifest, protected_manifest, reserved_manifest, destination, output
):
    """Add audited mixed-provenance originals as development data, never a new trial."""
    import zipfile

    if Path(output).resolve() == Path(reserved_manifest).resolve():
        raise ValueError("Preserve the reserved evaluation manifest")
    base = "https://data.mendeley.com/public-api/datasets/3mbnb82mxd"
    records = public_json(f"{base}/files?folder_id=root&version=2&$limit=1000")
    if (
        len(records) != 1
        or records[0]["content_details"]["sha256_hash"] != TOMATO_PK_SHA256
    ):
        raise ValueError("Original tomato archive differs from the pinned source")
    scratch = Path(__file__).resolve().parents[3] / "scratch/cropcare"
    archive = download_file(
        records[0]["content_details"]["download_url"],
        scratch / "3mbnb82mxd-v2.zip",
        TOMATO_PK_SHA256,
    )
    additions = []
    with zipfile.ZipFile(archive) as compressed:
        selected = original_tomato_members(compressed.namelist())
        if len(selected) != 830:
            raise ValueError("Original tomato image count changed")
        for name, label in selected:
            relative = Path(name)
            target = (
                Path(destination)
                / "tomato-pk-originals"
                / relative.parent.name
                / relative.name
            )
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(compressed.read(name))
            additions.append(
                {
                    "path": str(target.resolve()),
                    "label": label,
                    "source": "field_tomato_pk_mixed",
                    "official_split": "",
                }
            )
    source = {
        "source": "field_tomato_pk_mixed",
        "doi": "10.17632/3mbnb82mxd.2",
        "url": "https://data.mendeley.com/datasets/3mbnb82mxd/2",
        "license": "CC BY 4.0",
        "archive_sha256": TOMATO_PK_SHA256,
        "raw_images": 830,
        "excluded_augmented_images": 7200,
        "label_mapping": TOMATO_PK_LABELS,
        "capture_provenance": "Publisher claims Pakistan field capture, but many raw images overlap older sources; geographic originality is unverified. Mixed-provenance development data only.",
    }
    reserved = read_manifest(reserved_manifest)
    report = append_training(
        manifest, protected_manifest, additions, [source], output, reserved=reserved
    )
    report["additional_protected_manifests"] = {
        str(Path(reserved_manifest).resolve()): manifest_digest(reserved_manifest)
    }
    report["source_independence_established"] = False
    Path(output).with_suffix(".provenance.json").write_text(
        json.dumps(report, indent=2)
    )
    return report


def write_manifest(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def cds_inventory(scratch):
    target = scratch / "cds-original-inventory.json"
    if target.exists():
        return json.loads(target.read_text())
    inventory = []
    for split, folders in CDS_FOLDERS.items():
        for condition, folder in folders.items():
            url = f"https://api.osf.io/v2/nodes/s6ru5/files/osfstorage/{folder}/?page[size]=100"
            while url:
                page = public_json(url)
                for item in page["data"]:
                    attrs = item["attributes"]
                    if attrs["kind"] != "file" or not attrs["name"].lower().endswith(
                        ".jpg"
                    ):
                        raise ValueError("Unexpected original CD&S inventory entry")
                    inventory.append(
                        {
                            "name": attrs["name"],
                            "split": split,
                            "condition": condition,
                            "id": item["id"],
                            "version": attrs["current_version"],
                            "sha256": attrs["extra"]["hashes"]["sha256"],
                            "bytes": attrs["size"],
                        }
                    )
                url = page["links"].get("next")
    # The accessible publisher inventory has fewer originals than the paper reports.
    for condition, expected in (("nlb", 497), ("gls", 523)):
        if sum(r["condition"] == condition for r in inventory) != expected:
            raise ValueError(f"CD&S {condition} accessible inventory changed")
    target.write_text(json.dumps(inventory, indent=2))
    return inventory


def expand_diseases(manifest, protected_manifest, destination, output, holdout):
    destination, output, holdout = map(Path, (destination, output, holdout))
    if holdout.resolve() in {
        Path(manifest).resolve(),
        Path(protected_manifest).resolve(),
        output.resolve(),
    }:
        raise ValueError("Reserve test data in a separate manifest")
    scratch = Path(__file__).resolve().parents[3] / "scratch/cropcare"
    scratch.mkdir(parents=True, exist_ok=True)
    inventory = cds_inventory(scratch)

    def get(record):
        path = (
            destination / "cds" / record["split"] / record["condition"] / record["name"]
        )
        url = (
            f"https://files.osf.io/v1/resources/s6ru5/providers/osfstorage/{record['id']}"
            f"?action=download&version={record['version']}"
        )
        download_file(url, path, record["sha256"])
        sha, dhash = image_hashes(path)
        label = CDS_LABELS[record["condition"]]
        return {
            "path": str(path.resolve()),
            "label": label,
            "crop": CATALOG[label]["crop"],
            "source": "field_cds_us",
            "official_split": record["split"],
            "sha256": sha,
            "dhash": f"{dhash:016x}",
            "leaf": "",
            "group": "",
            "split": "train",
        }

    additions = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        for i, row in enumerate(pool.map(get, inventory), 1):
            additions.append(row)
            if i % 50 == 0:
                print(f"CD&S original photographs {i}/{len(inventory)}", flush=True)
    source = {
        "source": "field_cds_us",
        "url": "https://osf.io/s6ru5/",
        "paper": "https://arxiv.org/abs/2110.12084",
        "license": "No license declaration returned by OSF node API; research access only, redistribution not established",
        "inventory_sha256": hashlib.sha256(
            json.dumps(inventory, sort_keys=True).encode()
        ).hexdigest(),
        "records": inventory,
        "mapping": CDS_LABELS,
        "published_original_counts": {"nlb": 511, "gls": 524},
        "accessible_original_counts": {"nlb": 497, "gls": 523},
        "excluded": "Northern leaf spot is a different disease; augmented folders are excluded",
    }
    reference = read_manifest(manifest) + read_manifest(protected_manifest)
    reserved, exclusions = decontaminate(
        reference, [r for r in additions if r["official_split"] == "test"]
    )
    # A rerun cannot silently redefine an already reserved final cohort.
    provenance_path = holdout.with_suffix(".provenance.json")
    if provenance_path.exists():
        old = json.loads(provenance_path.read_text())
        stream = io.StringIO(newline="")
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(reserved)
        candidate_digest = hashlib.sha256(stream.getvalue().encode()).hexdigest()
        if old["external_manifest"] != candidate_digest:
            raise ValueError("Reserved cohort changed; use a new holdout path")
    write_manifest(holdout, reserved)
    report = append_training(
        manifest,
        protected_manifest,
        [r for r in additions if r["official_split"] == "train"],
        [source],
        output,
        reserved=reserved,
    )
    provenance_path.write_text(
        json.dumps(
            {
                "reference_manifest": manifest_digest(output),
                "external_manifest": manifest_digest(holdout),
                "role": "Reserved publisher test images; not farm/session independent and not a northern India trial",
                "exclusions": exclusions,
                "sources": [source],
                "retained_groups": len(
                    {r["group"] for r in reserved if r["split"] == "test"}
                ),
                "missing_coverage": "Two maize diseases only; no healthy or unsupported conditions",
            },
            indent=2,
        )
    )
    return report
