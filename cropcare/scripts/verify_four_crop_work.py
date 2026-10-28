"""Verify census/source bytes and describe conservative candidate capture guards."""

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "cropcare/src"))
from cropcare.adaptation import save_json
from cropcare.cohort_audit import partition_guards
from cropcare.external import file_sha256

from cropcare.data import read_manifest


def write_guard_csv(path, rows):
    if path.exists():
        existing = read_manifest(path)
        if existing != [{k: str(v) for k, v in r.items()} for r in rows]:
            raise ValueError("Preserve edited or changed capture-guard report")
        return
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    a = ROOT / "cropcare/artifacts"
    research = ROOT / "scratch/cropcare/four-crop-rebalance"
    census = a / "all-condition-assessment"
    report = json.loads((census / "assessment.json").read_text())
    verification = json.loads((census / "verification.json").read_text())
    for name, digest in verification["outputs"].items():
        if file_sha256(census / name) != digest:
            raise ValueError("Census output changed")
    for path, digest in {**report["inputs"], **report["implementation"]}.items():
        if file_sha256(path) != digest:
            raise ValueError("Census input or implementation changed")
    if len(report["support"]["teacher_available"]) != 19:
        raise ValueError("Incomplete condition inventory")
    sources = {}
    for source, script, package_name in [
        ("maize-up", "stage_maize_field_source.py", "maize-up-package.json"),
        ("tomato-tlid", "stage_tomato_greenhouse_source.py", "tlid-package.json"),
    ]:
        directory = a / "four-crop-source-audit" / source
        protocol = json.loads((directory / "protocol.json").read_text())
        if file_sha256(ROOT / "scratch/cropcare" / script) != protocol["code_sha256"]:
            raise ValueError("Source audit code changed")
        checked = json.loads((directory / "verification.json").read_text())
        if not checked["verified"] or checked["audit_sha256"] != file_sha256(
            directory / "audit.json"
        ):
            raise ValueError("Source report identity differs")
        for path, digest in checked["reference_hashes"].items():
            if file_sha256(path) != digest:
                raise ValueError("Reference partition changed")
        intake_protocol = json.loads((directory / "intake/protocol.json").read_text())
        for path, digest in intake_protocol["source_evidence"].items():
            if file_sha256(path) != digest:
                raise ValueError("Publisher evidence changed")
        package_path = research / package_name
        if file_sha256(package_path) != intake_protocol["package_sha256"]:
            raise ValueError("Source package changed")
        package = json.loads(package_path.read_text())
        for row in package["images"]:
            if file_sha256(row["path"]) != row["file_sha256"]:
                raise ValueError("Actual candidate image bytes differ")
        rows = read_manifest(directory / "intake/candidates.csv")
        if {r["candidate_id"] for r in rows} != {
            r["candidate_id"] for r in package["images"]
        } or any(r["split"] != "quarantine" for r in rows):
            raise ValueError("Preserve source quarantine and complete sample")
        if source == "tomato-tlid":
            metadata = json.loads((directory / "capture-metadata.json").read_text())
            meta = {r["member"]: r for r in metadata}
            ordered = [meta[r["candidate_id"].removeprefix("tlid-v2:")] for r in rows]
        else:
            audit = json.loads((directory / "audit.json").read_text())
            meta = {r["filename"]: r for r in audit["sample"]}
            ordered = [meta[Path(r["path"]).name] for r in rows]
        guards, guard_summary = partition_guards(rows, ordered)
        if any(
            g["proposal_role"] != "quarantine" or g["capture_identity_verified"]
            for g in guards
        ):
            raise ValueError(
                "Do not admit source candidates or certify capture identity"
            )
        write_guard_csv(directory / "partition-guards.csv", guards)
        components = defaultdict(list)
        for row in rows:
            components[row["group"]].append(row)
        conflicts = [
            {
                "duplicate_group": group,
                "conditions": sorted({r["proposed_label"] for r in members}),
                "files": [
                    {
                        k: r[k]
                        for k in ["candidate_id", "sha256", "dhash", "proposed_label"]
                    }
                    for r in members
                ],
                "distinct_decoded_images": len({r["sha256"] for r in members}),
            }
            for group, members in components.items()
            if len({r["proposed_label"] for r in members}) > 1
        ]
        save_json(conflicts, directory / "conflicting-label-components.json")
        sources[source] = {
            "actual_files_rehashed": len(package["images"]),
            "capture_guards": guard_summary,
            "original_timestamp_files": sum(
                m["timestamp_kind"] == "exif_original" for m in ordered
            ),
            "observed_original_days": len(
                {
                    m["observed_day"]
                    for m in ordered
                    if m["timestamp_kind"] == "exif_original"
                }
            ),
            "conflicting_label_duplicate_components": len(conflicts),
            "exact_decoded_cross_label_conflicts": sum(
                any(
                    len({r["proposed_label"] for r in c["files"] if r["sha256"] == sha})
                    > 1
                    for sha in {r["sha256"] for r in c["files"]}
                )
                for c in conflicts
            ),
            "note": "Guards are conservative date/duplicate components, not verified independent captures; missing-date or held components stay quarantined. Hash matches can require visual adjudication and do not authorize relabeling.",
            "verified_capture_groups": None,
        }
    paper_text = (research / "tlid-paper.txt").read_text()
    if not all(
        fragment in paper_text
        for fragment in ["three properties", "agronomic engineer", "cut and scaled"]
    ):
        raise ValueError(
            "Check original tomato publisher paper before recording provenance"
        )
    source_evidence = {
        "tomato_tlid": {
            "paper": "https://doi.org/10.5753/jbcs.2025.4581",
            "paper_sha256": file_sha256(research / "tlid-paper.pdf"),
            "paper_text_sha256": file_sha256(research / "tlid-paper.txt"),
            "reported_acquisition": "Northern Parana, Brazil; visits December-June on three properties with several greenhouses. Per-image property/plant/session mapping is not supplied in the audited archives.",
            "reported_labels": "Paper says an agronomic engineer visually confirmed classes. Publisher-reviewed symptoms, not independent local pathology confirmation or laboratory testing.",
            "image_relationships": "Leaves cut/scaled from photographed plant branches. TLID leaves are derivatives of larger photographs; 32x32 PTLID patches excluded. Crop-to-parent and same-plant links are required before a split.",
            "class_identity": "Match explicitly named leaf classes. Archive folders use 0-Healthy and 2-BacterialSpot, while paper class IDs start at 1; no unrelated numeric mapping is inferred.",
            "inventory_discrepancy": "Publisher summary says 15,260, paper/table 15,256; audited healthy 2,688 and bacterial spot 2,395 agree exactly with paper Table 2. Other five classes not downloaded or verified.",
        },
        "maize_up": {
            "source": "https://researchdata.up.ac.za/articles/dataset/Diseases_of_maize_in_the_field/20237613",
            "role": "Promising original field source for GLS/NCLB/common rust, not independent performance evidence. Full archive overlaps/grouping still need verification; no model selection or inference performed.",
            "mixed_diseases": "891 records have multiple flags. Other/unknown, southern rust, PLS and mixed labels remain outside single-label training.",
        },
        "healthy_bell_pepper": {
            "status": "Still no newly verified original field source admitted",
            "bellcrop": "Existing original-source access/provenance request remains relevant. No new message sent or reply status inferred.",
            "leafnet_paper": "https://pmc.ncbi.nlm.nih.gov/articles/PMC12325615/",
            "leafnet_xml_sha256": file_sha256(research / "pepper-yolo.xml"),
            "leafnet_finding": "Primary paper Table 2 attributes all 350 healthy bell-pepper files to PlantVillage. This is not a new field source, despite the multispecies detection framing.",
            "desert_paper": "https://doi.org/10.3389/fpls.2026.1830048",
            "desert_xml_sha256": file_sha256(research / "pepper-desert.xml"),
            "desert_finding": "Paper lists 1,309 healthy bell-pepper images, but section 2.5 describes public datasets plus Google/Bing, rather than assigning original greenhouse captures to that class. Data available on request subject to licensing; per-image origin, overlap and class-specific review still unresolved.",
            "chilli_exclusion": "https://zenodo.org/records/17901489 describes indoor chili cv. Shinhong, not verified bell-pepper field captures; same species name does not establish the intended crop/domain.",
        },
    }
    save_json(source_evidence, a / "four-crop-source-audit/source-evidence.json")
    result = {
        "verified": True,
        "verification_code_sha256": file_sha256(__file__),
        "assessment_sha256": file_sha256(census / "assessment.json"),
        "sources": sources,
        "preserved_inputs": report["inputs"],
        "new_training_admissions": 0,
        "new_model_fits": 0,
        "new_predictions": 0,
        "protected_photographs_opened": 0,
        "independent_field_performance_added": False,
        "source_evidence_sha256": file_sha256(
            a / "four-crop-source-audit/source-evidence.json"
        ),
    }
    save_json(result, a / "four-crop-source-audit/verification.json")
    print(
        json.dumps(
            {k: v for k, v in result.items() if k != "preserved_inputs"}, indent=2
        )
    )


if __name__ == "__main__":
    main()
