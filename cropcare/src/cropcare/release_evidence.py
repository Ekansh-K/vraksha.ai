"""Check release identity without treating a mirror or a class list as provenance."""

import hashlib
from collections import Counter


def publisher_hash_overlap(records, training_files):
    """Compare all supplied publisher byte hashes with original training files only."""
    known = {}
    for row in training_files:
        if row["split"] != "train":
            raise ValueError("Only original training photographs may be opened")
        known.setdefault(row["file_sha256"], []).append(row)
    matches = []
    for row in records:
        digest = row["content_details"]["sha256_hash"]
        if digest in known:
            matches.append(
                {
                    "publisher_id": row["id"],
                    "publisher_filename": row["filename"],
                    "file_sha256": digest,
                    "training_paths": [item["path"] for item in known[digest]],
                }
            )
    return {
        "publisher_records": len(records),
        "original_training_files_checked": len(training_files),
        "publisher_files_exactly_in_training": len(matches),
        "matches": matches,
        "unmatched_records_are_not_verified_originals": True,
        "protected_photographs_opened": 0,
    }


def match_annotation_export(reference, files, config):
    """Match every split/name/byte digest, and report an export's claimed class names.

    This verifies content correspondence only. A config's claimed project identity
    does not authenticate its publisher. Keep a separate acquisition/source review.
    """
    expected = {
        (row["publisher_split"], row["filename"]): row["file_sha256"]
        for row in reference
    }
    if len(expected) != len(reference):
        raise ValueError("Reference contains duplicate annotation identities")
    missing, extra = (
        sorted(expected.keys() - files.keys()),
        sorted(files.keys() - expected.keys()),
    )
    changed = sorted(
        key
        for key in expected.keys() & files.keys()
        if hashlib.sha256(files[key]).hexdigest() != expected[key]
    )
    names = config.get("names", [])
    if isinstance(names, dict):
        try:
            keys = {int(key): value for key, value in names.items()}
            names = [keys[i] for i in range(len(keys))]
        except (ValueError, TypeError, KeyError):
            names = []
    valid_names = (
        isinstance(names, list)
        and len(names) == 7
        and all(
            isinstance(name, str) and name.strip() and not name.strip().isdigit()
            for name in names
        )
        and len(set(names)) == 7
        and config.get("nc") == 7
    )
    claimed = config.get("roboflow", {})
    identity = (
        isinstance(claimed, dict)
        and claimed.get("workspace") == "ahmed-imtiaz-htzgn"
        and claimed.get("project") == "tomato-leaf-multi-disease"
        and claimed.get("version") == 1
    )
    exact = not missing and not extra and not changed
    return {
        "reference_annotations": len(reference),
        "candidate_annotations": len(files),
        "reference_partition_counts": dict(Counter(key[0] for key in expected)),
        "missing": missing,
        "extra": extra,
        "changed_bytes": changed,
        "annotation_release_exact_match": exact,
        "seven_named_classes_present": bool(valid_names),
        "claimed_export_identity_matches": bool(identity),
        "claimed_id_to_name": dict(enumerate(names)) if valid_names else {},
        "ready_for_provenance_review": bool(exact and valid_names and identity),
        "numeric_to_disease_mapping_verified": False,
        "training_images_admitted": 0,
        "note": "Exact content and metadata are necessary, not publisher authentication. Review original export acquisition. Numeric names, paper row order and matching counts cannot verify disease IDs. Black spot also needs an exact condition definition before mapping to a supported pathogen.",
    }
