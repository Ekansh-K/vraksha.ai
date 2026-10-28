"""Check source-owner response content without admitting data or authenticating senders."""

from collections import Counter


def check_capture_response(candidates, response):
    """Bind supplied groups to exact candidate bytes, preserving missing answers.

    The caller must separately retain the actual reply and verify the source owner.
    This content check cannot establish that supplied groups describe real farms.
    """
    expected = {row["candidate_id"]: row for row in candidates}
    if len(expected) != len(candidates):
        raise ValueError("Candidate identities must be unique")
    received = {}
    for row in response:
        identifier = row["candidate_id"]
        if identifier not in expected or identifier in received:
            raise ValueError("Unknown or repeated response identity")
        if row.get("file_sha256") != expected[identifier]["file_sha256"]:
            raise ValueError("Response refers to different photograph bytes")
        received[identifier] = row
    missing = sorted(set(expected) - set(received))
    incomplete = []
    labels_changed = []
    by_duplicate = {}
    for identifier, row in received.items():
        if (
            not isinstance(row.get("capture_group"), str)
            or not row["capture_group"].strip()
        ):
            incomplete.append(identifier)
        if row.get("confirmed_label") != expected[identifier]["proposed_label"]:
            labels_changed.append(identifier)
        group = expected[identifier].get("group")
        if group and row.get("capture_group"):
            by_duplicate.setdefault(group, set()).add(row["capture_group"])
    inconsistent = sorted(
        group for group, names in by_duplicate.items() if len(names) > 1
    )
    return {
        "candidate_images": len(expected),
        "received_images": len(received),
        "missing_images": missing,
        "missing_capture_groups": sorted(incomplete),
        "labels_needing_review": sorted(labels_changed),
        "duplicate_components_with_conflicting_capture_groups": inconsistent,
        "content_complete_for_owner_review": not (
            missing or incomplete or labels_changed or inconsistent
        ),
        "capture_identity_verified": False,
        "training_images_admitted": 0,
        "note": "Only content coverage and byte identity were checked. Authenticate the owner and examine group/label evidence separately. Keep whole-source holdouts protected; no existing split or label is changed.",
    }


def check_tomato_response(response, inventory_sha256):
    """Check all seven explicit IDs and exact release linkage, without guessing order."""
    if (
        response.get("dataset_doi") != "10.17632/bpfd9cns5g.2"
        or response.get("annotation_inventory_sha256") != inventory_sha256
    ):
        raise ValueError("Response is not linked to the exact frozen tomato release")
    names = response.get("id_to_name", {})
    expected = {str(i) for i in range(7)}
    if not isinstance(names, dict) or set(names) != expected:
        raise ValueError("Require explicit annotation IDs 0 through 6")
    invalid = [
        key
        for key, value in names.items()
        if not isinstance(value, str) or not value.strip() or value.strip().isdigit()
    ]
    normalized = [
        value.strip().casefold() for value in names.values() if isinstance(value, str)
    ]
    duplicates = [name for name, count in Counter(normalized).items() if count > 1]
    return {
        "explicit_id_to_name": names,
        "invalid_or_placeholder_names": sorted(invalid),
        "repeated_condition_names": sorted(duplicates),
        "content_complete_for_owner_review": not invalid and not duplicates,
        "numeric_to_disease_mapping_verified": False,
        "training_images_admitted": 0,
        "note": "An explicit complete map is not authenticated owner evidence. Preserve the actual reply and verify sender authority, release identity, black-spot definition and multi-condition policy. Never infer a map from display or paper order.",
    }


def main():
    """Save a repeatable content check beside the retained original reply evidence."""
    import argparse
    import csv
    import hashlib
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="kind", required=True)
    capture = commands.add_parser("capture")
    capture.add_argument("--candidates", type=Path, required=True)
    tomato = commands.add_parser("tomato")
    tomato.add_argument("--inventory", type=Path, required=True)
    for command in [capture, tomato]:
        command.add_argument("--response", type=Path, required=True)
        command.add_argument("--reply-evidence", type=Path, required=True)
        command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    reference = args.candidates if args.kind == "capture" else args.inventory
    paths = [reference, args.response, args.reply_evidence, Path(__file__)]
    if args.output.resolve() in {p.resolve() for p in paths}:
        raise ValueError("Do not overwrite input evidence")
    inputs = {
        str(p.resolve()): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths
    }
    if not args.reply_evidence.stat().st_size:
        raise ValueError("Retain the original reply evidence separately")
    if args.kind == "capture":
        with args.candidates.open(newline="") as stream:
            candidates = list(csv.DictReader(stream))
        with args.response.open(newline="") as stream:
            response = list(csv.DictReader(stream))
        checked = check_capture_response(candidates, response)
    else:
        checked = check_tomato_response(
            json.loads(args.response.read_text()), inputs[str(reference.resolve())]
        )
    report = {
        "recipe": "source-owner-reply-content-check-v1",
        "kind": args.kind,
        "inputs": inputs,
        "content_check": checked,
        "source_owner_authenticated": False,
        "training_images_admitted": 0,
        "note": "The original evidence is hashed, not authenticated. This command never updates labels, capture guards, manifests or split roles. Review authority, release linkage and source-specific contradictions before a separate admission decision.",
    }
    if args.output.exists() and json.loads(args.output.read_text()) != report:
        raise ValueError("Output already contains different evidence; use another path")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"output": str(args.output), "content_check": checked}))


if __name__ == "__main__":
    main()
