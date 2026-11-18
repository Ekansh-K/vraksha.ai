"""Keep named export relatives together without claiming original-image identity."""

import re
from collections import Counter, defaultdict
from pathlib import PurePosixPath


def audit_export_families(records, source):
    groups, unknown = defaultdict(list), []
    for row in records:
        name = PurePosixPath(row["filename"]).name
        match = re.fullmatch(
            r"(.+)\.rf\.([0-9a-f]{32})\.txt", name, flags=re.IGNORECASE
        )
        if not match:
            unknown.append(
                {"publisher_split": row["publisher_split"], "filename": name}
            )
            continue
        groups[source + ":" + match[1]].append(row)
    families = []
    for family, members in sorted(groups.items()):
        splits = sorted({row["publisher_split"] for row in members})
        families.append(
            {
                "filename_family": family,
                "annotation_files": len(members),
                "publisher_splits": splits,
                "touches_publisher_holdout": any(split != "train" for split in splits),
                "members": [
                    {
                        "filename": row["filename"],
                        "publisher_split": row["publisher_split"],
                        "file_sha256": row["file_sha256"],
                    }
                    for row in members
                ],
                "verified_original_capture": False,
                "training_eligible": False,
            }
        )
    return {
        "annotation_files": len(records),
        "recognized_filename_families": len(families),
        "family_size_counts": dict(
            Counter(row["annotation_files"] for row in families)
        ),
        "publisher_split_crossing_families": sum(
            len(row["publisher_splits"]) > 1 for row in families
        ),
        "holdout_touching_families": sum(
            row["touches_publisher_holdout"] for row in families
        ),
        "unknown_identity_files": unknown,
        "families": families,
        "mapping_verified": False,
        "training_images_admitted": 0,
        "limitation": "Filename prefixes conservatively link exported relatives but do not verify original images, plants or diagnoses. Every relative touching publisher valid/test must remain excluded from training. Exact publisher class mapping and export identity are still required.",
    }
