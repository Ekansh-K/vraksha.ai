"""Bounded archive coverage for capture discovery, without trusting ZIP dates."""

from collections import defaultdict
from pathlib import PurePosixPath


def select_archive_coverage(inventory, excluded, per_bucket=32):
    """Cover processing-date strata; actual capture identity still requires EXIF."""
    if per_bucket < 1:
        raise ValueError("Use a positive coverage budget")
    excluded = set(excluded)
    buckets = defaultdict(list)
    seen = set()
    for row in inventory:
        path = PurePosixPath(row["name"])
        if (
            len(path.parts) != 2
            or path.parts[0] != "earlyblt"
            or path.suffix.lower() != ".jpg"
        ):
            continue
        if row["name"] in seen:
            raise ValueError("Duplicate archive member")
        seen.add(row["name"])
        if row["name"] not in excluded:
            buckets[tuple(row["date_time"][:3])].append(row["name"])
    chosen = []
    for day, names in sorted(buckets.items()):
        names.sort(key=lambda name: (int(PurePosixPath(name).stem[8:]), name))
        count = min(per_bucket, len(names))
        for index in range(count):
            name = names[((2 * index + 1) * len(names)) // (2 * count)]
            chosen.append({"name": name, "archive_processing_day": list(day)})
    return chosen
