"""Choose a fixed source-audit sample and check capture-window consistency."""

from collections import defaultdict
from datetime import date
from pathlib import PurePosixPath


def sample_member_strata(records, per_stratum=8):
    """Sample size quantiles within case-sensitive file-extension strata.

    Extensions and sizes reveal mixed processing branches, not capture sessions.
    This is a diagnostic sample, not a prevalence estimate or a training split.
    """
    if per_stratum < 1:
        raise ValueError("Use a positive stratum budget")
    buckets, seen = defaultdict(list), set()
    for record in records:
        path = PurePosixPath(record["name"])
        if path.is_absolute() or ".." in path.parts:
            raise ValueError("Unsafe archive member")
        if path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        if record["name"] in seen:
            raise ValueError("Duplicate archive member")
        seen.add(record["name"])
        buckets[path.suffix].append(record)
    selected = []
    for extension, members in sorted(buckets.items()):
        members.sort(key=lambda row: (row["size"], row["name"]))
        count = min(per_stratum, len(members))
        for i in range(count):
            chosen = members[((2 * i + 1) * len(members)) // (2 * count)]
            selected.append({**chosen, "sampling_stratum": extension})
    return selected


def capture_window_status(metadata, first_day, last_day):
    """Require original EXIF inside the declared interval before using its day."""
    first, last = date.fromisoformat(first_day), date.fromisoformat(last_day)
    if first > last:
        raise ValueError("Reversed capture interval")
    if metadata["timestamp_kind"] != "exif_original":
        return "original_capture_time_unverified"
    try:
        observed = date.fromisoformat(metadata["observed_day"])
    except (ValueError, TypeError):
        return "original_capture_time_invalid"
    return (
        "inside_publisher_interval"
        if first <= observed <= last
        else "outside_publisher_interval"
    )
