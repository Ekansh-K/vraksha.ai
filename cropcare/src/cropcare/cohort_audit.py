"""Capture metadata and conservative partition guards for candidate field cohorts."""

import hashlib
import struct
import zlib
from collections import defaultdict
from datetime import datetime

import numpy as np
from PIL import ExifTags, Image


def select_members(inventory, included, per_class, seed=2026):
    names = sorted(row["name"] for row in inventory)
    included = sorted(set(included))
    if (
        per_class < len(included)
        or per_class > len(names)
        or not set(included) <= set(names)
    ):
        raise ValueError("Cohort size or retained sample identities are invalid")
    available = sorted(set(names) - set(included))
    chosen = np.random.default_rng(seed).choice(
        available, per_class - len(included), replace=False
    )
    return sorted([*included, *chosen.tolist()])


def decode_zip_member(content, info):
    """Validate a bounded local ZIP record against its published central directory."""
    if len(content) < 30:
        raise ValueError("Truncated local ZIP record")
    (
        signature,
        _,
        flags,
        method,
        _,
        _,
        crc,
        packed,
        unpacked,
        name_length,
        extra_length,
    ) = struct.unpack("<4s5H3I2H", content[:30])
    if (
        signature != b"PK\x03\x04"
        or flags & 1
        or method not in {0, 8}
        or method != info.compress_type
    ):
        raise ValueError("Unsupported local ZIP record")
    offset = 30 + name_length + extra_length
    name = content[30 : 30 + name_length].decode("utf-8" if flags & 0x800 else "cp437")
    if name != info.filename or offset + info.compress_size > len(content):
        raise ValueError("ZIP member identity or compressed length changed")
    if not flags & 8 and (crc, packed, unpacked) != (
        info.CRC,
        info.compress_size,
        info.file_size,
    ):
        raise ValueError("Local and central ZIP checksums differ")
    payload = content[offset : offset + info.compress_size]
    if method == 8:
        decoder = zlib.decompressobj(-15)
        result = decoder.decompress(payload, info.file_size + 1)
        if not decoder.eof or decoder.unused_data:
            raise ValueError("Incomplete or oversized deflated member")
    else:
        result = payload
    if len(result) != info.file_size or zlib.crc32(result) != info.CRC:
        raise ValueError("ZIP member CRC or decoded size changed")
    return result


def parse_timestamp(value):
    if not isinstance(value, str):
        return None
    try:
        return datetime.strptime(value.strip(), "%Y:%m:%d %H:%M:%S")
    except ValueError:
        return None


def capture_metadata(path):
    with Image.open(path) as photo:
        root = photo.getexif()
        nested = root.get_ifd(ExifTags.IFD.Exif)
        gps = root.get_ifd(ExifTags.IFD.GPSInfo)
        original = nested.get(36867, root.get(36867, ""))
        original_time = parse_timestamp(original)
        generic = root.get(306, "")
        generic_time = parse_timestamp(generic)
        timestamp = original_time or generic_time
        gps_date = str(gps.get(29, ""))
        return {
            "original_datetime": str(original),
            "generic_datetime": str(generic),
            "timestamp_kind": "exif_original"
            if original_time
            else "generic_only"
            if generic_time
            else "missing_or_invalid",
            "observed_day": timestamp.strftime("%Y-%m-%d") if timestamp else "",
            "observed_timestamp": timestamp.isoformat() if timestamp else "",
            "original_generic_delta_seconds": (
                generic_time - original_time
            ).total_seconds()
            if original_time and generic_time
            else None,
            "device_model": str(root.get(272, "")),
            # Metadata serials can link a single captured image across renamed derivatives.
            "image_unique_id": str(nested.get(42016, root.get(42016, ""))).strip(
                "\x00 \t\r\n"
            ),
            "gps_fields_present": bool(gps),
            "gps_latlon_fields_present": all(key in gps for key in [1, 2, 3, 4]),
            "gps_date_present": bool(gps_date),
            "gps_day_matches_original": gps_date == original_time.strftime("%Y:%m:%d")
            if gps_date and original_time
            else None,
            "width": photo.width,
            "height": photo.height,
            "metadata_is_not_verified_farm_identity": True,
        }


def partition_guards(rows, metadata, proposed=None):
    """Keep entire observed source days and confirmed duplicate components together."""
    if len(rows) != len(metadata) or not rows:
        raise ValueError("Use matching nonempty cohort and metadata rows")
    parents = list(range(len(rows)))

    def find(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    def join(i, j):
        parents[find(i)] = find(j)

    known = {}
    reasons = defaultdict(set)
    for i, (row, meta) in enumerate(zip(rows, metadata)):
        keys = [("decoded", row["sha256"]), ("duplicate_component", row["group"])]
        if meta["observed_day"]:
            # Date groups are deliberately wider than device sessions and cross labels.
            keys.append(("source_day", row["source"] + ":" + meta["observed_day"]))
        else:
            keys.append(("undated_source", row["source"]))
        if meta.get("image_unique_id"):
            keys.append(
                ("image_unique_id", row["source"] + ":" + meta["image_unique_id"])
            )
        for key in keys:
            if key in known:
                join(i, known[key])
                reasons[key[0]].add((known[key], i))
            else:
                known[key] = i
    members = defaultdict(list)
    for i in range(len(rows)):
        members[find(i)].append(i)
    ids = {
        i: hashlib.sha256(
            "|".join(sorted(rows[j]["candidate_id"] for j in indices)).encode()
        ).hexdigest()[:20]
        for i, indices in members.items()
    }
    result = []
    for i, (row, meta) in enumerate(zip(rows, metadata)):
        group = members[find(i)]
        has_missing = any(
            metadata[j]["timestamp_kind"] != "exif_original" for j in group
        )
        protected_role = any(
            rows[j]["source_split"] not in {"train", ""}
            or rows[j]["intake_status"] == "held"
            for j in group
        )
        group_id = ids[find(i)]
        result.append(
            {
                "candidate_id": row["candidate_id"],
                "partition_guard": group_id,
                "observed_day": meta["observed_day"],
                "timestamp_kind": meta["timestamp_kind"],
                "proposal_role": "quarantine"
                if protected_role or has_missing
                else "val"
                if int(group_id[:8], 16) / 2**32 >= 0.8
                else "train",
                "capture_identity_verified": False,
            }
        )
    crossings = []
    if proposed is not None:
        if set(proposed) != {row["candidate_id"] for row in rows}:
            raise ValueError("Proposed split must cover exactly this cohort")
        for indices in members.values():
            roles = {proposed[rows[i]["candidate_id"]] for i in indices}
            if len(roles) > 1:
                crossings.append([rows[i]["candidate_id"] for i in indices])
    return result, {
        "guard_groups": len(members),
        "largest_guard_group": max(map(len, members.values())),
        "linked_edges_by_evidence": {k: len(v) for k, v in reasons.items()},
        "proposed_split_crossings": crossings,
        "farm_or_plant_identity_verified": False,
        "rule": "Whole source capture days, decoded/known duplicate components and metadata ImageUniqueID links. Undated or non-original-timestamp components stay quarantined; held rows hold their whole component. Date grouping is conservative, not proof of independent farms.",
    }
