"""Build an offline label-review batch from screened TLID bacterial-spot candidates."""

import argparse
import base64
import hashlib
import json
from pathlib import Path

from vriksha.data import image_hashes, read_manifest


def prepare(reviews, output, limit, seed):
    rows = read_manifest(reviews)
    groups = {}
    for row in sorted(rows, key=lambda item: item["candidate_id"]):
        if (
            row["source"] == "tlid_v2"
            and row["label"] == "Tomato___Bacterial_spot"
            and row["split"] == "quarantine"
            and row["training_status"] == "held_for_source_review"
        ):
            groups.setdefault(row["group"], row)
    chosen = sorted(
        groups.values(),
        key=lambda row: hashlib.sha256(f"{seed}:{row['group']}".encode()).hexdigest(),
    )[:limit]
    if len(chosen) != limit:
        raise ValueError(f"Only {len(chosen)} eligible duplicate groups are available")

    cases = []
    for row in chosen:
        path = Path(row["path"])
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != row["file_sha256"] or image_hashes(path)[0] != row["sha256"]:
            raise ValueError(f"Review image changed: {row['candidate_id']}")
        cases.append({
            "id": row["candidate_id"],
            "sha256": row["sha256"],
            "image": "data:image/jpeg;base64," + base64.b64encode(data).decode("ascii"),
        })
    batch = hashlib.sha256(
        f"{seed}:".encode() + "".join(case["sha256"] for case in cases).encode()
    ).hexdigest()[:12]
    payload = json.dumps({"batch": batch, "cases": cases}, ensure_ascii=True).replace("<", r"\u003c")
    page = Path(__file__).with_name("tlid_review.html").read_text(encoding="utf-8")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        stream.write(page.replace("__REVIEW_DATA__", payload))
    return batch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reviews", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit must be positive")
    batch = prepare(args.reviews, args.output, args.limit, args.seed)
    print(f"Wrote batch {batch} with {args.limit} candidate images to {args.output}")


if __name__ == "__main__":
    main()
