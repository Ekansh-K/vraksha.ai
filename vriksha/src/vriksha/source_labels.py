"""Inspect numeric detection labels without guessing their disease mapping."""

import math
from collections import Counter


def inspect_yolo(text):
    boxes = []
    for line in text.splitlines():
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) != 5:
            raise ValueError("Expected YOLO class plus four box coordinates")
        try:
            index = int(fields[0])
            x, y, width, height = map(float, fields[1:])
        except ValueError as error:
            raise ValueError("Invalid numeric annotation") from error
        if (
            index < 0
            or str(index) != fields[0]
            or not all(math.isfinite(v) for v in [x, y, width, height])
        ):
            raise ValueError("Invalid class ID or nonfinite box")
        if (
            not 0 <= x <= 1
            or not 0 <= y <= 1
            or not 0 < width <= 1
            or not 0 < height <= 1
        ):
            raise ValueError("Box coordinate outside normalized bounds")
        if (
            min(x - width / 2, y - height / 2) < -1e-6
            or max(x + width / 2, y + height / 2) > 1 + 1e-6
        ):
            raise ValueError("Box extends outside the normalized image")
        boxes.append(index)
    counts = Counter(boxes)
    return {
        "boxes": len(boxes),
        "class_ids": sorted(counts),
        "boxes_by_id": dict(counts),
        "empty_annotation": not boxes,
        "multiple_class_image": len(counts) > 1,
        "numeric_to_disease_mapping_verified": False,
        "whole_image_label_eligible": False,
    }
