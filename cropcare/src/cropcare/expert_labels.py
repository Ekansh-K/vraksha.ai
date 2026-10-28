"""Preserve all expert reviews and flag disagreements before image intake."""

from collections import defaultdict
from pathlib import PurePosixPath

POTATO_NAMES = {
    "Early Blight": "Potato___Early_blight",
    "Late Blight": "Potato___Late_blight",
    "Healthy": "Potato___healthy",
}


def consolidate_potato_reviews(annotations, held_details=None):
    """Require unanimous crop and single-diagnosis reviews, without majority voting.

    Exact publisher names are retained as research labels. This does not establish
    laboratory pathogen confirmation or recover withheld farm/capture identities.
    """
    held_details = held_details or {}
    by_image = defaultdict(list)
    for row in annotations:
        path = PurePosixPath(row["image_file"])
        if len(path.parts) != 2 or path.parts[0] != "images" or path.suffix != ".jpg":
            raise ValueError("Use the current public image_file schema")
        by_image[row["image_file"]].append(row)
    result = []
    for image, reviews in sorted(by_image.items()):
        if not any(row["crop"] == "Potato" for row in reviews):
            continue
        crops = {row["crop"] for row in reviews}
        diagnoses = {
            tuple(
                sorted(
                    part.strip() for part in row["diagnosis"].split(";") if part.strip()
                )
            )
            for row in reviews
        }
        reasons = []
        if len(crops) != 1:
            reasons.append("reviewer_crop_disagreement")
        if len(diagnoses) != 1:
            reasons.append("reviewer_diagnosis_disagreement")
        single = next(iter(diagnoses)) if len(diagnoses) == 1 else ()
        if len(single) != 1:
            reasons.append("multiple_or_unresolved_conditions")
        label = POTATO_NAMES.get(single[0], "") if len(single) == 1 else ""
        if not label:
            reasons.append("unsupported_or_unresolved_condition")
        if image in held_details:
            reasons.append("expert_details_conflict_or_coexisting_condition")
        result.append(
            {
                "image_file": image,
                "reviews": len(reviews),
                "publisher_crops": sorted(crops),
                "publisher_diagnoses": [list(x) for x in sorted(diagnoses)],
                "proposed_label": label if not reasons else "",
                "hold_reasons": reasons,
                "detail_review_note": held_details.get(image, ""),
                "registered_farmer_states": sorted({row["state"] for row in reviews}),
                "registered_farmer_countries": sorted(
                    {row["country"] for row in reviews}
                ),
                "farm_or_capture_identity_verified": False,
            }
        )
    if set(held_details) - {row["image_file"] for row in result}:
        raise ValueError("Detail holds must refer to current potato images")
    return result
