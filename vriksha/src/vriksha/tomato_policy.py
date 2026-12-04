"""Shared eligibility and release checks for the first tomato policy."""

import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy.special import softmax
from scipy.stats import beta

from .catalog import CATALOG

RECIPE = "dinov3-tomato-whole-v1"
LABELS = frozenset({"Tomato___Bacterial_spot", "Tomato___Septoria_leaf_spot", "Tomato___healthy"})
RUNTIME_FILES = ("catalog.py", "dinov3_pilot.py", "models.py", "leaf_diagnostic.py", "photo_api.py", "tomato_policy.py")


def implementation_hashes():
    return {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest() for name in RUNTIME_FILES}


def check_final_sites(rows, references):
    if any(not str(row.get("site_id") or "").strip() for row in rows):
        raise ValueError("Record an independently reviewed site ID for each tomato assessment")
    final_sites = {row["site_id"].strip() for row in rows if row["study_role"] == "final_evaluation"}
    seen = {row["site_id"].strip() for row in rows if row["study_role"] != "final_evaluation"}
    seen.update(row["site_id"].strip() for row in references if row.get("site_id"))
    if final_sites & seen:
        raise ValueError("Final evaluation sites must be unseen")


def check_review_approval(path, calibration_report):
    if path is None:
        raise ValueError("Record independent approval before opening final tomato evidence")
    approval = json.loads(Path(path).read_bytes())
    if (
        approval.get("calibration_sha256") != hashlib.sha256(Path(calibration_report).read_bytes()).hexdigest()
        or approval.get("reference_standard_approved") is not True
        or approval.get("supplementary_bounds_approved") is not True
        or not isinstance(approval.get("review_reference"), str) or not approval["review_reference"].strip()
    ):
        raise ValueError("Reviewer approval does not cover this frozen calibration")
    return approval["review_reference"]


def allowed_rows(probabilities, labels, eligible):
    eligible = np.asarray(eligible)
    if eligible.dtype != bool or eligible.shape != (len(probabilities),):
        raise ValueError("Use one Boolean photo eligibility flag per score row")
    return eligible & np.isin(np.argmax(probabilities, axis=1), [labels.index(label) for label in LABELS])


def photo_flags(eligible, usable, active):
    eligible, usable = np.asarray(eligible), np.asarray(usable)
    if (
        eligible.shape != active.shape or usable.shape != active.shape
        or eligible.dtype != bool or usable.dtype != bool
        or (eligible & ~usable).any() or (usable & ~active).any()
    ):
        raise ValueError("Photo eligibility and quality flags must match the active score rows")
    return eligible, usable


def supplementary_bounds(probabilities, truth, labels, groups, accepted):
    predicted = probabilities.argmax(1)
    healthy = np.array([label.endswith("___healthy") for label in labels])
    tests = {
        label: (accepted & (predicted == labels.index(label)), truth != labels.index(label))
        for label in sorted(LABELS)
    }
    tests["healthy_false_disease"] = ((truth >= 0) & healthy[truth], accepted & ~healthy[predicted])
    tests["unsupported_false_acceptance"] = (truth == -1, accepted)
    tail = .05 / len(tests)
    results = {}
    for name, (included, wrong) in tests.items():
        support = len(set(groups[included]))
        failures = len(set(groups[included & wrong]))
        upper = float(beta.ppf(1 - tail, failures + 1, support - failures)) if failures < support else 1.0
        results[name] = {"groups": support, "error_groups": failures, "upper": upper, "passed": upper <= .10}
    return results


def load_release(path, expected_sha256, predictor):
    content = Path(path).read_bytes()
    if hashlib.sha256(content).hexdigest() != expected_sha256:
        raise ValueError("Qualification report does not match the deployment digest")
    release = json.loads(content)["tomato_release"]
    if (
        release["recipe"] != RECIPE or release["qualified"] is not True
        or release["bundle_sha256"] != predictor.bundle_sha256
        or release["labels"] != predictor.labels
        or release["implementation_sha256"] != implementation_hashes()
        or not release["review_reference"]
        or not math.isfinite(release["temperature"]) or release["temperature"] <= 0
        or not .5 <= release["threshold"] <= .99
    ):
        raise ValueError("The qualification does not cover this serving bundle")
    return {**release, "version": expected_sha256[:12]}


def accepted_condition(predictor, image, crop, release):
    if crop != "tomato":
        return None
    logits = predictor.logits(image)
    if not np.isfinite(logits).all():
        return None
    probabilities = softmax(np.asarray(logits, dtype=np.float64) / release["temperature"])
    index = int(probabilities.argmax())
    label = predictor.labels[index]
    if label in LABELS and probabilities[index] >= release["threshold"]:
        name = "No visible supported symptoms" if label.endswith("___healthy") else CATALOG[label]["en"]
        return {"id": label, "crop": crop, "name": name}
    return None
