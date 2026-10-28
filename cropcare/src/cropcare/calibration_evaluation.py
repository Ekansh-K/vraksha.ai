"""Evaluate a fixed acceptance policy once, without selecting on final data."""

from collections import defaultdict

import numpy as np
from scipy.special import softmax
from scipy.stats import beta

from .calibration import _logits, acceptance_metrics, audit_calibration_roles
from .training import summarize


def evaluate_frozen_policy(
    rows, reference_rows, final_logits, labels, fitted, held_sources=()
):
    """Consume only final scores after a qualified separate selection result.

    The caller must bind these rows, scores and policy to the same frozen model
    and cohort. This function never changes the policy or fits a scalar.
    """
    audit = audit_calibration_roles(rows, reference_rows, held_sources)
    if not audit["eligible_for_calibration_content_check"]:
        raise ValueError("Final cohort roles fail metadata/overlap checks")
    if fitted.get("recipe") != "separate-temperature-and-capture-policy-v1":
        raise ValueError("Require the frozen separate-calibration result")
    policy = fitted["policy_selection"]
    if not policy["policy_qualified_on_selection_cohort"] or not policy["selected"]:
        raise ValueError("Keep final data unopened until a selection policy qualifies")
    threshold = policy["threshold"]
    temperature = fitted["temperature_fit"]["temperature"]
    if (
        not np.isfinite(temperature)
        or temperature <= 0
        or not 0.5 <= threshold <= 0.99
        or threshold != policy["selected"]["threshold"]
    ):
        raise ValueError("Invalid frozen temperature or acceptance threshold")
    scores = np.asarray(final_logits, dtype=np.float64)
    if scores.shape != (len(rows), len(labels)) or len(set(labels)) != len(labels):
        raise ValueError("Final scores must match the complete frozen cohort order")
    mask = np.array([r["study_role"] == "final_evaluation" for r in rows])
    if not np.isnan(scores[~mask]).all():
        raise ValueError("Final score archive must leave fitting/selection rows NaN")
    selected = [r for r, use in zip(rows, mask) if use]
    truth = np.array(
        [labels.index(r["label"]) if r["label"] in labels else -1 for r in selected]
    )
    probabilities = softmax(_logits(scores[mask]) / temperature, axis=1)
    domains = np.array([r["source"] for r in selected])
    groups = np.array([r["capture_group"] for r in selected])
    by_source = {}
    for source in sorted(set(domains)):
        use = domains == source
        by_source[source] = acceptance_metrics(
            probabilities[use], truth[use], labels, threshold
        )
    accepted = probabilities.max(1) >= threshold
    correct = probabilities.argmax(1) == truth
    group_results = {}
    source_names = sorted(set(domains))
    group_sources = defaultdict(set)
    for source, group in zip(domains, groups):
        group_sources[group].add(source)
    if any(len(names) > 1 for names in group_sources.values()):
        raise ValueError("Capture identity ambiguously crosses final sources")
    tail = policy["targets"]["familywise_alpha"] / len(source_names)
    for source in source_names:
        use = domains == source
        active = sorted(set(groups[use & accepted]))
        n = len(active)
        errors = sum(
            not correct[use & accepted & (groups == group)].all() for group in active
        )
        upper = (
            1.0
            if not n or errors == n
            else float(beta.ppf(1 - tail, errors + 1, n - errors))
        )
        group_results[source] = {
            "accepted_groups": n,
            "groups_with_any_accepted_error": errors,
            "capture_groups": len(set(groups[use])),
            "group_coverage": n / len(set(groups[use])),
            "fixed_policy_group_error_upper_bound": upper,
            "bound_assumes_independent_representative_groups": True,
        }
    known = truth >= 0
    return {
        "recipe": "frozen-policy-final-evaluation-v1",
        "temperature_used": temperature,
        "threshold_used": threshold,
        "temperature_refitted": False,
        "threshold_reselected": False,
        "evaluated_final_rows": len(selected),
        "overall_acceptance": acceptance_metrics(
            probabilities, truth, labels, threshold
        ),
        "known_condition_classification": summarize(
            probabilities[known], truth[known], labels, threshold
        )
        if known.any()
        else None,
        "by_source_acceptance": by_source,
        "capture_group_error_results": group_results,
        "final_sources_absent_from_policy_selection": sorted(
            set(source_names) - set(policy["selected"]["by_source"])
        ),
        "candidate_promoted": False,
        "note": "Final fixed-policy evidence only. Per-image Wilson intervals and capture-group bounds have different assumptions. New final sources have no selection-cohort guarantee. Results do not prove northern India reliability or clinical/pathogen correctness. Any model/policy change informed by these results makes this an inspected regression cohort.",
    }


def main():
    import argparse
    import json
    from pathlib import Path

    from .calibration_model import head_arrays, observed_crops, resolve_model
    from .data import read_manifest
    from .external import file_sha256

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration-report", type=Path, required=True)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--model-spec", type=Path)
    parser.add_argument("--reference-manifests", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    paths = [
        args.calibration_report,
        args.scores,
        args.cohort,
        args.bundle,
        *args.reference_manifests,
        Path(__file__),
    ]
    if args.output.resolve() in {p.resolve() for p in paths}:
        raise ValueError("Do not overwrite input evidence")
    frozen = json.loads(args.calibration_report.read_text())
    if not frozen["calibration_fitted"]:
        raise ValueError("Calibration is not fitted; do not open final scores")
    required = [args.cohort, args.bundle, *args.reference_manifests]
    for path in required:
        if frozen["inputs"].get(str(path.resolve())) != file_sha256(path):
            raise ValueError(
                "Cohort, model or references differ from the frozen calibration report"
            )
    # A same-name replacement reference cannot silently remove overlap checks.
    expected_references = {
        p
        for p in frozen["inputs"]
        if p not in {str(args.cohort.resolve()), str(args.bundle.resolve())}
        and p.endswith(".csv")
    }
    if {str(p.resolve()) for p in args.reference_manifests} != expected_references:
        raise ValueError("Use the exact frozen reference-manifest set")
    if not frozen["research_calibration"]["policy_selection"][
        "policy_qualified_on_selection_cohort"
    ]:
        raise ValueError("Selection policy is unqualified; do not open final scores")
    model = resolve_model(args.bundle, args.reference_manifests, args.model_spec)
    if (
        frozen.get("scoring_model_sha256", file_sha256(args.bundle))
        != model["model_sha256"]
    ):
        raise ValueError("Final model differs from frozen calibration")
    model_paths = [
        Path(p) for p in {**model["artifact_inputs"], **model["implementation_inputs"]}
    ]
    model_paths.append(Path(__file__).with_name("calibration_model.py"))
    if args.output.resolve() in {p.resolve() for p in model_paths}:
        raise ValueError("Do not overwrite research model evidence")
    paths.extend(model_paths)
    import torch

    bundle = torch.load(args.bundle, map_location="cpu", weights_only=True)
    rows = read_manifest(args.cohort)
    observed_crops(rows, model["mode"])
    if args.model_spec:
        head_arrays(
            model,
            file_sha256(args.bundle),
            bundle["labels"],
            bundle["state_dict"]["head.weight"].numpy(),
            bundle["state_dict"]["head.bias"].numpy(),
        )
    references = [r for path in args.reference_manifests for r in read_manifest(path)]
    with np.load(args.scores, allow_pickle=False) as archive:
        if (
            str(archive["model_sha256"]) != model["model_sha256"]
            or archive["labels"].tolist() != bundle["labels"]
            or archive["sample_ids"].tolist() != [r["sample_id"] for r in rows]
        ):
            raise ValueError("Final scores differ from model, labels or cohort order")
        result = evaluate_frozen_policy(
            rows,
            references,
            archive["logits"],
            bundle["labels"],
            frozen["research_calibration"],
            frozen["protected_whole_sources"],
        )
    report = {
        "inputs": {str(p.resolve()): file_sha256(p) for p in paths},
        "final_evaluation": result,
        "scoring_model_sha256": model["model_sha256"],
        "scoring_mode": model["mode"],
    }
    if args.output.exists() and json.loads(args.output.read_text()) != report:
        raise ValueError(
            "Final evidence already exists with different inputs; preserve it"
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            {
                "output": str(args.output),
                "final_rows": result["evaluated_final_rows"],
                "candidate_promoted": False,
            }
        )
    )


if __name__ == "__main__":
    main()
