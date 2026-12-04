"""Separate score fitting, acceptance selection and unopened final evaluation."""

from collections import Counter, defaultdict

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp, softmax
from scipy.stats import beta

from .catalog import CATALOG
from .external import decontaminate
from .training import wilson_interval

ROLES = {"calibration_fit", "policy_selection", "final_evaluation"}
THRESHOLDS = np.linspace(0.5, 0.99, 50)


def audit_calibration_roles(rows, references, held_sources=()):
    """Check metadata and known overlap; supplied evidence assertions need review.

    Capture IDs must identify related photographs, not one arbitrary ID per file.
    No photograph or prediction is read. This check cannot authenticate an owner
    or independently confirm that capture-group/diagnosis assertions are true.
    """
    if not rows:
        raise ValueError("Declare nonempty candidate cohort metadata")
    issues = []
    identifiers = [row.get("sample_id") for row in rows]
    if any(not value for value in identifiers) or len(set(identifiers)) != len(rows):
        issues.append("missing_or_repeated_sample_ids")
    counts = Counter(row.get("study_role", "") for row in rows)
    for role in ROLES:
        if not counts[role]:
            issues.append(f"missing_role:{role}")
    captures, duplicates = defaultdict(set), defaultdict(set)
    for row in rows:
        role = row.get("study_role", "")
        if row.get("source") in held_sources:
            issues.append("source_is_protected_as_a_whole")
        if role not in ROLES:
            issues.append("unassigned_or_unknown_role")
        if row.get("label") not in CATALOG and row.get("label") != "unsupported":
            issues.append("unverified_condition_mapping")
        for flag in ["capture_verified", "label_verified", "license_verified"]:
            if row.get(flag) not in {True, "True"}:
                issues.append(f"missing_review:{flag}")
        if row.get("crop_input_origin") not in {"observed_user", "not_used"}:
            issues.append("crop_input_not_observed_or_not_declared")
        if not row.get("capture_group"):
            issues.append("missing_capture_identity")
        else:
            captures[row["capture_group"]].add(role)
        if not row.get("group") or not row.get("sha256") or not row.get("dhash"):
            issues.append("missing_duplicate_fingerprints")
        else:
            duplicates[row["group"]].add(role)
        if not row.get("source") or not row.get("evidence_reference"):
            issues.append("missing_source_evidence_reference")
    if any(len(roles) > 1 for roles in captures.values()):
        issues.append("capture_identity_crosses_roles")
    if any(len(roles) > 1 for roles in duplicates.values()):
        issues.append("duplicate_identity_crosses_roles")
    if not any("missing_duplicate_fingerprints" == issue for issue in issues):
        audited, _ = decontaminate(references, rows)
        if any(row["split"] == "quarantine" for row in audited):
            issues.append("overlap_with_reference_or_conflicting_candidate_labels")
        canonical_roles = defaultdict(set)
        for original, canonical in zip(rows, audited):
            canonical_roles[canonical["group"]].add(original.get("study_role", ""))
        if any(len(roles) > 1 for roles in canonical_roles.values()):
            issues.append("decoded_or_near_duplicate_component_crosses_roles")
    return {
        "eligible_for_calibration_content_check": not issues,
        "issues": sorted(set(issues)),
        "rows": len(rows),
        "role_counts": dict(counts),
        "declared_capture_groups": len(captures),
        "source_owner_or_capture_assertions_authenticated": False,
        "photographs_scored": 0,
        "note": "Metadata and conservative exact/dHash overlap checks only. Reviewed assertions are prerequisites, not automatically authenticated evidence. Keep source-level holds and existing reference cohorts out of fitting and selection.",
    }


def _logits(logits):
    values = np.asarray(logits, dtype=np.float64)
    if (
        values.ndim != 2
        or not len(values)
        or values.shape[1] < 2
        or np.isnan(values).any()
        or np.isposinf(values).any()
        or not np.isfinite(values).any(axis=1).all()
    ):
        raise ValueError(
            "Use nonempty matching logits; negative infinity may mask excluded crop labels"
        )
    return values


def fit_temperature(logits, truth):
    """Fit one scalar on declared calibration-fit rows, never policy/final rows."""
    values = _logits(logits)
    truth = np.asarray(truth)
    if (
        truth.shape != (len(values),)
        or not np.issubdtype(truth.dtype, np.integer)
        or np.any((truth < 0) | (truth >= values.shape[1]))
    ):
        raise ValueError("Temperature fitting requires known integer condition labels")
    if not np.isfinite(values[np.arange(len(values)), truth]).all():
        raise ValueError(
            "A supplied crop excludes a reference label; do not calibrate away a wrong crop"
        )

    def loss(log_temperature):
        scaled = values / np.exp(log_temperature)
        return float(
            np.mean(logsumexp(scaled, axis=1) - scaled[np.arange(len(values)), truth])
        )

    result = minimize_scalar(loss, bounds=(-4, 4), method="bounded")
    if not result.success or not np.isfinite(result.fun):
        raise ValueError("Temperature optimization failed")
    before = loss(0)
    log_temperature = float(result.x) if result.fun < before else 0.0
    return {
        "temperature": float(np.exp(log_temperature)),
        "samples": len(values),
        "nll_before": before,
        "nll_after": loss(log_temperature),
        "log_temperature_bounds": [-4, 4],
        "boundary_warning": abs(log_temperature) > 3.99,
        "note": "Temperature scaling preserves logit ranking. Lower fitted NLL is not evidence of independent-field reliability or corrected disease decisions.",
    }


def choose_group_policy(
    probabilities,
    truth,
    sources,
    groups,
    minimum_coverage=0.0,
    minimum_groups=30,
    maximum_group_error=0.1,
    alpha=0.05,
    eligible=None,
):
    """Bound any-error risk per accepted capture group, separately for each source.

    The exact binomial bounds assume independent representative capture groups
    within a source. Bonferroni adjustment covers all fixed thresholds and sources.
    This is a group-level bound, not a guaranteed per-image or regional accuracy.
    Unknown reference labels use -1 and any accepted prediction counts as wrong.
    No fixed coverage floor applies by default. Maximize coverage subject to
    unchanged source-specific group/error evidence requirements.
    """
    p = np.asarray(probabilities, dtype=np.float64)
    y, domains, captures = np.asarray(truth), np.asarray(sources), np.asarray(groups)
    if (
        p.ndim != 2
        or not len(p)
        or not np.isfinite(p).all()
        or (p < 0).any()
        or not np.allclose(p.sum(1), 1)
        or any(a.shape != (len(p),) for a in [y, domains, captures])
        or not np.issubdtype(y.dtype, np.integer)
        or ((y < -1) | (y >= p.shape[1])).any()
        or any(not isinstance(v, str) or not v for v in [*domains, *captures])
        or not 0 <= minimum_coverage <= 1
        or minimum_groups < 1
        or not 0 < maximum_group_error < 1
        or not 0 < alpha < 1
    ):
        raise ValueError(
            "Use valid probabilities, labels, sources, capture groups and declared policy targets"
        )
    group_sources = defaultdict(set)
    for source, group in zip(domains, captures):
        group_sources[group].add(source)
    if any(len(names) != 1 for names in group_sources.values()):
        raise ValueError("Capture IDs must not ambiguously cross sources")
    source_names = sorted(set(domains))
    tail = alpha / (len(THRESHOLDS) * len(source_names))
    correct = p.argmax(1) == y
    if eligible is not None and (np.asarray(eligible).dtype != bool or np.shape(eligible) != (len(p),)):
        raise ValueError("Acceptance eligibility must match score rows")
    candidates = []
    for threshold in THRESHOLDS:
        accepted = p.max(1) >= threshold
        if eligible is not None:
            accepted &= eligible
        by_source = {}
        passes = True
        for source in source_names:
            mask = domains == source
            active_groups = sorted(set(captures[mask & accepted]))
            failures = sum(
                not correct[mask & accepted & (captures == group)].all()
                for group in active_groups
            )
            n = len(active_groups)
            upper = (
                1.0
                if not n or failures == n
                else float(beta.ppf(1 - tail, failures + 1, n - failures))
            )
            image_coverage = float(accepted[mask].mean())
            group_coverage = n / len(set(captures[mask]))
            passed = (
                n >= minimum_groups
                and min(image_coverage, group_coverage) >= minimum_coverage
                and upper <= maximum_group_error
            )
            passes &= passed
            by_source[source] = {
                "images": int(mask.sum()),
                "accepted_images": int((mask & accepted).sum()),
                "image_coverage": image_coverage,
                "accepted_capture_groups": n,
                "group_coverage": group_coverage,
                "groups_with_any_accepted_error": failures,
                "accepted_image_accuracy": float(correct[mask & accepted].mean())
                if n
                else None,
                "simultaneous_group_error_upper_bound": upper,
                "pass": bool(passed),
            }
        candidates.append(
            {
                "threshold": float(threshold),
                "pass": bool(passes),
                "coverage": float(accepted.mean()),
                "by_source": by_source,
            }
        )
    valid = [c for c in candidates if c["pass"]]
    selected = (
        max(
            valid,
            key=lambda c: (
                c["coverage"],
                min(s["group_coverage"] for s in c["by_source"].values()),
                -c["threshold"],
            ),
        )
        if valid
        else None
    )
    return {
        "threshold": selected["threshold"] if selected else 1.01,
        "policy_qualified_on_selection_cohort": bool(selected),
        "coverage": selected["coverage"] if selected else 0.0,
        "selected": selected,
        "candidates": candidates,
        "targets": {
            "minimum_image_and_group_coverage_per_source": minimum_coverage,
            "minimum_accepted_capture_groups_per_source": minimum_groups,
            "maximum_any_error_group_risk": maximum_group_error,
            "familywise_alpha": alpha,
            "fixed_thresholds": THRESHOLDS.tolist(),
            "per_comparison_tail": tail,
        },
        "candidate_promoted": False,
        "note": "Finite-sample capture-group selection rule conditional on truthful independent/representative group identities, reviewed labels and declared sources. It neither authenticates those assumptions nor establishes new-farm, per-image or northern India reliability. A separate final cohort remains unopened.",
    }


def acceptance_metrics(probabilities, truth, labels, threshold, eligible=None):
    """Expose disease-specific coverage and unknown false acceptance separately."""
    p, y = np.asarray(probabilities, dtype=float), np.asarray(truth)
    if (
        p.shape != (len(y), len(labels))
        or not len(y)
        or len(set(labels)) != len(labels)
        or not np.isfinite(p).all()
        or (p < 0).any()
        or not np.allclose(p.sum(1), 1)
        or not np.issubdtype(y.dtype, np.integer)
        or ((y < -1) | (y >= len(labels))).any()
        or not np.isfinite(threshold)
    ):
        raise ValueError(
            "Use matching valid condition scores and known/unsupported labels"
        )
    accepted = p.max(1) >= threshold
    if eligible is not None:
        accepted &= eligible
    correct = p.argmax(1) == y

    def summarize(mask):
        n = int(mask.sum())
        a = int((mask & accepted).sum())
        right = int((mask & accepted & correct).sum())
        return {
            "support": n,
            "accepted": a,
            "coverage": a / n if n else None,
            "accepted_correct": right,
            "accepted_accuracy": right / a if a else None,
            "accepted_accuracy_95_wilson": wilson_interval(right, a),
            "correct_and_accepted_fraction_of_all_cases": right / n if n else None,
            "all_case_accuracy": float(correct[mask].mean()) if n else None,
        }

    healthy_indices = [
        i for i, label in enumerate(labels) if label.endswith("___healthy")
    ]
    healthy = np.isin(y, healthy_indices)
    known = y >= 0
    per_class = {label: summarize(y == i) for i, label in enumerate(labels)}
    return {
        "overall": summarize(np.ones(len(y), dtype=bool)),
        "healthy": summarize(known & healthy),
        "diseased": summarize(known & ~healthy),
        "unsupported": summarize(~known),
        "per_condition": per_class,
        "conditions_with_support_but_no_accepted_cases": [
            label
            for label, metrics in per_class.items()
            if metrics["support"] and not metrics["accepted"]
        ],
        "note": "Selection-cohort descriptive per-image metrics. Wilson intervals assume independent sampled images and are not capture/farm-level guarantees. Report unsupported acceptance and disease coverage even when pooled accepted accuracy is high.",
    }


def fit_declared_calibration(rows, reference_rows, logits, labels, held_sources=(), eligible=None, usable=None):
    """Require three disjoint metadata roles and NaN final scores before any fit."""
    audit = audit_calibration_roles(rows, reference_rows, held_sources)
    if not audit["eligible_for_calibration_content_check"]:
        raise ValueError(
            "Calibration cohorts are not eligible: " + "; ".join(audit["issues"])
        )
    if len(set(labels)) != len(labels) or any(label not in CATALOG for label in labels):
        raise ValueError("Use the model's exact catalog label order")
    values = np.asarray(logits, dtype=np.float64)
    if values.shape != (len(rows), len(labels)):
        raise ValueError("Score rows and model labels differ")
    roles = np.array([row["study_role"] for row in rows])
    final = roles == "final_evaluation"
    if not np.isnan(values[final]).all():
        raise ValueError(
            "Final evaluation scores must remain NaN until the policy is frozen"
        )
    fit, selection = roles == "calibration_fit", roles == "policy_selection"
    truth = np.array(
        [labels.index(row["label"]) if row["label"] in labels else -1 for row in rows]
    )
    if eligible is not None or usable is not None:
        from .tomato_policy import photo_flags

        eligible, usable = photo_flags(eligible, usable, fit | selection)
    fit_mask = fit if usable is None else fit & usable
    calibration = fit_temperature(values[fit_mask], truth[fit_mask])
    probabilities = softmax(
        _logits(values[selection]) / calibration["temperature"], axis=1
    )
    selection_eligibility = None
    if eligible is not None:
        from .tomato_policy import allowed_rows

        selection_eligibility = allowed_rows(probabilities, labels, np.asarray(eligible)[selection])
    policy = choose_group_policy(
        probabilities,
        truth[selection],
        [r["source"] for r, use in zip(rows, selection) if use],
        [r["capture_group"] for r, use in zip(rows, selection) if use],
        eligible=selection_eligibility,
    )
    return {
        "recipe": "separate-temperature-and-capture-policy-v1",
        "role_audit": audit,
        "temperature_fit": calibration,
        "policy_selection": policy,
        "policy_selection_condition_metrics": acceptance_metrics(
            probabilities, truth[selection], labels, policy["threshold"], selection_eligibility
        ),
        "final_rows_unscored": int(final.sum()),
        "candidate_promoted": False,
        "unknown_policy_examples": int((truth[selection] == -1).sum()),
    }


def main():
    """Audit first; optional model-bound scores fit a separate research artifact."""
    import argparse
    import json
    from pathlib import Path

    from .calibration_model import head_arrays, observed_crops, resolve_model
    from .data import read_manifest
    from .external import file_sha256

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--reference-manifests", type=Path, nargs="+", required=True)
    parser.add_argument("--held-source", action="append", default=[])
    parser.add_argument("--scores", type=Path)
    parser.add_argument("--bundle", type=Path)
    parser.add_argument("--model-spec", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if (args.scores is None) != (args.bundle is None):
        parser.error("Supply both --scores and --bundle for calibration fitting")
    if args.model_spec and not args.bundle:
        parser.error("A research model specification requires scores and a bundle")
    paths = [
        args.cohort,
        *args.reference_manifests,
        Path(__file__),
        *([args.scores, args.bundle] if args.scores else []),
        *([args.model_spec] if args.model_spec else []),
    ]
    if args.output.resolve() in {p.resolve() for p in paths}:
        raise ValueError("Do not overwrite input evidence")
    inputs = {str(p.resolve()): file_sha256(p) for p in paths}
    rows = read_manifest(args.cohort)
    references = [r for path in args.reference_manifests for r in read_manifest(path)]
    audit = audit_calibration_roles(rows, references, args.held_source)
    report = {
        "recipe": "calibration-content-audit-and-optional-fit-v1",
        "inputs": inputs,
        "protected_whole_sources": args.held_source,
        "role_audit": audit,
        "calibration_fitted": False,
        "reference_model_or_threshold_modified": False,
        "candidate_promoted": False,
        "photographs_decoded": 0,
    }
    if args.scores and audit["eligible_for_calibration_content_check"]:
        import torch
        from .tomato_policy import RECIPE as TOMATO_RECIPE, check_final_sites

        model = resolve_model(args.bundle, args.reference_manifests, args.model_spec)
        observed_crops(rows, model["mode"])
        if model["mode"] == TOMATO_RECIPE:
            check_final_sites(rows, references)
            sidecar_path = args.scores.with_suffix(args.scores.suffix + ".json")
            sidecar = json.loads(sidecar_path.read_bytes())
            if (sidecar["stage"] != "calibration"
                    or sidecar["score_archive_sha256"] != inputs[str(args.scores.resolve())]
                    or any(sidecar["inputs"].get(str(path.resolve())) != inputs[str(path.resolve())]
                           for path in [args.cohort, args.bundle, *args.reference_manifests])):
                raise ValueError("Use the score archive from the exact calibration run")
            if sidecar_path.resolve() == args.output.resolve():
                raise ValueError("Do not overwrite calibration scoring evidence")
            inputs[str(sidecar_path.resolve())] = file_sha256(sidecar_path)
        model_paths = [
            Path(p)
            for p in {**model["artifact_inputs"], **model["implementation_inputs"]}
        ]
        model_paths.append(Path(__file__).with_name("calibration_model.py"))
        if args.output.resolve() in {p.resolve() for p in model_paths}:
            raise ValueError("Do not overwrite research model evidence")
        inputs.update({str(p.resolve()): file_sha256(p) for p in model_paths})
        bundle = torch.load(args.bundle, map_location="cpu", weights_only=True)
        if bundle["training_manifest"] not in {
            inputs[str(p.resolve())] for p in args.reference_manifests
        }:
            raise ValueError(
                "Include the model's exact training manifest among references"
            )
        if model["mode"] == "supplied_crop":
            head_arrays(
                model,
                file_sha256(args.bundle),
                bundle["labels"],
                bundle["state_dict"]["head.weight"].numpy(),
                bundle["state_dict"]["head.bias"].numpy(),
            )
        with np.load(args.scores, allow_pickle=False) as scores:
            if (
                str(scores["model_sha256"]) != model["model_sha256"]
                or scores["labels"].tolist() != bundle["labels"]
                or scores["sample_ids"].tolist() != [r["sample_id"] for r in rows]
            ):
                raise ValueError(
                    "Scores do not match the frozen model, label order and exact cohort rows"
                )
            eligibility = {}
            if model["mode"] == TOMATO_RECIPE:
                eligibility = {"eligible": scores["eligible"], "usable": scores["usable"]}
            fitted = fit_declared_calibration(rows, references, scores["logits"], bundle["labels"],
                                              args.held_source, **eligibility)
        report.update(
            calibration_fitted=True,
            research_calibration=fitted,
            scoring_model_sha256=model["model_sha256"],
            scoring_mode=model["mode"],
        )
    elif args.scores:
        report["scores_not_opened_because_roles_are_ineligible"] = True
    if args.output.exists() and json.loads(args.output.read_text()) != report:
        raise ValueError(
            "Different input evidence already exists at output; use a new path"
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            {
                "output": str(args.output),
                "eligible": audit["eligible_for_calibration_content_check"],
                "issues": audit["issues"],
                "calibration_fitted": report["calibration_fitted"],
            }
        )
    )


if __name__ == "__main__":
    main()
