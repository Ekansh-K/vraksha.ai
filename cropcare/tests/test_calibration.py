import csv
import json
from copy import deepcopy

import numpy as np
import pytest
from cropcare.calibration import (
    THRESHOLDS,
    acceptance_metrics,
    audit_calibration_roles,
    choose_group_policy,
    fit_declared_calibration,
    fit_temperature,
)
from scipy.special import softmax

LABELS = ["Potato___Early_blight", "Potato___Late_blight"]


def cohort_fixture():
    rng = np.random.default_rng(21)
    rows, values = [], []
    for role, count in [
        ("calibration_fit", 100),
        ("policy_selection", 100),
        ("final_evaluation", 30),
    ]:
        for j in range(count):
            i = len(rows)
            rows.append(
                {
                    "sample_id": f"photo-{i}",
                    "group": f"duplicate-{i}",
                    "capture_group": f"session-{i}",
                    "source": "new-source",
                    "study_role": role,
                    "label": LABELS[j % 2],
                    "crop": "potato",
                    "capture_verified": True,
                    "label_verified": True,
                    "license_verified": True,
                    "crop_input_origin": "not_used",
                    "evidence_reference": "SYNTHETIC TEST ONLY",
                    "sha256": f"decoded-{i}",
                    "dhash": f"{rng.integers(0, 2**63):016x}",
                    "leaf": "",
                    "official_split": "",
                    "split": "test",
                }
            )
            correct = [4.0, -4.0] if j % 2 == 0 else [-4.0, 4.0]
            if role == "calibration_fit" and j % 10 == 0:
                correct = correct[::-1]
            if role == "final_evaluation":
                correct = [np.nan, np.nan]
            values.append(correct)
    return rows, np.array(values)


def test_temperature_reduces_overconfidence_without_changing_rankings():
    values = np.tile([8.0, -8.0], (100, 1))
    truth = np.array([0] * 90 + [1] * 10)
    fit = fit_temperature(values, truth)
    assert fit["temperature"] > 1
    assert fit["nll_after"] < fit["nll_before"]
    assert np.array_equal((values / fit["temperature"]).argmax(1), values.argmax(1))
    with pytest.raises(ValueError, match="wrong crop"):
        fit_temperature(np.array([[2.0, -np.inf]]), np.array([1]))
    with pytest.raises(ValueError, match="known integer"):
        fit_temperature(values, np.full(100, -1))


def test_no_fixed_coverage_floor_but_error_and_group_requirements_remain():
    p = np.vstack([np.tile([0.99, 0.01], (80, 1)), np.tile([0.5, 0.5], (920, 1))])
    truth = np.array([0] * 80 + [-1] * 920)
    groups = [f"capture-{i}" for i in range(1000)]
    actual = choose_group_policy(p, truth, ["source"] * 1000, groups)
    assert actual["policy_qualified_on_selection_cohort"]
    assert actual["coverage"] == pytest.approx(0.08)
    assert actual["targets"]["minimum_image_and_group_coverage_per_source"] == 0
    assert (
        actual["selected"]["by_source"]["source"]["groups_with_any_accepted_error"] == 0
    )
    old_floor = choose_group_policy(
        p, truth, ["source"] * 1000, groups, minimum_coverage=0.2
    )
    assert not old_floor["policy_qualified_on_selection_cohort"]


def test_policy_uses_simultaneous_capture_bounds_and_fails_on_pseudoreplication():
    p = np.tile([0.99, 0.01], (80, 1))
    truth = np.zeros(80, dtype=int)
    sources = ["field"] * 80
    independent = [f"capture-{i}" for i in range(80)]
    policy = choose_group_policy(p, truth, sources, independent)
    assert policy["policy_qualified_on_selection_cohort"]
    bound = policy["selected"]["by_source"]["field"][
        "simultaneous_group_error_upper_bound"
    ]
    assert bound == pytest.approx(1 - (0.05 / len(THRESHOLDS)) ** (1 / 80))
    assert policy["coverage"] == 1
    repeated = choose_group_policy(
        np.repeat(p, 5, axis=0),
        np.repeat(truth, 5),
        ["field"] * 400,
        ["same-session"] * 400,
    )
    assert repeated["threshold"] == 1.01
    assert repeated["coverage"] == 0
    assert (
        repeated["candidates"][0]["by_source"]["field"]["accepted_capture_groups"] == 1
    )


def test_one_failed_source_and_unknown_inputs_cannot_be_hidden_by_pooled_accuracy():
    p = np.tile([0.99, 0.01], (200, 1))
    domains = ["easy"] * 160 + ["hard"] * 40
    truth = np.array([0] * 160 + [-1] * 40)
    policy = choose_group_policy(
        p, truth, domains, [f"capture-{i}" for i in range(200)]
    )
    assert not policy["policy_qualified_on_selection_cohort"]
    assert policy["threshold"] == 1.01
    assert policy["candidates"][0]["by_source"]["hard"]["accepted_image_accuracy"] == 0


def test_declared_roles_fit_separately_and_do_not_score_final_rows():
    rows, values = cohort_fixture()
    result = fit_declared_calibration(rows, [], values, LABELS)
    assert result["temperature_fit"]["samples"] == 100
    assert result["final_rows_unscored"] == 30
    assert not result["candidate_promoted"]
    assert not result["role_audit"]["source_owner_or_capture_assertions_authenticated"]
    changed = values.copy()
    changed[-1] = [1, 0]
    with pytest.raises(ValueError, match="must remain NaN"):
        fit_declared_calibration(rows, [], changed, LABELS)
    with pytest.raises(ValueError, match="source_is_protected"):
        fit_declared_calibration(rows, [], values, LABELS, ["new-source"])


def test_role_audit_catches_capture_duplicate_and_historical_overlap():
    rows, _ = cohort_fixture()
    cross = deepcopy(rows)
    cross[-1]["capture_group"] = cross[0]["capture_group"]
    assert (
        "capture_identity_crosses_roles" in audit_calibration_roles(cross, [])["issues"]
    )
    cross = deepcopy(rows)
    cross[-1]["sha256"] = cross[0]["sha256"]
    cross[-1]["label"] = cross[0]["label"]
    assert (
        "decoded_or_near_duplicate_component_crosses_roles"
        in audit_calibration_roles(cross, [])["issues"]
    )
    assert (
        "overlap_with_reference_or_conflicting_candidate_labels"
        in audit_calibration_roles(
            rows, [dict(rows[0], source="old-training", split="train")]
        )["issues"]
    )
    rows[0]["crop_input_origin"] = "manifest_oracle"
    rows[0]["capture_verified"] = False
    checked = audit_calibration_roles(rows, [])
    assert not checked["eligible_for_calibration_content_check"]
    assert "crop_input_not_observed_or_not_declared" in checked["issues"]
    assert "missing_review:capture_verified" in checked["issues"]


def test_score_and_group_validation_rejects_incompatible_inputs():
    with pytest.raises(ValueError, match="ambiguously"):
        choose_group_policy(
            np.array([[1.0, 0.0], [1.0, 0.0]]),
            np.array([0, 0]),
            ["a", "b"],
            ["same", "same"],
        )
    with pytest.raises(ValueError, match="valid probabilities"):
        choose_group_policy(
            softmax(np.ones((2, 2)), axis=1),
            np.array([0, 3]),
            ["a", "a"],
            ["one", "two"],
        )


def test_command_does_not_open_scores_for_ineligible_cohorts(tmp_path, monkeypatch):
    from cropcare.calibration import main

    rows, _ = cohort_fixture()
    rows[0]["label_verified"] = False
    cohort = tmp_path / "cohort.csv"
    with cohort.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    reference = tmp_path / "reference.csv"
    reference.write_text("label,sha256,dhash,leaf,source,split\n")
    scores = tmp_path / "scores.npz"
    scores.write_bytes(b"Invalid archive must not be opened")
    bundle = tmp_path / "bundle.pt"
    bundle.write_bytes(b"Invalid bundle must not be loaded")
    output = tmp_path / "checked.json"
    arguments = [
        "calibration",
        "--cohort",
        str(cohort),
        "--reference-manifests",
        str(reference),
        "--scores",
        str(scores),
        "--bundle",
        str(bundle),
        "--output",
        str(output),
    ]
    monkeypatch.setattr("sys.argv", arguments)
    main()
    checked = json.loads(output.read_text())
    assert not checked["calibration_fitted"]
    assert checked["scores_not_opened_because_roles_are_ineligible"]
    assert not checked["reference_model_or_threshold_modified"]
    arguments[-1] = str(cohort)
    monkeypatch.setattr("sys.argv", arguments)
    with pytest.raises(ValueError, match="overwrite input"):
        main()


def test_command_binds_scores_to_model_and_exact_row_order(tmp_path, monkeypatch):
    import torch
    from cropcare.calibration import main
    from cropcare.external import file_sha256

    rows, values = cohort_fixture()
    cohort = tmp_path / "cohort.csv"
    with cohort.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    reference = tmp_path / "reference.csv"
    reference.write_text("label,sha256,dhash,leaf,source,split\n")
    bundle = tmp_path / "bundle.pt"
    torch.save({"training_manifest": file_sha256(reference), "labels": LABELS}, bundle)
    scores = tmp_path / "scores.npz"
    data = {
        "logits": values,
        "labels": np.array(LABELS),
        "sample_ids": np.array([r["sample_id"] for r in rows]),
        "model_sha256": np.array(file_sha256(bundle)),
    }
    np.savez(scores, **data)
    output = tmp_path / "fitted.json"
    arguments = [
        "calibration",
        "--cohort",
        str(cohort),
        "--reference-manifests",
        str(reference),
        "--scores",
        str(scores),
        "--bundle",
        str(bundle),
        "--output",
        str(output),
    ]
    monkeypatch.setattr("sys.argv", arguments)
    main()
    result = json.loads(output.read_text())
    assert result["calibration_fitted"]
    assert result["research_calibration"]["final_rows_unscored"] == 30
    assert not result["candidate_promoted"]
    data["sample_ids"] = data["sample_ids"][::-1]
    np.savez(scores, **data)
    arguments[-1] = str(tmp_path / "mismatched.json")
    monkeypatch.setattr("sys.argv", arguments)
    with pytest.raises(ValueError, match="exact cohort rows"):
        main()


def test_high_accepted_accuracy_cannot_hide_zero_disease_coverage():
    labels = ["Potato___healthy", "Potato___Early_blight"]
    scores = np.array([[0.99, 0.01], [0.6, 0.4], [0.55, 0.45]])
    metrics = acceptance_metrics(scores, np.array([0, 1, -1]), labels, 0.9)
    assert metrics["overall"]["accepted_accuracy"] == 1
    assert metrics["healthy"]["coverage"] == 1
    assert metrics["diseased"]["coverage"] == 0
    assert metrics["unsupported"]["accepted"] == 0
    assert metrics["conditions_with_support_but_no_accepted_cases"] == [labels[1]]
    assert metrics["diseased"]["accepted_accuracy"] is None
    abstain = acceptance_metrics(scores, np.array([0, 1, -1]), labels, 1.01)
    assert abstain["overall"]["accepted_accuracy_95_wilson"] is None


def test_unsupported_accepted_predictions_are_counted_as_errors():
    metrics = acceptance_metrics(np.array([[0.99, 0.01]]), np.array([-1]), LABELS, 0.9)
    assert metrics["unsupported"]["coverage"] == 1
    assert metrics["unsupported"]["accepted_accuracy"] == 0
    assert metrics["overall"]["accepted_correct"] == 0


def test_final_evaluation_keeps_frozen_policy_and_rejects_selection_contamination():
    from cropcare.calibration_evaluation import evaluate_frozen_policy

    rows, logits = cohort_fixture()
    fit = fit_declared_calibration(rows, [], logits, LABELS)
    assert fit["policy_selection"]["policy_qualified_on_selection_cohort"]
    final = np.full_like(logits, np.nan)
    for i, row in enumerate(rows):
        if row["study_role"] == "final_evaluation":
            final[i] = [5, -5] if row["label"] == LABELS[0] else [-5, 5]
    frozen = deepcopy(fit)
    report = evaluate_frozen_policy(rows, [], final, LABELS, fit)
    assert fit == frozen
    assert report["threshold_used"] == fit["policy_selection"]["threshold"]
    assert report["temperature_used"] == fit["temperature_fit"]["temperature"]
    assert not report["threshold_reselected"]
    assert not report["temperature_refitted"]
    assert report["evaluated_final_rows"] == 30
    assert report["overall_acceptance"]["overall"]["accepted_accuracy"] == 1
    assert report["capture_group_error_results"]["new-source"]["accepted_groups"] == 30
    final[0] = [5, -5]
    with pytest.raises(ValueError, match="fitting/selection rows NaN"):
        evaluate_frozen_policy(rows, [], final, LABELS, fit)
    final[0] = np.nan
    fit["policy_selection"]["policy_qualified_on_selection_cohort"] = False
    with pytest.raises(ValueError, match="unopened"):
        evaluate_frozen_policy(rows, [], final, LABELS, fit)


def test_final_command_rejects_unfitted_policy_before_opening_scores(
    tmp_path, monkeypatch
):
    from cropcare.calibration_evaluation import main

    report = tmp_path / "calibration.json"
    report.write_text(json.dumps({"calibration_fitted": False}))
    arguments = [
        "final",
        "--calibration-report",
        str(report),
        "--scores",
        str(tmp_path / "must-not-be-opened.npz"),
        "--cohort",
        str(tmp_path / "cohort.csv"),
        "--bundle",
        str(tmp_path / "model.pt"),
        "--reference-manifests",
        str(tmp_path / "reference.csv"),
        "--output",
        str(tmp_path / "evaluation.json"),
    ]
    monkeypatch.setattr("sys.argv", arguments)
    with pytest.raises(ValueError, match="do not open final"):
        main()
    assert not (tmp_path / "evaluation.json").exists()


def test_final_command_binds_original_calibration_evidence(tmp_path, monkeypatch):
    import torch
    from cropcare.calibration import main as fit_main
    from cropcare.calibration_evaluation import main as final_main
    from cropcare.external import file_sha256

    rows, values = cohort_fixture()
    cohort = tmp_path / "cohort.csv"
    with cohort.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    reference = tmp_path / "reference.csv"
    reference.write_text("label,sha256,dhash,leaf,source,split\n")
    bundle = tmp_path / "bundle.pt"
    torch.save({"training_manifest": file_sha256(reference), "labels": LABELS}, bundle)
    data = {
        "logits": values,
        "labels": np.array(LABELS),
        "sample_ids": np.array([r["sample_id"] for r in rows]),
        "model_sha256": np.array(file_sha256(bundle)),
    }
    scores = tmp_path / "fit.npz"
    np.savez(scores, **data)
    calibrated = tmp_path / "calibrated.json"
    monkeypatch.setattr(
        "sys.argv",
        [
            "fit",
            "--cohort",
            str(cohort),
            "--reference-manifests",
            str(reference),
            "--scores",
            str(scores),
            "--bundle",
            str(bundle),
            "--output",
            str(calibrated),
        ],
    )
    fit_main()
    final = np.full_like(values, np.nan)
    for i, row in enumerate(rows):
        if row["study_role"] == "final_evaluation":
            final[i] = [5, -5] if row["label"] == LABELS[0] else [-5, 5]
    data["logits"] = final
    scores = tmp_path / "final.npz"
    np.savez(scores, **data)
    output = tmp_path / "evaluated.json"
    arguments = [
        "final",
        "--calibration-report",
        str(calibrated),
        "--scores",
        str(scores),
        "--cohort",
        str(cohort),
        "--bundle",
        str(bundle),
        "--reference-manifests",
        str(reference),
        "--output",
        str(output),
    ]
    monkeypatch.setattr("sys.argv", arguments)
    final_main()
    checked = json.loads(output.read_text())
    assert checked["final_evaluation"]["evaluated_final_rows"] == 30
    assert not checked["final_evaluation"]["candidate_promoted"]
    reference.write_text(reference.read_text() + "Changed reference evidence")
    with pytest.raises(ValueError, match="differ from the frozen"):
        final_main()
    assert json.loads(output.read_text()) == checked
