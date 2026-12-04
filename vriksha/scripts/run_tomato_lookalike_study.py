"""Compare selected-leaf tomato heads on a fixed development cohort."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits

from compare_field_encoders import token_descriptor
from run_collection_transfer import fit_logistic, logistic
from run_field_source_addition import screen
from run_tomato_leaf_classifier import LABELS, PREPROCESS, RAW_SCORE, encode, prepare_cases
from vriksha.adaptation import save_json
from vriksha.catalog import CATALOG
from vriksha.data import manifest_digest
from vriksha.external import file_sha256, paired_accuracy_change
from vriksha.representation import source_class_weights, training_groups


OTHER = "other_tomato_condition"
OTHER_LABELS = tuple(sorted(label for label, info in CATALOG.items()
                            if info["crop"] == "tomato" and label not in LABELS))


def describe_patches(model, _name, images):
    tokens = model(pixel_values=images).last_hidden_state.float()
    spread = torch.nn.functional.normalize(tokens[:, 1:].std(dim=1, unbiased=False), dim=1)
    return torch.cat((token_descriptor(tokens, 1), spread), dim=1)


def weights(rows):
    return source_class_weights(rows, range(len(rows)))


def measure(scores, truth, rows, control):
    predicted = scores.argmax(axis=1)
    answered = (predicted < len(LABELS)) & (scores.max(axis=1) >= RAW_SCORE)
    known = truth >= 0
    correct = predicted == truth
    return {
        "known_correct": int((known & correct).sum()),
        "known_total": int(known.sum()),
        "known_macro_f1": float(f1_score(truth[known], predicted[known], labels=range(len(LABELS)),
                                         average="macro", zero_division=0)),
        "known_change": paired_accuracy_change(control[known], correct[known]),
        "per_class": {
            label: {
                "total": int((truth == index).sum()),
                "correct": int(((truth == index) & correct).sum()),
                "answered_correct": int(((truth == index) & correct & answered).sum()),
                "predicted": dict(Counter(map(int, predicted[truth == index]))),
            }
            for index, label in enumerate(LABELS)
        },
        "raw_score": {"correct": int((answered & correct).sum()), "answered": int(answered.sum()),
                      "lookalike_answered": int((answered & ~known).sum()), "lookalike_total": int((~known).sum()),
                      "healthy_false_disease": int((answered & (truth == 2) & (predicted < 2)).sum())},
        "lookalikes": {
            label: {"answers": int(sum(keep and row["label"] == label for row, keep in zip(rows, answered))),
                    "total": sum(row["label"] == label for row in rows)}
            for label in sorted({row["label"] for row in rows} - set(LABELS))
        },
    }


def prepare_named_cases(args):
    fit, test, rows, refs, exclusions = prepare_cases(args)
    lab = [row for row in rows if row["source"] == "plantvillage" and row["label"] in OTHER_LABELS]
    negatives = [lab[i] for i in training_groups(lab, OTHER_LABELS, max_per_class=60)]
    chosen_groups = {row["group"] for row in negatives}
    remaining_refs = [row for row in rows if row["group"] not in chosen_groups]
    remaining_refs += refs[len(rows):] + [row for row in fit if row["source"] != "plantvillage"]
    negatives, negative_exclusions = screen(remaining_refs, negatives, OTHER_LABELS)
    if {row["label"] for row in negatives} != set(OTHER_LABELS):
        raise ValueError("The screened look-alikes lack a catalog condition")
    fit_hashes = {row["file_sha256"] for row in fit + negatives}
    if fit_hashes & {row["file_sha256"] for row in test}:
        raise ValueError("A fitting photo crosses into the comparison cohort")

    reference = json.loads(args.baseline.read_bytes())
    if [(r["group"], r["source"], r["label"]) for r in test] != [
        (r["group"], r["source"], r["label"]) for r in reference["test_groups"]
    ]:
        raise ValueError("The comparison cohort differs from the saved selected-leaf run")
    return fit, negatives, test, reference, {"nazirpur": exclusions, "lookalikes": negative_exclusions}


def pooled_class_mass_weights(labels, weights, pooled_truth, pooled_weights):
    weights = weights.copy()
    for label in np.unique(labels):
        named = labels == label
        mass = pooled_weights[pooled_truth == min(label, len(LABELS))].sum()
        weights[named] *= mass / weights[named].sum() / (len(OTHER_LABELS) if label >= len(LABELS) else 1)
    return weights


def run(args):
    fit, negatives, test, reference, exclusions = prepare_named_cases(args)
    print(f"Encoding {len(fit)} target fitting groups, {len(negatives)} look-alikes and {len(test)} test groups", flush=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    values, encoder = encode(fit + test + negatives, device, describe_patches)
    base = values[:, 1, :1536]
    patch = values[:, 1] / np.sqrt(2)
    test_end = len(fit) + len(test)
    base_fit, base_test = base[:len(fit)], base[len(fit):test_end]
    truth = np.asarray([LABELS.index(row["label"]) for row in fit])
    expected = np.asarray([LABELS.index(row["label"]) if row["label"] in LABELS else -1 for row in test])
    pooled = fit + [dict(row, label=OTHER) for row in negatives]
    pooled_weights = weights(pooled)
    full_fit = np.concatenate((base_fit, base[test_end:]))
    pooled_truth = np.asarray([(*LABELS, OTHER).index(row["label"]) for row in pooled])
    named_labels = (*LABELS, *OTHER_LABELS)
    named_truth = np.asarray([named_labels.index(row["label"]) for row in fit + negatives])

    with threadpool_limits(limits=4):
        control = logistic(base_fit, truth, base_test, weights(fit))
        pooled_scores = logistic(full_fit, pooled_truth, base_test, pooled_weights)
        named_weights = pooled_class_mass_weights(named_truth, weights(fit + negatives), pooled_truth, pooled_weights)
        named_head = fit_logistic(full_fit, named_truth, named_weights)
        named_scores = named_head.predict_proba(base_test)
        patch_scores = logistic(patch[:len(fit)], truth, patch[len(fit):test_end], weights(fit))
        spots = truth < 2
        spot_rows = [row for row, use in zip(fit, spots) if use]
        specialist = logistic(base_fit[spots], truth[spots], base_test, weights(spot_rows))
    specialist_scores = control.copy()
    specialist_scores[:, :2] = control[:, :2].sum(axis=1, keepdims=True) * specialist
    scores = {"baseline": control, "patch_spread": patch_scores, "spot_specialist": specialist_scores,
              "pooled_lookalikes": pooled_scores,
              "named_lookalikes": np.column_stack((named_scores[:, :3], named_scores[:, 3:].sum(axis=1)))}
    saved = np.asarray([row["scores"]["leaf_crop"] for row in reference["test_groups"]])
    if not np.array_equal(control.argmax(axis=1), saved.argmax(axis=1)):
        raise ValueError("Baseline top labels differ from the saved selected-leaf run")

    results = {name: measure(values, expected, test, control.argmax(axis=1) == expected)
               for name, values in scores.items()}
    output = {
        "scope": "Previously inspected development cohorts; photo groups, no release evaluation",
        "protocol": {"encoder": encoder, "preprocess": PREPROCESS, "device": device, "raw_score": RAW_SCORE,
                     "manifest_sha256": manifest_digest(args.manifest), "runner_sha256": file_sha256(__file__),
                     "baseline_sha256": file_sha256(args.baseline), "candidate_sha256": file_sha256(args.nazirpur),
                     "boxes_sha256": file_sha256(args.boxes),
                     "reference_sha256": {str(path): manifest_digest(path) for path in args.reference},
                     "max_baseline_score_difference": float(np.abs(saved - control).max())},
        "labels": {"scored": (*LABELS, OTHER), "lookalike_fit": OTHER_LABELS},
        "training_counts": dict(Counter(f"{row['source']}/{row['label']}" for row in fit + negatives)),
        "exclusions": exclusions,
        "arms": results,
        "test_groups": [
            {"group": row["group"], "source": row["source"], "label": row["label"],
             "scores": {name: values[i].tolist() for name, values in scores.items()}}
            for i, row in enumerate(test)
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_json(output, args.output)
    save_json({"encoder": encoder, "preprocess": PREPROCESS, "labels": named_labels,
               "coefficients": named_head.coef_.tolist(), "intercept": named_head.intercept_.tolist(),
               "comparison_sha256": file_sha256(args.output)}, args.output.with_name("research-head.json"))
    for name, metrics in results.items():
        print(name, json.dumps({key: value for key, value in metrics.items() if key != "lookalikes"}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "nazirpur", "boxes", "baseline", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--reference", nargs="+", required=True, type=Path)
    torch.set_num_threads(2)
    run(parser.parse_args())
