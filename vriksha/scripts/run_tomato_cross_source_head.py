"""Test whether a tomato classifier benefits from pairing same-label photos across sources."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from run_tomato_camera_augmentation import descriptors
from run_tomato_classifier_options import evaluate, label_indices
from run_tomato_full_catalog import CATALOG_LABELS
from run_tomato_lookalike_study import weights
from run_tomato_siglip2 import prepare_matched_study
from vriksha.adaptation import save_json
from vriksha.external import file_sha256


SEEDS = (42, 43, 44)
CONTRAST_WEIGHT = .20


def cross_source_loss(hidden, truth, source, mass):
    same_label = truth[:, None] == truth[None, :]
    positive = same_label & (source[:, None] != source[None, :])
    valid = positive.any(1)
    if not valid.any():
        return hidden.new_zeros(())
    feature = F.normalize(hidden, dim=1)
    similarity = (feature @ feature.T)[valid] / .10
    allowed = (~same_label | positive)[valid]
    positive = positive[valid]
    target = (similarity * positive).sum(1) / positive.sum(1)
    losses = similarity.masked_fill(~allowed, -torch.inf).logsumexp(1) - target
    return (losses * mass[valid]).sum() / mass[valid].sum()


def fit(train, test, labels, sources, sample_weight, seed, strength):
    torch.manual_seed(seed)
    hidden = torch.nn.Linear(train.shape[1], 256)
    predict = torch.nn.Linear(256, len(CATALOG_LABELS))
    parameters = list(hidden.parameters()) + list(predict.parameters())
    optimizer = torch.optim.AdamW(parameters, lr=.003, weight_decay=.01)
    images = torch.as_tensor(train, dtype=torch.float32)
    targets = torch.as_tensor(labels)
    source = torch.as_tensor(sources)
    mass = torch.as_tensor(sample_weight, dtype=torch.float32)
    for _ in range(35):
        for batch in torch.randperm(len(train)).split(128):
            optimizer.zero_grad()
            embedding = F.gelu(hidden(images[batch]))
            losses = F.cross_entropy(predict(F.dropout(embedding, p=.20, training=True)), targets[batch], reduction="none")
            loss = (losses * mass[batch]).sum() / mass[batch].sum()
            if strength:
                loss = loss + strength * cross_source_loss(embedding, targets[batch], source[batch], mass[batch])
            loss.backward()
            optimizer.step()
    with torch.inference_mode():
        return predict(F.gelu(hidden(torch.as_tensor(test, dtype=torch.float32)))).softmax(1).numpy()


def run(args):
    prior, rows, cohorts = prepare_matched_study(args)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Validating the saved camera-view features", flush=True)
    cached, encoder = descriptors(rows, device, args.cache)
    features = cached["balanced"][:, 0]
    report = {"scope": "Previously inspected development photos; balanced DINOv2-Base features and all ten labels",
              "labels": CATALOG_LABELS, "encoder": encoder, "seeds": SEEDS, "contrast_weight": CONTRAST_WEIGHT,
              "feature_cache_sha256": file_sha256(args.cache), "baseline_sha256": file_sha256(args.previous), "cohorts": {}}
    for name, (train, test) in cohorts.items():
        training = [rows[i] for i in train]
        labels = label_indices(training)
        expected = label_indices([rows[i] for i in test])
        _, sources = np.unique([row["source"] for row in training], return_inverse=True)
        fit_weights = weights(training)
        print(f"Fitting the two matched neural heads for {name}", flush=True)
        by_seed = {arm: [fit(features[train], features[test], labels, sources, fit_weights, seed, strength)
                         for seed in SEEDS]
                   for arm, strength in (("mlp", 0.), ("cross_source_mlp", CONTRAST_WEIGHT))}
        predicted = {arm: np.mean(probabilities, axis=0).argmax(1) for arm, probabilities in by_seed.items()}
        saved = prior["cohorts"][name]["groups"]
        predicted["existing_linear"] = np.asarray([CATALOG_LABELS.index(row["predictions"]["linear"]) for row in saved])
        arms = {arm: evaluate(values, expected, predicted["mlp"]) for arm, values in predicted.items()}
        report["cohorts"][name] = {"arms": arms,
                                   "correct_by_seed": {arm: [int((p.argmax(1) == expected).sum()) for p in probabilities]
                                                       for arm, probabilities in by_seed.items()},
                                   "groups": [{"group": rows[i]["group"], "label": rows[i]["label"],
                                               "predictions": {arm: CATALOG_LABELS[values[j]] for arm, values in predicted.items()}}
                                              for j, i in enumerate(test)]}
        print(name, {arm: (m["correct"], round(m["macro_f1_observed_classes"], 3)) for arm, m in arms.items()}, flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_json(report, args.output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "nazirpur", "boxes", "baseline", "taiwan", "taiwan-archive", "previous", "cache", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True, nargs="+")
    torch.set_num_threads(2)
    run(parser.parse_args())
