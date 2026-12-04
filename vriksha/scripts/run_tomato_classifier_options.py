"""Compare full-catalog classifiers across separate tomato photo collections."""

import argparse
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

from run_collection_transfer import logistic
from run_field_photo_study import load_cohort
from run_field_source_addition import scan, screen
from run_tomato_full_catalog import CATALOG_LABELS
from run_tomato_leaf_classifier import PairedPhotos, encode
from run_tomato_lesion_study import baseline_features
from run_tomato_lookalike_study import prepare_named_cases, weights
from run_transfer_refinement import variance_scaled
from vriksha.adaptation import save_json
from vriksha.data import read_manifest
from vriksha.external import file_sha256, paired_accuracy_change
from vriksha.field_intake import taiwan_member
from vriksha.models import image_config, transform
from vriksha.training import partition


TAIWAN_SHA256 = "f623d13a7f0388dada08ca5b5f22716557defce3832f50ff6af7153e0eab676d"


class SmallEncoderPhotos(PairedPhotos):
    def __init__(self, rows):
        self.rows = rows
        self.prepare = transform(image_config("dinov2", "full", 224))


def taiwan_development(args, refs):
    if file_sha256(args.taiwan_archive) != TAIWAN_SHA256:
        raise ValueError("Taiwan archive differs from the publisher's v1 checksum")
    originals = []
    for path in sorted(args.taiwan.rglob("*")):
        if not path.is_file():
            continue
        item = taiwan_member(path.relative_to(args.taiwan).as_posix())
        if item is None:
            raise ValueError("Taiwan folder must contain only the unaugmented originals")
        originals.append({"path": str(path), "source": "taiwan_tomato_v1", "crop": "tomato",
                          "label": item["proposed_label"] or f"unmapped:{item['source_label']}",
                          "publisher_split": item["source_split"]})
    if len(originals) != 622:
        raise ValueError("The Taiwan unaugmented extract is incomplete")
    with ThreadPoolExecutor(max_workers=6) as pool:
        rows = list(pool.map(scan, originals))
    held = [r for r in rows if r["publisher_split"] == "test"]
    dev, excluded = screen(refs + held, [r for r in rows if r["publisher_split"] == "train"], CATALOG_LABELS)
    print(f"Taiwan development groups {len(dev)}; publisher test used for {len(held)} fingerprints", flush=True)
    return dev, excluded


def label_indices(rows):
    return np.asarray([CATALOG_LABELS.index(row["label"]) for row in rows])


def nearest(train, truth, test, fit_weights, k=15):
    similarities = test @ train.T
    neighbors = np.argpartition(similarities, -k, axis=1)[:, -k:]
    votes = fit_weights[neighbors] * np.exp(12 * np.take_along_axis(similarities, neighbors, axis=1))
    classes = (truth[neighbors, None] == np.arange(len(CATALOG_LABELS)))
    return (votes[..., None] * classes).sum(axis=1).argmax(axis=1)


def neural_head(train, truth, test, fit_weights):
    torch.manual_seed(42)
    head = torch.nn.Sequential(torch.nn.Linear(train.shape[1], 256), torch.nn.GELU(),
                               torch.nn.Dropout(.20), torch.nn.Linear(256, len(CATALOG_LABELS)))
    optimizer = torch.optim.AdamW(head.parameters(), lr=.003, weight_decay=.01)
    data, targets = torch.tensor(train, dtype=torch.float32), torch.tensor(truth)
    mass = torch.tensor(fit_weights, dtype=torch.float32)
    for _ in range(35):
        for batch in torch.randperm(len(train)).split(64):
            optimizer.zero_grad()
            loss = torch.nn.functional.cross_entropy(head(data[batch]), targets[batch], reduction="none")
            (loss * mass[batch]).sum().div(mass[batch].sum()).backward()
            optimizer.step()
    with torch.inference_mode():
        return head.eval()(torch.tensor(test, dtype=torch.float32)).argmax(1).numpy()


def compare(train, test, train_rows, small_train=None, small_test=None):
    truth, fit_weights = label_indices(train_rows), weights(train_rows)
    scaled, scaled_test = variance_scaled(train, test, truth, fit_weights)
    with threadpool_limits(limits=4):
        result = {"linear": logistic(train, truth, test, fit_weights).argmax(1),
                  "scaled_linear": logistic(scaled, truth, scaled_test, fit_weights).argmax(1),
                  "rbf_svm": SVC(C=10, gamma=1.0).fit(train, truth, sample_weight=fit_weights).predict(test),
                  "nearest_neighbors": nearest(train, truth, test, fit_weights),
                  "mlp": neural_head(train, truth, test, fit_weights)}
        if small_train is not None:
            result["dinov3_linear"] = logistic(small_train, truth, small_test, fit_weights).argmax(1)
            fusion = np.hstack((train, small_train)) / np.sqrt(2)
            fusion_test = np.hstack((test, small_test)) / np.sqrt(2)
            result["dinov2_dinov3_fusion"] = logistic(fusion, truth, fusion_test, fit_weights).argmax(1)
    return result


def evaluate(predicted, truth, control):
    matrix = confusion_matrix(truth, predicted, labels=range(len(CATALOG_LABELS)))
    return {"correct": int((predicted == truth).sum()), "total": len(truth),
            "macro_f1_observed_classes": float(f1_score(truth, predicted, labels=np.unique(truth), average="macro", zero_division=0)),
            "paired_change_vs_linear": paired_accuracy_change(control == truth, predicted == truth),
            "per_class": {name: {"correct": int(matrix[i, i]), "support": int(matrix[i].sum()),
                                 "predicted": int(matrix[:, i].sum())}
                          for i, name in enumerate(CATALOG_LABELS)}, "confusion": matrix.tolist()}


def prepare_cohorts(args):
    fitting, other, prior_test, _, _ = prepare_named_cases(args)
    all_fit = fitting + other
    lab_indices = [i for i, row in enumerate(all_fit) if row["source"] == "plantvillage"]
    naz_indices = [i for i, row in enumerate(all_fit) if row["source"] == "nazirpur_v1"]
    lab, naz = ([all_fit[i] for i in indices] for indices in (lab_indices, naz_indices))
    dev = read_manifest(args.manifest)
    refs = dev + [row for path in args.reference for row in read_manifest(path)]
    taiwan, exclusions = taiwan_development(args, refs + naz)
    pd_rows = [dict(dev[i]) for i in partition(dev, "train", {"plantdoc"}) if dev[i]["crop"] == "tomato"]
    bd_rows = [dev[i] for i in partition(dev, "train", {"field_tomato_bd"}) if dev[i]["crop"] == "tomato"][:90]
    boxes = {row["group"]: row for row in load_cohort(args.boxes)["cases"]
             if row["split"] == "train" and row.get("reference_box")}
    for row in pd_rows:
        case = boxes.get(row["group"])
        if case and case["original_sha256"] == row["file_sha256"] and case["label"] == row["label"]:
            row["reference_box"] = case["reference_box"]
    field_fit = pd_rows + bd_rows
    if {r["file_sha256"] for r in lab + field_fit} & {r["file_sha256"] for r in naz + taiwan}:
        raise ValueError("A held-out photo appears in fitting")
    return fitting, other, prior_test, field_fit, taiwan, exclusions


def run(args):
    fitting, other, prior_test, field_fit, taiwan, exclusions = prepare_cohorts(args)
    all_fit = fitting + other
    lab_indices = [i for i, row in enumerate(all_fit) if row["source"] == "plantvillage"]
    naz_indices = [i for i, row in enumerate(all_fit) if row["source"] == "nazirpur_v1"]
    lab, naz = ([all_fit[i] for i in indices] for indices in (lab_indices, naz_indices))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    base, encoder = baseline_features(args, fitting + prior_test + other, device)
    base_fit = np.vstack((base[:len(fitting)], base[len(fitting) + len(prior_test):]))
    base_test = base[len(fitting):len(fitting) + len(prior_test)]
    print(f"Encoding {len(field_fit)} field fitting groups and {len(taiwan)} Taiwan test groups", flush=True)
    new, new_encoder = encode(field_fit + taiwan, device)
    if encoder != new_encoder:
        raise ValueError("The DINOv2 feature cache and new features use different encoders")
    field, tai = new[:len(field_fit), 1], new[len(field_fit):, 1]
    train = np.vstack((base_fit[lab_indices], field))
    tests = np.vstack((base_fit[naz_indices], tai))
    small_base = small_new = small_encoder = None
    if args.fusion:
        print("Extracting DINOv3-Small features for the matched encoder comparison", flush=True)
        values, small_encoder = encode(all_fit + prior_test + field_fit + taiwan, device,
                                       dataset=SmallEncoderPhotos, encoder_name="dinov3-small")
        small_base = values[:len(all_fit) + len(prior_test), 1]
        small_new = values[len(small_base):, 1]
    prior = compare(base_fit, base_test, all_fit, small_base[:len(all_fit)] if args.fusion else None,
                    small_base[len(all_fit):] if args.fusion else None)
    field_ref = compare(train, tests, lab + field_fit,
                        np.vstack((small_base[lab_indices], small_new[:len(field_fit)])) if args.fusion else None,
                        np.vstack((small_base[naz_indices], small_new[len(field_fit):])) if args.fusion else None)
    lab_control = compare(base_fit[lab_indices], tests, lab)["linear"]
    scopes = {"plantdoc_bangladesh": (prior_test, prior),
              "nazirpur": (naz, {**{n: p[:len(naz)] for n, p in field_ref.items()}, "plantvillage_only": lab_control[:len(naz)]}),
              "taiwan": (taiwan, {**{n: p[len(naz):] for n, p in field_ref.items()}, "plantvillage_only": lab_control[len(naz):]})}
    report = {"scope": "Development only; whole collections withheld from fitting", "encoders": [encoder, small_encoder],
              "inputs": {str(p): file_sha256(p) for p in (args.manifest, args.nazirpur, args.full_baseline,
                                                           args.taiwan_archive, Path(__file__))}, "labels": CATALOG_LABELS,
              "taiwan_exclusions": exclusions, "field_fit": dict(Counter((r["source"] + "/" + r["label"]) for r in field_fit)),
              "cohorts": {}}
    for name, (rows, predictions) in scopes.items():
        truth = label_indices(rows)
        results = {arm: evaluate(values, truth, predictions["linear"]) for arm, values in predictions.items()}
        report["cohorts"][name] = {"arms": results, "groups": [
            {"group": row["group"], "label": row["label"], "predictions": {arm: CATALOG_LABELS[values[i]]
             for arm, values in predictions.items()}} for i, row in enumerate(rows)]}
        print(name, {arm: (m["correct"], m["total"], round(m["macro_f1_observed_classes"], 3)) for arm, m in results.items()}, flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_json(report, args.output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "nazirpur", "boxes", "baseline", "full-baseline", "cache", "taiwan", "taiwan-archive", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--reference", type=Path, nargs="+", required=True)
    parser.add_argument("--fusion", action="store_true")
    torch.set_num_threads(2)
    run(parser.parse_args())
