"""Compare frozen SigLIP 2 and DINOv2 on matched ten-class tomato studies."""

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits
from torch.utils.data import DataLoader

from compare_field_encoders import features, load_encoder
from run_collection_transfer import logistic
from run_tomato_classifier_options import evaluate, label_indices, prepare_cohorts
from run_tomato_full_catalog import CATALOG_LABELS
from run_tomato_leaf_classifier import PairedPhotos
from run_tomato_lookalike_study import weights
from vriksha.adaptation import save_json
from vriksha.external import file_sha256
from vriksha.models import image_config, transform


SIGLIP = "timm/vit_base_patch16_siglip_224.v2_webli"
SIGLIP_REVISION = "4c3661e5ac879a276ddc5ddc6d3f0ecc78fd5d82"
SIGLIP_SHA256 = "9106b0d8d9d02ea90fc3571fffd1557cf444736f695ee40b1e57c856bc3d9494"


class SelectedLeaves(PairedPhotos):
    def __init__(self, rows, prepare):
        self.rows = rows
        self.prepare = prepare

    def __getitem__(self, index):
        _, leaf = self.views(index)
        return self.prepare(leaf)


@torch.inference_mode()
def encode(rows, model, prepare, describe, device):
    started = time.perf_counter()
    model.to(device).eval()
    batches = []
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    for batch in DataLoader(SelectedLeaves(rows, prepare), batch_size=8):
        with torch.autocast(device_type=device, dtype=torch.float16, enabled=device == "cuda"):
            descriptors = describe(model, batch.to(device))
        batches.append(descriptors.float().cpu().numpy())
    values = np.concatenate(batches)
    if values.shape[0] != len(rows) or values.ndim != 2 or not np.isfinite(values).all():
        raise ValueError("Invalid selected-leaf descriptors")
    stats = {"rows": len(rows), "batch_size": 8, "seconds_with_preprocessing": time.perf_counter() - started,
             "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20 if device == "cuda" else None}
    return values, stats


def prepare_matched_study(args):
    prior = json.loads(args.previous.read_bytes())
    if list(CATALOG_LABELS) != prior["labels"] or any(
        file_sha256(path) not in prior["inputs"].values() for path in (args.manifest, args.nazirpur, args.taiwan_archive)
    ):
        raise ValueError("The previous baseline used a different label or source inventory")
    fitting, other, prior_test, field, taiwan, _ = prepare_cohorts(args)
    if dict(Counter(f"{r['source']}/{r['label']}" for r in field)) != prior["field_fit"]:
        raise ValueError("Field fitting groups changed")
    fit = fitting + other
    rows = fit + prior_test + field + taiwan
    lab = [i for i, row in enumerate(fit) if row["source"] == "plantvillage"]
    naz = [i for i, row in enumerate(fit) if row["source"] == "nazirpur_v1"]
    second_fit = lab + list(range(len(fit) + len(prior_test), len(rows) - len(taiwan)))
    cohorts = {"plantdoc_bangladesh": (list(range(len(fit))), list(range(len(fit), len(fit) + len(prior_test)))),
               "nazirpur": (second_fit, naz), "taiwan": (second_fit, list(range(len(rows) - len(taiwan), len(rows))))}
    for name, (_, test) in cohorts.items():
        if [(rows[i]["group"], rows[i]["label"]) for i in test] != [
            (r["group"], r["label"]) for r in prior["cohorts"][name]["groups"]
        ]:
            raise ValueError(f"The matched {name} test groups changed")
    return prior, rows, cohorts


def score_matched_study(prior, rows, cohorts, descriptors):
    results = {}
    for name, (train, test) in cohorts.items():
        training = [rows[i] for i in train]
        truth, expected = label_indices(training), label_indices([rows[i] for i in test])
        fit_weights = weights(training)
        baseline = np.asarray([CATALOG_LABELS.index(row["predictions"]["linear"])
                               for row in prior["cohorts"][name]["groups"]])
        with threadpool_limits(limits=4):
            predicted = {"dinov2_336": baseline, **{
                arm: logistic(values[train], truth, values[test], fit_weights).argmax(1)
                for arm, values in descriptors.items()
            }}
        results[name] = {"arms": {arm: evaluate(values, expected, baseline) for arm, values in predicted.items()},
                         "groups": [{"group": rows[i]["group"], "label": rows[i]["label"],
                                     "predictions": {arm: CATALOG_LABELS[values[j]] for arm, values in predicted.items()}}
                                    for j, i in enumerate(test)]}
        print(name, {arm: (m["correct"], m["total"], round(m["macro_f1_observed_classes"], 3))
                     for arm, m in results[name]["arms"].items()}, flush=True)
    return results


def run(args):
    import timm
    from safetensors.torch import load_file

    if file_sha256(args.checkpoint) != SIGLIP_SHA256:
        raise ValueError("SigLIP 2 does not match the pinned pretrained checkpoint")
    prior, rows, cohorts = prepare_matched_study(args)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Extracting pretrained SigLIP 2 features for {len(rows)} photos on {device}", flush=True)
    siglip = timm.create_model("vit_base_patch16_siglip_224.v2_webli", pretrained=False, num_classes=0)
    siglip.load_state_dict(load_file(str(args.checkpoint)), strict=True)
    sig_preprocess = timm.data.resolve_model_data_config(siglip)
    sig_prepare = timm.data.create_transform(**sig_preprocess, is_training=False)
    sig_values, sig_stats = encode(rows, siglip, sig_prepare,
                                   lambda model, x: torch.nn.functional.normalize(model(x).float(), dim=1), device)
    del siglip
    print("Extracting DINOv2-Base features at the same 224-pixel input size", flush=True)
    dino, dino_identity = load_encoder("dinov2-base")
    dino_preprocess = image_config("dinov2", "full", 224)
    dino_values, dino_stats = encode(rows, dino, transform(dino_preprocess),
                                    lambda model, x: features(model, "dinov2-base", x), device)

    report = {"scope": "Previously inspected development cohorts; frozen encoders and the same weighted linear head",
              "siglip2": {"repo": SIGLIP, "revision": SIGLIP_REVISION, "sha256": SIGLIP_SHA256,
                          "preprocess": sig_preprocess, "feature_extraction": sig_stats},
              "dinov2_224": {**dino_identity, "preprocess": dino_preprocess, "feature_extraction": dino_stats},
              "device": device, "labels": CATALOG_LABELS, "previous_report_sha256": file_sha256(args.previous),
              "cohorts": score_matched_study(prior, rows, cohorts, {"dinov2_224": dino_values, "siglip2_224": sig_values})}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_json(report, args.output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "nazirpur", "boxes", "baseline", "taiwan", "taiwan-archive", "checkpoint", "previous", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--reference", type=Path, nargs="+", required=True)
    torch.set_num_threads(2)
    run(parser.parse_args())
