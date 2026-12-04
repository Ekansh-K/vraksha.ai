"""Refit and export the collection-inclusive DINOv3-Small development head."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from vriksha.adaptation import atomic_save, save_json
from vriksha.catalog import CATALOG
from vriksha.data import check_manifest, manifest_digest, read_manifest
from vriksha.dinov3_pilot import ARCHITECTURE, PREPROCESS, REVISION, DinoV3Pilot, encode, new_encoder
from vriksha.external import file_sha256
from vriksha.representation import source_class_weights


@torch.inference_mode()
def export(manifest, study, output):
    if output.exists() or output.with_suffix(".json").exists():
        raise ValueError("Use a fresh bundle path")
    check_manifest(manifest, development_only=True)
    rows = read_manifest(manifest)
    labels = sorted(CATALOG)
    protocol = json.loads((study / "protocol.json").read_bytes())
    previous = json.loads((study / "dinov3-small.json").read_bytes())
    if (
        not protocol["all_data"] or protocol["manifest_sha256"] != manifest_digest(manifest)
        or protocol["preprocess"] != PREPROCESS or protocol["labels"] != labels
        or previous["revision"] != REVISION
    ):
        raise ValueError("The full study must match the manifest and DINOv3-Small recipe")
    inputs = np.load(study / "inputs.npy", mmap_mode="r")
    side = PREPROCESS["crop"]
    if inputs.shape != (len(rows), 3, side, side) or inputs.dtype != np.float32:
        raise ValueError("The shared image tensor does not match the full study")
    checkpoint = hf_hub_download(
        f"timm/{ARCHITECTURE}.lvd1689m", "model.safetensors", revision=REVISION,
    )
    weights_hash = file_sha256(checkpoint)
    if weights_hash != previous["weights_sha256"]:
        raise ValueError("The encoder weights changed from the full comparison")
    torch.set_num_threads(2)
    model = new_encoder().eval()
    model.load_state_dict(load_file(checkpoint), strict=True)
    model.cuda()
    feats = []
    batch = protocol["batch_size"]
    for start in range(0, len(rows), batch):
        with torch.autocast("cuda", dtype=torch.float16, enabled=protocol["amp"]):
            feats.append(encode(model, torch.from_numpy(inputs[start:start + batch].copy()).cuda()).cpu().numpy())
        if start % (batch * 200) == 0:
            print(f"Encoded {min(start + batch, len(rows))}/{len(rows)} photos", flush=True)
    features = np.concatenate(feats)
    truth = np.asarray([labels.index(row["label"]) for row in rows])
    train = np.asarray([i for i, row in enumerate(rows) if row["split"] == "train"])
    val = np.asarray([i for i, row in enumerate(rows) if row["split"] == "val"])
    head = LogisticRegression(C=10, max_iter=1000, random_state=42)
    with threadpool_limits(limits=4):
        head.fit(features[train], truth[train], sample_weight=source_class_weights(rows, train))
        reference = head.predict(features[val])
    if (
        val.tolist() != previous["inclusive"]["validation"]
        or reference.tolist() != previous["inclusive"]["predictions"]
        or head.classes_.tolist() != list(range(len(labels)))
    ):
        raise ValueError("Refitted head did not reproduce the full comparison predictions")
    weight = torch.as_tensor(head.coef_, dtype=torch.float32)
    bias = torch.as_tensor(head.intercept_, dtype=torch.float32)
    parity = torch.nn.functional.linear(torch.from_numpy(features[val]), weight, bias).argmax(1).numpy()
    if not np.array_equal(parity, reference):
        raise ValueError("Linear head export changed validation predictions")
    bundle = {
        "schema": 1, "encoder": ARCHITECTURE, "revision": REVISION,
        "preprocess": PREPROCESS, "labels": labels, "threshold": 1.01,
        "training_manifest": protocol["manifest_sha256"], "weights_sha256": weights_hash,
        "state_dict": model.cpu().state_dict(), "weight": weight, "bias": bias,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    atomic_save(bundle, output)
    pilot = DinoV3Pilot(output)
    selected = np.linspace(0, len(val) - 1, 64, dtype=int)
    samples = torch.from_numpy(inputs[val[selected]].copy())
    actual = torch.cat([
        torch.nn.functional.linear(encode(pilot.model, batch), pilot.weight, pilot.bias).argmax(1)
        for batch in samples.split(8)
    ]).numpy()
    result = {
        "model_version": pilot.version, "bundle_sha256": file_sha256(output),
        "training_rows": len(train), "validation_predictions_reproduced": len(val),
        "cpu_fp32_top1_agreement": int((actual == reference[selected]).sum()), "cpu_fp32_samples": len(selected),
        "diagnoses_enabled": False,
    }
    save_json(result, output.with_suffix(".json"))
    print(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    export(args.manifest, args.study, args.output)


if __name__ == "__main__":
    main()
