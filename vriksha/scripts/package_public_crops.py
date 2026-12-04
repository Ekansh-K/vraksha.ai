"""Fit and replay the extra crop heads for the hosted service."""

import importlib
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scratch"))

from audit_expansion_inputs import screen
from run_field_source_addition import encode
from vriksha.external import file_sha256
from vriksha.research import FrozenLinear


base = importlib.import_module("run-expansion-repairs")
scratch = Path("scratch")


def read(path):
    return json.loads(Path(path).read_bytes())


def write(path, value):
    Path(path).write_bytes((json.dumps(value, sort_keys=True, indent=2) + "\n").encode())


def linear(head, labels):
    weights, bias = head.coef_.tolist(), head.intercept_.tolist()
    if len(labels) == 2:
        weights, bias = [[0.0] * len(weights[0]), weights[0]], [0.0, bias[0]]
    return {"weights": weights, "bias": bias}


def bell(device):
    home = scratch / "bell-plantseg-v7"
    known = read(home / "yeesi-healthy-diagnostic.json")
    files = {p.stem: p for p in (home / "photos").iterdir()}
    old = base.checked([{**r, "path": str(files[r["file_sha256"]]), "label": "healthy",
                         "source": "yeesi_bell_healthy_v1", "prior": True} for r in known["rows"]])
    rows, _ = screen(base.refs, old + base.checked(read(home / "healthy-repair-intake.json")), {"healthy"})
    added = [r for r in rows if not r.get("prior") and r["timestamp_kind"] == "exif_original"
             and r["observed_day"].startswith(("2022-08-", "2022-09-")) and r["observed_day"] not in base.HELDOUT_DAYS]
    healthy = [r for r in rows if r["observed_day"] in base.HELDOUT_DAYS]
    manifest = base.read_manifest(base.manifest)
    values, _ = base.load_features(base.manifest, base.cache, True, len(manifest))
    mapping = {"Pepper,_bell___Bacterial_spot": "bacterial_spot", "Pepper,_bell___healthy": "healthy"}
    train_ids = [i for i, r in enumerate(manifest) if r["label"] in mapping and r["split"] == "train"
                 and r["source"] in {"plantvillage", "plantdoc"}]
    test_ids = [i for i,r in enumerate(manifest) if r["label"] in mapping and r["split"] == "val" and r["source"] == "plantdoc"]
    records = lambda ids: [dict(manifest[i], label=mapping[manifest[i]["label"]]) for i in ids]
    embeddings, _ = encode(added + healthy, device)
    train = records(train_ids) + added
    labels = sorted(mapping.values())
    head = linear(base.fit(train, np.concatenate((values[train_ids], embeddings[:len(added)])), labels), labels)
    return labels, head, records(test_ids) + healthy, np.concatenate((values[test_ids], embeddings[len(added):]))


def chilli(device):
    home = scratch / "chilli-hawassa-v1"
    original = base.checked(read(home / "screened.json"))
    fixed_test = base.checked(read(scratch / "chilli-bellary-v1/external-results.json")["cases"])
    ballari = base.checked(read(scratch / "expansion-final/chilli-rows.json"))
    labels = sorted({r["label"] for r in original + ballari})
    training, _ = screen(base.refs + original + fixed_test, ballari, set(labels))
    features, _ = encode(original + training + fixed_test, device)
    train = original + training
    head = linear(base.fit(train, features[:len(train)], labels), labels)
    return labels, head, fixed_test, features[len(train):]


def cassava(device):
    home = scratch / "cassava-ccmt-v1"
    checkpoint = home / "expanded-head.json"
    if file_sha256(checkpoint) != read(home / "field-addition-results.json")["expanded_head_sha256"]:
        raise ValueError("Cassava head differs from the evaluated export")
    model = read(checkpoint)
    rows = read(home / "cohort.json")["rows"] + read(home / "raw-extension.json")["rows"]
    rows += read(scratch / "expansion-final/cassava-rows.json")["cases"]
    values, _ = encode(rows, device)
    return model["labels"], {key: model[key] for key in ("weights", "bias")}, rows, values


def main():
    torch.set_num_threads(2)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    source = scratch / "vriksha-research/models-public-int8"
    bundle = read(source / "models.json")
    provenance = read(source / "training.json")
    output = source.with_name("models-public-seven")
    temp = scratch / "release-expansion"
    temp.mkdir(exist_ok=True)
    reports = {}
    for crop, fit in (("pepper", bell), ("chilli", chilli), ("cassava", cassava)):
        print("Evaluating", crop, flush=True)
        labels, head, tests, features = fit(device)
        bundle["heads"][crop] = {"labels": [f"{crop}___{label}" for label in labels], "linear": head}
        scores = FrozenLinear(head, 1536, len(labels)).scores(features)
        reports[crop] = []
        for row, values in zip(tests, scores, strict=True):
            best = int(values.argmax())
            reports[crop].append({"label": row["label"], "prediction": labels[best], "score": float(values[best]),
                                  "path": row["path"], "source": row["source"]})
        for label in labels:
            displayed = [r for r in reports[crop] if r["prediction"] == label]
            metrics = []
            for cutoff in (.5, .65, .75, .8, .85, .9, .95):
                accepted = [r for r in displayed if r["score"] >= cutoff]
                metrics.append((cutoff, sum(r["label"] == label for r in accepted), len(accepted)))
            print(crop, label, metrics, flush=True)
        write(temp / f"{crop}.json", reports[crop])
    if not output.exists():
        output.mkdir()
        for part in ("large", "base"):
            shutil.copytree(source / part, output / part, copy_function=lambda src, dst: Path(dst).hardlink_to(src))
        shutil.copyfile(source / "dinov2-license.txt", output / "dinov2-license.txt")
    provenance["public_crop_expansion"] = {
        crop: file_sha256(temp / f"{crop}.json") for crop in reports
    }
    write(output / "training.json", provenance)
    bundle["training_sha256"] = file_sha256(output / "training.json")
    write(output / "models.json", bundle)
    print(file_sha256(output / "models.json"), flush=True)


if __name__ == "__main__":
    main()
