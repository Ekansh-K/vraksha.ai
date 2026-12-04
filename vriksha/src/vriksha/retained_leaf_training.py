"""Keep the teacher head while adapting to the frozen matched leaf-processing data."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

from .adaptation import atomic_save, configure_trainable, save_json
from .external import file_sha256
from .matched_leaf_training import VIEWS, ProcessedImages, infer_processed, load_plan
from .matched_leaf_training import report as base_report
from .models import FeatureClassifier
from .replay import replay_keys
from .representation import source_class_weights


def protocol(data, output):
    plan = load_plan(data)
    if data.resolve() == output.resolve():
        raise ValueError("Preserve the completed head-refit comparison separately")
    output.mkdir(parents=True, exist_ok=True)
    for name in ["plan.json", "processing.json", "processed"]:
        destination = output / name
        source = (data / name).resolve()
        if destination.exists():
            if not destination.is_symlink() or destination.resolve() != source:
                raise ValueError("Retained training data attachment changed")
        else:
            destination.symlink_to(source, target_is_directory=source.is_dir())
    shared = plan["identity"]
    identity = {
        "recipe": "retained-head-matched-leaf-training-v1",
        "source_sha256": file_sha256(Path(__file__)),
        "data_plan_sha256": file_sha256(data / "plan.json"),
        "processing_sha256": file_sha256(data / "processing.json"),
        "preceding_head_refit_results_sha256": file_sha256(data / "results.json"),
        "head_initialization": "unchanged_teacher_head; no logistic regression refit",
        **{key: shared[key] for key in ["teacher_sha256", "seeds", "updates", "batch_size", "accumulation", "head_lr", "encoder_lr", "trainable_encoder_blocks"]},
        "selection": "all fixed final checkpoints reported; no promotion or adaptive update tuning",
        "reason": "Both whole-image head-refit controls lost original-regression accuracy. This adaptive development follow-up isolates retained initialization with identical data and optimization budgets.",
    }
    path = output / "protocol.json"
    if path.exists() and json.loads(path.read_text()) != identity:
        raise ValueError("Retained training protocol changed")
    save_json(identity, path)
    return plan, identity


def report(data, output):
    plan, identity = protocol(data, output)
    result = base_report(output)
    result["data_identity"] = result.pop("identity")
    result["identity"] = identity
    result["data_identity_note"] = "The source plan also records first-pilot head-refit settings. This follow-up uses only the retained training protocol above."
    for run in result["runs"].values():
        for cohort in run.values():
            cohort["before_retained_finetuning"] = cohort.pop("head_fit_before_finetuning")
    save_json(result, output / "results.json")
    return result


def train(data, output):
    plan, config = protocol(data, output)
    # Check every immutable input image before gradients, including completed reruns.
    for record in json.loads((data / "processing.json").read_text())["records"]:
        if any(file_sha256(data / "processed" / record["case_id"] / name) != digest for name, digest in record["files"].items()):
            raise ValueError("A materialized image changed")
    torch.set_num_threads(2)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    initial = torch.load(plan["teacher"], map_location="cpu", weights_only=True)
    cases, labels = plan["cases"], plan["labels"]
    training = [i for i, c in enumerate(cases) if c["role"] == "train"]
    evaluation = [i for i, c in enumerate(cases) if c["role"] != "train"]
    targets = np.array([labels.index(c["label"]) for c in cases])
    weights = source_class_weights(cases, training)
    model = FeatureClassifier("dinov2", len(labels), initial["descriptor"]).to(device)
    identity_hash = file_sha256(output / "protocol.json")
    for view in VIEWS:
        before = None
        for seed in config["seeds"]:
            folder = output / f"{view}-seed-{seed}"
            folder.mkdir(exist_ok=True)
            if (folder / "complete.json").exists():
                continue
            torch.manual_seed(seed)
            model.load_state_dict(initial["state_dict"])
            if before is None:
                before = infer_processed(model, data, plan, evaluation, view, device)
            encoder = configure_trainable(model, config["trainable_encoder_blocks"])
            optimizer = torch.optim.AdamW([{"params": encoder, "lr": config["encoder_lr"]},
                                           {"params": model.head.parameters(), "lr": config["head_lr"]}], weight_decay=.01)
            checkpoint, start, history = folder / "resume.pt", 0, []
            if checkpoint.exists():
                saved = torch.load(checkpoint, map_location=device, weights_only=True)
                if saved["protocol_sha256"] != identity_hash:
                    raise ValueError("Retained checkpoint protocol differs")
                model.load_state_dict(saved["state_dict"])
                optimizer.load_state_dict(saved["optimizer"])
                start, history = saved["updates"], saved["loss_history"]
            dataset = ProcessedImages(data, plan, training, view)
            for update in range(start, config["updates"]):
                model.train()
                optimizer.zero_grad(set_to_none=True)
                count = config["batch_size"] * config["accumulation"]
                order = [j for _, j in replay_keys(len(training), seed, update * count, count)]
                losses = []
                for offset in range(0, count, config["batch_size"]):
                    chosen = order[offset:offset + config["batch_size"]]
                    images = torch.stack([dataset[j] for j in chosen]).to(device)
                    truth = torch.tensor(targets[np.array(training)[chosen]], device=device)
                    loss = torch.nn.functional.cross_entropy(model(images), truth, reduction="none")
                    loss = (loss * torch.tensor(weights[chosen], dtype=loss.dtype, device=device)).mean()
                    (loss / config["accumulation"]).backward()
                    losses.append(float(loss.detach().cpu()))
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.)
                optimizer.step()
                history.append(float(np.mean(losses)))
                if (update + 1) % 20 == 0 or update + 1 == config["updates"]:
                    atomic_save({"protocol_sha256": identity_hash,
                                 "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                                 "optimizer": optimizer.state_dict(), "updates": update + 1, "loss_history": history}, checkpoint)
                    save_json({"stage": "training", "view": view, "seed": seed, "updates": update + 1, "total_updates": config["updates"], "pid": os.getpid()}, output / "progress.json")
                    print(f"Retained {view} seed {seed}: {update + 1}/{config['updates']}", flush=True)
            after = infer_processed(model, data, plan, evaluation, view, device)
            np.savez(folder / "predictions.npz", indices=np.array(evaluation), teacher=before, before=before, after=after)
            atomic_save({"recipe": config["recipe"], "protocol_sha256": identity_hash,
                         "plan_sha256": config["data_plan_sha256"], "processing_sha256": config["processing_sha256"],
                         "view": view, "seed": seed, "labels": labels, "preprocess": plan["preprocess"],
                         "threshold": 1.01, "updates": config["updates"], "research_only": True,
                         "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()}}, folder / "model.pt")
            save_json({"protocol_sha256": identity_hash, "model_sha256": file_sha256(folder / "model.pt"),
                       "predictions_sha256": file_sha256(folder / "predictions.npz"),
                       "loss_history": history, "updates": config["updates"], "candidate_promoted": False}, folder / "complete.json")
    return report(data, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["train", "report"])
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    (train if args.stage == "train" else report)(args.data, args.output)


if __name__ == "__main__":
    main()
