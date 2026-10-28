"""Controlled DINO adaptation with linear initialization and validation-only selection."""

import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
from torch.utils.data import DataLoader, Dataset, TensorDataset

from .augmentation import PROFILES, augment_image
from .catalog import CATALOG
from .data import check_manifest, manifest_digest, read_manifest
from .external import file_sha256
from .models import (
    DINO_MODEL,
    DINO_REVISION,
    FeatureClassifier,
    descriptor_features,
    encode_images,
    image_config,
    transform,
)
from .representation import source_class_weights, training_groups, validation_summary
from .training import Images, choose_threshold, extract, partition


def selection_score(validation):
    return float(
        np.mean(
            [validation[source]["macro_f1"] for source in ("plantvillage", "field_all")]
        )
    )


def atomic_save(value, path):
    temporary = Path(path).with_suffix(".partial.pt")
    torch.save(value, temporary)
    temporary.replace(path)


def save_json(value, path):
    path = Path(path)
    temporary = path.with_suffix(".partial.json")
    temporary.write_text(json.dumps(value, indent=2))
    temporary.replace(path)


def configure_trainable(model, blocks):
    layers = model.encoder.network.encoder.layer
    if not 0 <= blocks <= len(layers):
        raise ValueError("Invalid number of trainable DINO blocks")
    model.requires_grad_(False)
    model.head.requires_grad_(True)
    if blocks:
        for layer in layers[-blocks:]:
            layer.requires_grad_(True)
        model.encoder.network.layernorm.requires_grad_(True)
    return [p for p in model.encoder.parameters() if p.requires_grad]


class TrainingImages(Dataset):
    def __init__(
        self, rows, labels, weights, preprocess, seed, epoch, profile, old_mask=None
    ):
        if any(row["split"] != "train" for row in rows):
            raise ValueError("Only training rows can receive augmentation or gradients")
        if profile not in PROFILES:
            raise ValueError("Unknown augmentation profile")
        self.rows, self.labels, self.weights = rows, labels, weights
        self.old_mask = old_mask
        self.transform, self.seed, self.epoch, self.profile = (
            transform(preprocess),
            seed,
            epoch,
            profile,
        )

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        epoch = self.epoch
        if isinstance(index, tuple):
            epoch, index = index
        row = self.rows[index]
        seed = int(
            hashlib.sha256(f"{self.seed}:{epoch}:{row['group']}".encode()).hexdigest()[
                :8
            ],
            16,
        )
        with Image.open(row["path"]) as original:
            image = ImageOps.exif_transpose(original).convert("RGB")
        # Retain clean examples each epoch. Transform the same photograph before all views.
        if seed % 2:
            image = augment_image(image, seed, self.profile)
        result = (
            self.transform(image),
            self.labels.index(row["label"]),
            float(self.weights[index]),
        )
        return (
            result if self.old_mask is None else (*result, bool(self.old_mask[index]))
        )


def retention_losses(logits, targets, teacher_logits, old_mask, strength, temperature):
    """Keep ground-truth supervision everywhere; teacher agreement applies only to old rows."""
    losses = torch.nn.functional.cross_entropy(logits, targets, reduction="none")
    if strength:
        divergence = (
            torch.nn.functional.kl_div(
                (logits.float() / temperature).log_softmax(1),
                (teacher_logits.detach().float() / temperature).softmax(1),
                reduction="none",
            ).sum(1)
            * temperature**2
        )
        losses = losses + strength * old_mask.to(losses.dtype) * divergence
    return losses


@torch.inference_mode()
def infer(model, rows, indices, preprocess, batch_size, device, features=False):
    model.eval()
    outputs = []
    loader = DataLoader(
        Images([rows[i] for i in indices], preprocess),
        batch_size=batch_size,
        num_workers=4,
    )
    for number, batch in enumerate(loader, 1):
        batch = batch.to(device)
        values = (
            encode_images(model.encoder, batch) if features else model(batch).softmax(1)
        )
        outputs.append(values.cpu().numpy())
        if features and number % 100 == 0:
            print(
                f"Frozen features {min(number * batch_size, len(indices))}/{len(indices)}",
                flush=True,
            )
    return np.concatenate(outputs)


def fit_initial_head(raw, rows, selected, train, val, labels, model):
    features = descriptor_features(torch.from_numpy(raw), model.descriptor).numpy()
    positions = {int(index): position for position, index in enumerate(selected)}
    tr, va = [positions[int(i)] for i in train], [positions[int(i)] for i in val]
    y = np.asarray([labels.index(rows[i]["label"]) for i in selected])
    best, candidates = None, []
    weights = source_class_weights(rows, train)
    for c in (1.0, 10.0, 100.0):
        head = LogisticRegression(C=c, max_iter=1000, random_state=42)
        with threadpool_limits(limits=4):
            head.fit(features[tr], y[tr], sample_weight=weights)
            probabilities = head.predict_proba(features[va])
        validation = validation_summary(rows, val, probabilities, y[va], labels)
        candidate = {
            "C": c,
            "validation": validation,
            "selection_score": selection_score(validation),
        }
        candidates.append(candidate)
        if best is None or candidate["selection_score"] > best[0]:
            best = candidate["selection_score"], head, candidate, probabilities
    _, head, candidate, probabilities = best
    with torch.no_grad():
        model.head.weight.copy_(torch.from_numpy(head.coef_.astype("float32")))
        model.head.bias.copy_(torch.from_numpy(head.intercept_.astype("float32")))
    return candidate, candidates, probabilities


def adapt_dino(
    manifest,
    initialization,
    directory,
    *,
    blocks=2,
    resolution=224,
    views="full",
    profile="none",
    seed=42,
    epochs=3,
    batch_size=8,
    accumulation=4,
    max_per_class=500,
    encoder_lr=1e-5,
    head_lr=1e-4,
    head_initialization="linear",
    parent_manifest=None,
    new_data_weight=0.25,
    teacher_penalty=0.0,
    temperature=2.0,
    feature_cache=None,
    max_updates=None,
    eval_every=60,
):
    """Fit a linear head first, then update only the requested final transformer blocks."""
    check_manifest(manifest)
    retained = head_initialization == "retain"
    if max_updates is not None and (
        not retained or min(max_updates, eval_every) < 1 or seed < 0
    ):
        raise ValueError(
            "Fixed updates require a retained head, positive budgets and a nonnegative seed"
        )
    if (
        head_initialization not in {"linear", "retain"}
        or (parent_manifest is not None or teacher_penalty or feature_cache is not None)
        and not retained
    ):
        raise ValueError(
            "Parent replay, teacher agreement, and explicit features require retaining the head"
        )
    if (
        not all(np.isfinite(v) for v in [new_data_weight, teacher_penalty, temperature])
        or min(new_data_weight, teacher_penalty) < 0
        or temperature <= 0
    ):
        raise ValueError(
            "Data and teacher weights must be nonnegative; temperature must be positive"
        )
    if profile not in PROFILES or (not blocks and profile != "none"):
        raise ValueError(
            "Use a known augmentation profile; a frozen baseline uses none"
        )
    if (
        min(epochs, batch_size, accumulation, max_per_class) < 1
        or min(encoder_lr, head_lr) <= 0
    ):
        raise ValueError("Training sizes and learning rates must be positive")
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.manual_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rows, labels = read_manifest(manifest), sorted(CATALOG)
    sources = sorted({r["source"] for r in rows if r["split"] == "train"})
    train, val = (
        training_groups(rows, labels, max_per_class),
        partition(rows, "val", sources),
    )
    parent_count = len(rows)
    weights = source_class_weights(rows, train)
    if parent_manifest is not None:
        from .balancing import additive_weights, fixed_groups

        parent = read_manifest(parent_manifest)
        base, additions, val = fixed_groups(parent, rows, labels, max_per_class)
        train = np.concatenate([base, additions])
        weights = additive_weights(rows, base, additions, new_data_weight, "class_mass")
        parent_count = len(parent)
        # Zero-weight additions cannot affect optimization through batch composition.
        train, weights = train[weights > 0], weights[weights > 0]
    if max_updates is not None:
        # An equal update budget also needs equal mean loss scale across replay pools.
        weights = weights / weights.mean()
    if {rows[i]["label"] for i in train} != set(labels):
        raise ValueError("Every supported condition requires a training group")
    selected = np.concatenate([train, val])
    config = image_config("dinov2", views, resolution)
    run = {
        "recipe": "linear-init-partial-dino-v1",
        "manifest": manifest_digest(manifest),
        "initialization_sha256": file_sha256(initialization),
        "blocks": blocks,
        "preprocess": config,
        "profile": profile,
        "seed": seed if blocks or retained else 42,
        "epochs": epochs if blocks or retained else 0,
        "batch_size": batch_size,
        "accumulation": accumulation,
        "max_per_class": max_per_class,
        "encoder_lr": encoder_lr,
        "head_lr": head_lr,
    }
    if retained:
        run.update(
            recipe="retained-head-replay-v1",
            head_initialization="retain",
            parent_manifest=manifest_digest(parent_manifest or manifest),
            new_data_weight=new_data_weight,
            teacher_penalty=teacher_penalty,
            temperature=temperature,
            weight_mode="class_mass" if parent_manifest else "original",
            selection_policy="parent-cohort-guards-v1",
        )
        if feature_cache is not None:
            run["feature_cache_sha256"] = file_sha256(feature_cache)
    if max_updates is not None:
        run.update(
            recipe="retained-fixed-update-replay-v2",
            epochs=0,
            max_updates=max_updates,
            eval_every=eval_every,
            replay_order="shuffle-without-replacement-cycle-v1",
            weight_normalization="mean-one",
            epoch_role="evaluation_checkpoint_index",
            amp_initial_scale=1024.0,
        )
    identity = hashlib.sha256(json.dumps(run, sort_keys=True).encode()).hexdigest()[:12]
    version = f"adapt-dino-{identity}"
    bundle = directory / f"{version}.pt"

    def progress(stage, **values):
        save_json(
            {
                "model": version,
                "pid": os.getpid(),
                "updated_unix": time.time(),
                "stage": stage,
                "seed": run["seed"],
                "epochs": run["epochs"],
                "resolution": resolution,
                "views": views,
                "profile": profile,
                **(
                    {"max_updates": max_updates, "epoch_role": run["epoch_role"]}
                    if max_updates is not None
                    else {}
                ),
                **values,
            },
            directory / "progress.json",
        )

    if (
        bundle.exists()
        and bundle.with_suffix(".probabilities.npy").exists()
        and (
            torch.load(bundle, map_location="cpu", weights_only=True)["training"]["run"]
            == run
        )
    ):
        print(f"Reusing completed adaptation {bundle}", flush=True)
        progress("reused", bundle=str(bundle))
        return bundle
    progress("initialization")
    initial = torch.load(initialization, map_location="cpu", weights_only=True)
    if initial.get("encoder") != "dinov2" or initial["labels"] != labels:
        raise ValueError(
            "Initialize from a trusted DINO bundle with the same label order"
        )
    if retained and (
        initial.get("preprocess") != config
        or initial.get("training_manifest") != run["parent_manifest"]
    ):
        raise ValueError(
            "Retained initialization must match the parent manifest and preprocessing"
        )
    model = FeatureClassifier("dinov2", len(labels), initial["descriptor"])
    model.load_state_dict(initial["state_dict"])
    configure_trainable(model, blocks)
    model.to(device)
    feature_config = {
        "manifest": run["manifest"],
        "initialization_sha256": run["initialization_sha256"],
        "preprocess": config,
        "indices": selected.tolist(),
    }
    feature_id = hashlib.sha256(
        json.dumps(feature_config, sort_keys=True).encode()
    ).hexdigest()[:16]
    cache = directory / f"adapt-features-{feature_id}.npz"
    if feature_cache is not None:
        from .balancing import frozen_features

        verified = frozen_features(
            manifest,
            initialization,
            directory,
            selected,
            batch_size,
            existing=feature_cache,
        )
        raw = np.array(np.load(verified, mmap_mode="r")[selected])
    elif cache.exists():
        with np.load(cache) as cached:
            if cached["identity"].item() != json.dumps(feature_config, sort_keys=True):
                raise ValueError("Frozen feature cache identity differs")
            raw = cached["features"]
    else:
        progress("extracting_initialization_features", images=len(selected))
        print(
            f"Extracting {len(selected)} frozen initialization features at {resolution}px, {views}",
            flush=True,
        )
        original_encoder = (
            initial.get("training", {})
            .get("method", "")
            .startswith("frozen representation")
            and initial["training"].get("pretrained_models", {}).get(DINO_MODEL)
            == DINO_REVISION
        )
        if original_encoder and resolution == 224 and views in {"center", "full"}:
            # Reuse the previously audited full-manifest cache and encode only new rows.
            from .models import DINO_PREPROCESS

            cached_config = DINO_PREPROCESS if views == "center" else config
            raw_path = extract(
                manifest,
                Path(manifest).parent,
                kind="dinov2",
                batch_size=batch_size,
                preprocess=cached_config,
            )
            raw = np.array(np.load(raw_path, mmap_mode="r")[selected])
        else:
            raw = infer(
                model, rows, selected, config, batch_size, device, features=True
            )
        temporary = cache.with_suffix(".partial.npz")
        np.savez(
            temporary, features=raw, identity=json.dumps(feature_config, sort_keys=True)
        )
        temporary.replace(cache)
    fast_head = retained and not blocks
    cached_train, cached_val, cached_teacher = None, None, None
    anchor = None
    initial_parity = None
    if retained:
        from .balancing import cohort_metrics, selection_checks

        descriptors = descriptor_features(torch.from_numpy(raw), model.descriptor)
        with torch.no_grad():
            original_logits = model.head(descriptors.to(device)).float().cpu()
        _val_probabilities = original_logits[len(train) :].softmax(1).numpy()
        parent_probabilities = np.load(
            Path(initialization).with_suffix(".probabilities.npy")
        )
        old_val = val[val < parent_count]
        current_old = _val_probabilities[val < parent_count]
        expected_old = parent_probabilities[old_val]
        if not len(old_val) or not np.isfinite(expected_old).all():
            raise ValueError(
                "Retained initialization requires finite parent validation predictions"
            )
        delta = float(np.abs(current_old - expected_old).max())
        initial_parity = {
            "groups": len(old_val),
            "max_probability_difference": delta,
            "pass": delta <= 0.0001,
        }
        if not initial_parity["pass"]:
            raise ValueError(f"Retained initialization prediction mismatch {delta}")
        anchor = cohort_metrics(rows, old_val, expected_old, labels, parent_count)
        if fast_head:
            cached_train, cached_val = (
                descriptors[: len(train)],
                descriptors[len(train) :],
            )
            cached_teacher = original_logits[: len(train)]
        candidates = []
    else:
        progress("fitting_initial_head")
        initial_candidate, candidates, _val_probabilities = fit_initial_head(
            raw, rows, selected, train, val, labels, model
        )

    truth = np.asarray([labels.index(r["label"]) for r in rows])

    def candidate_for(probabilities):
        validation = validation_summary(rows, val, probabilities, truth[val], labels)
        result = {
            "validation": validation,
            "selection_score": selection_score(validation),
        }
        if retained:
            cohorts = cohort_metrics(rows, val, probabilities, labels, parent_count)
            result.update(
                cohorts=cohorts, parent_checks=selection_checks(cohorts, anchor)
            )
            if "new_collection" in cohorts:
                result["selection_score"] = float(
                    np.mean(
                        [
                            cohorts[s]["macro_f1"]
                            for s in ["old_diseased", "new_collection"]
                        ]
                    )
                )
        return result

    if retained:
        initial_candidate = candidate_for(_val_probabilities)
        initial_candidate["prediction_parity"] = initial_parity

    def validation_snapshot(probabilities, updates):
        if max_updates is None:
            return
        folder = directory / "checkpoints"
        folder.mkdir(exist_ok=True)
        path = folder / f"update-{updates:06d}.pt"
        exported = np.full((len(rows), len(labels)), np.nan, dtype="float32")
        exported[val] = probabilities
        temporary = path.with_suffix(".partial.npy")
        np.save(temporary, exported)
        temporary.replace(path.with_suffix(".probabilities.npy"))
        atomic_save(
            {
                "run": run,
                "optimizer_updates": updates,
                "labels": labels,
                "preprocess": config,
                "state_dict": {
                    k: v.detach().cpu() for k, v in model.state_dict().items()
                },
            },
            path,
        )
        save_json(
            {
                "run": run,
                "optimizer_updates": updates,
                "snapshot_sha256": file_sha256(path),
                "probabilities_sha256": file_sha256(
                    path.with_suffix(".probabilities.npy")
                ),
                "validation_indices": val.tolist(),
                "test_images_read": False,
            },
            path.with_suffix(".json"),
        )

    validation_snapshot(_val_probabilities, 0)
    del raw
    model.to(device)
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    best_score, best_epoch, best_candidate = (
        initial_candidate["selection_score"],
        0,
        initial_candidate,
    )
    history = [{"epoch": 0, **initial_candidate}]
    if max_updates is not None:
        history[0]["optimizer_updates"] = 0
        save_json(
            {
                "run": run,
                "training_indices": train.tolist(),
                "weights": weights.tolist(),
            },
            directory / "replay-pool.json",
        )
    last = directory / f"{version}.resume.pt"
    encoder_parameters = configure_trainable(model, blocks)
    optimizer = torch.optim.AdamW(
        [
            {"params": encoder_parameters, "lr": encoder_lr},
            {"params": model.head.parameters(), "lr": head_lr},
        ],
        weight_decay=0.01,
    )
    scaler = torch.cuda.amp.GradScaler(
        enabled=device == "cuda",
        **({"init_scale": run["amp_initial_scale"]} if max_updates is not None else {}),
    )
    teacher = None
    if retained and teacher_penalty and blocks:
        teacher = FeatureClassifier("dinov2", len(labels), initial["descriptor"])
        teacher.load_state_dict(initial["state_dict"])
        teacher.requires_grad_(False).eval().to(device)
    first_epoch = 1
    if (blocks or retained) and last.exists():
        saved = torch.load(last, map_location="cpu", weights_only=True)
        if saved["run"] != run:
            raise ValueError("Resume configuration changed")
        model.load_state_dict(saved["state_dict"])
        optimizer.load_state_dict(saved["optimizer"])
        scaler.load_state_dict(saved["scaler"])
        best_state, best_candidate, history = (
            saved["best_state"],
            saved["best_candidate"],
            saved["history"],
        )
        best_score, best_epoch, first_epoch = (
            saved["best_score"],
            saved["best_epoch"],
            saved["epoch"] + 1,
        )
    old_mask = train < parent_count
    windows = (
        (max_updates + eval_every - 1) // eval_every
        if max_updates is not None
        else epochs
    )
    for epoch in range(first_epoch, windows + 1) if blocks or retained else ():
        torch.manual_seed(seed + epoch)
        dataset = (
            TensorDataset(
                cached_train,
                torch.from_numpy(truth[train]),
                torch.tensor(weights, dtype=torch.float32),
                torch.from_numpy(old_mask),
                cached_teacher,
            )
            if fast_head
            else TrainingImages(
                [rows[i] for i in train],
                labels,
                weights,
                config,
                seed,
                epoch,
                profile,
                old_mask if retained else None,
            )
        )
        if max_updates is not None:
            from .replay import FixedUpdateBatches, ReplayDataset

            start_update = (epoch - 1) * eval_every
            stop_update = min(epoch * eval_every, max_updates)
            loader = DataLoader(
                ReplayDataset(dataset, images=not fast_head),
                batch_sampler=FixedUpdateBatches(
                    len(dataset),
                    seed,
                    batch_size,
                    accumulation,
                    start_update,
                    stop_update,
                ),
                num_workers=4,
                generator=torch.Generator().manual_seed(seed + epoch),
            )
        else:
            loader = DataLoader(
                dataset,
                batch_size=batch_size,
                shuffle=True,
                num_workers=4,
                generator=torch.Generator().manual_seed(seed + epoch),
            )
        model.train()
        optimizer.zero_grad(set_to_none=True)
        total_loss = 0.0
        batches = len(loader)
        progress(
            "training",
            epoch=epoch,
            batch=0,
            batches=batches,
            best_epoch=best_epoch,
            **(
                {
                    "optimizer_updates": start_update,
                    "window_start_update": start_update,
                    "window_stop_update": stop_update,
                }
                if max_updates is not None
                else {}
            ),
        )
        epoch_started = time.monotonic()
        for step, batch in enumerate(loader):
            images, targets, sample_weights = batch[:3]
            inputs = images.to(device)
            old = batch[3].to(device) if retained else None
            window_start = (step // accumulation) * accumulation * batch_size
            window_samples = (
                batch_size * accumulation
                if max_updates is not None
                else min(batch_size * accumulation, len(dataset) - window_start)
            )
            with torch.cuda.amp.autocast(enabled=device == "cuda"):
                logits = model.head(inputs) if fast_head else model(inputs)
                teacher_logits = batch[4].to(device) if fast_head else None
                if teacher is not None:
                    teacher_logits = torch.zeros_like(logits)
                    if old.any():
                        with torch.no_grad():
                            teacher_logits[old] = teacher(inputs[old])
                losses = retention_losses(
                    logits,
                    targets.to(device),
                    teacher_logits,
                    old,
                    teacher_penalty if retained else 0,
                    temperature,
                )
                loss = (losses * sample_weights.to(device)).sum() / window_samples
            scaler.scale(loss).backward()
            total_loss += float(loss.detach()) * window_samples
            if (step + 1) % accumulation == 0 or step + 1 == batches:
                scaler.unscale_(optimizer)
                norm = torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], 1.0
                )
                if max_updates is not None and not torch.isfinite(norm):
                    raise FloatingPointError(
                        "Nonfinite gradients invalidate the fixed-update comparison"
                    )
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
            if (
                step == 0
                or (step + 1) % (20 if retained else 100) == 0
                or step + 1 == batches
            ):
                progress(
                    "training",
                    epoch=epoch,
                    batch=step + 1,
                    batches=batches,
                    best_epoch=best_epoch,
                    seconds_elapsed=time.monotonic() - epoch_started,
                    **(
                        {
                            "optimizer_updates": start_update
                            + (step + 1) // accumulation,
                            "window_start_update": start_update,
                            "window_stop_update": stop_update,
                        }
                        if max_updates is not None
                        else {}
                    ),
                )
                position = (
                    f"updates {start_update + (step + 1) // accumulation}/{max_updates}"
                    if max_updates is not None
                    else f"epoch {epoch}/{epochs}"
                )
                print(f"{version} {position}, batch {step + 1}/{batches}", flush=True)
        progress(
            "validating",
            epoch=epoch,
            images=len(val),
            **({"optimizer_updates": stop_update} if max_updates is not None else {}),
        )
        with torch.no_grad():
            probabilities = (
                model.head(cached_val.to(device)).float().softmax(1).cpu().numpy()
                if fast_head
                else infer(model, rows, val, config, batch_size, device)
            )
        candidate = candidate_for(probabilities)
        exposure_count = (
            batches * batch_size if max_updates is not None else len(dataset)
        )
        history.append(
            {"epoch": epoch, "loss": total_loss / exposure_count, **candidate}
        )
        if max_updates is not None:
            from .replay import replay_coverage

            history[-1]["optimizer_updates"] = stop_update
            validation_snapshot(probabilities, stop_update)
            save_json(
                replay_coverage(
                    rows, train, seed, stop_update, batch_size * accumulation
                ),
                directory / "replay-coverage.json",
            )
        if (
            candidate.get("parent_checks", {"pass": True})["pass"]
            and candidate["selection_score"] > best_score
        ):
            best_score, best_epoch, best_candidate = (
                candidate["selection_score"],
                epoch,
                candidate,
            )
            best_state = {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            }
        atomic_save(
            {
                "run": run,
                "epoch": epoch,
                **(
                    {"optimizer_updates": stop_update}
                    if max_updates is not None
                    else {}
                ),
                "state_dict": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scaler": scaler.state_dict(),
                "best_state": best_state,
                "best_score": best_score,
                "best_epoch": best_epoch,
                "best_candidate": best_candidate,
                "history": history,
            },
            last,
        )
        display = {
            "model": version,
            "epoch": epoch,
            "loss": history[-1]["loss"],
            "selection_score": candidate["selection_score"],
            "best_epoch": best_epoch,
            **({"optimizer_updates": stop_update} if max_updates is not None else {}),
        }
        if retained:
            display["parent_checks"] = candidate["parent_checks"]
            display["cohorts"] = {
                name: {key: metrics[key] for key in ["samples", "accuracy", "macro_f1"]}
                for name, metrics in candidate["cohorts"].items()
            }
        else:
            display["validation"] = candidate["validation"]
        print(json.dumps(display), flush=True)
    progress("exporting", best_epoch=best_epoch)
    model.load_state_dict(best_state)
    probabilities = np.full((len(rows), len(labels)), np.nan, dtype="float32")
    with torch.no_grad():
        probabilities[val] = (
            model.head(cached_val.to(device)).float().softmax(1).cpu().numpy()
            if fast_head
            else infer(model, rows, val, config, batch_size, device)
        )
    threshold, acceptance = choose_threshold(
        probabilities[val], truth[val], domains=[rows[i]["source"] for i in val]
    )
    checkpoint = {
        "schema": 4,
        "encoder": "dinov2",
        "descriptor": initial["descriptor"],
        "version": version,
        "labels": labels,
        "preprocess": config,
        "training_manifest": run["manifest"],
        "training_sources": sources,
        "state_dict": best_state,
        "threshold": threshold,
        "threshold_selection": acceptance,
        "training": {
            "method": "retained classifier with supervised replay and optional teacher agreement"
            if retained
            else "linear probe followed by partial DINO fine-tuning"
            if blocks
            else "frozen DINO linear probe",
            "run": run,
            "initial_head_candidates": candidates,
            "selected": best_candidate,
            "history": history,
            "best_epoch": best_epoch,
            "train_groups": len(train),
            "validation_groups": len(val),
            **(
                {
                    "optimizer_updates": max_updates,
                    "best_update": min(best_epoch * eval_every, max_updates),
                    "epoch_role": run["epoch_role"],
                }
                if max_updates is not None
                else {}
            ),
            "test_role": "Not read during fitting or checkpoint selection",
            **(
                {
                    "initial_prediction_parity": initial_parity,
                    "teacher_agreement_rows": int(old_mask.sum())
                    if teacher_penalty
                    else 0,
                    "original_training_groups": int(old_mask.sum()),
                    "additional_training_groups": int((~old_mask).sum()),
                    "candidate_promoted": False,
                }
                if retained
                else {}
            ),
        },
    }
    temporary = bundle.with_suffix(".partial.npy")
    np.save(temporary, probabilities)
    temporary.replace(bundle.with_suffix(".probabilities.npy"))
    bundle.with_suffix(".metrics.json").write_text(
        json.dumps(
            {"validation": best_candidate["validation"], "test": "Not evaluated"},
            indent=2,
        )
    )
    atomic_save(checkpoint, bundle)
    progress(
        "complete",
        bundle=str(bundle),
        best_epoch=best_epoch,
        **(
            {
                "optimizer_updates": max_updates,
                "best_update": min(best_epoch * eval_every, max_updates),
            }
            if max_updates is not None
            else {}
        ),
    )
    print(
        json.dumps(
            {
                "bundle": str(bundle),
                "best_epoch": best_epoch,
                "validation": best_candidate["validation"],
            }
        ),
        flush=True,
    )
    return bundle


def adaptation_suite(
    manifest,
    initialization,
    directory,
    seeds=(42, 43, 44),
    epochs=3,
    max_per_class=500,
    batch_size=8,
    accumulation=4,
):
    """Paired, single-factor experiments. External test predictions never select a model."""
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    if len(set(seeds)) != len(seeds) or not seeds:
        raise ValueError("Supply distinct seeds")
    report = {
        "manifest": manifest_digest(manifest),
        "seeds": list(seeds),
        "models": [],
        "test_role": "External cohorts remain excluded from selection",
        "limitation": "Image duplicate groups do not establish farm/session independence",
    }

    def run(resolution=224, views="full", blocks=2, profile="none"):
        results = []
        for seed in seeds if blocks else (42,):
            bundle = adapt_dino(
                manifest,
                initialization,
                directory,
                blocks=blocks,
                resolution=resolution,
                views=views,
                profile=profile,
                seed=seed,
                epochs=epochs,
                batch_size=batch_size,
                accumulation=accumulation,
                max_per_class=max_per_class,
            )
            checkpoint = torch.load(bundle, map_location="cpu", weights_only=True)
            results.append(
                {
                    "bundle": str(bundle),
                    "seed": seed,
                    "score": checkpoint["training"]["selected"]["selection_score"],
                    "validation": checkpoint["training"]["selected"]["validation"],
                    "best_epoch": checkpoint["training"]["best_epoch"],
                }
            )
        result = {
            "resolution": resolution,
            "views": views,
            "blocks": blocks,
            "profile": profile,
            "runs": results,
            "mean_score": float(np.mean([r["score"] for r in results])),
            "score_std": float(np.std([r["score"] for r in results])),
        }
        report["models"].append(result)
        (directory / "adaptation-suite.json").write_text(json.dumps(report, indent=2))
        return result

    run(blocks=0)
    run()
    run(resolution=336, blocks=0)
    run(resolution=336)
    run(resolution=336, views="full_leaf")
    adapted = max(
        (r for r in report["models"] if r["blocks"]), key=lambda r: r["mean_score"]
    )
    for profile in ("lighting", "blur", "resolution", "jpeg", "moderate"):
        run(resolution=adapted["resolution"], views=adapted["views"], profile=profile)
    winner = max(report["models"], key=lambda r: r["mean_score"])
    report["selected_configuration"] = {k: v for k, v in winner.items() if k != "runs"}
    # First predefined seed avoids selecting a lucky seed after the configuration comparison.
    report["selected_bundle"] = winner["runs"][0]["bundle"]
    (directory / "adaptation-suite.json").write_text(json.dumps(report, indent=2))
    return report


def field_study(
    manifest,
    initialization,
    directory,
    external_manifest,
    reserved_manifest,
    regression_bundles=(),
    seeds=(42, 43, 44),
    epochs=3,
    batch_size=8,
):
    """Screen inexpensive experiments, confirm on larger fits, then open test cohorts."""
    from .evaluation import data_coverage, verify_export
    from .external import evaluate_external

    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Supply distinct seeds")
    report_path = directory / "field-study.json"
    identity = {
        "manifest": manifest_digest(manifest),
        "initialization": file_sha256(initialization),
        "external": manifest_digest(external_manifest),
        "reserved": manifest_digest(reserved_manifest),
        "regression_bundles": {str(p): file_sha256(p) for p in regression_bundles},
        "seeds": list(seeds),
        "epochs": epochs,
        "batch_size": batch_size,
        "pilot_groups_per_class": 100,
        "confirmation_groups_per_class": 500,
    }
    if report_path.exists():
        previous = json.loads(report_path.read_text())
        if previous["identity"] != identity:
            raise ValueError("Study inputs changed; use a new study directory")
        if previous["status"] == "complete":
            if (
                file_sha256(previous["selected_bundle"])
                != previous["selected_bundle_sha256"]
            ):
                raise ValueError("Completed study bundle changed")
            return previous
    report = {"identity": identity, "status": "pilot", "selected_bundle": None}

    def save():
        report["pid"] = os.getpid()
        report["updated_unix"] = time.time()
        save_json(report, report_path)

    save()
    pilot = adaptation_suite(
        manifest,
        initialization,
        directory,
        seeds=(seeds[0],),
        epochs=1,
        max_per_class=100,
        batch_size=batch_size,
    )
    config = max(
        (r for r in pilot["models"] if r["blocks"]), key=lambda r: r["mean_score"]
    )
    report.update(
        status="confirmation",
        pilot_selected_adaptation={
            k: config[k] for k in ("resolution", "views", "profile")
        },
    )
    save()
    confirmation = directory / "confirmation"
    frozen = adapt_dino(
        manifest,
        initialization,
        confirmation,
        blocks=0,
        resolution=config["resolution"],
        views=config["views"],
        epochs=epochs,
        batch_size=batch_size,
        max_per_class=500,
    )
    runs = [
        adapt_dino(
            manifest,
            initialization,
            confirmation,
            resolution=config["resolution"],
            views=config["views"],
            profile=config["profile"],
            epochs=epochs,
            batch_size=batch_size,
            max_per_class=500,
            seed=seed,
        )
        for seed in seeds
    ]

    def score(bundle):
        return torch.load(bundle, map_location="cpu", weights_only=True)["training"][
            "selected"
        ]["selection_score"]

    scores, frozen_score = [score(p) for p in runs], score(frozen)
    selected = runs[0] if np.mean(scores) > frozen_score else frozen
    report.update(
        status="verification",
        frozen_bundle=str(frozen),
        confirmation_bundles=[str(p) for p in runs],
        confirmation_scores=scores,
        confirmation_mean=float(np.mean(scores)),
        confirmation_std=float(np.std(scores)),
        frozen_score=frozen_score,
        selected_bundle=str(selected),
        selection="Mean confirmation validation macro F1 versus matching frozen baseline; predefined first seed supplies the adapted bundle",
    )
    save()
    report["selected_bundle_sha256"] = file_sha256(selected)
    report["export"] = verify_export(manifest, selected)
    report["coverage"] = data_coverage(manifest, directory / "data-coverage.json")
    save()
    # These calls occur only after model selection has finished and export parity passes.
    regression = list(
        dict.fromkeys([Path(p) for p in regression_bundles] + [frozen, selected])
    )
    report["status"] = "regression_evaluation"
    save()
    evaluate_external(
        manifest, external_manifest, regression, directory / "plantwild-regression.json"
    )
    report["status"] = "reserved_evaluation"
    save()
    evaluate_external(
        manifest,
        reserved_manifest,
        list(dict.fromkeys([frozen, selected])),
        directory / "reserved-evaluation.json",
    )
    report["status"] = "complete"
    report["field_reliability_established"] = False
    save()
    return report
