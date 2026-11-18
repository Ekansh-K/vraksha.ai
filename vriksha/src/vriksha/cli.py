"""Reproducible commands for data preparation, training, and evaluation."""

import argparse
import json
from pathlib import Path


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("Use a positive integer")
    return number


def main():
    parser = argparse.ArgumentParser(prog="vriksha")
    commands = parser.add_subparsers(dest="command", required=True)
    selection = commands.add_parser("evaluate-leaf-selection")
    for flag in ["manifest", "bundle", "study", "annotations", "output"]:
        selection.add_argument(f"--{flag}", type=Path, required=True)
    selection.add_argument(
        "--cache-dir", type=Path,
        default=Path(__file__).resolve().parents[3] / "scratch/cropcare/leaf-selection/models",
    )
    probe = commands.add_parser("probe-encoders")
    for flag in [
        "manifest",
        "parent-manifest",
        "teacher",
        "teacher-predictions",
        "output",
    ]:
        probe.add_argument(f"--{flag}", type=Path, required=True)
    probe.add_argument("--batch-size", type=positive_int, default=2)
    probe.add_argument("--legacy-cache", type=Path)
    probe.add_argument("--legacy-bundle", type=Path)
    probe.add_argument("--protected-manifests", type=Path, nargs="*", default=[])
    for name in ["prepare-leaf-diagnostic", "evaluate-leaf-diagnostic"]:
        leaf = commands.add_parser(name)
        leaf.add_argument("--manifest", type=Path, required=True)
        leaf.add_argument("--bundle", type=Path, required=True)
        leaf.add_argument("--output", type=Path, required=True)
        if name == "prepare-leaf-diagnostic":
            leaf.add_argument("--per-class", type=positive_int, default=4)
            leaf.add_argument("--seed", type=int, default=2026)
        else:
            leaf.add_argument("--annotations", type=Path, required=True)
    audit = commands.add_parser("audit-retention")
    audit.add_argument("--manifest", type=Path, required=True)
    audit.add_argument("--campaign", type=Path, required=True)
    audit.add_argument("--output", type=Path, required=True)
    audit.add_argument("--batch-size", type=positive_int, default=8)
    balance = commands.add_parser("balance-study")
    balance.add_argument("--manifest", type=Path, required=True)
    balance.add_argument("--parent-manifest", type=Path, required=True)
    balance.add_argument("--bundle", type=Path, required=True)
    balance.add_argument("--output", type=Path, required=True)
    balance.add_argument(
        "--alphas", type=float, nargs="+", default=[0, 0.1, 0.25, 0.5, 1]
    )
    balance.add_argument("--max-per-class", type=positive_int, default=500)
    balance.add_argument(
        "--weight-mode", choices=["additive", "class_mass"], default="additive"
    )
    balance.add_argument("--batch-size", type=positive_int, default=8)
    balance.add_argument(
        "--features",
        type=Path,
        help="Reuse a complete matching balance-study feature cache",
    )
    tomatoes = commands.add_parser("expand-tomato-originals")
    tomatoes.add_argument("--manifest", type=Path, required=True)
    tomatoes.add_argument("--protected-manifest", type=Path, required=True)
    tomatoes.add_argument("--reserved-manifest", type=Path, required=True)
    tomatoes.add_argument("--destination", type=Path, default=Path("data/field"))
    tomatoes.add_argument(
        "--output", type=Path, default=Path("artifacts/tomato-training.csv")
    )
    generalization = commands.add_parser("source-generalization")
    generalization.add_argument("--manifest", type=Path, required=True)
    generalization.add_argument("--features", type=Path, required=True)
    generalization.add_argument(
        "--output", type=Path, default=Path("artifacts/source-generalization.json")
    )
    generalization.add_argument("--sources", nargs="+")
    generalization.add_argument("--max-per-class", type=positive_int, default=500)
    generalization.add_argument("--development-only", action="store_true")
    generalization.add_argument("--training-addition", nargs=2, metavar=("SOURCE", "CROP"))
    study = commands.add_parser("field-study")
    study.add_argument("--manifest", type=Path, required=True)
    study.add_argument("--initialization", type=Path, required=True)
    study.add_argument("--external-manifest", type=Path, required=True)
    study.add_argument("--reserved-manifest", type=Path, required=True)
    study.add_argument("--regression-bundles", type=Path, nargs="*", default=[])
    study.add_argument(
        "--output", type=Path, default=Path("artifacts/adaptation-study")
    )
    study.add_argument("--epochs", type=positive_int, default=3)
    study.add_argument("--batch-size", type=positive_int, default=8)
    study.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    coverage = commands.add_parser("data-coverage")
    coverage.add_argument("--manifest", type=Path, required=True)
    coverage.add_argument(
        "--output", type=Path, default=Path("artifacts/data-coverage.json")
    )
    disease = commands.add_parser("expand-diseases")
    disease.add_argument("--manifest", type=Path, required=True)
    disease.add_argument("--protected-manifest", type=Path, required=True)
    disease.add_argument("--destination", type=Path, default=Path("data/field"))
    disease.add_argument(
        "--output", type=Path, default=Path("artifacts/disease-training.csv")
    )
    disease.add_argument(
        "--holdout", type=Path, default=Path("artifacts/cds-reserved.csv")
    )
    for name in ("adapt-dino", "adaptation-suite"):
        adaptation = commands.add_parser(name)
        adaptation.add_argument("--manifest", type=Path, required=True)
        adaptation.add_argument("--initialization", type=Path, required=True)
        adaptation.add_argument(
            "--output", type=Path, default=Path("artifacts/adaptation")
        )
        adaptation.add_argument("--epochs", type=positive_int, default=3)
        adaptation.add_argument("--batch-size", type=positive_int, default=8)
        adaptation.add_argument("--accumulation", type=positive_int, default=4)
        adaptation.add_argument("--max-per-class", type=positive_int, default=500)
        if name == "adapt-dino":
            adaptation.add_argument(
                "--head-initialization", choices=["linear", "retain"], default="linear"
            )
            adaptation.add_argument("--parent-manifest", type=Path)
            adaptation.add_argument("--new-data-weight", type=float, default=0.25)
            adaptation.add_argument("--teacher-penalty", type=float, default=0.0)
            adaptation.add_argument("--temperature", type=float, default=2.0)
            adaptation.add_argument("--features", type=Path)
            adaptation.add_argument("--head-lr", type=float, default=1e-4)
            adaptation.add_argument("--encoder-lr", type=float, default=1e-5)
            adaptation.add_argument("--max-updates", type=positive_int)
            adaptation.add_argument("--eval-every", type=positive_int, default=60)
            adaptation.add_argument("--blocks", type=int, default=2)
            adaptation.add_argument(
                "--resolution", type=int, choices=[224, 336, 448], default=224
            )
            adaptation.add_argument(
                "--views",
                choices=["center", "full", "dual", "leaf", "full_leaf"],
                default="full",
            )
            adaptation.add_argument(
                "--profile",
                choices=[
                    "none",
                    "lighting",
                    "blur",
                    "resolution",
                    "jpeg",
                    "moderate",
                    "augmix",
                ],
                default="none",
            )
            adaptation.add_argument("--seed", type=int, default=42)
        else:
            adaptation.add_argument(
                "--seeds", type=int, nargs="+", default=[42, 43, 44]
            )
    fetch = commands.add_parser("fetch-plantdoc")
    fetch.add_argument("--destination", type=Path, default=Path("data/plantdoc"))
    prepare = commands.add_parser("prepare")
    prepare.add_argument(
        "--village", type=Path, default=Path("../PlantVillage-Dataset")
    )
    prepare.add_argument("--plantdoc", type=Path)
    prepare.add_argument("--output", type=Path, default=Path("artifacts/manifest.csv"))
    check = commands.add_parser("check")
    check.add_argument("manifest", type=Path)
    predict = commands.add_parser("predict")
    predict.add_argument("--bundle", required=True, type=Path)
    predict.add_argument("--image", required=True, type=Path)
    predict.add_argument("--crop", choices=["tomato", "potato", "maize", "pepper"])
    tune = commands.add_parser("fine-tune")
    tune.add_argument("--manifest", type=Path, default=Path("artifacts/manifest.csv"))
    tune.add_argument("--bundle", type=Path, required=True)
    tune.add_argument("--output", type=Path, default=Path("artifacts"))
    tune.add_argument("--epochs", type=positive_int, default=4)
    tune.add_argument("--batch-size", type=positive_int, default=64)
    tune.add_argument("--max-per-class", type=positive_int, default=500)
    stress = commands.add_parser("stress-test")
    stress.add_argument("--manifest", type=Path, default=Path("artifacts/manifest.csv"))
    stress.add_argument("--bundle", type=Path, required=True)
    stress.add_argument("--village", type=Path, default=Path("../PlantVillage-Dataset"))
    stress.add_argument(
        "--output", type=Path, default=Path("artifacts/stress-test.json")
    )
    stress.add_argument("--per-class", type=positive_int, default=20)
    compare = commands.add_parser("compare")
    compare.add_argument(
        "--manifest", type=Path, default=Path("artifacts/manifest.csv")
    )
    compare.add_argument("--directory", type=Path, default=Path("artifacts"))
    compare.add_argument(
        "--output", type=Path, default=Path("artifacts/comparison.json")
    )
    verify = commands.add_parser("verify-export")
    verify.add_argument("--manifest", type=Path, default=Path("artifacts/manifest.csv"))
    verify.add_argument("--bundle", type=Path, required=True)
    verify.add_argument(
        "--output", type=Path, default=Path("artifacts/export-verification.json")
    )
    acceptance = commands.add_parser("select-threshold")
    acceptance.add_argument(
        "--manifest", type=Path, default=Path("artifacts/manifest.csv")
    )
    acceptance.add_argument("--bundle", type=Path, required=True)
    acceptance.add_argument("--output", type=Path, required=True)
    baseline_eval = commands.add_parser("evaluate-baseline")
    baseline_eval.add_argument(
        "--manifest", type=Path, default=Path("artifacts/manifest.csv")
    )
    baseline_eval.add_argument("--directory", type=Path, default=Path("artifacts"))
    errors = commands.add_parser("validation-errors")
    errors.add_argument("--manifest", type=Path, default=Path("artifacts/manifest.csv"))
    errors.add_argument("--bundle", type=Path, required=True)
    errors.add_argument(
        "--output", type=Path, default=Path("artifacts/validation-errors.json")
    )
    representation = commands.add_parser("train-representation")
    representation.add_argument(
        "--manifest", type=Path, default=Path("artifacts/manifest.csv")
    )
    representation.add_argument("--output", type=Path, default=Path("artifacts"))
    representation.add_argument(
        "--encoder", choices=["resnet", "dinov2", "fusion"], default="dinov2"
    )
    representation.add_argument("--batch-size", type=positive_int, default=32)
    representation.add_argument("--max-per-class", type=positive_int, default=500)
    representation.add_argument(
        "--views", choices=["center", "full", "dual"], default="center"
    )
    representation.add_argument("--augment", action="store_true")
    field = commands.add_parser("expand-field-training")
    field.add_argument("--manifest", type=Path, default=Path("artifacts/manifest.csv"))
    field.add_argument("--protected-manifest", type=Path, required=True)
    field.add_argument("--destination", type=Path, default=Path("data/field"))
    field.add_argument(
        "--output", type=Path, default=Path("artifacts/field-training.csv")
    )
    suite = commands.add_parser("experiment-suite")
    suite.add_argument(
        "--manifest", type=Path, default=Path("artifacts/field-training.csv")
    )
    suite.add_argument("--output", type=Path, default=Path("artifacts"))
    suite.add_argument("--batch-size", type=positive_int, default=32)
    reference = commands.add_parser("reference-validation")
    reference.add_argument(
        "--manifest", type=Path, default=Path("artifacts/field-training.csv")
    )
    reference.add_argument("--bundle", type=Path, required=True)
    reference.add_argument("--output", type=Path, default=Path("artifacts"))
    wild = commands.add_parser("prepare-plantwild")
    wild.add_argument("--manifest", type=Path, default=Path("artifacts/manifest.csv"))
    wild.add_argument("--destination", type=Path, default=Path("data/plantwild_v2"))
    wild.add_argument(
        "--output", type=Path, default=Path("artifacts/plantwild-evaluation.csv")
    )
    external = commands.add_parser("evaluate-external")
    external.add_argument(
        "--manifest", type=Path, default=Path("artifacts/manifest.csv")
    )
    external.add_argument("--external-manifest", type=Path, required=True)
    external.add_argument("--bundles", type=Path, nargs="+", required=True)
    external.add_argument(
        "--output", type=Path, default=Path("artifacts/external-evaluation.json")
    )
    for name in ("train-compact", "train-baseline"):
        train = commands.add_parser(name)
        train.add_argument(
            "--manifest", type=Path, default=Path("artifacts/manifest.csv")
        )
        train.add_argument("--output", type=Path, default=Path("artifacts"))
        train.add_argument("--max-per-class", type=positive_int, default=500)
        if name == "train-compact":
            train.add_argument(
                "--sources",
                nargs="+",
                choices=["plantvillage", "plantdoc"],
                default=["plantvillage"],
            )
            train.add_argument("--steps", type=positive_int, default=500)
    args = parser.parse_args()
    if args.command == "expand-tomato-originals":
        from .disease_data import expand_tomato_originals

        report = expand_tomato_originals(
            args.manifest,
            args.protected_manifest,
            args.reserved_manifest,
            args.destination,
            args.output,
        )
        print(json.dumps({k: v for k, v in report.items() if k != "sources"}, indent=2))
    elif args.command == "source-generalization":
        from .generalization import source_generalization

        source_generalization(
            args.manifest, args.features, args.output, args.sources, args.max_per_class,
            development_only=args.development_only,
            training_addition=args.training_addition,
        )
    elif args.command == "field-study":
        from .adaptation import field_study

        result = field_study(
            args.manifest,
            args.initialization,
            args.output,
            args.external_manifest,
            args.reserved_manifest,
            args.regression_bundles,
            seeds=tuple(args.seeds),
            epochs=args.epochs,
            batch_size=args.batch_size,
        )
        print(json.dumps(result, indent=2))
    elif args.command == "data-coverage":
        from .evaluation import data_coverage

        print(json.dumps(data_coverage(args.manifest, args.output), indent=2))
    elif args.command == "expand-diseases":
        from .disease_data import expand_diseases

        result = expand_diseases(
            args.manifest,
            args.protected_manifest,
            args.destination,
            args.output,
            args.holdout,
        )
        print(json.dumps({k: v for k, v in result.items() if k != "sources"}, indent=2))
    elif args.command in {"adapt-dino", "adaptation-suite"}:
        from .adaptation import adapt_dino, adaptation_suite

        options = {
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "accumulation": args.accumulation,
            "max_per_class": args.max_per_class,
        }
        if args.command == "adapt-dino":
            result = adapt_dino(
                args.manifest,
                args.initialization,
                args.output,
                blocks=args.blocks,
                resolution=args.resolution,
                views=args.views,
                profile=args.profile,
                seed=args.seed,
                head_initialization=args.head_initialization,
                parent_manifest=args.parent_manifest,
                new_data_weight=args.new_data_weight,
                teacher_penalty=args.teacher_penalty,
                temperature=args.temperature,
                feature_cache=args.features,
                head_lr=args.head_lr,
                encoder_lr=args.encoder_lr,
                max_updates=args.max_updates,
                eval_every=args.eval_every,
                **options,
            )
            print(json.dumps({"bundle": str(result)}))
        else:
            result = adaptation_suite(
                args.manifest,
                args.initialization,
                args.output,
                seeds=tuple(args.seeds),
                **options,
            )
            print(json.dumps(result, indent=2))
    elif args.command == "fetch-plantdoc":
        from .download import download_plantdoc

        print(json.dumps(download_plantdoc(args.destination), indent=2))
    elif args.command == "prepare":
        from .data import prepare

        result = prepare(args.village, args.output, args.plantdoc)
        print(json.dumps({k: v for k, v in result.items() if k != "counts"}, indent=2))
    elif args.command == "check":
        from .data import check_manifest

        print(json.dumps(check_manifest(args.manifest)))
    elif args.command == "predict":
        from .models import predict_image

        print(
            json.dumps(
                predict_image(args.bundle, args.image, args.crop),
                indent=2,
                ensure_ascii=False,
            )
        )
    elif args.command == "fine-tune":
        from .training import fine_tune

        fine_tune(
            args.manifest,
            args.bundle,
            args.output,
            args.epochs,
            args.batch_size,
            args.max_per_class,
        )
    elif args.command == "probe-encoders":
        from .encoder_probe import frozen_encoder_probe

        result = frozen_encoder_probe(
            args.manifest,
            args.parent_manifest,
            args.teacher,
            args.teacher_predictions,
            args.output,
            batch_size=args.batch_size,
            legacy_cache=args.legacy_cache,
            legacy_bundle=args.legacy_bundle,
            protected_manifests=args.protected_manifests,
        )
        print(
            json.dumps(
                {"state": result["state"], "output": str(args.output / "probe.json")}
            )
        )
    elif args.command == "evaluate-leaf-selection":
        from .leaf_selection import evaluate_leaf_selection

        result = evaluate_leaf_selection(
            args.manifest, args.bundle, args.study, args.annotations,
            args.output, args.cache_dir,
        )
        print(json.dumps({
            "sampled_cases": result["sampled_cases"],
            "boxed_cases": result["boxed_cases"],
            "output": str(args.output / "results.json"),
            "candidate_promoted": False,
        }))
    elif args.command == "prepare-leaf-diagnostic":
        from .leaf_diagnostic import prepare_leaf_diagnostic

        plan = prepare_leaf_diagnostic(
            args.manifest, args.bundle, args.output, args.per_class, args.seed
        )
        print(
            json.dumps(
                {
                    "cases": len(plan["cases"]),
                    "annotation_page": str(args.output / "annotate.html"),
                }
            )
        )
    elif args.command == "evaluate-leaf-diagnostic":
        from .leaf_diagnostic import evaluate_leaf_diagnostic

        result = evaluate_leaf_diagnostic(
            args.manifest, args.bundle, args.output, args.annotations
        )
        print(
            json.dumps(
                {
                    "evaluated_cases": result["evaluated_cases"],
                    "output": str(args.output / "results.json"),
                }
            )
        )
    elif args.command == "audit-retention":
        from .retention_audit import audit_retention

        audit_retention(args.manifest, args.campaign, args.output, args.batch_size)
    elif args.command == "balance-study":
        from .balancing import balance_study

        balance_study(
            args.manifest,
            args.parent_manifest,
            args.bundle,
            args.output,
            args.alphas,
            args.max_per_class,
            args.batch_size,
            args.features,
            args.weight_mode,
        )
    elif args.command == "validation-errors":
        from .evaluation import validation_errors

        report = validation_errors(args.manifest, args.bundle, args.output)
        print(
            json.dumps(
                {
                    "output": str(args.output),
                    "largest_confusions": report["confusions"][:12],
                },
                indent=2,
            )
        )
    elif args.command == "train-representation":
        from .representation import train_representation

        train_representation(
            args.manifest,
            args.output,
            args.encoder,
            args.batch_size,
            args.max_per_class,
            args.views,
            args.augment,
        )
    elif args.command == "prepare-plantwild":
        from .external import prepare_plantwild

        print(
            json.dumps(
                prepare_plantwild(args.manifest, args.destination, args.output),
                indent=2,
            )
        )
    elif args.command == "expand-field-training":
        from .field import expand_training

        result = expand_training(
            args.manifest, args.protected_manifest, args.destination, args.output
        )
        print(json.dumps({k: v for k, v in result.items() if k != "sources"}, indent=2))
    elif args.command == "experiment-suite":
        from .representation import experiment_suite

        result = experiment_suite(args.manifest, args.output, args.batch_size)
        print(
            json.dumps(
                {
                    "selected_bundle": result["selected_bundle"],
                    "compression_ready": result["compression_ready"],
                },
                indent=2,
            )
        )
    elif args.command == "reference-validation":
        from .representation import frozen_reference_validation

        print(
            json.dumps(
                frozen_reference_validation(args.manifest, args.bundle, args.output),
                indent=2,
            )
        )
    elif args.command == "evaluate-external":
        from .external import evaluate_external

        evaluate_external(
            args.manifest, args.external_manifest, args.bundles, args.output
        )
    elif args.command == "stress-test":
        from .evaluation import stress_test

        report = stress_test(
            args.manifest, args.bundle, args.village, args.output, args.per_class
        )
        print(json.dumps(report, indent=2))
    elif args.command == "compare":
        from .evaluation import compare

        report = compare(args.manifest, args.directory, args.output)
        print(
            json.dumps(
                {
                    "selected_bundle": report["selected_bundle"],
                    "selection_rule": report["selection_rule"],
                }
            )
        )
    elif args.command == "verify-export":
        from .evaluation import verify_export

        report = verify_export(args.manifest, args.bundle)
        args.output.write_text(json.dumps(report, indent=2))
        print(json.dumps(report, indent=2))
    elif args.command == "train-compact":
        from .training import train_compact

        train_compact(
            args.manifest, args.output, args.sources, args.steps, args.max_per_class
        )
    elif args.command == "select-threshold":
        from .evaluation import select_threshold

        print(
            json.dumps(
                select_threshold(args.manifest, args.bundle, args.output), indent=2
            )
        )
    elif args.command == "evaluate-baseline":
        from .evaluation import evaluate_baseline

        result = evaluate_baseline(args.manifest, args.directory)
        print(
            json.dumps(
                {
                    k: {m: v[m] for m in ("samples", "accuracy", "macro_f1")}
                    for k, v in result.items()
                },
                indent=2,
            )
        )
    elif args.command == "train-baseline":
        from .training import train_baseline

        train_baseline(args.manifest, args.output, args.max_per_class)


if __name__ == "__main__":
    main()
