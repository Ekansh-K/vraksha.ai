# Vriksha.ai course submission

The current application supports seven crops: tomato, potato, maize, rice, bell pepper, chilli and cassava. This document preserves an earlier course snapshot; its four-crop scope and measurements describe that earlier implementation.

## Historical course snapshot

The earlier system studied 19 visible leaf-condition outcomes across four crops. Its Android pilot captured a leaf, saved a draft and an optional close-up, and checked photo quality on AWS. Disease rankings were available in the local presenter CLI. The Galaxy A73 passed the mobile-data upload and retry test for that version.

## Results

| Experiment | Data and scope | Result |
| --- | --- | --- |
| Frozen DINOv3-Small replay | 64 evenly spaced rows from the existing collection-inclusive development validation split | 64/64 agreed with the saved top-1 prediction. 59/64 matched the dataset label. |
| New matched encoder run | Five withheld development collections. Shared pool of 2,889 photos, capped at 32 training groups per class and source in each fold. | Mean macro F1 0.347 for DINOv3-Small and 0.409 for DINOv2-Base. |
| Saved full encoder study | Full collection-held-out development comparison | Mean macro F1 0.401 for DINOv3-Small and 0.466 for DINOv2-Base. |
| Live AWS photo check | 100 timed requests, two synthetic fixtures, one request in flight, followed by a separate device check | 100 photo-only responses. p50 2.63 s, p95 4.69 s. The previously observed cold health response took 77 s. |

In the new matched run, DINOv3-Small and DINOv2-Base each correctly identified 0/21 PlantDoc bacterial-spot rows and 0/80 Bangladesh healthy-tomato rows. They identified 4/24 and 7/24 PlantDoc Septoria rows, respectively. These counts come from held-out development folds. The selected presenter cases use the separate collection-inclusive model, and serve as examples of one correct and one wrong result. [Prior encoder study](../encoder-comparison.md)

The measured CPU/CUDA replay uses identical preprocessed FP32 inputs, eight images per batch, two CPU threads, and an RTX 3050 Laptop GPU. It times three repetitions after warmup, with CUDA synchronized. Compare elapsed times and top-1 parity in the packaged benchmark. The test measures inference throughput through the frozen encoder and head. Training time and AWS network time are separate measurements.

## Run the demo

Use Python 3.12, the repository package, the foundation and encoder-study dependencies, and a locally available verified DINOv3 bundle. The measured environment used native Windows PyTorch 2.5.1+cu124 and timm 1.0.22. WSL detected the GPU, and its system Python lacked PyTorch. The course measurements used the working Windows environment. Run from the repository root. Existing virtual environments can use their own Python and dependency locations.

```powershell
$env:PYTHONPATH = 'scratch/vriksha-test-deps;scratch/encoder-study-deps;vriksha/src'
$manifest = 'cropcare/artifacts/bangladesh-maize-v2/development.csv'
$bundle = 'scratch/dinov3-pilot/dinov3-small.pt'
$study = 'scratch/field-encoder-full'
python vriksha/scripts/course_demo.py --manifest $manifest --study $study --bundle $bundle show --row 25736
python vriksha/scripts/course_demo.py --manifest $manifest --study $study --bundle $bundle show --row 25721
python vriksha/scripts/course_demo.py --manifest $manifest --study $study --bundle $bundle audit --output scratch/course-baseline-rerun.json
```

Row 25736 is correctly ranked as tomato Septoria. Row 25721 has the same reference label and is ranked first as bell-pepper bacterial spot. Each command checks the manifest and model hashes and reads the reference label separately from the model. The scores are raw logits. Run the two commands before the presentation to verify the local assets are present. Then show the original and close-up in the hosted APK. Turn off Wi-Fi, interrupt a check, restore mobile data, and retry. Use the backup recording if the network is unavailable.

```powershell
$env:HF_HOME = (Resolve-Path 'scratch/collection-baseline-hf').Path
$env:HF_HUB_OFFLINE = '1'
python vriksha/scripts/compare_field_encoders.py --manifest $manifest --output scratch/course-matched-rerun --encoders dinov3-small dinov2-base --device cuda --max-per-class 32 --batch-size 16 --amp
python vriksha/scripts/course_confusion.py scratch/course-matched-rerun scratch/course-tomato-rerun.png
python -m pytest -q vriksha/tests tools/tests
python tools/check_repository.py
```

The matched experiment preserves the five collection folds, group exclusions, source/class weights, and logistic regression recipe. It uses CUDA autocast for feature extraction. The distinct CPU/CUDA timing command uses FP32. The workbook-scale saved study and raw photo files stay with the research workspace. The submission contains the aggregate evidence, model and manifest identifiers, and commands needed to repeat it.

## Release status and remaining evidence

- [x] The baseline model, matched run, model comparison, APK, and deployed image have verifiable identities. The two presenter cases are selected from inspected development evidence.
- [x] The software supports a separately fitted tomato policy that requires an observed tomato hint and can abstain. Course/demo mode returns photo checks only.
- [ ] Restore the exact protected PlantWild and CD&S fingerprint manifests. The TLID report records `missing_reference_manifests`. Complete provenance and conflicting-label reviews for TLID and CCMT before any new fitting with those sources.
- [ ] Arrange an independent reviewer and new collection sites. A few unlabeled phone photos can validate capture and export. Qualification needs separately reviewed calibration, selection, and unopened final assessments.
- [ ] Run the frozen tomato policy once on new sites, clear each label and subgroup check, then complete the three-device release matrix, cold-start sample, scoped deployment, and rollback drill. Repeat the gate for potato, maize, bell pepper, and the remaining tomato labels.
- [ ] Obtain an institution-owned cloud and distribution arrangement before wider farmer rollout. The project account remains on the Free plan. Record approval and verify limits before deployment. [Field protocol](../docs/field-photo-research.md) · [AWS Free plan](https://docs.aws.amazon.com/awsaccountbilling/latest/aboutv2/free-tier-plans.html)
