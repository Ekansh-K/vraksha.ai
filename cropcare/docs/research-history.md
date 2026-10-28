# Research history

This is the preserved experiment narrative from before repository cleanup.
Use the main README for current setup and priorities. Historical commands
can refer to frozen local scripts in `scratch/cropcare`, local evidence or
earlier working-directory conventions. Versioned runner copies are in
`cropcare/scripts`. Original scratch scripts remain unchanged locally so
their recorded hashes and paths can still verify historical studies.
Run new studies with new output identities. Repointing a runner can change
a protocol's input paths even when its bytes are identical.

## Original experiment narrative

This implementation classifies 19 leaf-condition categories across tomato, potato,
maize, and bell pepper. Mobile application and AWS work are deferred. Training uses
public datasets. There is no user photo collection or correction workflow.

The [current four-crop assessment](#rebalance-all-19-conditions) supersedes older
next-step recommendations below. Historical experiments and their inputs remain
preserved. Potato-only results do not establish readiness across all 19 conditions.

## Set up the Python environment

Use Python 3.10. Install a compatible PyTorch and TorchVision pair for your device,
then install this package. The current workstation already has working CUDA builds.

```sh
cd /path/to/CropCare/cropcare
uv venv --system-site-packages .venv --python /usr/bin/python3
.venv/bin/python -m pip install -e '.[baseline,foundation,dev]'
.venv/bin/python -m pytest
```

The system-package option reuses this workstation's PyTorch installation. For a
different machine, use an isolated environment and install PyTorch first. Record
the installed package versions alongside the experiment output.
Use pip for dependency resolution in this inherited environment. Its dry run
recognizes the installed CUDA builds; an unconstrained uv install resolves a new
PyTorch build instead. To refresh only editable package metadata after code edits,
use `uv pip install --no-deps --python .venv/bin/python -e .`.

## Prepare the data

```sh
.venv/bin/cropcare fetch-plantdoc --destination data/plantdoc
.venv/bin/cropcare prepare --village ../PlantVillage-Dataset \
    --plantdoc data/plantdoc --output artifacts/manifest.csv
.venv/bin/cropcare check artifacts/manifest.csv
```

The downloader pins PlantDoc revision `5467f6012d78d1c446145d5f582da6096f852ae8`, verifies Git
object checksums, and saves its license and provenance. The downloaded archive goes
in the workspace's `scratch/cropcare` directory. Downloaded images and generated
artifacts are ignored by Git.

Preparation joins known photographs of the same leaf and duplicate candidates
before assigning splits. Exact duplicates use decoded RGB content. Near-duplicate
candidates use 64-bit difference hashes at Hamming distance at most two. This is a
conservative heuristic and cannot establish that every duplicate was found.
Groups with conflicting labels go to quarantine. They do not enter training or
evaluation. Every group containing an official PlantDoc test image stays in test.
Remaining PlantDoc groups split between training and validation. PlantVillage
groups use deterministic approximately 70/10/20 partitions.

Broad source labels such as `Corn leaf blight` and `Tomato leaf` are excluded.
The exact alias mapping is in `src/cropcare/catalog.py`. Inspect that mapping and
the source image labels before making agricultural claims.

## Run the fixed comparisons

```sh
# A: repaired notebook-style hybrid SVM, with training-only scalers and PCA.
.venv/bin/cropcare train-baseline --manifest artifacts/manifest.csv \
    --output artifacts --max-per-class 500

# B: pretrained MobileNetV3 Small with a trained linear head, PlantVillage only.
.venv/bin/cropcare train-compact --manifest artifacts/manifest.csv \
    --output artifacts --max-per-class 500

# C: the same compact model with PlantDoc training examples added.
.venv/bin/cropcare train-compact --manifest artifacts/manifest.csv \
    --output artifacts --sources plantvillage plantdoc --max-per-class 500

# D: fine-tune the compact network using mixed data and augmentation.
# Replace the bundle name with the mixed model produced by command C.
.venv/bin/cropcare fine-tune --manifest artifacts/manifest.csv \
    --bundle artifacts/compact-mixed-MANIFEST_HASH.pt --output artifacts --epochs 4

# Continue a promising run based on validation measurements, not test measurements.
.venv/bin/cropcare fine-tune --manifest artifacts/manifest.csv \
    --bundle artifacts/FIRST_FINETUNED_MODEL.pt --output artifacts --epochs 8
```

A and B select the same capped training groups. A uses the expanded notebook's
HOG recipe, LBP, RGB/HSV histograms, and frozen ResNet50 features. It removes LBP
bins that are always zero, reduces features with training-only PCA, and trains a
class-weighted RBF SVM. This is a repaired comparison, not a reproduction of the
old leaky tomato-only result. The original notebooks and artifacts remain intact.

C keeps the architecture and per-class cap while changing the training sources.
D additionally changes the training procedure. It samples crop-condition classes
and available sources evenly, and applies mild color, framing, rotation, and blur
augmentation only to training images. D chooses its checkpoint by the mean
validation macro F1 across sources. Test metrics do not select checkpoints.

Feature caches include the manifest digest and preprocessing metadata. Each compact
bundle contains the full network weights, ordered class mapping, preprocessing,
training provenance, and validation-selected confidence threshold. No historical
scaler or label-encoder pickle is used.

Acceptance selection checks each validation source separately, with one example per
duplicate group. A threshold must achieve at least 90% empirical accepted accuracy
on each source with at least 30 accepted examples, or every example if that source
has fewer than 30. This is an experiment criterion, not a reliability guarantee.
If no threshold qualifies, the saved threshold is `1.01`, above every softmax score,
and inference returns uncertain for all disease predictions. Research top-three
scores remain available. This also avoids accepting scores rounded to exactly one.

To apply the current acceptance policy to an older trained compact bundle, run:

```sh
.venv/bin/cropcare select-threshold --manifest artifacts/manifest.csv \
    --bundle artifacts/YOUR_TRAINED_MODEL.pt --output artifacts/selected-model.pt
```

This reuses cached predictions and validation labels. It does not retrain the model
or select a threshold using test results. Old experiment bundles retain their
historical thresholds. Use the source-checked bundle for new-photo inference.

## Train a stronger frozen representation

```sh
.venv/bin/cropcare validation-errors --manifest artifacts/manifest.csv \
    --bundle artifacts/selected-model.pt --output artifacts/validation-errors.json
.venv/bin/cropcare train-representation --manifest artifacts/manifest.csv \
    --output artifacts --encoder resnet
.venv/bin/cropcare train-representation --manifest artifacts/manifest.csv \
    --output artifacts --encoder dinov2 --batch-size 32
```

The error census uses validation groups only. It records training coverage,
wrong-crop predictions, and disease confusions. Six categories have no PlantDoc
training groups. More training epochs cannot supply those missing examples.

The new experiment compares frozen ResNet50 and DINOv2 Small representations.
It retains field training groups before filling each class cap with PlantVillage.
Each class receives equal total loss weight. Available sources within each class
also receive equal weight. A multinomial logistic head tests three regularization
strengths. DINOv2 also compares the global token alone with the global token and
mean patch representation. Each representation block receives L2 normalization.
Mean validation macro F1 across sources selects the head. The test does not select it.

DINOv2 uses the pinned `facebook/dinov2-small` revision
`ed25f3a31f01632728cabb09d1542f84ab7b0056`. Its cache records that revision and the
published bicubic preprocessing. A saved bundle includes all weights and requires
the `foundation` extra for inference, but requires no model download at inference.
Existing compact bundles retain their architecture and preprocessing.

## Evaluate a separate field dataset

```sh
.venv/bin/cropcare prepare-plantwild --manifest artifacts/manifest.csv \
    --destination data/plantwild_v2 --output artifacts/plantwild-evaluation.csv
.venv/bin/cropcare evaluate-external --manifest artifacts/manifest.csv \
    --external-manifest artifacts/plantwild-evaluation.csv \
    --bundles artifacts/selected-model.pt \
      artifacts/representation-dinov2-ab69ee4e3d-b01e5d.pt \
    --output artifacts/plantwild-evaluation.json
```

Preparation downloads the authors' 1.64 GB PlantWild v2 archive into workspace
scratch, checks its SHA-256, and extracts 13 explicitly mapped disease categories.
It excludes any duplicate component touching an existing training, validation, or
test photograph, plus components with conflicting external labels. It preserves
the original training manifest. The retained external images are all evaluation
data. This allocation is local, not an official publisher test partition.

Evaluation records bundle hashes before inference and never fits a model or
threshold on external labels. It reports image and distinct-group results, plus a
paired bootstrap interval for the accuracy change against the first model.
The interval describes this cohort and does not estimate northern India performance.
Hash checks cannot establish that all web-image or foundation-pretraining overlap
has been removed. The source aliases also need an agronomic label audit.

PlantWild remains outside the training commands. If later experiments use these
results to choose models, treat this evaluation as development evidence and reserve
new data for the next final assessment. Do not merge this evaluation set into
training while continuing to report it as an unseen test.

## Predict a new photograph

```sh
.venv/bin/cropcare predict --bundle artifacts/representation-dinov2-ab69ee4e3d-b01e5d.pt \
    --image /absolute/path/to/leaf.jpg --crop tomato
```

The result is identified, uncertain, crop mismatch, or retake. Research output
includes the top three model scores. These scores are not calibrated disease
probabilities. The quality check detects near-blank and extremely dark images.
It does not prove an image contains a leaf. Confidence thresholds are selected on
known-class validation images and do not establish unknown-disease detection.

## Measure difficult conditions

```sh
.venv/bin/cropcare stress-test --manifest artifacts/manifest.csv \
    --bundle artifacts/YOUR_MODEL.pt --village ../PlantVillage-Dataset \
    --output artifacts/stress-test.json

.venv/bin/cropcare compare --manifest artifacts/manifest.csv \
    --directory artifacts --output artifacts/comparison.json
.venv/bin/cropcare verify-export --manifest artifacts/manifest.csv \
    --bundle artifacts/YOUR_MODEL.pt --output artifacts/export-verification.json
```

The stress test uses held-out groups. It reports the original image result and
results after darker lighting, brighter lighting, blur, and lower resolution.
It also probes false acceptance on other PlantVillage crops. These artificial
changes supplement the PlantDoc test. They are not a substitute for field data.

Metrics files separate PlantVillage and PlantDoc, and include per-crop results,
per-class support, confusion matrices, accepted-prediction accuracy, and coverage.
`macro_f1` averages only over labels represented in that evaluation subset.
Classes without test examples are listed. A second summary keeps one image per
duplicate group so repeated photographs do not dominate the score.

The comparison command selects a classifier bundle by validation macro F1 across
sources, using one image per group. Equal scores prefer source-checked acceptance.
It then reports held-out results. Export verification opens real
validation photos and compares CPU predictions to those recorded during training.
It also measures CPU latency and bundle size. Run the commands with the exact same
manifest used to train the bundle.

To reevaluate a fitted SVM without repeating feature extraction or training, run:

```sh
.venv/bin/cropcare evaluate-baseline --manifest artifacts/manifest.csv --directory artifacts
```

The PlantDoc test is small and does not cover every supported category. Results
on it do not establish reliability across northern India or on mixed infections.
Keep its test partition fixed. Use a new independent dataset for a later unbiased
evaluation if future model changes are informed by these test results.

## Earlier experiment results

The combined manifest `ab69ee4e3d494fec9e5b1042fabbad9cfad30d39cfe45ecaf51fbb241a2bf4a6`
contains 27,799 images. The duplicate audit quarantines 58 PlantDoc images with
conflicting labels. Test partitions contain 5,542 PlantVillage images and 98
PlantDoc images. PlantDoc covers 12 of the 19 categories in this test partition.

| Experiment | PlantVillage test accuracy | PlantDoc test accuracy |
| --- | ---: | ---: |
| Repaired hybrid SVM | 91.37% | 17.35% |
| Frozen compact model, PlantVillage training | 92.55% | 19.39% |
| Frozen compact model, mixed training | 90.83% | 43.88% |
| Fine-tuned compact model, mixed training | 90.62% | 52.04% |
| Frozen ResNet50, balanced linear head | 90.51% | 43.88% |
| Frozen DINOv2 Small, balanced linear head | 94.17% | 56.12% |

The earlier validation comparison selected `representation-dinov2-ab69ee4e3d-b01e5d.pt`. PlantDoc
validation accuracy is 66.67%, compared with 54.69% for the previous fine-tuned
compact model. Mean validation macro F1 across sources rises from 0.7174 to 0.8083.
The existing PlantDoc test gain is four additional correct photographs. That small,
previously inspected test is a regression benchmark, not a fresh final evaluation.

The DINOv2 bundle is about 88.4 MB. CPU verification on 24 real validation photos
passes with maximum probability difference below 0.000008 and median inference
time about 119 ms. See `artifacts/dinov2-export-verification.json`.
`artifacts/selected-model.pt` remains the previous source-checked compact baseline,
about 3.9 MB, for repeatable comparisons. The comparison report names the current
validation winner explicitly.

The separately prepared PlantWild v2 cohort initially contains 1,635 images across
13 disease categories. The audit excludes 161 overlap candidates and 44 images in
conflicting-label components. Evaluation uses the remaining 1,430 images, or 1,411
distinct groups. Neither model trained on PlantWild or selected a head using it.

| Model | PlantWild image accuracy | PlantWild distinct-group accuracy |
| --- | ---: | ---: |
| Fine-tuned compact baseline | 50.21% | 49.89% |
| Frozen DINOv2 Small | 57.69% | 57.48% |

The DINOv2 gain is useful research evidence, but its field accuracy remains too low
for dependable diagnosis. This cohort has no healthy-class evaluation and is not
a regional field trial. Results and frozen model identities are in
`artifacts/plantwild-evaluation.json` and its `.frozen.json` companion.
The paired group bootstrap estimates a 7.58 percentage point accuracy gain, with
a 95% interval of 4.75 to 10.56 points within this cohort. Dataset provenance has
a separate `artifacts/plantwild-evaluation.provenance.json` file so repeated
evaluation cannot overwrite it.

The accuracy table reports the highest-scoring class before abstention. No
confidence threshold met the empirical 90% acceptance criterion separately on both
validation sources, including the new DINOv2 experiment. These bundles return uncertain rather
than an accepted diagnosis. This changes acceptance, not the model's weights or
ranking. Historical bundles retain their original pooled thresholds for comparison.

Synthetic blur and low-resolution tests show further degradation. With the old
pooled threshold, the selected weights falsely accepted 82.6% of the 190
unsupported-crop probe images. The revised policy abstains on them, but abstaining
on every image does not solve unknown-disease recognition. Broader field training
data and a separate untouched evaluation are still needed before deployment.

On the same fixed 94-group PlantDoc stress subset, the newer DINOv2 model improves
dark-image accuracy from 40.43% to 53.19%, blurred-image accuracy from 42.55% to
53.19%, and low-resolution accuracy from 36.17% to 42.55%. These are synthetic
changes to the existing test photographs, not new field observations. The DINOv2
measurements are in `artifacts/dinov2-stress-test.json`.

## Expand field training and compare robustness changes

```sh
.venv/bin/cropcare expand-field-training --manifest artifacts/manifest.csv \
    --protected-manifest artifacts/plantwild-evaluation.csv \
    --destination data/field --output artifacts/field-training.csv
.venv/bin/cropcare reference-validation --manifest artifacts/field-training.csv \
    --bundle artifacts/representation-dinov2-ab69ee4e3d-b01e5d.pt --output artifacts
.venv/bin/cropcare experiment-suite --manifest artifacts/field-training.csv \
    --output artifacts --batch-size 32
```

Field expansion imports three versioned sources with CC BY 4.0 licenses. It uses
healthy tomato photographs from Bangladesh, healthy potato photographs from
Indonesia, and original Bangladesh maize photographs labeled healthy, common
rust, or gray leaf spot. Generic diseased tomato images, broad potato disease
families, and unsupported maize conditions stay outside the 19-class task.
Archive or per-file SHA-256 checks verify downloads. Archives stay in workspace
scratch. The metadata in `field-training.provenance.json` records source files,
checksums, licenses, exclusions, and counts.

The expanded manifest appends 3,333 images in 2,247 groups to the original 27,799
rows. Every original row and split stays unchanged. The overlap audit checks all
existing photos and the complete protected PlantWild manifest, including its
quarantined rows. It excludes one overlapping photo and 15 photos in components
with conflicting labels. New tomato groups respect the publisher's validation
allocation. Other new groups use a deterministic 80/20 training/validation split.
All new photos stay out of the existing test partitions. Known leaf identities,
RGB hashes, and near-duplicate hashes keep matching photos together. The new
sources lack plant or capture-session IDs, so these checks cannot establish
session-independent validation.

Three of the six former field-training gaps now have examples. Tomato target
spot, maize northern leaf blight, and healthy bell pepper still lack accepted
field training data. A candidate tomato target-spot source remains excluded
because its numeric annotation class map is unverified.

The suite compares these configurations:

- The existing center crop.
- The full photograph fitted inside a square with mean-color padding.
- Both views, with their raw encoder descriptors averaged before normalization.
- The validation-winning view with training-only AugMix and extra corruption.
- That view with concatenated DINOv2 and ResNet50 representations.
- The fused representation with training-only augmentation.

Each head tests the same regularization strengths. Source and class weights keep
large sources from dominating the fit. At least half a class's capped samples
come from PlantVillage when both domains have enough training groups. Field
sources share their allocation by round-robin selection.

The augmentation experiment adds one deterministic corrupted example per selected
training group, while retaining its clean example. It uses TorchVision AugMix
with severity three, followed by probabilistic brightness, blur, and resolution
loss. Each pair shares the original sample's total loss weight. Validation and
test photos receive no random augmentation. This is an AugMix-style frozen-feature
experiment, not a reproduction of the paper's consistency-loss training recipe.

The previous selection metric averaged PlantVillage and PlantDoc validation.
PlantDoc contains no healthy examples in our mapping. On the expanded validation
cohort, the previous DINOv2 model got zero of 80 healthy tomato photos correct.
Selection now averages macro F1 on PlantVillage and all field validation sources
pooled. Each source, including PlantDoc, is also reported separately. This change
prevents a disease-only benchmark from excluding healthy recognition from the
selection task. Only represented labels enter each macro F1 calculation.

The experiment report is `artifacts/experiments-b6de09f4f94e.json`. Completed
bundles and matching feature caches can be reused when the command runs again.
Preprocessing, view policy, augmentation recipe, data digest, encoder revisions,
and head settings identify each experiment. New bundles load through the same
`predict` and `verify-export` commands as older models.

For a single controlled run, use:

```sh
.venv/bin/cropcare train-representation --manifest artifacts/field-training.csv \
    --output artifacts --encoder dinov2 --views dual --augment
.venv/bin/cropcare train-representation --manifest artifacts/field-training.csv \
    --output artifacts --encoder fusion --views dual --augment
```

Compression waits until the selected teacher reaches at least 0.85 macro F1 on
pooled field validation and 0.90 on PlantVillage validation. These are research
criteria, not deployment guarantees. Unknown-image tests, calibration, new final
evaluation data, and agronomic label review remain necessary before deployment.
The protected PlantWild cohort is a regression benchmark after its first reported
evaluation. Do not use it to choose a view, augmentation recipe, or classifier.

## Expanded-data experiment results

The six completed configurations use the same expanded manifest
`b6de09f4f94e1a5fa215a06396054e5ed4274542b46880185b422b5e7016db64`.
Validation keeps one representative per duplicate group. Pooled field validation
contains 648 groups and 15 represented conditions. This is a mixed-source
development cohort, including new sources with incomplete disease coverage.

| Configuration | Field validation accuracy | Field validation macro F1 | Selection score |
| --- | ---: | ---: | ---: |
| DINOv2, center crop | 84.88% | 0.7034 | 0.8186 |
| DINOv2, full image | 83.95% | 0.6954 | 0.8170 |
| DINOv2, both views | 85.03% | 0.7110 | 0.8268 |
| DINOv2, both views and augmentation | 84.57% | 0.7089 | 0.8225 |
| DINOv2 plus ResNet50, both views | 85.80% | 0.7285 | 0.8357 |
| DINOv2 plus ResNet50, both views and augmentation | 85.34% | 0.7204 | 0.8301 |

The selection score averages PlantVillage macro F1 and pooled field macro F1.
The earlier DINOv2 model scores 43.67% accuracy and 0.4462 macro F1 on the same
648-group field validation cohort. Its healthy tomato result is 0/80 correct;
the selected expanded-data model gets 76/80 correct. These are validation results,
not independent evidence of healthy-leaf performance across farms or sessions.

Validation selects `representation-fusion-b6de09f4f9-85bc3c.pt`. Its PlantVillage
test accuracy is 95.71% and PlantDoc test accuracy is 62.24%, compared with 94.17%
and 56.12% for the earlier DINOv2 model. Those test photographs have been inspected
during development and remain regression benchmarks. Source-separated confidence
selection still finds no acceptable threshold. Inference therefore returns
uncertain with research rankings.

The saved fusion bundle is 182.9 MB. Export verification on 33 real validation
photos finds a maximum probability difference below 0.000004. Median CPU inference
time is about 398 ms on this workstation. `field-fusion-export-verification.json`
records the measurements. Repeating the suite reused all six completed bundles
without retraining; the check log is in workspace scratch.

The fixed PlantWild regression does not show an overall improvement:

| Model | PlantWild image accuracy | PlantWild distinct-group accuracy |
| --- | ---: | ---: |
| Earlier DINOv2 | 57.69% | 57.48% |
| Expanded-data fusion with both views | 56.71% | 56.48% |

The paired group accuracy change is -0.99 percentage points, with a 95% bootstrap
interval of -3.26 to +1.20 points. This does not establish a generalization gain.
Potato and bell pepper improve while tomato and maize decline on this cohort.
It has no healthy classes, so it cannot assess the new healthy-leaf capability.
Both models remain available. The selected bundle is the winner of the expanded
validation task, not a replacement certified across field conditions.

The fixed 94-group PlantDoc stress subset also shows a mixed result:

| Condition | Earlier DINOv2 accuracy | Expanded-data fusion accuracy |
| --- | ---: | ---: |
| Original photograph | 55.32% | 61.70% |
| Low light | 53.19% | 54.26% |
| Brighter light | 51.06% | 58.51% |
| Blur | 53.19% | 54.26% |
| Low resolution | 42.55% | 51.06% |

These are artificial perturbations of previously inspected test images. On the
369-group PlantVillage subset, fusion reduces blurred-image accuracy from 86.72%
to 81.84% and low-resolution accuracy from 87.53% to 81.57%. It therefore does not
improve robustness across all sources or conditions. Complete measurements are
in `artifacts/field-fusion-stress-test.json`.

The regression freezes both model hashes before inference. New field imports are
audited against the protected cohort, and its original manifest remains unchanged.
Results are in `artifacts/field-plantwild-regression.json` and
`artifacts/field-comparison.json`. Compression has not started because field macro
F1 is below 0.85. The next data work needs verified examples for the three remaining
gaps and an independent healthy-and-diseased field evaluation with plant or
session identifiers. The AugMix-style recipe is available for further controlled
tests, but it was not selected in this experiment.

To reproduce the selected model's regression evaluation:

```sh
.venv/bin/cropcare evaluate-external --manifest artifacts/field-training.csv \
    --external-manifest artifacts/plantwild-evaluation.csv \
    --bundles artifacts/representation-dinov2-ab69ee4e3d-b01e5d.pt \
      artifacts/representation-fusion-b6de09f4f9-85bc3c.pt \
    --output artifacts/field-plantwild-regression.json
.venv/bin/cropcare verify-export --manifest artifacts/field-training.csv \
    --bundle artifacts/representation-fusion-b6de09f4f9-85bc3c.pt \
    --output artifacts/field-fusion-export-verification.json
```

`artifacts/comparison.json` contains the full model comparison, and
`artifacts/stress-test.json` contains lighting, blur, resolution, and unsupported-crop
measurements. The generated artifacts stay local and are excluded from Git.

## Dataset sources

- [PlantVillage](https://github.com/spMohanty/PlantVillage-Dataset)
- [Original cropped PlantDoc classification dataset](https://github.com/pratikkayal/PlantDoc-Dataset)
- [PlantDoc paper](https://arxiv.org/abs/1911.10317)
- [PlantWild authors and download page](https://tqwei05.github.io/PlantWild/)
- [DINOv2 paper and official implementation](https://github.com/facebookresearch/dinov2)
- [Frozen backbone comparison for plant disease recognition](https://www.frontiersin.org/journals/plant-science/articles/10.3389/fpls.2026.1860665/full)
- [AugMix robustness approach](https://arxiv.org/abs/1912.02781)
- [CD&S original maize field photographs](https://arxiv.org/abs/2110.12084)
- [Linear probing before fine-tuning](https://arxiv.org/abs/2202.10054)
- [Healthy and diseased tomato field photographs, Bangladesh](https://data.mendeley.com/datasets/rnbsw72zb5/1)
- [Seasonal maize field photographs, Bangladesh](https://data.mendeley.com/datasets/vy629dngm8/1)
- [Potato leaves in uncontrolled environments, Indonesia](https://data.mendeley.com/datasets/ptz377bwb8/1)

PlantDoc publishes a CC BY 4.0 license. Source attribution is retained in the
download directory. PlantWild uses CC BY-NC-ND 4.0 and is used here only for academic
evaluation. Its source attribution, exact revision, archive hash, and label mapping
are recorded alongside the external manifest. DINOv2 model weights use Apache 2.0.


## Adapt disease features and preserve symptom detail

Run these commands from the `cropcare` directory. The existing bundles and
manifests remain available. New artifacts use a separate directory.

```bash
.venv/bin/cropcare expand-diseases --manifest artifacts/field-training.csv \
    --protected-manifest artifacts/plantwild-evaluation.csv \
    --destination data/field --output artifacts/disease-training.csv \
    --holdout artifacts/cds-reserved.csv
.venv/bin/cropcare data-coverage --manifest artifacts/disease-training.csv \
    --output artifacts/disease-data-coverage.json
.venv/bin/cropcare field-study --manifest artifacts/disease-training.csv \
    --initialization artifacts/representation-dinov2-b6de09f4f9-458a13.pt \
    --external-manifest artifacts/plantwild-evaluation.csv \
    --reserved-manifest artifacts/cds-reserved.csv \
    --regression-bundles artifacts/representation-fusion-b6de09f4f9-85bc3c.pt \
    --output artifacts/adaptation-study --epochs 3 --batch-size 8 --seeds 42 43 44
```

`expand-diseases` imports the publisher's CD&S original northern leaf blight and
gray leaf spot photographs. It excludes northern leaf spot, which is a different
disease, and all synthetic-background folders. The current accessible inventory
has 497 northern leaf blight and 523 gray leaf spot images. The paper reports
511 and 524. The saved inventory identifies every accessible file version and
its SHA256. OSF did not return a dataset license declaration. Do not infer
redistribution rights from public download access.

The importer reserves the publisher's test images before adding training data.
A duplicate component that touches the reserved cohort cannot enter training.
Existing manifest rows and splits remain unchanged. This cohort contains two
maize diseases, with no healthy or unknown-condition examples. Its photographs
come from the same collection as the new training data. It does not establish
performance on new farms or in northern India.

The study screens each configuration with one seed, one epoch, and at most
100 training groups per class. It then compares the strongest adapted
configuration against its matching frozen baseline with up to 500 groups per
class and the requested confirmation seeds. Configuration selection uses mean
confirmation validation scores. The first predefined seed supplies the adapted
bundle. If its configuration does not beat the frozen baseline, the study retains
the baseline. Export verification must pass before either test cohort is opened.
`field-study.json` records the current stage and final selection. Rerunning the
same command reuses completed experiments and resumes interrupted epochs.
Each experiment directory also has `progress.json` with the process ID, update
time, current seed, epoch, batch, and stage. Check that process ID is still alive
before treating a saved stage as active training. An interruption before the
first completed epoch restarts that epoch and reuses its initialization features.

The lower-level `adaptation-suite` command runs the complete matrix at a common
training budget and repeats every adapted configuration across its supplied seeds.

The adaptation suite compares frozen linear heads with partial DINO fine-tuning
at 224 and 336 pixels, then compares a full-image-plus-leaf-candidate view.
Lighting, blur, resolution, JPEG compression, and their moderate combination are
separate experiments on the validation-winning adapted configuration. Each
adapted configuration uses the requested seeds. Mean validation macro F1 across
PlantVillage and pooled field validation selects the configuration. The first
predefined seed supplies the selected bundle. Test scores never select it.

The leaf candidate uses a green connected component with a wide margin. It
falls back to the full photograph when it cannot find a component. This is a
foreground heuristic for comparison, not a trained leaf detector. The combined
view retains the full photograph because brown lesions or clutter can make this
heuristic crop the wrong region. No test annotations provide prediction crops.

Each adaptation starts by fitting its linear head on the selected training
groups. It then unfreezes only the final two transformer blocks and final layer
normalization. The encoder learning rate is 0.00001; the head rate is 0.0001.
Training retains class and source loss weights. Gradient accumulation and CUDA
mixed precision limit memory use. Epoch zero is eligible for selection, so a
fine-tuning run can retain its frozen baseline when every later epoch is worse.
Validation and test images receive no random augmentation.

For one experiment, or to test 448 pixels explicitly:

```bash
.venv/bin/cropcare adapt-dino --manifest artifacts/disease-training.csv \
    --initialization artifacts/representation-dinov2-b6de09f4f9-458a13.pt \
    --output artifacts/adaptation --blocks 2 --resolution 448 \
    --views full --profile moderate --seed 42 --epochs 3 \
    --batch-size 4 --accumulation 8
```

Set `--blocks 0 --profile none` for the matching frozen baseline. Saved schema 4
bundles record resolution, view selection, and the leaf-crop recipe. Inference
loads them offline with the same preprocessing. Existing schemas still load.
Frozen initialization features are cached by manifest, initialization checksum,
preprocessing, and selected row indices. Completed runs are reused. An interrupted
run resumes from its latest complete epoch with optimizer and scaler state.
Changing any recorded training option creates a different experiment.

The training command caches validation predictions only. Test rows contain NaN,
and evaluation rejects missing predictions. After choosing a configuration,
freeze its bundle and run `evaluate-external` separately on PlantWild and
`cds-reserved.csv`. PlantWild remains a previously inspected regression benchmark.
The reserved CD&S cohort is additional collection-specific evidence. Neither
replaces a northern India field trial. Grouped evaluation now includes every
class's recall, confidence intervals, and accuracy versus accepted-image coverage.
Healthy and diseased field validation results are also reported separately.

Two field-training gaps still require verified sources: tomato target spot and
healthy bell pepper. Tomato spider-mite damage has very few field groups.
The candidate tomato dataset `10.17632/bpfd9cns5g.2` needs a verified numeric
annotation-label mapping. The candidate pepper dataset `10.17632/w9drvtxg9g.1`
contains laboratory photographs in its inspected sample and lacks documented
field-capture provenance. Eleven of twelve inspected sample images overlap our
existing data under the duplicate audit. They are not silently treated as new field data.


## Completed adaptation study and collection-transfer checks

The run in `artifacts/adaptation-pilot/field-study.json` completed all ten pilot
configurations and three confirmation seeds. The selected first-seed model is
`adapt-dino-9c84e9d6d28c.pt` in that directory's `confirmation` folder. Every
confirmation seed completed three epochs. Their selected field-validation macro
F1 scores are 0.7348, 0.7383, and 0.7210. The selection score stored in the study
is the mean of PlantVillage and field macro F1, not field accuracy.

| Model | PlantWild accuracy, one image per group | PlantWild macro F1 | CD&S reserved-cohort accuracy |
| --- | ---: | ---: | ---: |
| Previous fusion | 56.48% | 0.5412 | Not evaluated |
| Matching frozen DINO, 336 pixels and both views | 54.78% | 0.5446 | 95.87% |
| Selected adapted DINO | 59.67% | 0.5937 | 96.46% |

PlantWild contains 1,411 distinct groups. Against previous fusion, the selected
model gains 3.19 percentage points of accuracy. Its paired bootstrap 95% interval
is 0.64 to 5.53 points. Against matching frozen DINO it gains 4.89 points, with
an interval of 2.98 to 6.73 points. These intervals describe this web-image cohort.
They do not establish northern India field reliability. The 509-group CD&S
cohort covers two maize diseases from the same collection as the new training
data. Its high accuracy is not a four-crop deployment score. Both evaluation
cohorts have now been inspected and remain regression evidence for future work.

The selected model still abstains on every input under its saved acceptance
policy. At a diagnostic softmax cutoff of 0.99, PlantWild accepted accuracy is
only 84.04% with 33.31% coverage. That cutoff is not the saved prediction policy,
and the scores are not calibrated disease probabilities. Field macro F1 remains
below the compression gate. Mobile, cloud deployment, and compression remain
pending improvements in field reliability.

`followup-summary.json` records model and cohort hashes and the paired comparison.
`selected-validation-errors.json` ranks missing field coverage and measured
validation errors. Potato early blight and tomato bacterial spot have poor
validation recall. Tomato target spot and healthy bell pepper have no field
training examples, and spider-mite damage has only two field training groups.

The next implemented check withholds each field collection from fitting a head
on the original frozen DINO features. It uses a fixed C of 10 and the same
validation photographs for the source-inclusive control and source-withheld head.
It excludes every touching duplicate group across sources and never fits or
scores official test rows. This is a development diagnostic for the frozen
baseline, not an evaluation of a teacher already adapted on the withheld source.

```bash
.venv/bin/cropcare source-generalization --manifest artifacts/disease-training.csv \
    --features artifacts/dinov2-f7cb4bd6aed0-ad8a9ed3.npy \
    --output artifacts/adaptation-pilot/source-generalization.json
```

| Validation collection | Source-inclusive control accuracy | Source-withheld accuracy |
| --- | ---: | ---: |
| CD&S maize | 92.63% | 37.89% |
| Bangladesh maize | 91.79% | 22.49% |
| Indonesia healthy potato | 100.00% | 46.81% |
| Bangladesh healthy tomato | 95.00% | 0.00% |
| PlantDoc | 59.38% | 22.40% |

These results support collecting more independent examples for the same
conditions. They do not isolate background, geography, phenotype, or acquisition
session as the cause of the transfer gap.

## Audit additional tomato originals

The published [Pakistan tomato dataset](https://data.mendeley.com/datasets/3mbnb82mxd/2)
contains 830 raw images and 7,200 augmented copies. Its augmented train, validation,
and test folders are excluded. The archive SHA256 is
`2a2b36a8f972337f6d0e95e436835e55ffee5291fa07277157b40f0441f42f50`.
The raw-image audit excludes 300 overlaps with existing or protected data and six
images in conflicting-label components. The remaining 524 images form 517 groups.
They are mixed-provenance development data. Reuse of older photographs means the
publisher's geographic originality claim is unverified. They are not an
independent Pakistan field trial.

```bash
.venv/bin/cropcare expand-tomato-originals --manifest artifacts/disease-training.csv \
    --protected-manifest artifacts/plantwild-evaluation.csv \
    --reserved-manifest artifacts/cds-reserved.csv --destination data/field \
    --output artifacts/tomato-training.csv
.venv/bin/cropcare reference-validation --manifest artifacts/tomato-training.csv \
    --bundle artifacts/adaptation-pilot/confirmation/adapt-dino-9c84e9d6d28c.pt \
    --output artifacts
```

The new manifest preserves all parent rows and protects both evaluation cohorts.
It adds 431 training images in 424 groups and 93 validation groups. Exact mappings
cover early blight, late blight, leaf mold, Septoria, yellow leaf curl virus, and
healthy tomato. It does not fill the target-spot or healthy-pepper gaps.
`reference-validation` now supports the adapted parent model. It reuses 2,165
existing validation predictions and infers only 93 new groups. Training and test
predictions remain untouched. Parent weights score 49.46% accuracy on these new
validation groups, which is additional development evidence rather than a new
protected test result.

A second candidate, `10.17632/93h9p62kg4.1`, has no overlap in the ten inspected
samples, but those samples show detached leaves on white backgrounds. It has not
been added as additional natural-scene field training. The source sample audit
and contact sheet remain in the workspace scratch directory.

### First matched tomato-data pilot

The first experiment changes the development training data while retaining the
same pretrained DINO encoder, 224-pixel full-image processing, 500-group class
cap, and head regularization search. Both searches selected C=100. This is a
frozen-encoder screening experiment, not a replacement for the adapted teacher.

| Identical validation cohort | Before additional tomato data | After additional tomato data |
| --- | ---: | ---: |
| New mixed-provenance tomato, 93 groups | 44.09% | 79.57% |
| Original field, 743 groups | 84.52% | 83.58% |
| Original PlantDoc subset, 192 groups | 57.81% | 55.21% |
| PlantVillage, 1,422 groups | 95.71% | 94.66% |

On the new tomato cohort the paired change is +35.48 percentage points, with a
95% bootstrap interval of +25.81 to +46.24 points. On the original field cohort
it is -0.94 points, with an interval of -2.29 to +0.40 points. Original field macro
F1 declines from 0.7033 to 0.6757. Tomato bacterial-spot recall declines from
34.78% to 13.04%, although this additional dataset has no bacterial-spot class.
These are development comparisons after head selection, not unbiased test gains.

The candidate remains experimental and both heads retain threshold 1.01. The
next controlled experiment should vary source sampling or weights, review the
bacterial-spot and leaf-mold confusions, and preserve performance on the original
validation groups. Do not launch full adaptation or promote this candidate solely
because it recognizes its additional source better. The protected cohorts were
not used to choose these heads and were not reevaluated for this pilot.

`artifacts/tomato-pilot/data-ablation.json` records matching-cohort metrics,
per-class recalls, model hashes, and paired intervals. Reproduce that comparison
from the repository root using
`PYTHONPATH=cropcare/src cropcare/.venv/bin/python scratch/cropcare/compare_tomato_data.py`. The candidate export check passes on 39 real validation
images, with maximum probability difference 0.00000814. Both original protected
manifest hashes remain unchanged and the added groups have no detected overlap
with either cohort. Duplicate screening cannot prove capture independence.

### Selected teacher disease recall on PlantWild regression

These are distinct-group results from the inspected web-image benchmark. No
healthy classes occur in this cohort. The selected teacher has 99.18% healthy
and 80.36% diseased accuracy on development field validation, which is a separate
protocol. Across confirmation seeds, diseased validation accuracy ranges from
79.76% to 80.96%.

| Disease label | Groups | Recall |
| --- | ---: | ---: |
| Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot | 95 | 92.63% |
| Corn_(maize)___Common_rust_ | 156 | 83.97% |
| Corn_(maize)___Northern_Leaf_Blight | 126 | 36.51% |
| Pepper,_bell___Bacterial_spot | 57 | 92.98% |
| Potato___Early_blight | 103 | 55.34% |
| Potato___Late_blight | 99 | 88.89% |
| Tomato___Bacterial_spot | 100 | 42.00% |
| Tomato___Early_blight | 150 | 36.67% |
| Tomato___Late_blight | 149 | 29.53% |
| Tomato___Leaf_Mold | 148 | 76.35% |
| Tomato___Septoria_leaf_spot | 95 | 37.89% |
| Tomato___Tomato_Yellow_Leaf_Curl_Virus | 77 | 87.01% |
| Tomato___Tomato_mosaic_virus | 56 | 39.29% |

Tomato target spot, spider-mite damage, and all healthy classes lack evidence
in this regression cohort. The 96.46% CD&S result has a paired gain of only
0.59 points over matching frozen DINO, with a 95% interval of -0.59 to +1.77
points. It does not establish improvement on new farms.

## Fixed-parent data-balancing study

Use `balance-study` to test additional tomato data without replacing existing
training examples. The parent manifest must be an exact prefix of the expanded
manifest, and the encoder bundle must belong to that parent manifest. This
study freezes the encoder. It does not repeat partial fine-tuning.

The current comparison retains 6,966 parent training groups, adds 424 training
groups, and evaluates the same 2,258 validation groups for every candidate.
The original class and source weights remain unchanged. For each represented
class, the added examples share 0, 0.1, 0.25, 0.5, or 1 times that class's original
training weight. Zero is the matched control. Choose C from 1, 10, and 100 using
only the control's original validation cohorts, then retain that C throughout
the additional-data comparison.

```bash
.venv/bin/cropcare balance-study --manifest artifacts/tomato-training.csv \
    --parent-manifest artifacts/disease-training.csv \
    --bundle artifacts/adaptation-pilot/confirmation/adapt-dino-9c84e9d6d28c.pt \
    --output artifacts/balance-pilot/adapted
.venv/bin/cropcare balance-study --manifest artifacts/tomato-training.csv \
    --parent-manifest artifacts/disease-training.csv \
    --bundle artifacts/tomato-pilot/adapt-dino-6635979e1584.pt \
    --output artifacts/balance-pilot/pretrained
```

The second command uses the original pretrained encoder through its saved
parent-data control bundle. Its head is refitted under the same protocol.
Separate results answer whether the additional collection helps either fixed
representation. Neither experiment establishes generalization to new farms.

Candidates must pass checks against both the matched zero-weight control and
the saved parent model on identical original validation photographs. The declared
research tolerances are 0.01 absolute macro F1 on original field, diseased-only,
and PlantVillage cohorts, 0.03 on each original field source, and 0.05 absolute
recall for original field classes with at least ten validation groups. Classes
below that support remain uncertain. Passing these checks does not meet the
existing 0.85 field macro F1 compression target or establish deployment readiness.

The protocol and selected indices are saved before feature extraction. Features
are bound to the encoder bundle hash, preprocessing, and manifest hash. Extraction
resumes only missing development rows. Official test and quarantined photographs
are not encoded by this command, and their saved prediction rows remain NaN.
A changed protocol requires a separate output directory. Re-running the same
command reuses completed feature rows and deterministically refits the heads.

`balance-study.json` reports original and additional cohorts separately, healthy
and diseased class recalls through cohort metrics, paired accuracy intervals,
and all rejected checks. Conditional validation intervals do not account for
model selection and must not be presented as independent test intervals.
`review/index.html` displays up to 36 validation mistakes with their nearest
training examples. `review/cases.csv` and `cases.json` contain paths, labels, and
review status. Similarity does not prove an incorrect label. No label, split,
parent model, threshold, or protected evaluation cohort is changed by this study.

Use `--features <fixed-features-...npy>` to reuse a completed cache in a separate
weight-grid output directory. The command verifies the exact encoder hash,
manifest, preprocessing, selected indices, and feature completeness before reuse.
It refuses a cache from a different encoder or sample selection. Review statuses
and notes edited in `review/cases.csv` survive regeneration for retained groups.
The internal visual observations in `artifacts/balance-pilot/curation-observations.json`
flag possible annotation inconsistencies and a captioned web image. They are not
verified diagnoses, and no training label was changed.

After the original pretrained-encoder grid rejected every nonzero weight, a
second development grid tested weights 0.01, 0.025, 0.05, and 0.075. It reused the
same complete features and control. This is adaptive validation tuning, not a new
independent experiment cohort. Both the original and follow-up grids remain in
separate directories under `artifacts/balance-pilot`.

### Completed balancing results

All three development grids completed. No nonzero candidate passed the declared
regression checks, and the selected teacher remains unchanged.

| Encoder and head | New-data weight | Original field macro F1 | Additional tomato accuracy | Eligible |
| --- | ---: | ---: | ---: | --- |
| Original encoder, matched control | 0 | 0.7041 | 43.01% | Control |
| Original encoder, smaller-weight follow-up | 0.05 | 0.7043 | 69.89% | No |
| Adapted encoder, refitted control head | 0 | 0.7217 | 52.69% | Control |
| Adapted encoder, refitted head | 0.25 | 0.7143 | 81.72% | No |

At weight 0.05, the original encoder preserves pooled field macro F1 but tomato
bacterial-spot recall falls from 34.78% to 26.09%. The adapted control's macro F1
is already below the saved teacher's 0.7348, so a better result on the additional
source is insufficient to replace that teacher. Original per-source and per-class
results and the reasons for rejection remain in each `balance-study.json`.

These results establish that the tested fixed-feature head recipes do not yet
safely incorporate the additional source. They do not establish that the source
is unusable or that label errors caused the regressions. The subsequent class-mass
and retained-head comparisons are recorded below. Review the flagged source labels
before further data changes. Do not infer improvement
from fitting a new head alone. These checks apply to `balance-study`; historical
adaptation experiments retain their original selection protocol and identity.

Run the saved verification from the repository root:

```bash
PYTHONPATH=cropcare/src cropcare/.venv/bin/python scratch/cropcare/verify_balance_study.py
```

It checks parent-row preservation, fixed parent weights, saved selection checks,
review-image isolation, missing test features and predictions, the unchanged
teacher hash, and both unchanged protected-cohort hashes. Results are saved in
`artifacts/balance-pilot/verification.json`. This work adds no new verified field
examples for healthy bell pepper or target spot. Spider-mite field coverage
remains two training groups and no validation groups.

## Retain the classifier while adapting to additional data

The class-mass comparison adds `--weight-mode class_mass` to `balance-study`.
Every class retains its original total training weight. For a class represented
in the additional collection, the original groups share `1 / (1 + alpha)` of
that weight and the additional groups share `alpha / (1 + alpha)`. Original
source proportions are retained within the old share. Existing additive studies
keep their original defaults and experiment identities. Both encoder comparisons
at weights 0.1, 0.25, 0.5, and 1 rejected all candidates under the original checks.
Their reports are in `artifacts/class-mass-pilot`.

`adapt-dino --head-initialization retain` starts from the complete saved teacher,
including its classifier. Matching parent data and preprocessing are required.
Before optimization, the command compares all original validation predictions
against the saved teacher cache and rejects differences above 0.0001. An optional
`--parent-manifest` fixes the original training sample and applies class-mass
weights to the additions. `--features` reuses a verified complete encoder cache,
including a verified superset when the pilot uses fewer training groups.

With `--blocks 0`, retained-classifier training optimizes the classifier directly
on cached descriptors. With `--blocks 1`, it also updates the final transformer
block and final layer normalization using images. Existing `--head-initialization
linear` experiments retain their original linear-head fitting behavior.

`--teacher-penalty 0.5 --temperature 2` adds temperature-scaled KL agreement on
original training rows. Ground-truth cross-entropy remains active on every
training row. New rows receive no teacher-agreement penalty. During image
training, the frozen teacher evaluates the same augmented old-image tensors as
the student. During cached-descriptor training, original teacher logits are held
fixed. This regularizes the same architecture and does not compress the model.

```bash
.venv/bin/cropcare adapt-dino --manifest artifacts/tomato-training.csv \
    --parent-manifest artifacts/disease-training.csv \
    --initialization artifacts/adaptation-pilot/confirmation/adapt-dino-9c84e9d6d28c.pt \
    --output artifacts/retention-pilot/head-kd --head-initialization retain \
    --blocks 0 --resolution 336 --views full_leaf --profile none \
    --new-data-weight 0.25 --teacher-penalty 0.5 --temperature 2 \
    --features artifacts/balance-pilot/adapted/fixed-features-03546b691515a380.npy \
    --epochs 5 --batch-size 128 --accumulation 1 --max-per-class 500
```

Retained training applies the parent-cohort checks at each epoch before selecting
a replacement checkpoint. Epoch zero remains available if every update fails.
Among eligible epochs, selection averages original diseased-field and additional
collection macro F1. Every epoch's metrics and rejection reasons remain in the
bundle history, including rejected epochs. Resume files preserve model, optimizer,
scaler, selected checkpoint, and history at completed epoch boundaries. All new
training and selection parameters contribute to experiment identity.

The five-epoch head-only controls completed with and without teacher agreement,
and with original training data only. Initialization matched 2,165 original
validation groups within 0.0000015. All three selected epoch two. Original field
macro F1 was 0.7422, versus the teacher's 0.7348. Additional tomato accuracy was
50.54% for both mixed-data objectives and 49.46% for the old-only control. This
is one additional correct photograph out of 93. It does not establish a useful
improvement from additional data or teacher agreement. All three exports passed
on 39 real validation images with maximum probability differences below 0.000005.
These results remain development evidence, not a deployment claim.

The completed fixed pilot compared one-block training with ordinary supervised replay,
replay plus teacher agreement, and an original-data-only control. It used seed
42, two epochs, 100 parent groups per class, all additional training groups,
336-pixel full and leaf views, resolution augmentation, batch size four, and
accumulation eight. The supervisor is
`../scratch/cropcare/run_retention_pilots.py` relative to this directory. Run it
from the repository root with the project Python and `PYTHONPATH=cropcare/src`.
It serializes GPU runs, rejects simultaneous supervisors with a file lock,
reuses completed runs, verifies real-image exports, and checks unchanged parent
and protected-cohort hashes. `artifacts/retention-pilot/campaign.json` records
child PIDs, commands, results, and pinned inputs. Changing campaign inputs or
trainer code requires an explicit new study. This pilot does not use protected
cohorts for fitting or selection and does not promote a model automatically.

## Audit of the completed retained-classifier pilots

All three one-block pilots completed both epochs and passed export verification.
Every selected checkpoint is epoch zero, with weights exactly equal to the
original teacher. None of the trained epochs passed the parent-disease checks.
The apparent additional-tomato gains below belong to rejected final checkpoints.
They are development diagnostics and are not deployed results.

| Checkpoint | Original field macro F1 | Additional tomato accuracy |
| --- | ---: | ---: |
| Original teacher and selected fallbacks | 0.7348 | 49.46% |
| Rejected supervised replay, epoch two | 0.7139 | 69.89% |
| Rejected replay with teacher agreement, epoch two | 0.7148 | 69.89% |
| Rejected old-data-only control, epoch two | 0.7072 | 60.22% |

The old-only control also regresses, so the additional source is not the only
variable requiring investigation. The replay pilot includes 1,900 of the
teacher's 6,966 original training groups, about 27%. It retains 50 of 70 PlantDoc
potato-late-blight groups, 50 of 74 tomato-bacterial-spot groups, and 50 of 69
leaf-mold groups. This reduces example diversity even when class totals are
balanced. Mixed-data pilots also perform 146 optimizer updates versus 120 in
the old-only control. Matching epochs did not match the update budget.

`audit-retention` loads each actual final resume snapshot and evaluates only its
validation photographs. It compares selected and rejected snapshots with the
original teacher and the matched old-only control, reports paired accuracy and
macro F1 intervals, and generates regression galleries with training-only
neighbors. Rejected snapshots are never substituted for selected bundles.

```bash
.venv/bin/cropcare audit-retention --manifest artifacts/tomato-training.csv \
    --campaign artifacts/retention-pilot/campaign.json \
    --output artifacts/retention-pilot/checkpoint-audit
```

Audit inputs are frozen by file hash. Completed prediction caches can be reused
only for those same checkpoints. Training, test, and quarantined prediction rows
remain NaN. The command checks initialization and saved export results and
preserves teacher, checkpoint, and protected-cohort hashes. A fresh 39-image
export check of one fallback also passes with maximum probability difference
0.00000370. All three fallback models have identical teacher parameters.

Epoch-one per-image predictions were not saved by the original trainer. Its
aggregate history includes recalls and confusion matrices, but exact paired
per-photo comparisons cannot be reconstructed from those aggregates. The audit
therefore reports exact paired comparisons for the selected and actual final
epoch-two snapshots. Conditional bootstrap intervals exclude selection and
regional sampling uncertainty. Some recall checks involve only 12 to 23 groups,
so point-metric rejection is not proof of a population-level loss.

`artifacts/retention-pilot/replay-coverage.json` records replay coverage by class
and source. `training-review.csv` queues 292 disagreements among 2,373 scored
field-training groups. Of those disagreements, 258 are in the new collection
that the teacher has never trained on. These are review cues, not 292 verified
annotation errors. `training-review.png` displays a diverse 24-case sample, and
`training-review-observations.json` records visual observations separately from
the regenerated queue. No labels or data partitions were changed.

Reproduce that training-only review from the repository root with
`PYTHONPATH=cropcare/src cropcare/.venv/bin/python scratch/cropcare/review_retention_replay.py`.
The next training comparison should control replay diversity and optimizer-update
budget separately, after reviewing the uncertain source labels and target-leaf
ambiguity. Another broad hyperparameter sweep or three-seed confirmation of
these rejected updates is not supported by the current results. Verified field
coverage for healthy bell pepper and target spot, and sufficient spider-mite
examples, remain missing.

The completed audit confirms that rejected mixed-data final snapshots improve
additional-collection accuracy by 9.68 percentage points over the rejected
old-only final snapshot. The conditional paired 95% interval is +2.15 to +18.28
points. Their macro F1 change intervals on that collection include zero. On
original field validation, final macro F1 changes relative to the teacher are
-0.0208 for ordinary replay and -0.0200 with teacher agreement; both conditional
intervals also include zero. Acceptance failures remain observed practical
regressions, not proof of population-level loss or of label noise.

Ordinary replay's final healthy accuracy is 98.77% and diseased accuracy 79.96%,
versus 99.18% and 80.36% for the original teacher. Teacher agreement scores 98.77%
and 80.16%. For both mixed-data final snapshots, potato-late-blight recall drops
from 78.95% to 68.42% across 19 groups and tomato-early-blight recall from 50.00%
to 33.33% across 12 groups. Septoria improves with teacher agreement, while
bacterial spot worsens. Every class's recall, support, and confusion matrix is
in `checkpoint-audit/audit.json`; zero-support classes remain unevaluated.

All final diagnostic predictions match their recorded training histories. The
saved teacher, selected fallbacks, latest snapshots, and protected data retain
their frozen hashes. `checkpoint-audit/verification.json` records these checks.
Reproduce them from the repository root with
`PYTHONPATH=cropcare/src cropcare/.venv/bin/python scratch/cropcare/verify_retention_audit.py`.
The expanded test suite passes 61 tests, including rejected-checkpoint loading,
cache reuse, active-campaign refusal, paired F1 checks, and protected prediction
isolation. No training run or diagnostic inference remains pending after this audit.

## Compare replay coverage at a fixed optimizer-update budget

`adapt-dino --max-updates 240 --eval-every 60` retains the selected classifier and
uses 240 optimizer updates with a full effective batch at each update. The
existing epoch-based recipes keep their previous defaults and identities.
The new recipe is `retained-fixed-update-replay-v2`. Its `epoch` and `best_epoch`
fields count evaluation checkpoints; `optimizer_updates` and `best_update`
record optimization progress directly.

Each replay cycle visits every group in the chosen training pool once in a seeded
shuffle. Cycles continue across evaluation boundaries and resumes. Augmentation
uses the group and its replay cycle, so restarting a completed checkpoint does
not change the next examples. Class-mass weights have mean one to keep the average
loss scale comparable between pool sizes. Nonfinite gradients stop the run rather
than silently counting a skipped optimizer update. The initial AMP scale of 1024
is pinned in the recipe. The first attempt with the default scale overflowed
before its first update; its failed record remains in `artifacts/fixed-replay`.

The local campaign in `artifacts/fixed-replay-scaled` compares 1,900-group replay
against all 6,966 original teacher-training groups. It runs both original-data
controls first. If complete replay has no nonzero checkpoint that passes the
existing parent checks, it repeats both controls at one tenth of the learning
rates. Mixed-data arms run only at a rate with a stable complete-replay control.
Their additional pool has 424 groups. All arms use seed 42, one trainable block,
336-pixel full and leaf views, resolution augmentation, batch four and accumulation
eight. The 7,680 exposures allow at least one complete pass through each pool.
A nonzero checkpoint passing development checks is a pilot result, not a model
promotion or confirmation across seeds.

From the repository root, inspect or run the serialized supervisor:

```bash
cropcare/.venv/bin/python scratch/cropcare/run_fixed_replay.py --dry-run
PYTHONPATH=cropcare/src cropcare/.venv/bin/python scratch/cropcare/run_fixed_replay.py
```

`campaign.json` pins code, inputs, protected manifests and child processes. Preserve
healthy workers. Each arm writes `progress.json`, `replay-pool.json`, cumulative
`replay-coverage.json`, and weights plus validation-only predictions at updates
0, 60, 120, 180 and 240. Other prediction rows remain NaN. Resume snapshots retain
optimizer and scaler state. Completed arms receive export verification and a
`checkpoint-report.json` with per-disease metrics, healthy/diseased results and
paired changes against the teacher. Mixed arms also compare against their
matching old-only arm at the same update. Reports verify actual final weights on
real images, including rejected checkpoints. Protected cohorts remain outside
training and selection. No external evaluation or promotion runs automatically.

## Audit field sources and prepare the target-leaf diagnostic

Reproduce the metadata and coverage audit from the repository root:

```bash
cropcare/.venv/bin/python scratch/cropcare/audit_field_sources.py
```

The report in `artifacts/fixed-replay-scaled/data-audit` prioritizes two missing
training classes, scarce spider-mite coverage and weak original-validation
recalls. It records missing plant/farm/session identifiers. Its nonlaboratory
counts include mixed and web sources; they do not certify original field capture.
The existing training-only disagreement queue remains a review aid. No label or
partition changed, and no candidate image was imported.

All 1,635 archive images in the currently mapped PlantWild categories are already
assigned to the protected manifest, including quarantined images. The archive
inventory contains no unused mapped training pool. FieldPlant's public v11 lists
5,156 images, 30 class names, remapped classes and a 100% training split. Reconcile
that release with the paper before importing exact disease labels or creating
our own grouped partitions. PlantSeg also needs an overlap audit because its
authors link its images to PlantWild. The candidate ledger records those limits.

The leaf diagnostic samples four field-development groups per represented class,
with source balancing and a fixed seed. The prepared 64-case page hides filenames,
class labels and model predictions. It provides no automatic target boxes.
Open `artifacts/leaf-diagnostic/annotate.html` in a browser. Mark one intended leaf,
including discolored tissue, or mark the case ambiguous or without a target.
Do not consult the private `sample.json` ledger or model predictions while
annotating. Browser storage retains edits; export the finished `annotations.json`.
Every case must have a final status before evaluation.

```bash
.venv/bin/cropcare prepare-leaf-diagnostic --manifest artifacts/tomato-training.csv \
    --bundle artifacts/adaptation-pilot/confirmation/adapt-dino-9c84e9d6d28c.pt \
    --output artifacts/leaf-diagnostic --per-class 4 --seed 2026
.venv/bin/cropcare evaluate-leaf-diagnostic --manifest artifacts/tomato-training.csv \
    --bundle artifacts/adaptation-pilot/confirmation/adapt-dino-9c84e9d6d28c.pt \
    --output artifacts/leaf-diagnostic --annotations artifacts/leaf-diagnostic/annotations.json
```

The CPU evaluator compares whole-image, green-crop, current full-plus-green,
manual target-leaf, and full-plus-manual views on the same eligible photographs.
The manual crop retains a fixed 10% margin. Reports include exclusion counts,
class support, paired uncertainty and validation-only predictions. Manual boxes
are a diagnostic; their scores do not establish automatic localization quality.
A learned selector remains conditional on the diagnostic results. The matched
frozen-encoder probe below follows the completed replay controls. Mobile, AWS and
compression remain deferred.

A separate provisional visual review marked 44 of the 64 cases and excluded 20
ambiguous or unsuitable cases. `annotations-agent-visual.json` records a single
AI visual reviewer, not an independent human or plant-pathology expert. Its
provenance file freezes the boxes before diagnostic inference. One excluded
photograph contains a diagnostic caption inside the image, so hiding filenames
alone cannot guarantee blinding. No diagnosis label changed.

| View on the same 44 eligible development cases | Correct | Accuracy | Macro F1 |
| --- | ---: | ---: | ---: |
| Current full-plus-green | 40 | 90.91% | 0.8681 |
| Whole photograph | 40 | 90.91% | 0.8681 |
| Green crop | 40 | 90.91% | 0.8681 |
| Provisional manual crop | 37 | 84.09% | 0.7631 |
| Full-plus-manual crop | 39 | 88.64% | 0.8415 |

These selected, target-identifiable cases represent 15 conditions and exclude the
hardest ambiguous scenes. They do not update the model's field benchmark scores.
No manual-view variant corrected a baseline mistake. Conditional paired intervals
include zero. The result supports retaining the current views for the next
comparison; it does not rule out jointly trained localization or a different
capture protocol. An independent blinded reviewer must verify the annotations
before treating this diagnostic as evidence for an architectural decision.

Run `cropcare/.venv/bin/python scratch/cropcare/verify_fixed_replay.py` from the
repository root to verify available replay snapshots, actual worker identity,
protected hashes, training-only replay and isolated prediction arrays. The current
leaf baseline matches the teacher's saved initialization predictions within
0.00000591. Verification writes
`artifacts/fixed-replay-scaled/implementation-verification.json`. The full test
suite passed 68 tests at that stage; its saved output is
`../scratch/cropcare/fixed-replay-tests.log`.

### Compare selected crops and prompted masks

`evaluate-leaf-selection` reuses the frozen 64-photo sample and its provisional
boxes. It compares the whole image, the current full-plus-green views, the selected
crop, the masked crop, full-plus-selected views, and full-plus-masked views.
Both selected crops retain the same 10% margin. Masked pixels use the classifier's
preprocessing mean color. The classifier and its acceptance threshold stay fixed.

The segmenter is [SlimSAM](https://huggingface.co/Zigeng/SlimSAM-uniform-77),
pinned to revision `79c09c1ce6b4ae51f00634ed171d9b8e888f6911`. It accepts the
existing box as a prompt through the installed Transformers 4.46.3 SAM API.
This experiment does not test SAM 2, automatic target selection, or farmer taps.
The [Leaf Only SAM study](https://arxiv.org/abs/2305.09418) motivates checking
segmentation quality rather than assuming that a general segmenter preserves
the intended leaf. Its segmentation results do not establish classification gains.

Run the comparison from the `cropcare` directory:

```sh
.venv/bin/cropcare evaluate-leaf-selection --manifest artifacts/tomato-training.csv \
    --bundle artifacts/adaptation-pilot/confirmation/adapt-dino-9c84e9d6d28c.pt \
    --study artifacts/leaf-diagnostic \
    --annotations artifacts/leaf-diagnostic/annotations-agent-visual.json \
    --output artifacts/leaf-selection
```

The default model cache is in `../scratch/cropcare/leaf-selection/models`.
CPU inference uses two threads. The command saves its protocol before inference
and refuses a changed recipe in the same output directory. A completed rerun
checks saved artifact hashes without repeating inference. An interrupted run
restarts the sample because partial probability arrays are not persisted.

`artifacts/leaf-selection/results.json` reports the 44 boxed cases separately
from all 64 sampled photographs. For ranking comparisons, unresolved targets
use the whole-image prediction and empty masks use the selected crop. The separate
selection-workflow report counts unresolved targets and empty masks as unsolved.
These are research rankings. The unchanged threshold of 1.01 accepts no diagnoses.
Training, protected-test, and unsampled prediction rows remain NaN.

`artifacts/leaf-selection/review/index.html` shows the target box, predicted mask,
crop, and masked crop without class labels or classifier predictions. A copy of
`review/annotations-template.json` can record an independent review of the intended
leaf, preserved symptoms, and merged leaves. A nonempty mask or a high predicted
mask score does not establish any of those facts. Existing image labels have not
been independently verified as diagnoses of each selected leaf.

The October 27 run completed all 64 photographs. SlimSAM generated a nonempty
mask for each of the 44 boxed cases. The other 20 cases remained unresolved.
No crop or mask variant corrected a whole-image baseline error.

| View | Correct on 44 boxed cases | Accuracy | Macro F1 | Correct on all 64 with declared fallbacks |
| --- | ---: | ---: | ---: | ---: |
| Whole image | 40 | 90.91% | 0.8681 | 53 |
| Current full-plus-green | 40 | 90.91% | 0.8681 | 53 |
| Selected crop | 37 | 84.09% | 0.7631 | 50 |
| Selected masked crop | 22 | 50.00% | 0.3930 | 35 |
| Full-plus-selected crop | 39 | 88.64% | 0.8415 | 52 |
| Full-plus-masked crop | 35 | 79.55% | 0.6744 | 48 |

Masking introduced 18 errors relative to the whole image on the boxed cases.
The paired accuracy change is -40.91 percentage points, with a conditional 95%
bootstrap interval of -54.55 to -25.00 points. Full-plus-masked processing
introduced five errors, with a change of -11.36 points and an interval of
-22.73 to -2.27 points. These intervals describe this inspected development
sample, not new farms or the uncertainty in leaf-level diagnosis labels.

| Crop | Sampled photos | Boxed photos | Whole-image correct on boxed photos | Selected-crop correct | Masked-crop correct | Full-plus-masked correct |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Maize | 16 | 16 | 16 | 16 | 11 | 16 |
| Bell pepper | 4 | 2 | 2 | 2 | 2 | 2 |
| Potato | 12 | 7 | 6 | 5 | 3 | 5 |
| Tomato | 32 | 19 | 16 | 14 | 6 | 12 |

Only three boxed targets occupy at most 35% of their photo area. Whole-image,
selected-crop, masked-crop, and full-plus-masked processing score 3/3, 2/3, 1/3,
and 2/3 respectively. This sample is too small to settle the small-target question.
Requiring a resolved target instead of using fallback leaves 20/64 cases unsolved.
The masked-only workflow then has 22 correct research rankings out of all 64.

A single AI visual screen of all 44 previews records illustrative issues in
`artifacts/leaf-selection/provisional-mask-observations.json`. Masks exclude
prominent brown tissue in cases 024, 050, and 053, and remove strips along some
central veins. Other previews retain background fragments or adjacent foliage.
These observations were recorded before reading the per-case classifier outputs.
They are not independently verified mask-failure counts. The review template
remains pending. Median CPU segmentation time is 6.94 seconds per boxed photo,
with a 95th percentile of 7.14 seconds. This excludes classifier and UI latency.

The current model remains the baseline. No classifier was trained or promoted.
This run rejects adding this exact masking procedure to the frozen classifier's
default inference. It does not determine the effect of a different segmenter or
matched training. A further study needs independent leaf and symptom annotations,
more small targets and ambiguous scenes, and qualifying disjoint training data
before comparing training procedures.

From the repository root, verify the actual arrays, inputs, and fresh predictions:

```sh
PYTHONWARNINGS=ignore cropcare/.venv/bin/python scratch/cropcare/leaf-selection/verify_results.py
```

`artifacts/leaf-selection/verification.json` verifies 126 unchanged code and input
files and 96 artifact hashes. The historical whole-image, current, selected-crop,
and combined-crop probabilities match exactly. Ten fresh view predictions across
two real photographs also match exactly. The verifier checks NaN rows, all four
crop reports, the 44-case gallery, fallback behavior, and completed-cache reuse.
The full project suite passed 157 tests in
`../scratch/cropcare/leaf-selection/full-tests.log`.

### Retrain with the same leaf processing at training and evaluation

The matched training study uses 374 training targets, 122 validation targets,
and the earlier 44 photographs as a separate regression check. Training covers
all 19 classes. It contains 146 PlantDoc targets and 228 PlantVillage photographs.
The validation sample contains 46 PlantDoc targets and 76 PlantVillage photographs.
Twenty-four PlantDoc validation targets occupy at most 35% of their image area.
These are additional development examples from existing web photographs, not new
independent farm captures.

The [publisher's detection annotations](https://github.com/pratikkayal/PlantDoc-Object-Detection-Dataset)
are pinned to revision `4730a233a555b30ee98e0879c63ad25d82407455`.
The sampler matches the exact Git image bytes, image dimensions, and existing
class aliases before accepting a box. It uses only existing training and
validation rows and one target per manifest group. The former 64-case diagnostic
groups are excluded from the additional validation sample. Publisher boxes may
cover partial leaves. These checks do not independently verify leaf diagnoses,
capture identity, or the completeness of duplicate screening.

All four arms use the same source photographs and target boxes. They compare
whole images, selected crops, point-prompted raw masks, and masks with enclosed
holes filled. A positive point at the box center is a simulated selection input.
It is not an observed farmer tap and can fall outside a curled or partially
visible leaf. If the filled mask retains less than 80% of a neighborhood around
that point, both mask arms use the crop. The neighborhood radius is the larger
of two pixels and 3% of the smaller box side. This check detects some selection
errors. It cannot certify symptom preservation.

Hole filling restores original RGB pixels inside enclosed mask holes. It never
removes a pixel retained by the raw mask. It cannot restore an outer region that
the segmenter omitted. Both mask arms have the same declared crop fallback.
The processing is materialized once and used unchanged for training and scoring.
The classifier uses its original 336-pixel preprocessing and normalization.

The first preparation used boxes alone. Its census found excluded box centers
in 204/228 laboratory training masks and 71/76 laboratory validation masks.
Visual inspection showed background selection. That preparation was rejected
before starting the mask training arms. Its inputs, two completed whole-image
controls, source snapshot, and `selection-census.json` remain under
`artifacts/matched-leaf-training` and the workspace scratch directory.

The corrected preparation is in `artifacts/matched-leaf-training-v2`.
It uses 46 explicit crop fallbacks across all 540 targets. Hole filling changes
461 masks. These counts are mechanical checks, not counts of verified leaf masks.
`processing-audit.json` separates sources and roles. A fixed sample of 91 previews
has a single AI visual screen in `provisional-mask-review.json`. Source slides
and collages contain captions, so hiding metadata does not provide full blinding.
The screen flags remaining tissue loss, retained background, blurred targets,
and questionable target-label correspondence. Other masks remain unreviewed.
The independent review template stays pending.

There are two training phases. The first fits a new linear head for each arm
with fixed C=10, then fine-tunes the head and last DINO block. The second keeps
the original teacher head and fine-tunes the same parameters. Each phase uses
seeds 42 and 43, 80 optimizer updates per arm, effective batch size eight, and
identical replay orders within a seed. Learning rates are 0.001 for the head and
0.00001 for the final encoder block. Final checkpoints are reported without
validation-based early stopping or candidate promotion.

The retained-head phase is an adaptive development follow-up. It was declared
after the two whole-image head-refit controls fell from the teacher's 40/44
correct regression predictions to 28/44. It tests whether changing the head
initialization explains that loss. It reuses the same data and processing, and
therefore supplies no new independent evaluation evidence.

Both phases completed all eight runs. Counts below are correct predictions for
seeds 42 / 43. The frozen teacher has one deterministic result per arm.

| Processing | Frozen teacher, field /46 | Refit head, field /46 | Retained head, field /46 | Retained head, small targets /24 | Retained head, old regression /44 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Whole image | 26 | 26 / 25 | 26 / 24 | 12 / 13 | 38 / 38 |
| Selected crop | 23 | 24 / 23 | 22 / 22 | 9 / 9 | 36 / 36 |
| Raw mask with crop fallback | 16 | 18 / 18 | 20 / 24 | 10 / 12 | 28 / 29 |
| Filled mask with crop fallback | 17 | 20 / 19 | 22 / 22 | 10 / 11 | 30 / 28 |

The frozen whole-image teacher scored 14/24 on the small targets and 40/44 on
the regression check. The frozen raw and filled masks each scored 6/24 on the
small targets. Matching the training processing improves masked inputs in this
pilot, especially when retaining the original head. It does not establish an
advantage over whole images. Raw masks tie their matched whole-image control
for seed 43 on the 46 field cases, while introducing seven errors and correcting
seven different errors. The paired bootstrap interval for that difference is
-15.2 to +15.2 percentage points. These are development-cohort intervals, not
regional field-trial estimates.

The 76 laboratory validation cases score 74 / 73 with retained whole-image
training, 73 / 72 with crops, 61 / 63 with raw masks, and 67 / 68 with filled
masks. Full per-class, per-crop, paired-error, and uncertainty reports are in
`artifacts/matched-leaf-training-v2/results.json` and
`artifacts/matched-leaf-retained/results.json`. Neither phase supplies a
replacement model. The remaining tissue loss and label problems need correction
before a larger training study or a deployment decision.

Run the preparation and first phase from the repository root:

```sh
cropcare/.venv/bin/python -m cropcare.matched_leaf_training prepare \
    --manifest cropcare/artifacts/tomato-training.csv \
    --teacher cropcare/artifacts/adaptation-pilot/confirmation/adapt-dino-9c84e9d6d28c.pt \
    --previous cropcare/artifacts/leaf-diagnostic \
    --annotations scratch/cropcare/matched-leaf-training/train_labels.csv \
    --tree scratch/cropcare/matched-leaf-training/detection-tree.json \
    --output cropcare/artifacts/matched-leaf-training-v2
cropcare/.venv/bin/python -m cropcare.matched_leaf_training materialize \
    --output cropcare/artifacts/matched-leaf-training-v2
cropcare/.venv/bin/python -m cropcare.matched_leaf_training train \
    --output cropcare/artifacts/matched-leaf-training-v2
cropcare/.venv/bin/python -m cropcare.retained_leaf_training train \
    --data cropcare/artifacts/matched-leaf-training-v2 \
    --output cropcare/artifacts/matched-leaf-retained
```

The annotation files and publisher tree are cached in workspace scratch. Their
hashes are bound into the plan, and the CSV is checked against its Git blob.
Processed images resume by verified receipts. Training checkpoints resume every
20 updates. Completed runs verify their model and prediction hashes. Changed
protocols require separate output directories. The retained phase links to the
same immutable processing directory rather than copying it.

Build the review previews with the display helper, which fits all four complete
336-pixel images into their 236-pixel preview cells:

```sh
cropcare/.venv/bin/python scratch/cropcare/matched-leaf-training/build_review.py
cropcare/.venv/bin/python scratch/cropcare/matched-leaf-training/audit_processing.py
```

This display helper corrects preview clipping without changing any training
pixels, masks, or scores. Review pages and the pending annotation template are
in `artifacts/matched-leaf-training-v2/review`. Exported models are research
bundles tied to their processing protocol. They are not replacements for the
default raw-photo predictor. The teacher, original manifests and acceptance
policy remain unchanged, and no diagnosis is accepted.

The verifiers check all 540 image receipts, disjoint manifest groups, actual
parameter updates, unchanged frozen encoder blocks, model exports on real photos,
and fresh raw-photo segmentation for two cases. They recompute each report and
check that the teacher and protected manifests are unchanged:

```sh
cropcare/.venv/bin/python scratch/cropcare/matched-leaf-training/verify_training.py
cropcare/.venv/bin/python scratch/cropcare/matched-leaf-training/verify_retained.py
```

Each study saves its verification result in `verification.json`. The full project
test suite and these checks establish implementation behavior. They do not
establish independent symptom preservation or correct leaf-level diagnoses.

## Completed replay controls and matched frozen encoders

All four replay controls completed 240 optimizer updates. Every nonzero checkpoint
failed the existing parent checks, so the supervisor correctly skipped the mixed
arms. All four selected bundles retain the teacher's exact parameters.

| Original-data arm | Final old-field accuracy | Final old-field macro F1 | Final added-source accuracy |
| --- | ---: | ---: | ---: |
| Teacher, update zero | 86.54% | 0.7348 | 49.46% |
| Standard rate, reduced replay | 86.54% | 0.7107 | 55.91% |
| Standard rate, complete replay | 87.08% | 0.7160 | 48.39% |
| One-tenth rate, reduced replay | 86.41% | 0.7215 | 52.69% |
| One-tenth rate, complete replay | 86.94% | 0.7267 | 52.69% |

These are actual final checkpoints, including rejected weights. Tomato bacterial
spot failed its recall check at all 16 nonzero points; potato late blight failed
at 15. At update 120, the lower-rate complete control reached macro F1 0.7357,
but still failed both disease checks. Its paired macro-F1 change was +0.0009,
with a conditional 95% interval of [-0.0229, +0.0251]. None of the final-point
paired macro-F1 intervals excludes zero. Small supports make the recall checks
sensitive to individual images; rejected checks do not prove population-level
harm. They also do not justify relaxing the checks or promoting a fallback.

Run `cropcare/.venv/bin/python scratch/cropcare/analyze_fixed_replay.py` from the
repository root to regenerate `campaign-analysis.json` and `disease-recalls.csv`.
The reports retain every matched update, disease support and recall, paired
comparisons, rejection reasons, and real-image verification results.

The completed comparison freezes DINOv2-small and public DINOv2-base, using pinned
weight revisions. Both receive the same 6,966 original training groups, 336-pixel
full-plus-leaf views, normalized CLS-plus-mean-patch features, source/class weights,
and a fixed logistic head (C=10). The 424 added-source training groups are excluded
to isolate the representation change. Validation has 2,258 groups, including the
93 added-source groups. This is development evidence, without external evaluation
or automatic model promotion. A larger encoder does not guarantee improvement.

From the repository root, run or resume the same probe:

```bash
PYTHONPATH=cropcare/src cropcare/.venv/bin/python -m cropcare.cli probe-encoders \
    --manifest cropcare/artifacts/tomato-training.csv \
    --parent-manifest cropcare/artifacts/disease-training.csv \
    --teacher cropcare/artifacts/adaptation-pilot/confirmation/adapt-dino-9c84e9d6d28c.pt \
    --teacher-predictions cropcare/artifacts/fixed-replay-scaled/standard-reduced-old/checkpoints/update-000000.probabilities.npy \
    --output cropcare/artifacts/encoder-probe --batch-size 2 \
    --legacy-cache cropcare/artifacts/adaptation-pilot/confirmation/adapt-features-28bc22f9fe436a55.npz \
    --legacy-bundle cropcare/artifacts/adaptation-pilot/confirmation/adapt-dino-9b12eec0a9d8.pt \
    --protected-manifests cropcare/artifacts/plantwild-evaluation.csv cropcare/artifacts/cds-reserved.csv
```

`protocol.json` pins inputs, model revisions and relevant code. Preserve a healthy
worker; the probe lock rejects duplicates. Feature caches resume without reading
completed photos. The small arm reuses the verified frozen-parent cache and checks
real-image parity before reporting. Predictions remain NaN outside validation;
unselected feature rows remain NaN. `probe.json` includes per-disease metrics,
healthy/diseased results, paired comparisons against the teacher and matched small
encoder, acceptance checks, frozen-weight hashes, and exported-head parity. It
does not produce a deployment bundle. The full suite now passes 72 tests, including
actual tiny DINO encoders, interrupted cache recovery and protected-file isolation.
Saved output: `../scratch/cropcare/encoder-probe-tests.log`.

Run `cropcare/.venv/bin/python scratch/cropcare/verify_encoder_probe.py` from the
repository root to verify live process identity, pinned hashes, group isolation,
saved head predictions and finished-model artifacts. It writes
`artifacts/encoder-probe/verification.json` without opening protected photographs.

The fixed-C10 comparison finished with both frozen-weight checks and real-image
parity passing. Saved head reconstruction matches predictions exactly. Parent,
teacher and protected hashes remain unchanged. The verifier also writes
`artifacts/encoder-probe/disease-recalls.csv`, including zero-support conditions.

| Development cohort | Teacher accuracy / macro F1 | Frozen small accuracy / macro F1 | Frozen base accuracy / macro F1 |
| --- | ---: | ---: | ---: |
| Original field, 743 groups | 86.54% / 0.7348 | 83.85% / 0.6818 | 87.48% / 0.7496 |
| Original diseased, 499 groups | 80.36% / 0.6846 | 76.95% / 0.6262 | 81.96% / 0.7071 |
| Original healthy, 244 groups | 99.18% / 0.9958 | 97.95% / 0.9900 | 98.77% / 0.9936 |
| Added source, 93 groups | 49.46% / 0.5208 | 51.61% / 0.5614 | 54.84% / 0.5349 |

Base improves original-field macro F1 by 0.0678 over matched small, with a
conditional paired 95% interval [0.0308, 0.1089]. Against the trained teacher,
the change is +0.0148 with interval [-0.0256, 0.0617]. These adaptively inspected
development comparisons support testing the representation further. They do not
establish an independent field gain. Added-source macro F1 is lower than matched
small despite higher accuracy, and its paired intervals include zero.

Base passes the aggregate parent checks but fails potato late-blight recall:
14/19 versus the teacher's 15/19. This one-image decrease exceeds the existing
five-percentage-point tolerance. Other weak recalls remain 7/23 for tomato
bacterial spot and 8/20 for potato early blight. Both probes select threshold
1.01, so acceptance coverage is zero under the existing per-source target.
Neither is promoted or evaluated on protected cohorts.

## Select head regularization within training data

The next diagnostic varies only logistic-head regularization. It uses three
training-only folds over the same 6,966 original groups. Each source/condition cell
is spread across folds, with one representative per duplicate group. Weights are
recomputed on each fold's training rows. The existing C values 1, 10 and 100 are
ranked by mean pooled-field and PlantVillage out-of-fold macro F1. The smaller C
breaks exact ties. Both encoders follow the same rule; no added-source training
image enters this study. This controls head selection without choosing C to repair
the already inspected 19-case potato subset.

Only the selected C for each encoder receives outer validation. The reports retain
training-only candidates, all disease metrics, paired changes against the teacher,
the same encoder at fixed C10, and the matched selected-small control. Encoders
remain frozen. Selected heads receive fresh real-image CPU parity checks. The
existing rejection and acceptance rules still apply, with no automatic promotion.

```bash
PYTHONPATH=cropcare/src cropcare/.venv/bin/python -m cropcare.head_probe \
    --manifest cropcare/artifacts/tomato-training.csv \
    --parent-manifest cropcare/artifacts/disease-training.csv \
    --teacher cropcare/artifacts/adaptation-pilot/confirmation/adapt-dino-9c84e9d6d28c.pt \
    --teacher-predictions cropcare/artifacts/fixed-replay-scaled/standard-reduced-old/checkpoints/update-000000.probabilities.npy \
    --probe-directory cropcare/artifacts/encoder-probe \
    --output cropcare/artifacts/encoder-head-cv
```

The output protocol pins the source probe, code, folds and selection rule. The
worker lock prevents duplicate launches. Inner prediction caches resume completed
folds; inspect a failed or partial fold before resuming. Non-validation final
predictions remain NaN. The study does not load protected photographs or export a
deployment bundle. A deterministic head fit does not gain evidence from repeating
an identical seed; stochastic encoder tuning still requires matched controls and
three-seed confirmation before any frozen regression evaluation.

This diagnostic completed locally. Training-only selection chose C=100 for both
encoders. Small reached original-field accuracy 84.79% and macro F1 0.6892. Base
reached 87.89% and 0.7267, with added-source accuracy 58.06% and macro F1 0.5699.
Base's old-field macro-F1 change against the teacher was -0.0081, with conditional
paired 95% interval [-0.0575, 0.0472]. It failed potato late-blight and tomato yellow
leaf-curl recall checks. Its higher accuracy did not establish better disease
classification. Both heads still require complete abstention under the existing
acceptance target. The teacher remains unchanged.

Run `cropcare/.venv/bin/python scratch/cropcare/verify_head_probe.py` from the
repository root. The verifier recomputes training-only C selection from all saved
out-of-fold predictions, checks final head reconstruction and NaN isolation, and
confirms input hashes. Both selected heads passed fresh 25-image CPU parity,
within 0.00000752. `artifacts/encoder-head-cv/verification.json` records the checks;
`training-confusions.csv` compares laboratory and field training folds by disease.
The full suite passes 74 tests, including fold isolation, interruption recovery,
real tiny-encoder inference, head selection and completed-artifact corruption.
Saved output: `../scratch/cropcare/head-probe-tests.log`.

The training-only confusion census favors a targeted data audit before more
classifier settings or encoder tuning. For the base encoder at its selected C,
laboratory early/late potato-blight recall exceeds 98%, while field recall is
37/75 and 38/70. Field bacterial-spot recall is 22/74, with 22 predictions of
Septoria. Septoria has 19 reverse confusions. These are development-group folds
without farm/session independence; disagreement does not prove incorrect labels.

Run `cropcare/.venv/bin/python scratch/cropcare/audit_confused_training.py` to check
the four confused classes' original training-image digests and source-folder
mappings. The script writes a training-only 32-case queue with equal numbers of
paired confusions and correct controls, preserving review notes on reruns. It
does not change labels, add data or inspect protected photographs. Queue metadata
includes declared labels and predictions, so this is an unblinded review aid,
not an independent diagnosis. Disease verification, original-capture provenance
and the missing field classes remain the next data requirements. Frozen base is
a promising representation comparison, not an eligible replacement model.

## Audit candidate field data before admission

The next data pass implements `cropcare.field_intake`, reusing decoded RGB hashes,
duplicate grouping and protected-manifest decontamination. It pins candidate file
bytes, publisher evidence and all reference manifests. It records exact label
mapping separately from capture setting, original-image identity, licence and
publisher split. Review notes survive reruns. Every output row stays in quarantine,
including rows marked `ready_for_review`; this command never changes training data
or approves a diagnosis. It is an offline research tool, not an app photo-submission
or expert-correction feature.

The first pass audited 683 candidate images. Taiwan's pinned archive separates
622 unaugmented preprocessed images from 4,976 augmented images. Only 314 originals
have class names that map directly to supported conditions. Black mold and gray
spot remain unmapped. The omitted upstream PlantDoc `Bell_pepper leaf` folder has
61 images, but its neutral name does not establish that every leaf is healthy.
Together, these sources have 69 images overlapping existing or protected data
under the current duplicate rule. All 683 remain quarantined. Publisher test images
and any candidate relatives of their groups cannot enter training.

Reproduce that intake from the repository root:

```bash
PYTHONPATH=cropcare/src cropcare/.venv/bin/python scratch/cropcare/stage_field_candidates.py
```

Inspect `artifacts/field-intake/candidates.csv`, `audit.json`, and
`source-ledger.json`. The seven-source ledger also records the unresolved numeric
mapping in the Bangladesh target-spot release, the white-paper capture setting and
fruit target-spot class in another tomato release, mixed field/web provenance in
the Rajasthan candidate, and unresolved public image access for BellCrop. Do not
map fruit lesions to leaf diagnoses, generic fungal categories to specific blights,
chilli to bell pepper, or neutral leaf folders to verified healthy classes.

The strongest new potato lead is the original
[Irish potato smallholder dataset](https://zenodo.org/records/8286529). Its publisher
names early blight, late blight and healthy images, describes capture in Mbeya,
Tanzania, and provides CC BY 4.0 metadata. The intake inventoried all 58,709 image
members and sampled 12 per class with a fixed seed. All 36 samples passed current
overlap checks and have named publisher labels and capture evidence. They remain
quarantined pending cohort and capture-group verification. Publisher labels are
distinct from independent local pathology confirmation.

```bash
PYTHONPATH=cropcare/src cropcare/.venv/bin/python scratch/cropcare/sample_irish_potato.py
PYTHONPATH=cropcare/src cropcare/.venv/bin/python scratch/cropcare/verify_field_intake.py
```

`cropcare.range_archive` reads ZIP directories and sampled members using bounded
HTTP byte ranges. It rejects servers that ignore the range or return a different
length, and enforces a transfer budget. Sampling used 17,136,413 bytes rather than
downloading the three full archives. ZIP CRC checks and saved sample SHA256 hashes
passed. The full archives' advertised MD5 checksums were not verified; the transfer
receipts say so explicitly. Reruns reuse matching sample files.

Results are in `artifacts/field-intake-irish`. The sample contains available EXIF
metadata: 13 photos have GPS tags, eight include latitude/longitude fields, and
all 36 have generic DateTime values. These are grouping hints, not verified farm
or session identities; generic DateTime can be modification time. The capture
hint report omits coordinates. A single AI visual reviewer noticed two similar
early-blight views; dHash distance at most 10 flagged no pair in this sample.
That observation is an unconfirmed same-leaf hypothesis and shows why current
hash checks cannot certify capture independence. No labels or identities changed.

The verifier checks all 719 downloaded candidate files, pins and quarantine roles
without opening protected photographs. Training manifests, the teacher and
protected cohorts remain unchanged. The full suite passes 83 tests, including
publisher-holdout relatives, ambiguous mappings, changed evidence/image bytes,
review-note preservation, bounded ZIP access and invalid server responses.
Saved output: `../scratch/cropcare/field-intake-tests.log`.

Before another training run, expand the potato audit to the proposed admitted
cohort and resolve capture groups using available metadata and duplicate review.
Create source-held-out comparisons before any regional claims. Healthy bell pepper,
tomato target-spot leaves and scarce spider-mite examples still need verified
field evidence. This pass admits zero new training images and reports no model
accuracy improvement. Mobile, AWS and compression remain deferred.

## Expand the potato audit with capture metadata

The larger audit selects 200 images per potato class, including the original
36-image sample, with a fixed seed. Downloaded files resume after CRC verification.
The original article, [Laizer and Mduma, 2025](https://doi.org/10.1016/j.dib.2025.111549),
reports plant-pathologist checks and a dataframe mapping original image names to
renamed files and metadata. The inspected ZIP inventories contain class images;
they do not provide that mapping dataframe or verified farm/plant identifiers.

The earlier EXIF reader missed `DateTimeOriginal` in the nested Exif IFD. The
corrected reader finds original timestamps in all 36 initial samples. Seven
generic DateTime values differ from their original timestamps, so the audit uses
the nested original value first. The two similar early-blight photographs were
captured nine seconds apart. This supports keeping their capture day together,
without claiming that the same leaf has been independently verified.

`cropcare.cohort_audit` combines whole source capture days with existing duplicate
components and metadata image-ID links. These partition guards can span multiple
disease labels; they are separate from the training loader's duplicate-group IDs.
Do not put a capture-day ID in the manifest's `group` column: the current loader
keeps one representative per group and would discard most photos that day. The
guard report compares a naive image-level proposal with a proposal that keeps
these components intact. Missing original timestamps, dates outside the publisher
interval and held intake components stay quarantined. Date grouping can overmerge
unrelated captures and still miss related leaves across days; it does not establish
farm-independent evaluation.

Run or resume the audit from the repository root:

```bash
PYTHONPATH=cropcare/src cropcare/.venv/bin/python scratch/cropcare/audit_potato_cohort.py
PYTHONPATH=cropcare/src cropcare/.venv/bin/python scratch/cropcare/verify_potato_cohort.py
```

Preserve a healthy worker. `artifacts/potato-cohort-200-capture/protocol.json` pins
selection, inputs, teacher and code. Its worker lock prevents duplicate launches.
`progress.json` records actual completed images. The first unpaced run stopped
after a server range refusal. Its protocol and failed progress remain in
`artifacts/potato-cohort-200`; source snapshots are in `../scratch/cropcare`.
The paced version reuses its completed files, shares one request per second among
archive sessions, and honors numeric Retry-After responses with bounded retries.
It never falls back to downloading a full archive after a range failure.
The paced run downloaded all 600 images, then failed while writing camera IDs
with trailing NUL padding to CSV. Its failed record remains in
`artifacts/potato-cohort-200-paced`. The final capture audit normalizes that padding
and reuses the 600 files after local CRC checks, without downloading them again.

The completed report is `capture-audit.json`. `capture-metadata.csv` omits precise
GPS coordinates. `partition-guards.csv` is a proposed assignment, not a training
manifest or data admission. The verifier rereads actual images and metadata,
recomputes guards, and checks the teacher and all protected-manifest hashes.
It does not open protected photographs or evaluate any disease model.

The completed cohort has 200 images per class, 581 distinct decoded images and
27 observed capture-day components. All 600 files contain nested original EXIF
timestamps within the publisher's interval; 88 generic timestamps differ from
their original values. A naive image-level proposal crosses 19 capture components.
The intact-group hash proposal crosses none, but has no early-blight validation
images and only one late-blight validation image. It is unsuitable for evaluation.
Farm and plant identities remain unverified. These are metadata and integrity
results, not a visual or pathology review of all 600 photographs.

The concentration is structural: 173 early-blight images share one day, and the
class spans just four observed day components. `cropcare.capture_support` computes
exact per-class subset bounds while keeping components intact and excluding held
components. Its screening floor requires 30 distinct decoded images and two
capture components per class on each side. This is a configurable support check,
not a statistical power guarantee. Early blight can supply at most 24 distinct
images to the smaller side under those group requirements. Late blight and healthy
pass their individual bounds, which does not establish a joint split's feasibility.
No split is selected and no image is admitted.

```bash
PYTHONPATH=cropcare/src cropcare/.venv/bin/python scratch/cropcare/audit_potato_support.py
```

The pinned support report is
`artifacts/potato-cohort-200-support/support-audit.json`. The next potato intake
needs additional distinct early-blight capture groups and the publisher's original
name/metadata mapping where available. Increasing image counts from the same day
does not resolve this split limitation. Capture dates also correlate with disease
labels in this sample, with 24 of 27 components containing one class, so even a
future day-separated comparison would need explicit source-confounding checks.
Independent farm identity and northern India performance remain unestablished.

## Verify the remaining source labels

The target-spot follow-up checks all 689 available numeric TXT annotations against
publisher file SHA256 hashes. `cropcare.source_labels` validates normalized boxes
and reports empty annotations and multi-class scenes. It never guesses the
numeric-to-disease mapping or treats an empty annotation as a healthy leaf. A
single-class annotation also remains ineligible until its exact mapping and image
provenance are established.

```bash
PYTHONPATH=cropcare/src cropcare/.venv/bin/python scratch/cropcare/audit_missing_sources.py
```

The report in `artifacts/field-intake/source-followup/source-status.json` records
remaining evidence requirements. A downstream GitHub project's display-name list
is not an authoritative mapping for the original publisher release. The newer
healthy-pepper paper inspected in this pass combines public datasets with Google
and Bing images, and offers raw data through the authors. It does not establish
public access, per-image original capture or licensing for a new pepper cohort.
No author was contacted and no label was changed.

The annotation audit completed with all 689 publisher hashes and numeric formats
passing. There are 230 multi-class images and 19 empty annotations. The remaining
440 files contain one numeric class, which still lacks an authoritative mapping.
No disease name is inferred from these counts or numeric IDs, and no target-spot
images are admitted. This is a detection annotation inventory, not evidence that
every photograph has one usable classification label.

The full test suite passes 101 tests, including actual local-ZIP decoding and CRC
checks, original nested EXIF timestamps, capture-day grouping across labels,
duplicate links across days, preserved publisher holdouts, request pacing and
bounded retries, multi-class annotation rejection, and exact split-support bounds
that count distinct decoded images and preserve held components. Saved output:
`../scratch/cropcare/potato-cohort-tests.log`.

## Search for additional capture groups and missing labels

The next intake searches 256 unseen early-blight images across eight archive
processing-date strata, with numeric-rank coverage inside each stratum. ZIP dates
mostly describe later processing and never become capture identities. Original
EXIF values determine the capture-day guards. The selection uses no model outputs
and is a purposive discovery sample, not representative field evaluation.

```bash
PYTHONPATH=cropcare/src cropcare/.venv/bin/python scratch/cropcare/discover_potato_captures.py
PYTHONPATH=cropcare/src cropcare/.venv/bin/python scratch/cropcare/verify_capture_discovery.py
PYTHONPATH=cropcare/src cropcare/.venv/bin/python scratch/cropcare/plan_capture_partitions.py
```

The completed report is `artifacts/potato-capture-discovery/discovery.json`. It
retains all previous photos and adds 256 candidates, for 856 images in total.
Early blight now has 456 images, 410 distinct decoded images and six observed day
components. January 27 and February 1, 2023 are new days for this class. Both were
already present among other potato classes, so the source still has 27 capture-day
components and no verified new farms. Another 199 of the 256 images share the
already dominant February 15 capture day. The discovery transfers 29,327,275 bytes;
all 256 sampled-member CRCs pass and the verifier rereads all 856 image files.
Full archive hashes remain unverified.

`cropcare.capture_partition` adds a bounded joint allocation check after the
per-class support screen. It searches 10,000 fixed-seed assignments using class
counts and capture components alone, while keeping held components quarantined.
The proposal in `artifacts/potato-capture-partition` has zero capture-component
crossings. It contains 35 distinct early-blight, 47 late-blight and 40 healthy
validation images. Their training counterparts contain 375, 150 and 160 distinct
images. Each class has at least two capture components per side. Validation has
four components per class. The early-blight validation fraction is only 8.5%,
below the 20% target. The bounded search does not prove a global optimum.
This is a development proposal, not a training manifest, an independent field
benchmark or a data-admission decision. Preserve the loader's separate duplicate
groups; no actual candidate split changes.

A newer [publisher potato release](https://zenodo.org/records/17553016) offers nine
early-blight archives. A bounded sample takes two photos per archive. All 18
sampled-member CRCs pass with no overlap found against the existing teacher data,
protected fingerprints and the 856 candidate fingerprints. Thirteen photos have
original EXIF timestamps from December 13, 2024; five only have generic timestamps.
The source's named classes and CC BY 4.0 license are verified, but its capture
protocol, independent pathology checks and plant/farm identifiers are unresolved.
The sample therefore remains quarantined. It does not add nine independent
capture groups merely because it uses nine archives.

The initial new-release overlap report stopped because an intake candidate CSV
lacks the canonical reference columns. Its failed protocol and completed downloads
remain in `artifacts/potato-2025-source-audit`. `cropcare.intake_reference` translates
candidate fingerprints into the existing overlap schema without admitting them.
The recovery rereads the 18 cached files and their inventory CRCs, downloads no new
images and saves `artifacts/potato-2025-source-audit-recovered`:

```bash
PYTHONPATH=cropcare/src cropcare/.venv/bin/python scratch/cropcare/finish_new_potato_audit.py
PYTHONPATH=cropcare/src cropcare/.venv/bin/python scratch/cropcare/audit_source_releases.py
PYTHONPATH=cropcare/src cropcare/.venv/bin/python scratch/cropcare/audit_pepper_candidate.py
```

The publisher-tree search inspects both Mendeley tomato versions, including all
interior folders, and finds no YAML, names file or class-map document. The
[Ahmed Imtiaz Roboflow version 1](https://universe.roboflow.com/ahmed-imtiaz-htzgn/tomato-leaf-multi-disease/dataset/1)
lists the same 689 outputs and 597/61/31 split counts as the inspected Mendeley
release, but also reports three outputs per training example and rotation
augmentation. Matching counts and owner names do not establish annotation identity
or original capture. Its export page requires sign-in. No account access, author
message, guessed class order, new disease label or tomato image import occurs.
The next required artifact is the publisher's exact export with `data.yaml` and
matching annotation files, or an explicit author-confirmed ID mapping. Original
and augmented-image identity must also be resolved before any use.

The new [healthy bell-pepper candidate](https://data.mendeley.com/datasets/w9drvtxg9g/1)
contains 1,524 files in its explicitly named healthy folder and has a CC BY 4.0
license. A fixed 32-photo sample verifies publisher SHA256 hashes. Thirty photos
overlap current data under existing checks; none of the 32 has original EXIF
timestamps. A single AI visual review observes 30 detached-leaf scenes and two
plant scenes in the contact sheet. The two plant scenes are also the two photos
without hash-rule overlap; they still lack verified bell-pepper crop identity,
health and capture provenance. This review does not relabel them or establish
pathology. See `artifacts/pepper-source-audit` and the contact sheet under
`../scratch/cropcare/research/pepper-w9-sample`. The candidate does not fill the
healthy bell-pepper field-data gap.

The author-uploaded
[BellCrop manuscript](https://www.researchgate.net/publication/389085982_BellCrop_-A_Bell_Pepper_Leaf_Dataset_for_Disease_Classification_and_Yield_Enhancement_using_Machine_Learning)
states that researchers must request dataset access and university permission.
It remains an access-dependent lead, rather than a public download with verified
image-use terms. No author or university is contacted in this pass.

All candidates remain quarantined. Teacher weights and protected manifests remain
unchanged, and no protected photograph is opened. There is no new model accuracy
claim. The full suite passes 106 tests, including the observed candidate-reference
schema failure, joint split constraints and deterministic archive coverage.
Saved output: `../scratch/cropcare/capture-expansion-tests.log`.
Rerun `scratch/cropcare/verify_expansion_sources.py` to check the 50 pepper and
newer-potato source photos, publisher snapshots and unchanged teacher/protected
hashes. Its report is `artifacts/capture-expansion-verification.json`.

## Admit the potato research cohort and test its contribution

The prediction-blind review in `artifacts/potato-admission` covers all 807 distinct
decoded images in 13 montages. Four flagged cases were also inspected at larger
size. A single AI reviewer checks gross usability and suspected capture relatives;
this does not independently verify crop identity or pathogens. Research labels
retain the original publisher's diagnoses and the article's reported pathologist
validation. Moderately soft focus, partial views and natural lighting remain.

The review excludes four images. Two similar healthy-leaf views have dHash distance
eight across proposed capture partitions, so both duplicate components are held
without declaring them the same leaf. One image has an obscured white-coated
surface and one has severe motion blur. No label changes. Exclusions propagate to
whole duplicate components, while the frozen capture-day proposal remains intact.

`research-training.csv` preserves all 31,643 original parent rows and appends all
856 candidate rows. The new research-only roles are 727 training photos, 125
validation photos and four quarantined photos. The loader takes one representative
per duplicate component, yielding 669 new training groups and 121 validation groups.
The latter contain 35 early-blight, 47 late-blight and 39 healthy cases across nine
capture components. Capture IDs stay in `admission-index.csv`; duplicate-group IDs
stay in the canonical manifest. Original intake records remain quarantined and the
historical teacher and parent manifests do not change.

```bash
PYTHONPATH=cropcare/src cropcare/.venv/bin/python scratch/cropcare/prepare_potato_admission.py
PYTHONPATH=cropcare/src cropcare/.venv/bin/python scratch/cropcare/finalize_potato_admission.py
PYTHONPATH=cropcare/src cropcare/.venv/bin/python scratch/cropcare/run_potato_comparison.py
PYTHONPATH=cropcare/src cropcare/.venv/bin/python scratch/cropcare/verify_potato_experiment.py
PYTHONPATH=cropcare/src cropcare/.venv/bin/python scratch/cropcare/summarize_potato_comparison.py
```

The comparison freezes the existing teacher encoder and reuses verified cached
features for 6,966 original training groups and 2,165 original validation groups.
It extracts features only for the 790 newly selected training/validation groups.
The two deterministic logistic heads use C=10, fixed before inference. The
old-data-only control uses exactly the original training pool. The added-data arm
shares each potato class's original weight with the new source using alpha=0.25,
giving the new source 20% of the combined class mass. Each training capture day
within a potato class receives equal total new-source weight. Total class masses
and the original source proportions remain unchanged.

This tests the new data without repeating encoder fine-tuning, whose historical
fixed-update controls all failed weak-disease safeguards. The protocol pins that
census, the reviewed manifest, code, weights, feature cache and protected hashes.
A worker lock prevents duplicate launches. Matching completed studies and finite
feature rows are reused. Only validation predictions are written; all other
prediction rows and nonselected feature rows remain NaN.

Completed development results in `artifacts/potato-frozen-comparison` are:

| Model | New potato accuracy, 121 groups | New potato macro F1 | Original field macro F1, 743 groups |
| --- | ---: | ---: | ---: |
| Original teacher | 74.38% | 0.7695 | 0.7348 |
| Matched old-data-only head | 76.03% | 0.8048 | 0.7154 |
| Head with reviewed potato data | 92.56% | 0.9249 | 0.7339 |

The added-data arm gets 30/35 early-blight, 43/47 late-blight and 39/39 healthy
new validation cases correct. Against the matched control, accuracy improves
16.53 percentage points with a paired capture-component interval of
[9.56, 27.09] points; macro F1 changes by +0.1202 with interval [0.0392, 0.2237].
These use whole-component bootstrap resampling across only nine observed capture
components. They are conditional development evidence, not farm-independent or
northern India performance. Per-image Wilson intervals in the ordinary summaries
do not account for that capture correlation; use the cluster reports for this
cohort's uncertainty.

The candidate is rejected. Original field accuracy changes from 643/743 to 644/743,
but old potato late-blight recall falls from 15/19 to 13/19 and tomato leaf-mold
recall from 8/15 to 7/15. It fails the unchanged parent checks against the teacher
and the matched control. The teacher-to-candidate old-field macro-F1 change is
-0.00091 with paired interval [-0.0352, 0.0321]. A better aggregate point score
would not override those condition failures. All 19 original conditions appear
in `old-condition-recalls.csv`; changed decisions and new validation mistakes are
saved for review. Those validation cases must not become training examples.

The unchanged teacher rejection threshold is 1.01, so acceptance coverage is zero
for all three models under that fixed policy. The report saves coverage curves,
healthy/diseased metrics and the unchanged threshold rather than lowering it to
force diagnoses. Confidence calibration and useful acceptance coverage remain
unresolved requirements after condition retention improves.

Saved-head reconstruction matches every validation prediction exactly. Fresh CPU
inference on six real images matches cached teacher/head outputs within 0.00000132.
The independent verifier checks all 856 source-image byte hashes, the parent prefix,
all saved arrays, model rejections and unchanged teacher/protected hashes. No
protected photograph is opened and no deployment model is promoted. Deterministic
convex fits do not require identical repeated seeds; any subsequent stochastic
fine-tuning candidate still needs three-seed matched confirmation before protected
regression evaluation.

The retained-classifier comparisons below test a potato-only update with the same
condition safeguards. The whole-head result establishes a useful contribution from
the research data while showing regressions in existing classes. It does not
justify more full-encoder training or relaxed gates.

The parallel tomato annotation audit adds `filename-family-audit.json` under
`artifacts/field-intake/source-followup`. The 689 annotation files form 308 named
export families: 165 contain three files, 51 contain two and 92 contain one.
There are no observed filename-family crossings between publisher partitions;
92 families touch validation/test. Prefixes link export relatives, not verified
original captures or plants. The disease-ID mapping remains unverified and no
tomato image is admitted. Healthy bell-pepper source requirements are unchanged.

The full suite passes 112 tests. Saved output:
`../scratch/cropcare/potato-admission-tests.log`.

## Retain the teacher and update potato decisions

`potato_adapter.py` adds a research-only residual to the teacher's three potato
logits. The encoder and original classifier parameters stay frozen. A correction
applies only when both the original teacher and the proposed classifier choose
potato. All other cases return the teacher's entire probability row. This preserves
non-potato teacher decisions by construction, but cannot repair teacher crop
mistakes. A frozen classifier row alone would not provide that guarantee because
changes to potato logits can change the winning class and softmax normalization.

Both studies reuse the verified feature cache, the original training pool and the
reviewed 669-group potato addition. Only training rows enter optimization. The
teacher-only control minimizes teacher KL divergence plus positive L2, so its
exact optimum is the original zero residual. The added-data arm uses supervised
loss on the new potato rows and teacher KL on old training rows. Both keep
alpha=0.25, equal training capture-day mass within each potato class and L2=0.001.
The deterministic convex L-BFGS fits have no validation hyperparameter sweep.

The first study, `artifacts/potato-retained-comparison`, uses the full 19-class
softmax objective. It passes all original retention checks but changes new potato
accuracy from 90/121 to only 91/121. Its paired new-cohort macro-F1 interval includes
zero, so it is not an improvement candidate.

The second study, `artifacts/potato-conditional-comparison`, concentrates the same
objective on the three potato conditions. Its old-data control uses 685 original
potato training groups. The added arm uses those groups plus 669 new groups, with
all original non-potato teacher decisions still locked at inference. The protocol
freezes this objective change before validation inference.

| Model | New potato correct, 121 groups | New macro F1 | Old field macro F1, 743 groups | Old retention checks |
| --- | ---: | ---: | ---: | --- |
| Original teacher and exact old-only controls | 90 | 0.7695 | 0.7348 | Reference |
| Full-softmax potato residual | 91 | 0.7807 | 0.7390 | Pass |
| Conditional potato residual | 94 | 0.8121 | 0.7390 | Pass |
| Previous head's potato rows under the same routing rule | 97 | 0.8301 | 0.7364 | Fail potato late blight |
| Previous whole-head refit, historical comparison | 112 | 0.9249 | 0.7339 | Fail potato late blight and tomato leaf mold |

The conditional residual gets 21/35 new early-blight, 40/47 late-blight and 33/39
healthy cases correct. The teacher gets 17/35, 42/47 and 31/39. Thus the gain is
uneven: new early-blight and healthy recall improve, while late-blight recall loses
two cases. The old field cohort changes from 643/743 to 644/743, with one corrected
error and no new errors. Old potato late-blight recall remains 15/19 and tomato
leaf-mold recall remains 8/15. PlantVillage development accuracy and macro F1 stay
unchanged. The CSV reports every original condition's recall and support.

Against the teacher, the conditional new-cohort macro-F1 change is +0.0426 with
capture-component bootstrap interval [0.0225, 0.1273]. Accuracy changes by +3.31
percentage points with interval [-0.82, 8.00] points. These are conditional
development intervals across only nine capture components, after several studies
have inspected this validation cohort. They do not account for experiment
selection or establish independent farm, regional or diagnostic reliability.
The report's `development_candidate` flag means only that its stated development
gates pass. No deployment promotion follows.

This retains four of the earlier whole-head refit's 22 net extra correct cases.
It does not preserve most of that earlier gain. The routing diagnostic shows that
freezing non-potato decisions removes the tomato regression but leaves a potato
late-blight regression, 14/19 instead of 15/19. There is no reason to relax that
gate. More broad encoder training is still unsupported. The remaining data work
needs independent early-blight capture groups and examples covering the residual
early/late confusions, with validation photographs excluded from training. The
admitted early-blight training rows currently span only two capture-day groups.

The fixed teacher rejection threshold remains 1.01, so acceptance coverage stays
zero. The new residual is not a calibrated diagnosis service. Original healthy
field accuracy stays 99.18%. Original diseased accuracy changes from 80.36% to
80.56%. On the new cohort, healthy accuracy changes from 79.49% to 84.62% and
diseased accuracy from 71.95% to 74.39%. These remain development measurements.

The verifier reconstructs all saved validation arrays exactly, checks that 2,046
non-potato teacher probability rows remain identical, confirms the zero-residual
control, verifies all 856 admitted-source byte hashes and preserves the original
parent and protected manifest hashes. Training and non-validation predictions stay
NaN. Fresh CPU inference on six real images matches saved adapter outputs within
0.00000030. Neither study opens protected photographs or produces a promoted
deployment bundle. Identical repeats of these deterministic convex fits do not add
seed evidence. Stochastic fine-tuning would still require matched three-seed
confirmation before protected regression evaluation.

```bash
PYTHONPATH=cropcare/src cropcare/.venv/bin/python scratch/cropcare/run_potato_retention.py
PYTHONPATH=cropcare/src cropcare/.venv/bin/python scratch/cropcare/verify_potato_retention.py
PYTHONPATH=cropcare/src cropcare/.venv/bin/python scratch/cropcare/run_potato_conditional.py
PYTHONPATH=cropcare/src cropcare/.venv/bin/python scratch/cropcare/verify_potato_retention.py --study potato-conditional-comparison
```

## Verify pepper provenance and tomato export identity

`artifacts/source-provenance-followup` extends the existing audits without adding
training images or changing labels. It compares all 1,524 published healthy-file
byte hashes from Mendeley `w9drvtxg9g` with original healthy-pepper training bytes.
Exactly 957 publisher files already occur in original training. The unmatched
records do not become verified originals. The earlier sampled natural scenes
still lack verified bell-pepper identity, health and capture provenance.

The [Figshare Pepper Leaf DataSet](https://figshare.com/articles/dataset/Pepper_Leaf_DataSet/29298239)
description omits its healthy count. A bounded ZIP-directory read finds 446 healthy
entries. All 446 basenames already occur in the parent manifest, and 294 occur in
original training. A fixed SHA256-name-ranked sample of 16 training matches has
identical image bytes and valid ZIP member CRCs. The audit opens no existing
validation/test photographs, does not inspect sample pixels and does not claim
full-archive MD5 verification. This release supplies no verified new healthy field
evidence. Filename matches and sampled byte equality remain separate claims.

The author's [AIUB institutional deposit](https://dspace.aiub.edu/jspui/handle/123456789/2859)
contains a DOCX with abstract and publication metadata, with no numeric mapping or
embedded export. The [AgML tomato mirror](https://huggingface.co/datasets/Project-AgML/tomato_leaf_disease_detection/blob/main/README.md)
reports the same 689 images and 2,278 boxes but still calls the classes `0` through
`6`. It also places everything under a top-level `train` split while retaining
original publisher roles in a separate `split` column. Importing its top-level
split would incorrectly turn original holdouts into training data.

`release_evidence.match_annotation_export` checks every split, filename and byte
hash against the 689 cached publisher annotations. It also checks whether a
candidate export supplies seven distinct nonnumeric names and claims the expected
Roboflow workspace, project and version. Content correspondence does not
authenticate that claim. Acquisition provenance still needs review, and the tool
never admits images automatically. The cached labels pass exact-byte comparison
but supply no names. Paper class order, downstream display lists and matching
counts cannot fill that gap. Black spot also needs an exact condition definition
before any mapping to a supported pathogen.

The original export YAML or author-confirmed ID mapping remains an external
dependency. The known Roboflow export requires sign-in. No authentication bypass,
author outreach or unverified image import is performed. BellCrop remains a
potential original bell-pepper source with author/institution permission required.

```bash
PYTHONPATH=cropcare/src cropcare/.venv/bin/python scratch/cropcare/audit_release_evidence.py
# When an original YOLOv8 export is available, inspect its YAML and annotations:
PYTHONPATH=cropcare/src cropcare/.venv/bin/python scratch/cropcare/audit_release_evidence.py --export-directory /absolute/path/to/export
```

The optional export check uses the existing local PyYAML installation. It reads
annotation text and YAML, not publisher holdout photographs. Saved receipts and
protocol hashes make the provenance checks repeatable. The full suite passes 116
tests, including analytical-gradient checks, crop-routing invariance, exact
teacher-only control, byte/partition mismatches and numeric-name rejection. Saved
output: `../scratch/cropcare/potato-retention-tests.log`.

## Expand field-source evidence without reusing validation for tuning

The next data pass adds source audits and a prospective source holdout. It does
not fit or score a model. No candidate image enters a training manifest, and all
historical teacher, parent, protected cohort and experiment identities remain
unchanged. A downloaded photograph is not counted as a verified independent farm,
plant or capture group.

`capture_source.py` selects a deterministic diagnostic sample across file-extension
branches and size quantiles. This catches mixed processing branches that a sample
from the largest file pool could miss. Extensions and ZIP modification dates do
not become capture identities. Original EXIF must agree with a publisher's stated
collection interval before that day can support a prospective capture partition.
Missing or contradictory dates remain unresolved rather than receiving an assumed
clock correction.

### Audit the Uttar Pradesh potato release

[PLDD-UP](https://data.mendeley.com/datasets/3j4nfkvp2n/1) reports field collection
in Mainpuri, Etawah and Jaswantnagar from October 2025 through March 2026. Its three
archives contain the stated 4,803 early-blight, 6,116 late-blight and 4,600 healthy
images. The bounded sample covers 24 images per class, eight per case-sensitive
extension branch at fixed size quantiles. ZIP directory and sampled member CRCs
are checked. Full archive SHA256 checks are not claimed.

The sample in `artifacts/pldd-up-source-audit` contains 72 distinct decoded images
and 71 duplicate components. No current exact/dHash-rule overlap is found against
the original and reviewed potato manifests, prior candidates or protected cohort
fingerprints. That rule does not exclude every transformed duplicate.

None of the 72 photos has original EXIF inside the stated season. Nineteen are
dated 2099-03-09, three 2024-12-18 and two 2024-12-19. The other 48 lack original
capture timestamps. A camera-clock error is possible, but the sample does not
establish the claimed season or independent farms. The archive also contains
small resized images and high-resolution camera images. A single AI reviewer
inspected all 72 cases without model predictions. The scenes include field
close-ups, whole plants and detached leaves on plain surfaces. This is gross
scene review, not independent crop/pathogen verification. All 72 stay quarantined.

### Stage original Indian farmer photographs as a whole-source holdout

The [Digital Green dataset](https://huggingface.co/datasets/DigiGreen/Crop_Disease_Images)
states that farmers submitted original plot photographs and agronomists reviewed
them. The pinned revision is `2b18be861bddeb525c83cf2d7e07eb7f649dfed9`, licensed
CC BY 4.0. The potato subset contains 102 review rows over 98 distinct photographs.
Four photographs have conflicting supplied diagnoses. Multiple reviews never
become separate images, and the intake does not resolve disagreement by voting.

`expert_labels.py` consolidates every review for each image and permits only an
unanimous crop and exact single supported condition as a candidate label. A
prediction-blind text review freezes 13 additional holds. For example, three
Early Blight category entries explicitly discuss powdery mildew instead, while
several Healthy entries discuss nutrient deficiency or other stress. Two entries
describe coexisting conditions. These discrepancies cause holds, not relabeling.

The downloaded candidate set has seven early-blight, seven late-blight and 19
healthy files. Two healthy files decode identically, so it contains 32 distinct
images and 32 duplicate components. Every file matches its pinned repository
SHA256. No overlap is found by the current intake fingerprint rule. All 33 refer
to farmers registered in Bihar. Registered state is not verified image location.

The publisher intentionally withholds farm identities, per-image dates and
capture/session links and strips EXIF. Thus the whole source stays together as
one prospective audit holdout, pending QC and label clarification. It is not split
randomly or counted as 32 independent farms. A single AI reviewer inspected the
33 files without predictions. Most depict whole plants or fields with overlapping
foliage, distance and lighting variation. This scene review cannot independently
confirm the diagnoses.

`artifacts/digigreen-potato-audit/source-role-guards.csv` records the local role
and forbids training. The package deliberately uses `source_split=test` to make
the existing intake engine enforce that local protection. For this source only,
the inherited `publisher_holdout` counter refers to our local source holdout,
not a test split supplied by Digital Green. The publisher's top-level Hugging Face
`train` table is an annotation table, not a verified field train/test allocation.
The canonical intake rows remain quarantined. No model has scored these photos.

### Keep unresolved releases out of the training pool

The [Pota-Toma-To release](https://data.mendeley.com/datasets/354fsxwccb/1) has 435
raw images, but every raw directory includes `Google Search` in its name. The
archive's description explicitly says images were aggregated from public
repositories. Its exact class list also has no potato early-blight class. It is
not accepted as new capture evidence. Only archive metadata and its description
are read, with no image download.

The [2025 greenhouse-pepper paper](https://link.springer.com/article/10.1186/s13007-025-01387-4)
describes 8,046 images and points to Mendeley `tg3z7xxkdb`. That record's
`images.zip` has 4,539 image entries and no annotation map. Of those filenames,
859 already occur in parent manifest metadata. This is a filename comparison,
not a byte-overlap claim. Its separate `PepperDiseaseTest.zip` contains 100 images;
no test photograph is opened. `original.rar` remains uninspected, so there is no
claim that the complete release lacks labels. The link alone does not reconcile
the paper's collection, exact healthy labels, bell-pepper identity and capture
groups with the public image branch. Digital Green's one generic `Pepper Healthy`
entry also does not establish bell-pepper identity and is not downloaded.

The exact tomato ID mapping remains unresolved. A focused connected GitHub code
search returns no matching export within its search scope; that is not proof that
no public copy exists. The required evidence remains the original export or an
author-confirmed mapping for the exact 689-annotation release. Existing
split/name/byte checks remain available. Paper order and other projects' display
labels are not substituted for that evidence.

`artifacts/targeted-field-expansion/evidence-requests.json` saves the concrete
source questions. They cover PLDD-UP's capture dates and diagnosis protocol,
Digital Green's inconsistent reviews and privacy-preserving capture groups,
the tomato release's numeric IDs and black-spot definition, and authorized
BellCrop access with image-use terms. These external
clarifications now determine admission. More validation tuning or a larger
download does not resolve them.

### Reproduce and verify this data pass

```bash
PYTHONPATH=cropcare/src cropcare/.venv/bin/python scratch/cropcare/audit_pldd_up.py
PYTHONPATH=cropcare/src cropcare/.venv/bin/python scratch/cropcare/audit_digigreen_potato.py
PYTHONPATH=cropcare/src cropcare/.venv/bin/python scratch/cropcare/verify_source_expansion.py
```

The verifier checks all 105 downloaded source files against byte hashes, PLDD-UP
member CRCs, real-image capture metadata, pinned evidence and unchanged teacher
and protected manifests. It reconstructs review decisions and verifies complete
visual-review coverage and the Digital Green whole-source role. Saved output is
`artifacts/targeted-field-expansion/verification.json`. No previously protected
photograph is opened. New admitted training images, verified independent capture
groups and model predictions are all zero. The full suite passes 120 tests, saved
in `../scratch/cropcare/source-expansion-tests.log`.

### Prepare and check source-owner clarification

`artifacts/source-clarification` contains four requests with exact sample IDs and
the questions needed for admission. The tomato request asks the published
corresponding author for IDs 0 through 6 in the exact Mendeley v2 export. The
BellCrop request asks its published first-author contact for authorized image
access, terms, healthy-label evidence and anonymized capture groups. Both emails
were sent after the user's explicit approval. Fresh Gmail readbacks confirm the
approved recipients and bodies, with SENT labels. This confirms Gmail accepted
the messages, not recipient delivery or an owner reply. No public discussion
message has been posted.

`requests.json` and `packet-hashes.json` freeze the preparation snapshot, which
predates Gmail connection. `delivery.json` records the connected account and
historical draft IDs and current sent receipts without account credentials.
The Digital Green public
discussion draft remains unposted; PLDD-UP still needs a verified contact route.
Digital Green's existing public reply confirms the original Farmer.Chat source
and registered-state scope, but does not settle diagnoses or capture groups.

The capture-response templates bind 72 PLDD-UP and 33 Digital Green candidates
to their exact file hashes. Every capture group remains blank. The tomato
template binds all seven unanswered IDs to the frozen annotation inventory.
These are internal forms, not owner evidence.

After retaining an actual reply and transcribing its supplied table, check its
content with the corresponding command. Use a new output path for changed
evidence. Neither command authenticates the sender or admits data.

```bash
PYTHONPATH=cropcare/src cropcare/.venv/bin/python -m cropcare.clarification capture --candidates CANDIDATES.csv --response OWNER_TABLE.csv --reply-evidence ORIGINAL_REPLY.eml --output CHECK.json
PYTHONPATH=cropcare/src cropcare/.venv/bin/python -m cropcare.clarification tomato --inventory cropcare/artifacts/field-intake/source-followup/annotation-inventory.json --response OWNER_MAP.json --reply-evidence ORIGINAL_REPLY.eml --output CHECK.json
PYTHONPATH=cropcare/src cropcare/.venv/bin/python scratch/cropcare/verify_source_requests.py
```

The last command verifies the preparation hashes, draft and sent readback receipts
and unanswered forms. Its saved `verification.json` reports zero authenticated
owner responses and zero admitted images. The full suite passes 124 tests, saved
in `../scratch/cropcare/source-clarification-tests.log`.

### Account for the potato gain that retention did not preserve

`../scratch/cropcare/census_potato_gains.py` reads the verified saved development
predictions without fitting, changing routing, or opening protected photographs.
Its output is `artifacts/potato-gain-census/census.json` and a case-level CSV.

On the 121 added potato development groups, the teacher gets 90 correct, the
rejected whole-head refit 112, and the conditional retained correction 94. The
retained correction loses 19 whole-head successes and gains one different case.
Twelve of those 19 are blocked by the teacher's non-potato decision; the other
seven still fail within potato. The crop restriction therefore explains much,
but not all, of the lost gain. Perfect potato decisions under the current gate
could score at most 108/121 on this inspected cohort. That is a diagnostic upper
bound, not an estimated achievable score.

On the 743 old field groups, both candidates get 644 correct versus 643 for the
teacher. Their safety differs: the whole-head refit corrects 14 teacher errors
but introduces 13 new errors, including two potato late-blight cases. The
retained correction fixes one and introduces none. It retains four net additional
potato successes out of the whole-head refit's 22, not most of its improvement.
These repeatedly inspected development results do not establish new-farm
performance or justify selecting another gate. The original classifier remains
current; fresh capture groups and verified labels remain the next evidence needed.

## Compare explicit crop input with automatic crop decisions

`artifacts/supplied-crop-diagnostic/protocol.json` freezes a four-arm diagnostic
before inference. It reuses the verified teacher, cached features and conditional
potato residual. There is no new training or hyperparameter selection. The two
automatic arms retain their previously saved predictions. The other arms apply a
stable softmax over the supplied crop's labels, with or without the same potato
residual. A missing crop returns the exact joint teacher probabilities.

The supplied crop comes from development manifest metadata. This is an optimistic
crop-information diagnostic on repeatedly inspected data. It does not measure
farmer crop-identification accuracy or establish independent field performance.
The residual must be compared with the matching supplied-crop teacher to separate
the correction from the extra crop information.

| Development arm | Added potato correct, 121 groups | Added potato macro F1 | Old field accuracy, 743 groups | Old field macro F1 |
| --- | ---: | ---: | ---: | ---: |
| Automatic teacher | 90 | 0.7695 | 86.54% | 0.7348 |
| Automatic retained correction | 94 | 0.8121 | 86.68% | 0.7390 |
| Correct crop supplied, teacher | 102 | 0.8439 | 87.35% | 0.7638 |
| Correct crop supplied, potato correction | 108 | 0.8940 | 87.48% | 0.7678 |

Against the matching supplied-crop teacher, the correction fixes eight added
potato errors and introduces two, for six net additional correct cases. Early
blight changes from 25/35 to 30/35, late blight from 43/47 to 41/47, and healthy
from 34/39 to 37/39. The paired capture-component macro-F1 change is +0.0500,
with conditional 95% interval [0.0185, 0.1248]. The accuracy change is +4.96
percentage points with interval [0.00, 10.53]. Only nine capture components enter
that calculation. The intervals do not account for repeated experiment inspection
or uncertainty in farmer input, diagnosis labels or independent farms.

On old field development groups, the supplied-crop correction fixes one matching
teacher error and introduces none. Both supplied-crop arms pass the existing
parent checks against the original teacher and the matching supplied-crop
teacher. The correction preserves all 2,034 non-potato supplied-crop rows exactly.
Old potato late-blight recall stays 16/19 under both supplied-crop arms. Old potato
early-blight recall remains only 8/20 with the correction, versus 7/20 for its
matching teacher. Supplying the crop helps but does not resolve disease transfer.

`condition-recalls.csv` retains every original and added condition's recall and
support, including zero-support labels. `crop-inputs.csv` records the metadata
origin of every diagnostic crop. `changed-decisions.csv` records case-level
changes. The verifier reconstructs all validation arrays, cohort metrics, gates
and paired intervals. Six fresh CPU images match exported heads within 0.00000235.
Non-validation predictions remain NaN, the original parent and protected hashes
stay unchanged, and no protected photograph is opened.

```bash
PYTHONPATH=cropcare/src cropcare/.venv/bin/python scratch/cropcare/compare_supplied_crop.py --prepare-only
PYTHONPATH=cropcare/src cropcare/.venv/bin/python scratch/cropcare/compare_supplied_crop.py
PYTHONPATH=cropcare/src cropcare/.venv/bin/python scratch/cropcare/verify_supplied_crop.py
```

The worker lock prevents simultaneous launches. Completed runs are reused only
when their pinned inputs and artifact hashes match. The study exports research
heads, not a promoted classifier. The unchanged threshold is 1.01, so accepted
diagnosis coverage remains zero. Conditional score normalization is not score
calibration and cannot validate a crop hint or unsupported condition.

### Run the separate research photo command

`supplied_crop_inference.py` accepts an explicit caller crop and checks that its
research head matches the frozen teacher's hash, labels and classifier weights.
It returns the joint and supplied-crop rankings, flags joint crop disagreement,
and retains uncertain status. Missing crop input returns the joint teacher.
A wrong supported crop excludes the correct disease from conditional rankings;
the command does not treat those rankings as accepted diagnoses. The existing
`predict` command and its crop-mismatch behavior remain unchanged.

```bash
PYTHONPATH=cropcare/src cropcare/.venv/bin/python -m cropcare.supplied_crop_inference --teacher cropcare/artifacts/adaptation-pilot/confirmation/adapt-dino-9c84e9d6d28c.pt --head cropcare/artifacts/supplied-crop-diagnostic/supplied_potato.head.npz --image YOUR_PHOTO.jpg --crop potato
PYTHONPATH=cropcare/src cropcare/.venv/bin/python scratch/cropcare/check_supplied_crop_inference.py
```

The photo check exercises correct, missing and wrong crop inputs on a real
development image, verifies saved-score parity and rejects a mismatched teacher.
Its saved report is `photo-inference-verification.json`. The full suite passes
127 tests in `../scratch/cropcare/supplied-crop-tests.log`.

### Audit the evidence still needed for the first stage

`../scratch/cropcare/audit_stage_one_readiness.py` writes
`artifacts/stage-one-readiness/readiness.json`, with per-condition available field
support and added potato capture guards. It reuses the existing coverage counter,
checks original row preservation and keeps the prospective Digital Green source
out of training. It does not score that source or assign new split roles.

The two missing field-training classes remain healthy bell pepper and tomato
target spot. Spider-mite field training still has only two duplicate groups.
The supplied-crop diagnostic still misses the 0.85 field macro-F1 compression
criterion. Separate calibration and final capture cohorts, actual supplied-crop
observations, unknown-condition evidence and a prespecified useful coverage
requirement remain unresolved. The report records a future evaluation contract
without claiming that fresh data or independent farms already exist.

The tomato and BellCrop requests remain recorded as sent. The earlier Gmail
connection limitation is preserved in `owner-reply-check.json`. A subsequent
readback restored access under the historical sender account. Both original
threads currently contain only the sent requests, and a focused sender search
found no incoming author messages. The newer observation is saved in
`artifacts/source-clarification/owner-reply-check-access-restored.json`.
No requests were resent and no source admission changed.

```bash
PYTHONPATH=cropcare/src cropcare/.venv/bin/python scratch/cropcare/audit_stage_one_readiness.py
```

## Prepare separate calibration and acceptance evidence

`calibration.py` adds a research path that keeps three roles separate:
`calibration_fit`, `policy_selection` and `final_evaluation`. The metadata audit
rejects capture groups or duplicate components crossing roles, overlap with
reference data, unresolved review assertions, oracle crop inputs and declared
whole-source holds. It uses the existing decontamination engine. The audit checks
content and fingerprints; it cannot authenticate an owner or prove that supplied
capture identities represent independent farms.

Temperature scaling fits one positive scalar on calibration-fit logits, leaving
class rankings unchanged. The subsequent acceptance search uses only the separate
policy-selection cohort. Final scores must remain NaN. Score files bind the exact
sample order and labels to a model hash. The model's original training manifest
must be among the references. No existing classifier, threshold or inference
command is modified by saving a research calibration result.

The new acceptance design tests 50 fixed thresholds, from 0.50 through 0.99.
The current policy has no minimum percentage coverage, following the user's
October 27 preference. It maximizes accepted image coverage among passing
thresholds, then uses the lowest source group coverage and the lower threshold
as tie-breakers. Each source still needs at least 30 accepted capture groups.
A group counts as erroneous if any accepted
photograph in it is wrong. Unknown reference labels use `-1`; accepting one always
counts as an error. One-sided exact binomial group-error bounds receive a
Bonferroni adjustment over thresholds and sources, with familywise alpha 0.05.
The upper bound must not exceed 0.10. When no candidate qualifies, the result is
threshold 1.01 and zero coverage.

The previous 20% coverage floor remains recorded in historical reports, but is
no longer the default for new fits. The error and group-count settings are
experimental design defaults, not agreed product requirements.
The bound concerns any-error risk per accepted capture group. It assumes truthful,
independent, representative groups within each declared source; it does not
guarantee per-image diagnostic accuracy or regional reliability. Thirty groups
alone may be insufficient: with three sources and no observed errors, the stated
simultaneous bound requires at least 76 accepted independent groups per source.

Reports separate healthy, diseased, unsupported and every known condition's
coverage, accepted accuracy, and correct-and-accepted fraction. They list supported
conditions with no accepted cases. Thus accepting healthy leaves alone cannot
look like broad disease coverage. A qualified selection policy still does not
promote a model or replace final independent evaluation.

The first actual capacity check reads 117 candidate files, containing 116 distinct
decoded images, from Digital Green, PLDD-UP and the newly audited West Bengal
release. None currently supplies verified separate calibration roles. The audit
projection leaves every role unassigned and review assertions unfilled, including
those not yet linked to per-image evidence. Publisher license statements remain
recorded in source packages; a missing review assertion is not a claim that the
publisher supplied no license. Digital Green remains protected as a whole source.
No candidate photograph receives model inference, and no real-data temperature or
acceptance threshold is fitted. Saved reports are in `artifacts/calibration-readiness`.

```bash
PYTHONPATH=cropcare/src cropcare/.venv/bin/python scratch/cropcare/audit_calibration_capacity.py
PYTHONPATH=cropcare/src cropcare/.venv/bin/python -m cropcare.calibration --cohort cropcare/artifacts/calibration-readiness/unassigned-candidates.csv --reference-manifests cropcare/artifacts/potato-admission/research-training.csv cropcare/artifacts/tomato-training.csv cropcare/artifacts/plantwild-evaluation.csv cropcare/artifacts/cds-reserved.csv --held-source candidate_digigreen --output cropcare/artifacts/calibration-readiness/role-audit-current.json
```

For a future reviewed cohort, optional `--scores SCORES.npz --bundle MODEL.pt`
fits the separate research artifact after the role audit passes. The score archive
must contain `logits`, `sample_ids`, `labels` and `model_sha256`, with NaN final
rows. Any whole-source hold must also be declared with `--held-source`. Failed
metadata checks prevent score loading. Changed evidence needs a new output path.
Synthetic tests exercise fitting, source failures, capture pseudoreplication,
wrong crop exclusions, unknown acceptance, model/row binding and unopened final
rows. They are implementation tests and add no agricultural performance evidence.

### Evaluate a frozen policy without refitting

`calibration_evaluation.py` completes the separate final-evaluation path. It
requires a fitted, qualified selection policy before loading final scores. The
cohort, model and complete reference-manifest set must match the saved calibration
report hashes. The final score archive uses the same `sample_ids`, `labels` and
`model_sha256` fields; all fitting and selection score rows must now be NaN.

The evaluator applies the frozen temperature and threshold without changing
either. It reports known-condition classification, per-condition and per-source
accepted accuracy/coverage, unknown false acceptance and any-error capture-group
bounds. Since the threshold is fixed, final bounds adjust across final sources
only. They retain the independence and representativeness assumptions. Sources
absent from policy selection are flagged. An evaluation report never promotes
the model, and changed inputs cannot overwrite existing evidence.

```bash
PYTHONPATH=cropcare/src cropcare/.venv/bin/python -m cropcare.calibration_evaluation --calibration-report CALIBRATED.json --scores FINAL_SCORES.npz --cohort REVIEWED_COHORT.csv --bundle MODEL.pt --reference-manifests TRAINING.csv DEVELOPMENT.csv PROTECTED.csv --output FINAL_REPORT.json
```

No current field cohort qualifies, so this command has only been exercised with
synthetic test fixtures. Those tests check that final scoring refuses an unfitted
policy, fitting/selection score contamination, changed reference evidence and
incompatible model/cohort identities. They also verify that the temperature and
threshold stay fixed. No real final field photograph has been scored by this path.
The full suite passes 140 tests in `../scratch/cropcare/calibration-tests.log`.

## Audit additional original-source candidates

The [West Bengal potato release](https://data.mendeley.com/datasets/mwbwbdzz7z/1)
has 4,000 publisher file records in each of HEALTHY, EARLY LEAF SPOT and LATE LEAF
SPOT. All 12,000 metadata records were inventoried. Twelve healthy files were
chosen at fixed size quantiles before pixel inspection. Their published SHA256s
match, and each is a distinct decoded image. No overlap is detected by the current
reference fingerprint rule. All 12 are 2500x2500 with no original or generic EXIF
timestamp or device model. A single AI scene review sees leaves amid foliage,
soil and hands, with blur and illumination variation. This is not independent
pathology or capture verification. All 12 remain quarantined. The disease folder
names are not assumed to mean early and late blight.

The initial intake attempt failed on an unsupported keyword after downloading
the fixed sample. The recovered v2 runner uses the existing protected-reference
argument and retains exactly the same selection and bytes. The failed v1 protocol
and recovered v2 protocol remain separate. The original audit's uninformative
`image_dimensions` counter used an absent metadata key; the verifier reconstructs
correct dimensions from `width`, `height` and actual files.

The previously uninspected pepper `original.rar` now has a bounded header audit,
stopping after 128 headers. It is not a full archive inventory. A separate 128 KiB
prefix permits CRC-checked decoding of three front-of-archive images. They appear
to show one detached serrated leaf under brightness changes. Their dHash distances
are 1, 1 and 2, with aligned pixel-brightness relationships. They are not counted as
three verified independent captures.

The header path `original/Alternaria_Boltch` also matches a condition name in the
[primary Apple Leaf Pathology description](https://pmc.ncbi.nlm.nih.gov/articles/PMC10346931/).
A reformatted mirror attributes a similarly named five-class collection to the
pepper paper. Neither the mirror's attribution nor these bounded observations
verify the complete RAR's crop identity. They strengthen the provenance hold;
no archive class is mapped to bell pepper or used as a healthy class. The separate
publisher test archive remains unopened. Focused checks of the Banja and Televitis
papers did not locate a verified public original-image release suitable for import.
Source links and limitations are saved in `artifacts/next-field-evidence/research-sources.json`.

```bash
PYTHONPATH=cropcare/src cropcare/.venv/bin/python scratch/cropcare/audit_west_bengal_potato.py
PYTHONPATH=cropcare/src cropcare/.venv/bin/python scratch/cropcare/verify_calibration_data_pass.py
```

The verifier checks new image bytes, decoded fingerprints, EXIF, pepper sample
CRCs, candidate roles, calibration audit inputs, unchanged teacher and historical
protected inputs. Its saved output is `artifacts/next-field-evidence/verification.json`.
RAR helpers use rarfile 4.2 installed only in `../scratch/cropcare/tools`; the
core project dependency set is unchanged. Initial calibration code and reports
before adding per-condition metrics are preserved in
`../scratch/cropcare/calibration-initial-evidence`. No new data enters training,
no new classifier is fitted, and accepted diagnosis coverage remains zero.

## Generate scores for separate calibration roles

`calibration_scoring.py` connects a reviewed cohort to the existing model loader
and exact saved preprocessing. The calibration stage scores only fitting and
policy-selection photographs. The final stage requires a qualified frozen
calibration report with the same model, cohort, reference manifests and
whole-source holds. It scores only final photographs. Inactive array rows remain
NaN, and their photographs are never opened. The source audit still cannot
authenticate review assertions or establish independent farms.

The scorer verifies active decoded fingerprints and optional file checksums,
includes the model's exact training manifest among references, checks inputs
again after inference and refuses to overwrite an existing score archive. Each
NPZ contains logits, the complete sample order, label order and model hash. Its
JSON sidecar records input identities and active photograph hashes. These raw
classifier scores apply no quality filtering and make no diagnosis or acceptance
decision. A poor-quality photograph is not silently removed from the denominator.

Without `--model-spec`, this path scores automatic classifiers in standard model
bundles and requires unused crop hints. The supplied-crop extension below binds
the separate potato research head to its own identity. That diagnostic's saved
head and results remain unchanged.

For a future reviewed cohort, generate fitting/selection scores, then pass them
to the existing calibration command. Generate final scores only after selection
qualifies, then pass them to the fixed-policy evaluator:

```bash
PYTHONPATH=cropcare/src cropcare/.venv/bin/python -m cropcare.calibration_scoring --stage calibration --bundle MODEL.pt --cohort REVIEWED.csv --reference-manifests TRAINING.csv DEVELOPMENT.csv PROTECTED.csv --output CALIBRATION_SCORES.npz
PYTHONPATH=cropcare/src cropcare/.venv/bin/python -m cropcare.calibration_scoring --stage final --bundle MODEL.pt --cohort REVIEWED.csv --reference-manifests TRAINING.csv DEVELOPMENT.csv PROTECTED.csv --calibration-report FITTED.json --output FINAL_SCORES.npz
```

Declare any whole-source holds with the same `--held-source` arguments in scoring,
fitting and final scoring. No current real cohort qualifies. Tests use synthetic
image files and a small test model to prove role isolation, fingerprint rejection,
frozen identity checks and overwrite refusal. A separate check on two existing
development photos reproduces saved teacher probabilities within 0.00000012.
It scores no new field candidates or protected photographs. The full suite passes
146 tests in `../scratch/cropcare/calibration-scoring-full-tests.log`.

## Check the ancestry of a paper-linked potato release

The [EF-SSD paper](https://www.nature.com/articles/s41598-025-33423-7) links a
public Drive folder and describes Indian field collection during 2023 and 2024.
The connected Drive tools retrieved the first 100 file records from each of its
three class folders. This is a partial inventory, not a random sample of the
complete release. Four fixed file-size quantiles per listed folder were selected
before pixel inspection or inference, for 12 photographs total.

Among the 100 listed early-blight entries, 96 names and sizes match the original
Tanzania archive. All four selected early-blight photographs were compared with
the original archive members, using bounded downloads, CRC checks and full byte
and SHA256 comparisons. All four are byte-identical. They retain Samsung
SM-A032F EXIF from February 2023. This contradicts treating those files as verified
new Indian DSLR captures. It does not establish the identity of every file in the
linked release. The eight selected late-blight and healthy photos lack original
capture dates and device identifiers. Five of the 12 selected photographs overlap
existing project data under the current fingerprint rule.

All 12 remain quarantined. No separate image-release license, authoritative
per-image source table or new independent capture groups were verified. Article
access terms are not substituted for dataset terms. The sample receives no model
inference and adds no training photographs. The saved selection and audit are in
`artifacts/next-field-evidence/efssd-selection.json` and
`artifacts/linked-potato-release-audit/audit.json`.

Two further primary-source checks also remain unresolved. The University of
Diyala page describes 20 healthy pepper leaves, but its linked leaf archive
returns HTTP 404. Exact bell-pepper identity and image-use terms remain unverified.
The Tomato-DD article names target spot and describes mixed public and collected
images, but its availability statement says no datasets were generated or
analysed, and the retrieved full article supplies no usable original-image link.
Neither source fills a missing class. URLs and decisions are recorded in
`artifacts/linked-potato-release-audit/other-source-findings.json`.

```bash
PYTHONPATH=cropcare/src cropcare/.venv/bin/python scratch/cropcare/audit_linked_potato_release.py
PYTHONPATH=cropcare/src cropcare/.venv/bin/python scratch/cropcare/verify_resumed_field_work.py
```

The first runner reuses the materialized Drive metadata and fixed image sample;
it does not repeat Drive discovery. The verifier checks the actual sample bytes,
quarantine fingerprints, original archive comparisons, frozen experiment inputs
and scoring parity. Its output is
`artifacts/linked-potato-release-audit/scoring-verification.json`. The reference
classifier, potato research head and protected manifests remain unchanged.

## Bind the supplied-crop model to calibration

`calibration_model.py` removes the gap between the saved potato research head and
the separate calibration workflow. All three commands accept an optional
`--model-spec`. The specification binds the exact teacher, research head, head
training manifest and inference implementation. Its own file hash identifies
the composite model in score archives and calibration/final reports. A correction
head cannot reuse the automatic teacher's score identity. The teacher's training
manifest and the head's training manifest must both appear among references.

The saved specification is
`artifacts/supplied-crop-calibration/model.json`. It preserves the existing
teacher and supplied-crop potato residual. It creates no newly trained model and
does not promote the research head. Specification checks detect changed artifacts
or code; they do not authenticate a dataset's capture or pathology claims.

For the supplied-crop mode, each cohort row records `crop_input_origin` and
`supplied_crop`. Use `observed_user` with a supported recorded crop, or `not_used`
with an empty hint. The scorer never reads the reference label or filename to
construct a crop hint. All declared rows, including unopened final rows, must
follow that metadata contract. Correct known crop values in the historical
diagnostic cannot be relabelled as actual user observations.

Raw logits reproduce the existing crop-local softmax and apply the residual only
for a potato hint. Other-crop logits are negative infinity. Missing hints retain
the joint teacher. A wrong hint retains its incorrect exclusion. Temperature
fitting refuses a reference condition excluded by that hint rather than silently
discarding the example or repairing its crop. Wrong-hint selection/final cases
remain errors when accepted. Conditional scores alone cannot verify crop identity.

Append the same specification to scoring, calibration fitting and final evaluation:

```bash
PYTHONPATH=cropcare/src cropcare/.venv/bin/python -m cropcare.calibration_scoring --stage calibration --bundle TEACHER.pt --model-spec cropcare/artifacts/supplied-crop-calibration/model.json --cohort REVIEWED.csv --reference-manifests TEACHER_TRAINING.csv HEAD_TRAINING.csv DEVELOPMENT.csv PROTECTED.csv --output CALIBRATION_SCORES.npz
PYTHONPATH=cropcare/src cropcare/.venv/bin/python -m cropcare.calibration --bundle TEACHER.pt --model-spec cropcare/artifacts/supplied-crop-calibration/model.json --cohort REVIEWED.csv --reference-manifests TEACHER_TRAINING.csv HEAD_TRAINING.csv DEVELOPMENT.csv PROTECTED.csv --scores CALIBRATION_SCORES.npz --output FITTED.json
```

Final scoring and evaluation still require the same frozen qualified policy and
exact cohort/reference identity. No current cohort qualifies, so no actual field
temperature or threshold has been fitted. Use the verifier for existing-photo
parity checks:

```bash
PYTHONPATH=cropcare/src cropcare/.venv/bin/python scratch/cropcare/verify_supplied_calibration.py
```

The verification output is
`artifacts/supplied-crop-calibration/verification.json`. Its six correct, missing
and wrong-hint cases use two already inspected development photos. They are
implementation checks, not new crop-input observations or independent evidence.
Historical verification files retain their previous code hashes; the new report
records this extension's implementation identity.
The full suite passes 151 tests in
`../scratch/cropcare/supplied-calibration-full-tests.log`. The six real-photo
checks match saved experiment probabilities within 0.000000033.

### Status of the six field-improvement steps

| Step | Current status | Work still needed |
| --- | --- | --- |
| Verified field expansion | Incomplete | Weak tomato conditions, healthy bell-pepper provenance, maize source generalization, scarce spider-mite data, and independent potato confirmation. |
| Separate evaluation protocol | Implemented in code, not populated with qualifying data | Reviewed disjoint fitting, selection and final capture cohorts. Digital Green remains protected. |
| Supplied-crop comparison | Development diagnostic complete | Actual independently recorded user crop inputs, including wrong and missing inputs. The 108/121 result is an optimistic known-crop diagnostic. |
| Targeted candidate | Teacher and potato residual preserved | A targeted comparison justified by the all-condition assessment, with matched controls and explicit checks on every condition. |
| Uncertainty behavior | Scoring, calibration and fixed-policy evaluation implemented | Fit on qualifying data, report the achievable coverage without a percentage floor, and test unsupported/poor-quality inputs. Current acceptance remains zero. |
| Fresh final evidence | Incomplete | Qualify and freeze a policy, then score a separately reserved cohort once. Inspected results become regression evidence after further changes. |

## Acquire and audit further potato source photographs

The October 27 intake downloaded the complete publisher archives for
[Holeta v2](https://data.mendeley.com/datasets/v4w72bsts5/2) and
[BARI v1](https://data.mendeley.com/datasets/d5b3fzpw3g/1), then checked a fixed
eight-photo sample from the publisher-linked
[SFLD v1](https://data.mendeley.com/datasets/sd5m3mgvvx/1) original branch.
All publisher archive sizes and SHA256s match. The source pages record CC BY 4.0
terms. File checks and publisher statements do not independently verify disease
labels, original capture identities or farm independence.

| Source | Files checked | Distinct decoded images | Main finding |
| --- | ---: | ---: | --- |
| Holeta | 430 | 429 | 363 healthy and 67 late-blight files, versus the publisher's stated 363 and 63. All checked images are 256x256 and lack original capture timestamps. |
| BARI `orig_` branch | 84 | 72 | The full ZIP contains 2,351 JPEGs, including 2,267 `aug_` files. The original-named branch has only four distinct healthy images and 20 late-blight images. It does not supply the claimed complete 804 original captures. |
| SFLD fixed sample | 8 | 8 | Four healthy and four late-blight JPEGs. Seven exceed the current model's 16-million-pixel input limit. All lack capture timestamps/device IDs; visual review mostly shows isolated leaves on white backgrounds. |

The combined intake contains 522 files and 509 distinct decoded images. The
existing exact/dHash fingerprint rule finds no overlap with the declared training,
protected and prior candidate references for the checked files. This rule does
not detect every crop, transformed duplicate or source-pretraining overlap.
No new verified early-blight examples were obtained. Potato viruses and bacterial
soft rot remain unsupported conditions rather than early/late-blight labels.

The first Holeta extraction backend failed on 24 members. An independent
libarchive reader recovered all 430 files and verified every length and CRC.
Those failures were a local reader limitation, not evidence of archive damage.
The earlier 406-file audit and code snapshots remain preserved. The complete
current audit is `artifacts/original-potato-intake/complete/audit.json`.

The SFLD publisher's 133-byte link file leads to an original-image tree containing
transformation PNGs alongside JPEGs. Drive connector listings expose at most 100
entries. The browser's public listing supplied 35 visible late-blight JPEG names,
from which four were selected before pixels or inference. The healthy listing
contains 32 original-named JPEGs. This is a partial late-folder inventory and a
bounded sample, not an inventory of all SFLD original captures. Its current report
is `artifacts/original-potato-intake/sfld/audit.json`.

All candidates remain quarantined. Holeta stays intact as one unresolved
collection. BARI and SFLD share a conservative collection-family guard pending
clarification of their relationship. They are not treated as independent releases
for splitting. These two unresolved families cannot populate separate training,
development, calibration-fit, policy-selection and final roles without verified
finer capture identities.

`artifacts/original-potato-intake/unassigned-review.csv` records the actual
candidate files, fingerprints and collection families. It leaves all study roles
unassigned, capture IDs empty, and label/capture review assertions false. Known
publisher license evidence is recorded. No user crop observation is manufactured
from a reference label. Reruns preserve review notes and refuse to overwrite
edited role, crop-input or evidence fields. This is a review queue, not a set of
reviewed or admitted cohorts.

The verifier records the exact outstanding source-owner questions, including
complete originals, derivative links, diagnosis verification and anonymized
capture groups. The tomato numeric mapping and healthy bell-pepper provenance
remain unresolved. The current Gmail connection again returns 404 for the
historical requests and its profile differs from the historical sender, so reply
status cannot currently be verified. This observation is saved separately in
`artifacts/source-clarification/owner-reply-check-2026-10-27.json`; no email was
resent or new external message sent.

```bash
PYTHONPATH=cropcare/src cropcare/.venv/bin/python scratch/cropcare/inspect_new_potato_archives.py
PYTHONPATH=cropcare/src cropcare/.venv/bin/python scratch/cropcare/recover_holeta_archive.py
PYTHONPATH=cropcare/src cropcare/.venv/bin/python scratch/cropcare/audit_original_potato_sources.py
PYTHONPATH=cropcare/src cropcare/.venv/bin/python scratch/cropcare/audit_sfld_original_branch.py
PYTHONPATH=cropcare/src cropcare/.venv/bin/python scratch/cropcare/verify_original_potato_intake.py
```

The scripts reuse downloaded bytes and refuse changed source identities. The SFLD
runner uses the already materialized fixed Drive sample; it does not repeat cloud
discovery. Archive helpers rarfile 4.2 and libarchive-c 5.3 remain in workspace
scratch, outside the core dependency set. Context7 did not resolve the Python
libarchive wrapper; its official repository documented the independent reader.
The final verification report is `artifacts/original-potato-intake/verification.json`.
Ten relevant intake and capture tests pass in
`../scratch/cropcare/original-potato-intake-tests.log`.

No new candidate image receives model inference. The teacher, retained potato
head, training partitions and protected manifests remain unchanged. Targeted
training, real calibration and fresh final evaluation remain gated on qualifying
data. The previous potato result and zero accepted-diagnosis coverage do not
change as a result of acquiring or auditing these files.

## Rebalance all 19 conditions

The October 27 assessment restores the full tomato, potato, maize and bell-pepper
scope. `artifacts/all-condition-assessment/condition-summary.csv` has one row per
condition. It separates photograph records, distinct decoded images, duplicate
groups, actual teacher sampling, available research expansions, recall, precision,
F1, major confusions and inspected PlantWild evidence. `condition-support.csv`
breaks support down by source and partition. `condition-metrics.csv` separates
automatic classification from the optimistic known-crop diagnostic. Capture-group
counts are unknown where no verified identities exist. File records and hash
groups never become independent captures by assumption.
Here, field follows the historical non-PlantVillage source designation, including
web-sourced PlantDoc. It does not certify original farm capture or correct labels.

The assessment reuses saved predictions. It opens no protected photographs,
changes no partitions, fits no model and selects no threshold. The teacher sampler
reconstructs 6,966 training groups. Saved teacher caches have identical decisions
and differ by at most 0.000001014 in probability. All four research arms retain
NaN non-validation predictions. The matched comparisons verify identical cohort
identities and report every condition's recall regression, including changes
smaller than historical rejection tolerances.

| Automatic teacher, original field development | Support | Accuracy | Macro F1 |
| --- | ---: | ---: | ---: |
| Tomato | 194 | 74.74% | 0.6651 |
| Potato | 86 | 77.91% | 0.6698 |
| Maize | 453 | 92.94% | 0.9206 |
| Bell pepper | 10 | 100.00% | 1.0000 |
| Combined | 743 | 86.54% | 0.7348 |

Macro F1 averages reference conditions represented in each cohort. The combined
field cohort measures 16 conditions. Healthy bell pepper, tomato target spot and
spider mites are absent. Bell pepper has only bacterial-spot examples, so its
100% accuracy does not evaluate the healthy-versus-diseased decision. Healthy
exact-diagnosis accuracy is 99.18%, versus 80.36% for diseased leaves. Fifteen
diseased leaves are predicted healthy and two healthy leaves are predicted
diseased. Only 12 of 100 errors involve the wrong crop. Supplied crop information
cannot address most disease confusions by itself.

The priorities follow these gaps rather than equal crop quotas:

1. **Tomato disease evidence.** Bacterial spot is correct on 7/23 original field
   groups, early blight on 6/12, leaf mold on 8/15, and Septoria on 17/27.
   Bacterial spot and Septoria account for 15 reciprocal errors. Verify targeted
   source labels and parent-photo relationships before another parameter search.
   Target-spot numeric IDs remain unresolved. Spider mites have two original field
   training groups and no field development support.
2. **Healthy bell pepper.** Obtain original bell-pepper images with a healthy-label
   basis and usable rights. Existing reused PlantVillage images, chilli cultivars
   and neutral leaf folders do not fill this gap. The new bounded literature check
   rejects LeafNet's healthy-pepper class as new field evidence because its own
   Table 2 attributes all 350 images to PlantVillage. Another desert-greenhouse
   paper lists 1,309 healthy peppers, but its main dataset combines public and web
   sources and requires access/provenance clarification.
3. **Maize generalization.** The high development score is collection-dependent.
   Earlier frozen-head source withholding reduced CD&S accuracy from 92.63% to
   37.89% and Bangladesh maize from 91.79% to 22.49%. Those are matched frozen-head
   diagnostics, not adapted-teacher trial results. Teacher northern-blight recall
   on inspected PlantWild is 46/126 (36.51%), despite 48/48 original development
   groups. Audit an additional original source without using regression scores to
   choose candidate parameters.
4. **Potato confirmation.** Preserve the teacher and conditional correction. On
   added development, the automatic correction retains 94/121 correct versus
   90/121 for its teacher. Early blight improves from 17/35 to 21/35 and healthy
   from 31/39 to 33/39, while late blight regresses from 42/47 to 40/47. On old
   field data it corrects one error and introduces none. The 108/121 supplied-crop
   result uses reference crop metadata. It is not observed farmer-input behavior.
   Independent confirmation remains necessary, but another potato search is not
   the default next experiment.

### Begin targeted tomato and maize source verification

The new tomato intake audits both named healthy and bacterial-spot TLID v2
archives: 2,688 and 2,395 files. Complete publisher SHA256s and every extracted
member CRC pass. The [publisher paper](https://doi.org/10.5753/jbcs.2025.4581)
reports visual class confirmation by an agronomic engineer and collection on three
Brazilian properties. It also states that leaf images were cropped and resized
from larger branch photographs. Per-image parent, plant, property and session
links remain unavailable. The paper's class names and counts match these two
archives; numeric IDs are not borrowed from the unrelated Bangladesh source.

The audit finds 2,686 distinct healthy images in 2,552 hash groups and 2,385
distinct bacterial-spot images in 2,380 groups. Fourteen near-duplicate components
contain conflicting labels, affecting 64 files. None is an exact decoded
cross-label match. These are review flags, not confirmed label errors. Conservative
date/duplicate guards connect 4,778 files into one unresolved component. The
remaining guards do not establish independent farms. No random file split is
created, and no 32x32 PTLID patches are downloaded or counted as captures.

The maize intake inventories all 2,355 images and named binary annotations in the
[University of Pretoria release](https://researchdata.up.ac.za/articles/dataset/Diseases_of_maize_in_the_field/20237613).
It finds 630 pure GLS, 140 pure northern-blight and 107 pure common-rust records.
Another 891 records have multiple flags. Southern rust, PLS, unknown conditions
and mixed labels are not collapsed into supported single-disease classes.
Twelve filenames were fixed before pixels or inference. All sampled ZIP CRCs
and overlap checks against the declared references pass. All 12 retain original
EXIF timestamps across five observed days, linked into four conservative guards.
Those guards are not verified captures. Three no-foliar-symptom samples remain
unmapped pending healthy-label clarification. The 10.76 GB archive's full MD5 is
not verified; the bounded sample and central directory are verified separately.
A transfer timeout was diagnosed, and the same selected files resumed using
smaller ranges. The failed attempt is preserved.

All 5,095 newly audited files stay quarantined and receive no predictions.
`artifacts/four-crop-source-audit/source-evidence.json` records source claims,
contradictions and outstanding questions. Each source has a candidate review CSV,
capture guards and verification report. Existing review notes survive intake
reruns. `scratch/cropcare/verify_four_crop_work.py` rehashes the actual candidate
files and checks the census, source pins, teacher, potato correction and declared
training/protected references.

The next controlled tomato comparison can use an unresolved collection only as
one training source after label-conflict and rights review. Leaf derivatives must
remain linked or conservatively held together, with source weight bounded. Such
a training-only source must not also supply development, calibration or final
rows. Missing parent links block claims about independent support and finer
splits; they do not make every derivative unusable for source-level research.
Keep new maize data unassigned until full cohort overlap, label and capture audit.

Evaluate any candidate on all four crops, every supported condition, each original
source, the added tomato cohort and the preserved potato cohort. Compare the same
crop-input mode and photographs against a matched control. Retain the potato
correction where compatible and report any lost gains. Stochastic fine-tuning
requires three-seed confirmation before further frozen regression evaluation.
Repeated deterministic head fits do not provide new confirmation evidence.

Calibration fitting, acceptance-policy selection and final evaluation remain
separate. Actual supplied-crop inputs must be recorded independently of reference
labels, including wrong and missing inputs. Maximize accepted coverage passing the
existing error and evidence checks, with no fixed percentage floor. Historical
wording about a required minimum coverage target is superseded. Current coverage
remains zero, and no qualifying calibration/final cohort is populated.

Reproduce the completed work from the repository root:

```bash
PYTHONPATH=cropcare/src cropcare/.venv/bin/python scratch/cropcare/assess_all_conditions.py
PYTHONPATH=cropcare/src cropcare/.venv/bin/python scratch/cropcare/stage_tomato_greenhouse_source.py
PYTHONPATH=cropcare/src cropcare/.venv/bin/python scratch/cropcare/stage_maize_field_source.py
PYTHONPATH=cropcare/src cropcare/.venv/bin/python scratch/cropcare/verify_four_crop_work.py
```

Implementation completed: the all-condition assessment and targeted source audits.
Development improvements demonstrated: historical potato gains retained, with the
late-blight regression stated above; no new model gain from this work. Independent
field performance demonstrated: none added. PlantWild remains an inspected web
regression, and reserved CD&S covers two diseases from a training collection.
Work blocked or not yet qualified: missing bell-pepper provenance, target-spot IDs,
spider-mite coverage, source parent/capture links, reviewed conflict components,
actual crop-input observations and independent calibration/final cohorts.

Verification: 175 tests pass with three existing dependency warnings. The saved
test log is `../scratch/cropcare/all-condition-tests.log`. The source verifier
rehashes all 5,095 candidate files and confirms the preserved model/data inputs.
These software checks do not demonstrate better classification or field readiness.
