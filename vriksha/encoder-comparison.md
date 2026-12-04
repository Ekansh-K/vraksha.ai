# Field encoder comparison

## Full dataset results

All seven encoders processed the full verified development manifest and fit new heads. DINOv3-Base led when every training collection was available. DINOv2-Base led on mean macro F1 when the evaluation collection was withheld.

| Frozen encoder | Overall validation accuracy | Field accuracy with collection included in training | Mean macro F1 on withheld field collections |
| --- | ---: | ---: | ---: |
| DINOv3-Base | 95.28% | 89.92% | 0.442 |
| DINOv2-Base | 94.95% | 89.72% | 0.466 |
| DINOv3-Small | 94.24% | 89.31% | 0.401 |
| DINOv2-Small | 94.05% | 88.61% | 0.319 |
| EfficientNet-B0 | 91.27% | 84.48% | 0.318 |
| MobileNetV3-Large | 91.11% | 85.08% | 0.239 |
| MobileNetV3-Small | 88.97% | 83.87% | 0.204 |

The overall column includes 2,652 PlantVillage and 992 field validation rows. To compare on identical field cases, DINOv3-Base scored 657/753 on the duplicate-group representatives when training included their collections, and 336/753 when it withheld each collection. All seven scored 0/21 on held-out PlantDoc bacterial spot. DINOv3-Base recognized 1/80 healthy tomato cases in the Bangladesh holdout. The other six recognized zero. [Full per-source and per-condition results](../scratch/field-encoder-full/results.json)

## Earlier capped comparison

**DINOv2-Base had the highest mean field macro F1. DINOv3-Small is the first candidate for a CPU service benchmark.** It improved mean field macro F1 from 0.330 to 0.406 against DINOv2-Small and reduced median CPU forward time from 192 ms to 157 ms. EfficientNet-B0 was the strongest compact CNN.

| Frozen encoder | Mean field macro F1 | CPU p50 | CPU p95 |
| --- | ---: | ---: | ---: |
| DINOv2-Base | 0.455 | 634 ms | 664 ms |
| DINOv3-Base | 0.434 | 498 ms | 517 ms |
| DINOv3-Small | 0.406 | 157 ms | 163 ms |
| EfficientNet-B0 | 0.347 | 49 ms | 55 ms |
| DINOv2-Small | 0.330 | 192 ms | 202 ms |
| MobileNetV3-Large | 0.259 | 29 ms | 35 ms |
| MobileNetV3-Small | 0.215 | 17 ms | 19 ms |

The rank varied by collection. DINOv3-Base led on PlantDoc at 0.315 macro F1, while DINOv2-Base led on Bangladesh maize and Indonesian potato at 0.520 and 0.747. All seven scored 0/80 correct on the held-out Bangladesh healthy-tomato collection. Across encoders, 1/21 was the best PlantDoc bacterial-spot recall. Those results keep all seven within research use. The earlier two-condition PlantDoc study used a different train/test task, which explains why its MobileNetV3-Large result does not rank the encoders here.

The MobileNetV3-Small rerun reproduced all predictions after moving photo preprocessing outside the per-encoder loop. The four pinned DINO checkpoints also passed a CPU feature shape and finiteness check. Full counts, per-condition recall and paired comparisons are in [the saved results](../scratch/field-encoder-comparison-v2/results.json).

## Comparison design

Compare frozen DINOv2 ViT-S/14 and ViT-B/14, DINOv3 ViT-S/16 and ViT-B/16, MobileNetV3-Small and Large, and EfficientNet-B0. Each model receives a 224-pixel, aspect-preserving whole-photo view with the same normalization. The transformer descriptor combines the normalized class token and mean image-patch tokens. It excludes DINOv3 register tokens. The CNN descriptor uses normalized pooled features. Model checkpoints and revisions appear in the result JSON. [DINOv2](https://github.com/facebookresearch/dinov2) · [DINOv3](https://github.com/facebookresearch/dinov3) · [timm ViT-S/16](https://huggingface.co/timm/vit_small_patch16_dinov3.lvd1689m) · [timm ViT-B/16](https://huggingface.co/timm/vit_base_patch16_dinov3.lvd1689m)

Fit the same 19-condition logistic head for each encoder, with regularization fixed at C=10. Hold out one complete field collection per fold and remove overlapping training groups, image hashes and capture guards. Cap training at 96 duplicate groups per label and use the existing source and class weights. Score each collection's development validation groups. Macro F1 covers labels present in that collection's validation data, and the headline gives each collection equal weight.

The run used 5,690 unique manifest rows across all training and validation folds. The validation folds scored 753 group-source cases across five collections. The source holdouts reuse the project's duplicate checks. Farm and session independence remain unverified.

Feature extraction uses CUDA. The CPU measurement times one preprocessed image at a time after warmup with two PyTorch threads. It excludes image decoding, preprocessing, the classifier head, and HTTP. The available development data does not contain independently reviewed user taps or paired phone close-ups.

## Reproduce the comparison

Install the foundation and encoder-study extras. Use the restored, combined version 2 development manifest from the [collection baseline](docs/collection-baseline.md).

```powershell
python -m pip install -e './vriksha[foundation,encoder-study]'
python vriksha/scripts/compare_field_encoders.py --manifest cropcare/artifacts/bangladesh-maize-v2/development.csv --output scratch/field-encoder-capped-replay
```

Use `--device cpu` if CUDA is unavailable. The runner decodes and preprocesses the selected photos once, using about 3.2 GiB for the shared inputs on the current cohort. A repeated run with the same protocol reads completed encoder reports from the output directory. Use a new directory when changing the protocol. Per-source reports contain condition recall, confusion matrices, and paired accuracy comparisons against DINOv2-Small.

## Run every verified row

The original run capped training at 96 groups per label. The full run uses all 22,551 training rows and scores all 3,644 validation rows, including PlantVillage and the five field collections. The manifest contains 25,531 distinct files and some repeated rows. Validation still reports one representative per duplicate group for paired field comparisons. The all-row scores remain available separately.

The full run fits one head with every training collection represented and five more heads that each exclude an entire field collection and its linked records. The encoders and validation images are the same across arms. Protected tests and quarantined data remain outside the development manifest.

```powershell
python vriksha/scripts/compare_field_encoders.py --manifest cropcare/artifacts/bangladesh-maize-v2/development.csv --output scratch/field-encoder-full --all-data --amp --batch-size 64
```

All seven encoders use the same CUDA autocast setting in this run. CPU timing still uses float32. The full run caches normalized inputs on disk and needs about 14.7 GiB of disk space for the cache. Use `--device cpu` without `--amp` if CUDA is unavailable.

## Follow-up on unfamiliar collections

The follow-up used the same 753 validation groups across five development
collections for every method. Each fit excluded the evaluation collection and
its linked groups. The runs used the existing development manifest and all
19 condition labels. Macro F1 averages over the labels present in each
collection, then over the five collections.

Training-only removal of source differences gave the largest gain. For each
condition present in more than one training source, the runner measures how
the mean feature vector changes by source. It finds up to four shared
directions in those differences and reduces their contribution by 75%.
It applies the same adjustment to training and validation features before
fitting or scoring the weighted logistic head. Background shortcuts offer
one motivation for this test. The study does not identify which visual
properties the adjustment removed. [PlantVillage background study](https://arxiv.org/abs/2206.04374)

| Encoder and maximum training groups per label | Balanced logistic head | Remove source differences |
| --- | ---: | ---: |
| DINOv2-Small, 500 | 0.324 | 0.409 |
| DINOv2-Small, 96 | 0.353 | 0.424 |
| DINOv2-Base, 32 | 0.409 | 0.433 |

With DINOv2-Small at the 500-group cap, correct predictions improved from
8/47 to 24/47 on Indonesian potato and from 60/176 to 68/176 on PlantDoc.
Irish potato fell from 73/121 to 66/121. With the 96-group cap, PlantDoc
Septoria improved from 11/24 to 17/24. Held-out Bangladesh healthy tomato
improved from 0/80 to 4/80, and PlantDoc bacterial spot stayed at 0/21.
The smaller training cap and second encoder reuse the same evaluation
groups. The gains establish a development result with remaining crop-specific
regressions.

On DINOv2-Base at 32 groups per label, colour augmentation scored 0.414,
the original plus an automatically cropped green region scored 0.414,
and averaging the Small and Base prediction scores scored 0.382.
Colour augmentation and the crop left the counts unchanged for the three
target tomato outcomes in that comparison. Extra field weight and
source-balanced class prototypes lowered mean F1 in all three head studies.
Even a correct crop supplied from reference metadata left held-out healthy
tomato at 0/80 with both crop-based controls. User taps and same-leaf
close-ups require paired field photos.

Use `run_collection_transfer.py` with the verified development manifest and
the preserved DINOv2-Small feature cache. Each mode writes the input
identity, per-condition metrics, and paired intervals to its own output
directory. The Small head study fits on CPU. The Base runs extract new
features with CUDA autocast.

```powershell
$manifest = 'cropcare/artifacts/bangladesh-maize-v2/development.csv'
$features = 'cropcare/artifacts/bangladesh-maize-v2/dinov2-6fae19f5aa9d.npy'
python vriksha/scripts/run_collection_transfer.py --manifest $manifest --features $features --mode heads --max-per-class 500 --output scratch/transfer-heads-500
python vriksha/scripts/run_collection_transfer.py --manifest $manifest --features $features --mode heads --max-per-class 96 --output scratch/transfer-heads-96
python vriksha/scripts/run_collection_transfer.py --manifest $manifest --features $features --mode views --max-per-class 32 --output scratch/transfer-views-32
python vriksha/scripts/run_collection_transfer.py --manifest $manifest --features $features --mode base-heads --max-per-class 32 --output scratch/transfer-base-heads-32
```

## Separate crop and symptom predictions

The next experiments kept the same five outer folds and 753 validation
groups. One head predicts the crop. A second head pools catalog examples
across crops to predict whether the image shows a supported symptom.
The original 19-way head ranks conditions within each resulting group.
Both extra heads use image features and training labels. They receive
no validation crop hint. A separate version pools healthy, bacterial-spot
and other-condition examples, then keeps only the crop and condition
combinations present in the catalog.

The projection refinement chooses its rank and shrinkage by withholding
one of the available training collections at a time. The outer validation
collection plays no part in choosing the setting. This follows the
training-domain selection principle studied in DomainBed. [DomainBed](https://arxiv.org/abs/2007.01434)

| DINOv2-Small, up to 96 training groups per label | Mean macro F1 |
| --- | ---: |
| Balanced logistic baseline | 0.353 |
| Fixed source projection | 0.424 |
| Projection selected using training sources | 0.433 |
| Average original and fixed-projection scores | 0.376 |
| Scale features by within-condition variance | 0.351 |
| Separate source prototypes | 0.253 |
| Pooled symptom head | 0.466 |
| Separate crop and symptom heads | 0.532 |
| RBF SVM | 0.300 |

Separate crop and symptom heads raised Bangladesh healthy tomato from
0/80 to 10/80 and PlantDoc Septoria from 11/24 to 13/24. PlantDoc
bacterial spot stayed at 0/21. These folds have been inspected repeatedly,
so the results measure development transfer. The predicted scores
are uncalibrated and carry no approval to display labels in the app.

With the same Small embeddings and training cap, combining the fixed source
projection with separate crop and symptom heads raised mean macro F1 to
0.560. Healthy tomato reached 15/80 and Septoria reached 17/24. The version
pooling bacterial spot explicitly scored 0.540, recognized 1/21 bacterial-spot
cases, and classified three other PlantDoc cases as bacterial spot. A single
head predicting the crop and symptom status jointly scored 0.420.

The full DINOv2-Base cache contains 26,195 development descriptors. Each
outer fold used all eligible training rows. Its logistic control reproduced
all 753 historical predictions on the same validation groups.

| DINOv2-Base, all eligible training rows | Mean macro F1 across five collections |
| --- | ---: |
| Balanced logistic baseline | 0.466 |
| Fixed source projection | 0.466 |
| Projection selected using training sources | 0.472 |
| Average original and fixed-projection scores | 0.467 |
| Scale features by within-condition variance | 0.460 |
| Separate source prototypes | 0.356 |
| Pooled symptom head | 0.501 |
| Separate crop and symptom heads | 0.550 |
| Pooled healthy and bacterial-spot head | 0.494 |
| Separate crop and three-way symptom heads | 0.571 |

Adding the fixed projection to the three-way head was tested separately on
the two tomato evaluation collections with all eligible Base training rows.
Healthy tomato rose from 0/80 to 23/80, and Septoria rose from 6/24 to 12/24.
False healthy tomato predictions on the 104 diseased tomato cases in
PlantDoc fell from 28 to 18. Bacterial spot stayed at 0/21, with one false
bacterial-spot call. The combination remains unmeasured on the other three
full-training folds. Healthy tomato and diseased tomato were tested in
different collections, so the counts leave performance on mixed symptoms
from a new site open.

```powershell
$manifest = 'cropcare/artifacts/bangladesh-maize-v2/development.csv'
$small = 'cropcare/artifacts/bangladesh-maize-v2/dinov2-6fae19f5aa9d.npy'
$base = 'scratch/transfer-refinement-replay/base-cache/features.npy'
python vriksha/scripts/cache_transfer_features.py --manifest $manifest --image-cache scratch/field-encoder-full/inputs.npy --output scratch/transfer-refinement-replay/base-cache
python vriksha/scripts/run_transfer_refinement.py --manifest $manifest --features $small --output scratch/transfer-refinement-replay/small
python vriksha/scripts/run_transfer_refinement.py --manifest $manifest --features $small --factorial --output scratch/transfer-refinement-replay/small-combined
python vriksha/scripts/run_transfer_refinement.py --manifest $manifest --features $base --all-data --output scratch/transfer-refinement-replay/base-all
python vriksha/scripts/run_transfer_refinement.py --manifest $manifest --features $base --all-data --factorial --sources field_tomato_bd plantdoc --output scratch/transfer-refinement-replay/base-tomato-combined
```

The cache records its manifest, input tensor and output feature checksums,
encoder revision, and runtime versions. The result files contain the exact
validation row lists, held-collection confusion matrices, and paired
accuracy intervals.

## Symptom prediction after crop selection

The Android app now asks the user to choose the crop before capture or
gallery import. The development study routes each photo to its chosen
crop's condition classifier. It fits no crop predictor. To measure
performance under correct selection, it supplies the reference crop
for each of the same 753 held-collection validation groups.

| Method | DINOv2-Small, 96 groups per label | DINOv2-Base, all eligible rows |
| --- | ---: | ---: |
| Condition head for the selected crop | 0.352 | 0.434 |
| Add the pooled healthy, bacterial-spot, and other-condition head | 0.601 | 0.613 |
| Reduce source differences before the condition head | 0.455 | 0.468 |
| Reduce source differences and add the pooled symptom head | 0.628 | 0.632 |

With the combined method, Base recognized 25/80 healthy tomato and 12/24
Septoria cases. Its crop-specific control recognized 0/80 and 10/24,
respectively. Base bacterial spot stayed at 0/21. Small recognized
31/80 healthy tomato, 18/24 Septoria, and 1/21 bacterial-spot cases.
Four other PlantDoc cases were called bacterial spot in the Small run.
On the 104 diseased tomato groups in PlantDoc, false healthy calls fell
from 29 to 20 for Base and from 24 to 8 for Small.

The study tried each of the other three crops on each photo. Base's
combined method gave a top score of at least 0.80 in 1,334 of 2,259
of these deliberately wrong selections. Those scores are uncalibrated.
Before that model can return condition names, qualification must test
actual crop choices, missing choices, and unsupported images alongside
correctly selected crops.

An additional probe checks the photo against a bank of training examples
only for the selected crop. It learns similarity cutoffs from inner
training-collection holdouts. The probe passed 714/753 correct selections
and rejected 1,698/2,259 wrong choices overall. It rejected only 87/240
wrong choices on the Bangladesh healthy-tomato photos. This probe still
leaves important wrong choices unchecked and is research evidence.

```powershell
python vriksha/scripts/run_selected_crop_study.py --manifest $manifest --features $small --output scratch/selected-crop-small
python vriksha/scripts/run_selected_crop_study.py --manifest $manifest --features $base --all-data --output scratch/selected-crop-base
python vriksha/scripts/probe_selected_crop_support.py --manifest $manifest --features $base --output scratch/selected-crop-support.json
```

## Tomato bacterial spot specialist

The specialist changes only the bacterial spot score in the selected-crop
model. The other tomato scores retain their order. Four fixed fits compare
tomato-only training, extra weight for similar-looking tomato conditions,
and both of those recipes with bell pepper examples. The latter use bell
pepper for one quarter of the weight of each binary outcome. The run uses
the same 104 diseased PlantDoc tomato groups and 80 healthy Bangladesh groups
as the earlier comparison. Each fold withholds the entire collection and
its identified relatives. PlantVillage supplied all tomato bacterial spot
training groups for the PlantDoc fold, 371 in Base and 96 in the capped Small run.

| Model and method | PlantDoc bacterial spot, correct of 21 | Other PlantDoc diseases called bacterial spot, of 83 | Healthy leaves called bacterial spot, of 80 | PlantDoc Septoria, correct of 24 |
| --- | ---: | ---: | ---: | ---: |
| Small selected-crop control | 1 | 4 | 29 | 18 |
| Small tomato only | 3 | 5 | 22 | 17 |
| Small tomato, extra weight for look-alikes | 3 | 5 | 35 | 17 |
| Small tomato and pepper | 6 | 9 | 35 | 16 |
| Small tomato and pepper, extra weight for look-alikes | 6 | 8 | 38 | 17 |
| Base selected-crop control | 0 | 1 | 20 | 12 |
| Base tomato only | 0 | 0 | 24 | 13 |
| Base tomato, extra weight for look-alikes | 0 | 0 | 31 | 13 |
| Base tomato and pepper | 0 | 1 | 29 | 12 |
| Base tomato and pepper, extra weight for look-alikes | 0 | 1 | 34 | 12 |

All four Base specialists missed all 21 bacterial spot cases at the top-score
decision rule. The Base variant that used pepper and weighted look-alikes
improved bacterial spot average precision on PlantDoc from 0.314 to 0.372,
but its false calls on healthy Bangladesh leaves rose from 20 to 34. The
Small tomato-only fit reduced false bacterial spot calls on healthy leaves
from 29 to 22, while recovering only three bacterial spot cases. Its PlantDoc
bacterial spot average precision fell from 0.361 to 0.317. No specialist
earned a release change. Healthy and diseased leaves come from different
collections, and these development groups have been inspected repeatedly.
Use a fresh mixed cohort for an independent assessment.

```powershell
$env:PYTHONPATH = 'vriksha/src'
$manifest = 'cropcare/artifacts/bangladesh-maize-v2/development.csv'
$small = 'cropcare/artifacts/bangladesh-maize-v2/dinov2-6fae19f5aa9d.npy'
$base = 'scratch/transfer-refinement/base-cache/features.npy'
python vriksha/scripts/run_tomato_spot_study.py --manifest $manifest --features $small --output scratch/tomato-spot-replay/small.json
python vriksha/scripts/run_tomato_spot_study.py --manifest $manifest --features $base --all-data --output scratch/tomato-spot-replay/base.json
```
