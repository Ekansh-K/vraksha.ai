# Field-photo pilot results

November 18, 2026

**Keep the whole-photo classifier view in the research app.** Crop selection gives the user a way to identify the leaf and lets the service check detail and lighting in that region. The available classifier experiments did not support switching the model's input to a crop or adding segmentation.

## Frozen classifier

I matched the local public field package to the pinned PlantDoc detection annotations using Git blob hashes, the shared manifest's file checksums and labels, coordinate dimensions, and EXIF orientation. The development comparison contained 21 bacterial-spot and 24 Septoria cases in distinct validation groups. Forty-four had a matching publisher box. When several boxes matched the label, the runner selected the largest one. The cases contain no recorded uploader intent, verified taps, or same-leaf close-ups. [PlantDoc detection snapshot](https://github.com/pratikkayal/PlantDoc-Object-Detection-Dataset/tree/4730a233a555b30ee98e0879c63ad25d82407455)

| Frozen teacher input | Correct on 44 matched cases | Correct over all 45 |
| --- | ---: | ---: |
| Current whole plus green-region view | 22 | 23 |
| Whole photo | 21 | 22 |
| Padded publisher crop | 20 | 20 |
| Whole photo plus padded crop | 20 | 20 |

On the 44 paired cases, the crop fixed three predictions and introduced five errors relative to the current view. The change was −4.5 percentage points with a paired 95% bootstrap interval of −15.9 to +6.8. Among 29 boxes covering at most 35% of the photo, the current view scored 15/29 and the crop scored 13/29. The small-target subset also gives no reason to switch.

A separate, deterministic sample of 32 healthy Bangladesh tomato development groups returned 31/32 correct research rankings for both the current and whole-photo views. That sample has no bounding boxes and comes from a different collection than the two disease cohorts. It cannot establish a healthy false-positive rate for actual app uploads. Unscored views are listed with zero scored cases in the JSON. They are missing measurements.

## Matched classifier heads

All four encoders used the same 162 boxed training groups and 44 boxed validation groups. Each view used the same balanced logistic regression settings. The heads chose between two conditions. The frozen teacher above predicts among 19, so its accuracy is a separate comparison. The DINOv2 arm used its saved 336-pixel preprocessing. The three CNNs used 224 pixels.

| Frozen encoder with a matched head | Whole | Crop | Whole plus crop |
| --- | ---: | ---: | ---: |
| Saved DINOv2-Small | 28/44 | 29/44 | 28/44 |
| MobileNetV3-Small | 26/44 | 28/44 | 27/44 |
| MobileNetV3-Large | 30/44 | 29/44 | 29/44 |
| EfficientNet-B0 | 27/44 | 28/44 | 26/44 |

All paired intervals for crop versus whole include zero. MobileNetV3-Large had the highest aggregate result here with the whole photo. The crop reduced its bacterial-spot recall from 16/21 to 11/21 and improved Septoria recall from 14/23 to 18/23. That trade-off and the small cohort make it a CPU benchmark candidate. It is not a replacement for the preserved model.

## Simulated poor clarity

The MobileNetV3-Large follow-up compared fitting on original images with fitting on the same originals plus darkened and defocused copies. Copies shared the training weight of their original. The same 44 validation images were scored under each test condition.

| Validation input | Train on originals | Train on originals and degraded copies |
| --- | ---: | ---: |
| Original | 30/44 | 30/44 |
| Synthetic low light | 26/44 | 23/44 |
| Synthetic defocus | 21/44 | 24/44 |

The blur gain came with a low-light loss, and both paired intervals include zero. Keep the augmentation recipe out of the app's default model. The same experiment produced identical predictions on the local CPU and RTX 3050 GPU. The measured feature preparation and head-fitting block took 21.78 seconds on a two-thread CPU and 15.97 seconds with CUDA, about 1.36× faster in this run. This includes shared CPU work and disk reads. It is a local frozen-feature experiment, with no AWS timing or full neural-network training benchmark.

## Reproduce the study

Download the pinned recursive [detection tree](https://api.github.com/repos/pratikkayal/PlantDoc-Object-Detection-Dataset/git/trees/4730a233a555b30ee98e0879c63ad25d82407455?recursive=1) as `tree.json` and the corresponding `train_labels.csv` and `test_labels.csv` beside it. Prepare the public field package and retained teacher as described in the [repository README](../README.md).

```powershell
python vriksha/scripts/run_field_photo_study.py prepare-plantdoc --package path/to/field --annotations path/to/annotations --output scratch/field-photo-pilot/plantdoc-cases.json
python vriksha/scripts/run_field_photo_study.py run --cases scratch/field-photo-pilot/plantdoc-cases.json --bundle path/to/teacher.pt --output scratch/field-photo-pilot/plantdoc-frozen.json
python vriksha/scripts/run_field_photo_study.py run --cases scratch/field-photo-pilot/plantdoc-cases.json --bundle path/to/teacher.pt --output scratch/field-photo-pilot/matched-mobilenet-large.json --matched mobilenet-large --device cuda
```

Use a new output path on reruns. The other matched values are `teacher`, `mobilenet-small`, and `efficientnet-b0`. Use `--stress` for the paired low-light and blur comparison. Use `--device cpu` to run the same fit without CUDA. Detailed counts and per-case outputs from this session are in `scratch/field-photo-pilot`.

## Run the actual phone study

Use the [Android study build](../android/README.md#record-actual-user-selections-for-the-field-study) to save each original and final selection. Collect an independent reference box, the observed target selection outcome, and a true close-up of that same leaf. Keep the participant's first capture uncoached. Annotate target identity separately from the visible condition. Use null for unresolved labels. Keep all views, retries and related captures from a plant and session in one split, and reserve entirely fresh sites for eventual qualification.

The case file has a `cohort` name and a `cases` array. Each case supplies:

| Key | Meaning |
| --- | --- |
| `id`, `group`, `source`, `split` | Case identifier, capture group, collection, and `train` or `val`. |
| `label` | Reviewed catalog label such as `Tomato___Septoria_leaf_spot`, or null for unresolved or unsupported. |
| `original`, `original_sha256` | Original phone image path relative to the case file and its SHA-256. Use the image that matches the coordinate space of the app export. |
| `reference_box` | Reviewer box in normalized coordinates on the orientation-corrected upload, or null. The runner adds a 10% margin. |
| `tap_box`, `tap_target` | Final app box from the study export and independently reviewed `correct`, `wrong`, or `unreviewed`. Leave unset when unavailable. |
| `closeup`, `closeup_sha256` | Optional same-leaf close-up and checksum. |

Run the frozen comparison on the new manifest before training. The report scores the original, reference, user crop, and true close-up, tracks missing inputs and wrong-leaf selections, and records quality-gate outcomes. For a representative trial, track usable uploads, retakes, supported-condition accuracy, errors on healthy leaves, and the rate of accepted answers. For a release decision, use separate calibration and final evaluation groups.

The fresh phone trial needs independently reviewed paired captures. The existing alternate bacterial-spot source is also pending protected-set overlap checks and label review. No candidate cleared deployment qualification in this pilot.

## Selecting one leaf in a mixed JAAS photo

The JAAS v11 COCO export labels leaves as `Healthy` or `Unhealthy`. Use the
boxes to test whether the model can assess the selected leaf when both types
appear in one photo. [JAAS source audit](docs/tomato-source-review.md#jaas-greenhouse-candidate)

Fit one balanced logistic head to the verified frozen DINOv2-Base cache
using 22,551 existing development-training rows. Pool catalog labels into
healthy and symptomatic outcomes. Use the same head and 224-pixel
preprocessing for each whole photo and each leaf crop. The crop adds a 15%
margin on each side. Include only photos with both leaf types and boxes at
least 32 pixels across in both dimensions. Exclude the confirmed PlantDoc
duplicate and its identified relatives. No JAAS images enter fitting.

The study scored 190 mixed photos with 1,421 healthy boxes and 1,370
unhealthy boxes. It grouped clips by filename and detected duplicates into
161 groups. The leaf crops ranked a randomly paired unhealthy leaf over a
healthy leaf from the same photo with an area under the ROC curve of 0.763.
The group bootstrap interval was 0.734 to 0.791. A single whole-photo score
ties every pair and scores 0.500 by definition.

| Input at the uncalibrated 0.50 cutoff | Healthy leaves correct | Unhealthy leaves correct |
| --- | ---: | ---: |
| Whole photo | 172 / 1,421 | 1,258 / 1,370 |
| Selected leaf with padding | 280 / 1,421 | 1,298 / 1,370 |

The selected view helped ranking within mixed photos. It still flagged
1,141 healthy leaves as unhealthy. The study used publisher boxes and
broad labels. It leaves disease identification, actual phone selections,
independent plant identity, and any release cutoff unverified.

```powershell
$env:PYTHONPATH = 'vriksha/src'
$zip = Join-Path $env:USERPROFILE 'Downloads/Leaf and Tomato.v11i.coco.zip'
$manifest = 'cropcare/artifacts/bangladesh-maize-v2/development.csv'
$base = 'scratch/transfer-refinement/base-cache/features.npy'
$output = 'scratch/jaas-leaf-replay'
python vriksha/scripts/audit_jaas_export.py $zip --reference $manifest `
  --reference scratch/tomato-recovery/plantdoc-test/plantdoc-publisher-fingerprints.csv `
  --reference scratch/tomato-recovery/plantwild-v2/plantwild-publisher-fingerprints.csv `
  --reference scratch/tomato-recovery/cds-osf/cds-publisher-fingerprints.csv --output "$output/audit.json"
python vriksha/scripts/run_jaas_leaf_study.py $zip --audit "$output/audit.json" `
  --manifest $manifest --features $base --output "$output/leaf-study.json"
```

## Automatic tomato leaf suggestions

21 November 2026. The local Android study can propose up to four leaves on the original tomato photo. It draws numbered outlines and waits for the user to tap a box or its matching button. The user can also select manually or resize the confirmed box. When the selected area is too small or fails the current lighting and sharpness checks, the study asks for a close-up and keeps the original and its selection. [Run the Android study](../android/README.md#try-automatic-tomato-leaf-suggestions)

We fine-tuned a one-class SSDLite320 MobileNetV3 detector. JAAS healthy and unhealthy boxes were merged into a single location label. Fruit labels were excluded. Its overlap audit excluded groups that could affect the development comparison. The second fit added 162 PlantDoc development training photos with publisher `TRAIN` boxes, verified original Git hashes and dimensions, and excluded exact publisher test blobs and the evaluation groups. Both fits used six epochs, batch size eight, seed 42, the same pretrained initialization, and a fixed suggestion limit of four. [Torchvision detector](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.detection.ssdlite320_mobilenet_v3_large.html) · [JAAS audit](docs/tomato-source-review.md#jaas-greenhouse-candidate) · [PlantDoc annotation snapshot](https://github.com/pratikkayal/PlantDoc-Object-Detection-Dataset/tree/4730a233a555b30ee98e0879c63ad25d82407455)

| Locator training | Photos | Leaf boxes | First suggestion matched | Any of four matched |
|---|---:|---:|---:|---:|
| JAAS | 361 | 5,607 | 6/44 | 19/44 |
| JAAS and PlantDoc development training | 523 | 6,017 | 27/44 | 41/44 |

A match required at least 0.50 intersection over union with the publisher's reference box. The expanded fit included the reference among four suggestions on 19/21 bacterial spot and 22/23 Septoria photos. Its median and p95 local CPU proposal times were about 98 ms and 298 ms after the first image, excluding JPEG decoding, upload, and display. The second fit has seen other PlantDoc training examples. These are development photos with reference boxes as a proxy for the farmer's intended leaf. They lack fresh farm captures, intended-leaf taps, known negatives, and true close-ups, so the counts measure localization only.

On the 41 cases where a suggestion matched, we ran the frozen DINOv3-Small disease model on four views. It got 16/41 right using the whole photo, 17/41 using the first suggestion, 18/41 using the suggestion with the best reference overlap, and 16/41 using the publisher crop. The reference-matched view fixed five cases and introduced three errors relative to the whole photo. The paired 95% interval for the difference was −7.3 to +19.5 percentage points. The reference box simulates a perfect choice among proposals, and this replay leaves out the three missed leaves. It gives no clear disease accuracy gain. Real same-leaf close-ups and cases with no appropriate leaf still need field testing. The script and per-case rankings are in `scratch/tomato-leaf-prototype/`.

### Compare suggestions with the ten-class tomato model

22 November 2026. Score all 44 earlier PlantDoc reference cases with one frozen, crop-selected DINOv2-Base classifier. Fit all ten tomato labels on the prior PlantVillage and Nazirpur groups. The classifier fitting pool excluded PlantDoc. Verify the detector report and publisher boxes against their saved checksums. Apply 10% crop padding. Use the whole photo when none of the four proposals reaches 0.50 intersection over union with the publisher box. This happened on three cases. The publisher crop stands in for a correctly marked leaf. These cases do not include user taps or new close-ups.

| View | Correct / tested | Bacterial spot correct | Septoria correct |
|---|---:|---:|---:|
| Whole photo | 23/44 | 0/21 | 23/23 |
| First suggestion | 24/44 | 1/21 | 23/23 |
| Best reference match, or whole photo | 23/44 | 0/21 | 23/23 |
| Publisher crop | 24/44 | 2/21 | 22/23 |

The largest gain was one net correct call. Bacterial spot remained weak even with the publisher crop. Keep the proposal workflow for leaf selection research and retain the disease comparison as development evidence.

### Reproduce the detector study

Use the audited JAAS v11 ZIP, the verified feature-study cohort above, and its pinned PlantDoc annotations. Run without `--plantdoc-annotations` and use a different output path for the JAAS-only comparison. The commands build a local detector bundle and record the input and bundle hashes, proposal matches, and CPU timings.

```powershell
$env:PYTHONPATH = 'vriksha/src;scratch/foundation-4.46.3'
$zip = Join-Path $env:USERPROFILE 'Downloads/Leaf and Tomato.v11i.coco.zip'
python vriksha/scripts/train_leaf_proposals.py --archive $zip --audit scratch/jaas-source-audit/v11/audit.json --manifest cropcare/artifacts/bangladesh-maize-v2/development.csv --targets scratch/field-photo-pilot/plantdoc-cases.json --plantdoc-annotations scratch/field-photo-pilot --output scratch/tomato-leaf-prototype/matched-development
```

The ten-class replay also uses the baseline inputs and verified feature cache from the camera comparison below. Run it with the `$studyArgs` defined in that section.

```powershell
$proposal = 'scratch/tomato-leaf-prototype/matched-development'
python vriksha/scripts/run_tomato_proposal_classifier.py @studyArgs --targets scratch/field-photo-pilot/plantdoc-cases.json --proposals "$proposal/results.json" --output "$proposal/ten-class-views.json"
```

## Train the tomato disease classifier on selected leaves

21 November 2026. We trained three tomato classifiers on the same 883 fitting groups. All three used frozen DINOv2-Base features at 336 pixels and the same weighted logistic regression. The inputs were the whole photo, a single leaf crop, or both. Fitting used 480 PlantVillage groups and 403 screened, publisher-labeled Nazirpur groups. Both PlantDoc and the Bangladesh healthy test collection stayed out of classifier fitting. The Nazirpur groups are for research. The conflict screen excluded 127 files. [Earlier Nazirpur audit and comparison](docs/new-source-training.md#tomato-and-maize) · [DINOv2](https://github.com/facebookresearch/dinov2)

The test used 124 groups for the three target outcomes and 59 PlantDoc look-alikes. The 44 supported disease cases used publisher reference boxes with 10% padding for the crop. Reference boxes were also available for 56 of 59 look-alikes. All fitting photos and test photos without boxes used the same foliage heuristic for the crop. This is a proxy for crop-focused training and has no verified tap or true close-up labels. The sources were previously inspected during development.

| Classifier input | Macro F1 | Correct overall | Bacterial spot | Septoria | Healthy called diseased | Look-alikes with top raw score ≥0.90 |
|---|---:|---:|---:|---:|---:|---:|
| Whole photo | 0.488 | 88/124 | 0/21 | 22/23 | 14/80 | 36/59 |
| Leaf crop | 0.554 | 91/124 | 2/21 | 22/23 | 13/80 | 35/59 |
| Whole photo plus crop | 0.486 | 88/124 | 0/21 | 22/23 | 14/80 | 35/59 |

The crop arm fixed four answers and introduced one error relative to the whole-photo arm. The paired 95% group-bootstrap interval for the accuracy change was −0.8 to +6.5 percentage points. It still assigned 15 of 21 bacterial spot cases to Septoria. The raw 0.90 score is a diagnostic cutoff. On the crop arm, 35 of 79 high-score answers were correct across supported and unsupported cases. The evidence supports continuing the crop study and leaves diagnosis in photo-check mode.

We reran the existing study APK on the emulator. It saved the confirmed box after restart, offered a close-up for the small leaf, and preserved the draft during a connection loss. On the same image, the local photo API passed the whole photo and requested a close-up for the selected region. Both responses withheld a condition. This tests the app workflow. Disease model comparison remains in the research runner until there is a candidate with stronger bacterial spot and look-alike results.

```powershell
$env:PYTHONPATH = 'vriksha/src;scratch/foundation-4.46.3'
$env:HF_HOME = (Resolve-Path 'scratch/collection-baseline-hf').Path
$env:HF_HUB_OFFLINE = '1'
$out = 'scratch/tomato-leaf-classifier-replay'
$refs = (Get-ChildItem 'scratch/tomato-recovery' -Recurse -Filter '*publisher-fingerprints.csv').FullName
python vriksha/scripts/run_field_photo_study.py prepare-plantdoc --all-tomato --package scratch/collection-baseline-manifests/field --annotations scratch/field-photo-pilot --output "$out/plantdoc-boxes.json"
python vriksha/scripts/run_tomato_leaf_classifier.py --manifest cropcare/artifacts/bangladesh-maize-v2/development.csv --nazirpur scratch/new-source-training/nazirpur.json --boxes "$out/plantdoc-boxes.json" --reference $refs --output "$out/results.json"
```

## Check the existing crop before requesting a close-up

21 November 2026. The local tomato study opens the zoomed view after leaf selection. The server checks size, lighting, and sharpness on the saved photo's original crop pixels. If they pass, the existing model resizes and analyzes that crop. A failed quality check offers a camera retake or a gallery close-up of the same leaf. The original, crop selection, and optional separate close-up remain in the draft.

In a replay of 44 PlantDoc reference boxes, 40 crops passed the existing quality rules. The other four were below the minimum size for the selected area's short side. This records whether the saved crop cleared the photo check. It leaves the effect on disease classification and retake rates on farmer photos open. [Local study build](../android/README.md#try-automatic-tomato-leaf-suggestions)

The first Galaxy A73 trial exposed a blurry whole photo that passed the size, exposure, and contrast checks. The local study now also measures fine edges with Laplacian variance, without upscaling the input for that measurement. It asks for a close-up when a whole tomato photo or selected crop fails. Replaying the reported photo produced a blur retake for the whole image and its suggested crop. After the APK update, the original's hash matched and the same draft showed the blur message with camera and gallery close-up buttons on the Galaxy A73. Of the 44 development crops, 39 passed the updated check. The updated check flagged all 40 deliberately defocused copies of the initially usable crops. The reference photos and synthetic blur do not establish a field retake rate. [Focus measures study](https://www.sciencedirect.com/science/article/pii/S0031320312004736)

The larger photo supplied during the phone test passed as a whole image and also passed after the detector selected the symptomatic leaf. The smaller, blurry photo asked for a retake. At the same pixel scale, the smaller image matched the bottom-left region of the larger image within five intensity levels for 98.4% of RGB channel values. These two files support the zoom and retake workflow check. A separate camera capture and an independently reviewed condition are still needed to compare zoom with a true close-up for disease classification.

## Distinguish diseases on the selected tomato leaf

21 November 2026. The 768 × 1,312 follow-up photo passed the local quality check. Matching the original to it found 1,369 of 1,374 consistent feature correspondences at 2× scale. The aligned grayscale pixels had a correlation of 0.9976. The three uploads represent one leaf in one exposure. Use them to test zoom and blur handling.

The matched classifier run reproduced every saved baseline score. It kept the same DINOv2-Base encoder, crop and 883 original fitting groups. Two arms added 420 screened PlantVillage training groups, 60 per additional tomato condition. One used a pooled other-condition label. The other fit all ten named conditions and summed the seven extra scores when deciding whether to withhold one of the three target labels. The other two arms added variation across image patches or a binary bacterial spot and Septoria classifier. The binary arm redistributed the two disease scores while holding their sum fixed. Adding labeled examples of out-of-scope conditions is related to outlier exposure. [Outlier exposure paper](https://openreview.net/forum?id=HyxCxhRcY7)

| Model | Bacterial spot correct | Septoria correct | Healthy correct | Total correct | Macro F1 | Look-alikes given a target answer at ≥0.90 | Correct answers at ≥0.90 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Reproduced crop baseline | 2/21 | 22/23 | 67/80 | 91/124 | 0.554 | 35/59 | 35/79 |
| Patch variation | 2/21 | 22/23 | 68/80 | 92/124 | 0.558 | 25/59 | 25/56 |
| Bacterial spot and Septoria head | 2/21 | 22/23 | 68/80 | 92/124 | 0.559 | 29/59 | 28/62 |
| Pooled look-alikes | 1/21 | 22/23 | 64/80 | 87/124 | 0.517 | 14/59 | 26/45 |
| Named look-alikes | 1/21 | 22/23 | 69/80 | 92/124 | 0.537 | 10/59 | 28/43 |

The 0.90 cutoff is a fixed research stress test on uncalibrated scores. Every arm gave zero correct bacterial spot answers at that cutoff. The named arm reduced high-scoring answers on look-alikes by 25 while losing seven correct accepted answers on the same 183 groups. Its paired 95% bootstrap interval for the change on the 124 labeled target groups was −3.2 to +4.8 percentage points. The reference cases are previously inspected development data. Healthy test cases came from the Bangladesh collection and the disease examples came from PlantDoc. These comparisons leave release qualification open.

### Reproduce the classifier comparison

```powershell
$env:PYTHONPATH = 'vriksha/src;scratch/foundation-4.46.3'
$env:HF_HOME = (Resolve-Path 'scratch/collection-baseline-hf').Path
$env:HF_HUB_OFFLINE = '1'
$refs = (Get-ChildItem 'scratch/tomato-recovery' -Recurse -Filter '*publisher-fingerprints.csv').FullName
python vriksha/scripts/run_tomato_lookalike_study.py --manifest cropcare/artifacts/bangladesh-maize-v2/development.csv --nazirpur scratch/new-source-training/nazirpur.json --boxes scratch/tomato-leaf-classifier/plantdoc-boxes.json --reference $refs --baseline scratch/tomato-leaf-classifier/results.json --output scratch/tomato-lookalike-study/results.json
```

The run writes group scores, aggregate results, reference fingerprints and the local `research-head.json` beside the output. `--research-head` enables the named classifier in the loopback study server. The research APK displays its highest-ranked condition for Android tests after the photo passes quality checks. The result uses a research heading, has no qualified condition, and does not show a confidence percentage. The named model comparison table applies the research rejection policy to the three target outcomes. The Android preview exposes the raw top label across all ten classes for inspection.

### Android photo-by-photo check

The Android emulator submitted each saved draft to `tomato-dinov2-study-81aa68b28c62`. The test checked the label or retake message displayed in the app against the API response. The web photos came from university diagnostic pages. Each source names the condition in its caption or gallery. The app checked the gallery photos as whole-photo drafts. A separate replay selected the leaf on the 2× zoom. The screenshots and JSONL results are in `scratch/tomato-lookalike-study/web-app`.

| Photo | Reference | What the app displayed | Source |
|---|---|---|---|
| Original upload | Unreviewed | Septoria leaf spot | Chat upload |
| Blurry detail | Same unreviewed leaf | Take a clearer photo | Chat upload |
| 2× view | Same unreviewed leaf | Septoria leaf spot | Chat upload |
| Selected leaf in 2× view | Same unreviewed leaf | Septoria leaf spot | Chat upload |
| Spotted foliage | Bacterial spot | Septoria leaf spot | [Minnesota, photo 1](https://apps.extension.umn.edu/garden/diagnose/plant/vegetable/tomato/leavesspots.html) |
| Affected fruit | Bacterial spot on fruit, outside the leaf task | Bacterial spot | [Minnesota, photo 3](https://apps.extension.umn.edu/garden/diagnose/plant/vegetable/tomato/leavesspots.html) |
| Spotted leaf | Bacterial spot | Septoria leaf spot | [Maryland, lead photo](https://extension.umd.edu/resource/bacterial-diseases-tomato) |
| Spotted leaves | Bacterial spot | Septoria leaf spot | [Florida, figure 1](https://ask.ifas.ufl.edu/publication/PP353) |
| Spotted leaf close-up | Septoria leaf spot | Septoria leaf spot | [Minnesota, photo 1](https://apps.extension.umn.edu/garden/diagnose/plant/vegetable/tomato/leavesspots.html) |
| Foliage on a white background | Septoria leaf spot | Septoria leaf spot | [Minnesota, photo 2](https://apps.extension.umn.edu/garden/diagnose/plant/vegetable/tomato/leavesspots.html) |
| Spotted foliage close-up | Septoria leaf spot | Septoria leaf spot | [Maryland, lead photo](https://extension.umd.edu/resource/septoria-leaf-spot-tomatoes) |
| Leaf with ringed lesions | Early blight | Septoria leaf spot | [Minnesota, photo 1](https://apps.extension.umn.edu/garden/diagnose/plant/vegetable/tomato/leavesspots.html) |
| Foliage outdoors | Early blight | Septoria leaf spot | [Minnesota, photo 3](https://apps.extension.umn.edu/garden/diagnose/plant/vegetable/tomato/leavesspots.html) |
| Diseased shoot on a plain background | Late blight | Septoria leaf spot | [Minnesota, photo 1](https://apps.extension.umn.edu/garden/diagnose/plant/vegetable/tomato/leavesspots.html) |
| Leaves with broad lesions | Late blight | Septoria leaf spot | [UMass, Ohio State photo](https://www.umass.edu/agriculture-food-environment/greenhouse-floriculture/photos/late-blight-of-tomato) |
| Leaf with pale blotches | Leaf mold | Septoria leaf spot | [Virginia Tech, figure 2](https://www.pubs.ext.vt.edu/SPES/spes-820-Identifying-and-managing-three-major-disease-threats-in-greenhouse-tomatoes.html) |
| Small curled leaves | Yellow leaf curl virus | No visible supported symptoms | [UC IPM, Robert Gilbertson photo](https://ipm.ucanr.edu/PMG/T/D-TO-TYLV-FO.007.html) |
| Comparison of affected leaves | Target spot | Septoria leaf spot | [Florida, figure 1](https://ask.ifas.ufl.edu/publication/pp351) |
| Spotted foliage | Bacterial speck, outside the catalog | Septoria leaf spot | [Minnesota, bacterial speck](https://apps.extension.umn.edu/garden/diagnose/plant/vegetable/tomato/leavesspots.html) |
| Leaf with a large lesion | Gray mold, outside the catalog | Septoria leaf spot | [Virginia Tech, figure 4](https://www.pubs.ext.vt.edu/SPES/spes-820-Identifying-and-managing-three-major-disease-threats-in-greenhouse-tomatoes.html) |

The model ranked Septoria first on 14 of 16 web examples. The screen found exact matches for the two Minnesota Septoria photos in the available PlantWild and PlantDoc fingerprints. It also found three near matches, two with conflicting tomato and potato labels. The Maryland Septoria photo and all three bacterial spot leaf examples had no match under the byte, decoded-image and dHash checks. These are diagnostic examples with publisher captions. They establish neither independence across captures nor field accuracy. Keep the app preview local and qualify any serving candidate on reviewed leaves from new sites.

To replay the research preview, build with `-PvrikshaLeafStudy=true` and start the service using the frozen head. The emulator maps its local port to the study server. The default phone check service can keep running separately.

```powershell
$env:PYTHONPATH = 'vriksha/src;scratch/encoder-study-deps;scratch/foundation-4.46.3'
$env:HF_HOME = (Resolve-Path 'scratch/collection-baseline-hf').Path
$env:HF_HUB_OFFLINE = '1'
python -m vriksha.leaf_study_api --bundle scratch/dinov3-pilot/dinov3-small.pt --detector scratch/tomato-leaf-prototype/matched-development/tomato-leaf-ssdlite.pt --research-head scratch/tomato-lookalike-study/research-head.json --port 8878
```

In a second terminal, use `adb -s emulator-5554 reverse tcp:8877 tcp:8878` before opening the research APK.

## Train all ten tomato classes with equal weight

21 November 2026. The earlier ten-condition head gave seven classes a combined weight equal to one priority class. That was a way to study rejection for a limited set of answers. We reproduced its saved scores exactly and tested a ten-way classifier with the same total fitting weight for each named class. All arms used the same 1,303 screened fitting groups, DINOv2-Base encoder, and 183 development test groups. Each test source was absent from fitting. The fitted catalog includes target spot and spider mite damage. The matched test has no examples of either, so macro F1 covers the eight represented classes.

| Fitting method | Correct out of 183 | Macro F1 | Bacterial spot out of 21 | Septoria out of 23 | Late blight out of 18 |
|---|---:|---:|---:|---:|---:|
| Earlier class weights | 94 | 0.188 | 1 | 22 | 2 |
| Equal class weights | 100 | 0.276 | 2 | 22 | 6 |
| Reduce directions that separate collections | 95 | 0.267 | 2 | 22 | 6 |
| Give field examples three times the laboratory weight within each class | 102 | 0.279 | 1 | 22 | 7 |
| Downweight features that vary widely within a class | 103 | 0.279 | 1 | 22 | 7 |
| Compare with one prototype per class and training source | 86 | 0.216 | 0 | 14 | 1 |
| Combine the full photo and selected crop | 95 | 0.210 | 0 | 23 | 3 |

Equal weighting improved late blight and picked up one additional bacterial spot case. The strongest total result came from downweighting features with high variation within a condition. Its paired accuracy gain was 4.9 percentage points, with a 95% bootstrap interval of +1.6 to +8.7 points on these development groups. It still correctly labeled only one bacterial spot case and missed every leaf mold and mosaic case. The original method ranked Septoria first on 92 of 183 photos. Equal weighting reduced that to 86, and feature scaling reduced it to 81. Only 23 reference cases were Septoria. The observed gains support continued research with the full catalog. They leave the release gate open.

The comparison uses the raw highest-ranked named label. It applies no disease allowlist or release threshold. The saved output also reports what would happen at the earlier raw 0.90 cutoff. At that cutoff, equal weighting answered 14 times with 10 correct, while feature scaling answered 7 times with 4 correct. Report those counts with the coverage if comparing cutoffs.

In a local replay of the research APK's photo-quality and classifier pipeline, the equal-weight head corrected one of the two public early blight photos. It still called all three bacterial spot leaf photos Septoria. The target spot example also came back as Septoria. Both heads returned no visible supported symptoms for the new Maryland spider mite photo. The overlap screen found no byte, decoded-image, or close dHash match for that photo in the available references. These are individual checks, with results saved in `scratch/tomato-full-catalog/public-examples.json`. [Maryland diagnostic photo, figure 2](https://extension.umd.edu/resource/using-augmentative-biological-control-managing-thrips-and-mites-maryland-high-tunnels-fs-2025-0749)

```powershell
$env:PYTHONPATH = 'vriksha/src;scratch/foundation-4.46.3'
$env:HF_HOME = (Resolve-Path 'scratch/collection-baseline-hf').Path
$env:HF_HUB_OFFLINE = '1'
$refs = (Get-ChildItem 'scratch/tomato-recovery' -Recurse -Filter '*publisher-fingerprints.csv').FullName
python vriksha/scripts/run_tomato_full_catalog.py --manifest cropcare/artifacts/bangladesh-maize-v2/development.csv --nazirpur scratch/new-source-training/nazirpur.json --boxes scratch/tomato-leaf-classifier/plantdoc-boxes.json --reference $refs --baseline scratch/tomato-leaf-classifier/results.json --named-baseline scratch/tomato-lookalike-study/results.json --output scratch/tomato-full-catalog/results.json
```

## Train with marked lesion regions

21 November 2026. We verified the PlantSeg v7 archive's published checksum and screened all 460 tomato training rows. We excluded 35 with source URLs shared with the reserved splits and two with unverified mask orientation. All 423 remaining photos had an exact byte or decoded-pixel match in the rebuilt PlantWild v2 fingerprints. PlantSeg contributed zero training photos. The 74 publisher validation photos and 133 publisher test photos supplied fingerprints only. [PlantSeg release](https://zenodo.org/records/17719108) · [PlantSeg study](https://pmc.ncbi.nlm.nih.gov/articles/PMC12891534/)

We marked visible symptoms on 44 of 54 sampled photos already in the fitting set. The sample covered seven diseases and included 40 PlantVillage photos and four Nazirpur photos. The marks are provisional, and disease labels still come from the original datasets. All arms fit the same 1,303 groups across all ten classes. The baseline uses the regular leaf crop. In each patch arm, the 44 marked photos split their original weight equally between the regular crop and an extra square patch. The patch measures 45% of the original short side. One arm centers it on the photo and the other centers it on the mark. All arms use the same ordinary test photos without marks. The separate target-spot and spider-mite examples are captioned gallery photos. Cases within a gallery may share a plant or capture session.

| Training view | Correct out of 183 | Macro F1 across eight observed classes | Bacterial spot | Septoria |
|---|---:|---:|---:|---:|
| Regular leaf crop | 100 | 0.276 | 2/21 | 22/23 |
| Regular crop plus center patch | 101 | 0.277 | 2/21 | 22/23 |
| Regular crop plus marked symptom patch | 99 | 0.268 | 1/21 | 22/23 |

The marked patches failed to improve this run. They introduced two errors compared with the same-size center patches, a change of −1.1 percentage points with a paired 95% bootstrap interval of −2.7 to 0.0 points. The sample tests a small set of marked regions on existing training photos, most of which come from PlantVillage. Testing lesion supervision on new field data remains open.

The three models made the same predictions on the six gallery examples. The INRAE target-spot foliage and leaflet both returned Septoria. The cropped tomato leaf panel from the Florida target-spot figure returned late blight. The two INRAE mite examples returned Septoria and the Maryland leaf returned no visible supported symptoms. All six cleared the available overlap screen. This gallery test is development evidence. It provides no independent field cohorts for those two classes. [INRAE target spot](https://ephytia.inrae.fr/en/D/7494) · [Florida figure 5](https://ask.ifas.ufl.edu/publication/pp351) · [INRAE mite gallery](https://ephytia.inrae.fr/en/ContentDiagnostics/view/299) · [Maryland figure 2](https://extension.umd.edu/resource/using-augmentative-biological-control-managing-thrips-and-mites-maryland-high-tunnels-fs-2025-0749)

The intake and marked points are in `scratch/tomato-plantseg`. The report at `scratch/tomato-plantseg/results.json` records per-group rankings and input hashes. Use the same Python and model setup as the full-catalog experiment above.

```powershell
$out = 'scratch/tomato-plantseg'
$dev = 'cropcare/artifacts/bangladesh-maize-v2/development.csv'
$refs = (Get-ChildItem 'scratch/tomato-recovery' -Recurse -Filter '*publisher-fingerprints.csv').FullName
$intakeRefs = @($dev) + $refs
python vriksha/scripts/prepare_plantseg_tomato.py --archive "$out/plantseg.zip" --reference $intakeRefs --output "$out/intake"
python vriksha/scripts/run_tomato_lesion_study.py --manifest $dev --nazirpur scratch/new-source-training/nazirpur.json --boxes scratch/tomato-leaf-classifier/plantdoc-boxes.json --baseline scratch/tomato-leaf-classifier/results.json --full-baseline scratch/tomato-full-catalog/results.json --reference $refs --cache "$out/baseline-features.npy" --output "$out/results.json" --intake "$out/intake/intake.json" --existing-marks "$out/existing-review/marks.json" --stress "$out/public-stress/cases.json"
```

## Compare classifier heads on separate collections

21 November 2026. Keep all ten named tomato labels in every fit. Compare a linear head, the existing within-class feature scaling method, an RBF support vector machine, weighted nearest neighbors, and a small neural network on frozen DINOv2-Base features. The encoder comparison adds DINOv3-Small with its own linear head and a linear head on the two encoders' concatenated, normalized features. Use the same underlying selected leaves in each comparison. Freeze the training recipe before reading development results.

The 183-case PlantDoc and Bangladesh comparison retains its original PlantVillage and Nazirpur fitting sources. For the second transfer comparison, add 430 PlantDoc training groups across eight diseases and 90 healthy Bangladesh training groups to the same 900 PlantVillage groups. Hold out the entire Nazirpur and Taiwan collections from that fit. The Taiwan trial uses 250 unaugmented rows from the publisher's training branch as local development evidence. The publisher's 127 test photos supply fingerprints only. Taiwan's file checksum matches the publisher. Its mixed capture settings and unknown plant identities limit generalization claims. Three classes have exact mappings in this comparison. The original Taiwan dataset also labels black mold, gray spot, and powdery mildew, which remain outside these mappings. [Taiwan dataset](https://data.mendeley.com/datasets/ngdgg79rzb/1)

| Method | PlantDoc and Bangladesh correct out of 183 | Nazirpur correct out of 403 | Taiwan correct out of 250 |
|---|---:|---:|---:|
| PlantVillage-only linear control | N/A | 9 | 79 |
| DINOv2-Base linear head with field photos | 100 | 123 | 135 |
| DINOv2-Base linear head with feature scaling | 103 | 120 | 138 |
| RBF support vector machine | 92 | 88 | 131 |
| Weighted nearest neighbors | 62 | 234 | 109 |
| Small neural network | 94 | 107 | 142 |
| DINOv3-Small linear head | 70 | 95 | 109 |
| DINOv2 and DINOv3 fusion | 101 | 126 | 130 |

Adding field photos to the DINOv2 linear fit raised Taiwan accuracy from 31.6% to 54.0% and macro F1 from 0.228 to 0.625. Bacterial spot rose from 9/88 to 22/88. The small neural network reached 142/250 and macro F1 0.646 on Taiwan. Its paired 95% interval versus the linear head ran from −1.6 to +7.2 percentage points. On PlantDoc and Bangladesh the neural head picked up two more bacterial spot cases and lost ten correct healthy answers. The support vector machine caught 36/88 Taiwan bacterial spot cases at the cost of 18 incorrect bacterial spot calls. The linear head made 11 incorrect bacterial spot calls.

The nearest-neighbor model's higher Nazirpur accuracy came mostly from correctly calling 222 of 269 healthy photos. It got 10/57 bacterial spot and 2/77 Septoria cases right. The linear fit got 11/57 bacterial spot and 0/77 Septoria. These counts show why aggregate accuracy alone would pick the wrong model for the disease task. DINO fusion reached no consistently stronger result across the three collections. For the next matched study, keep DINOv2 with a linear head as the control and prioritize adding reviewed field examples of the diseases each source lacks. Use the full catalog and track disease precision, recall, and false calls on healthy leaves.

### Other classifier choices

| Method | Evidence and role for Vriksha |
|---|---|
| ResNet, EfficientNet, and MobileNet | Convolutional models provide compact baselines. EfficientNet-B0 was the strongest CNN in Vriksha's earlier held-out collection comparison. Consider it for a faster CPU candidate if its disease-level results meet the same checks. [Earlier encoder comparison](encoder-comparison.md) |
| DINOv2, DINOv3, supervised ViT, and CLIP | A controlled-to-field benchmark found frozen DINOv2 strongest among the backbones it tested. Its field results still showed substantial errors. Use the matched cross-collection results to choose between foundation encoders. [Cross-domain benchmark](https://doi.org/10.3389/fpls.2026.1826962) |
| Fusion of two encoders | A separate plant disease study found gains from combining different frozen encoders. Test the gain on Vriksha's same cases and measure CPU serving cost before choosing a two-encoder model. [Fusion study](https://doi.org/10.3389/fpls.2026.1860665) |
| Fine-tune the last encoder block | This can change what visual detail the representation retains. A controlled-to-field study found full fine-tuning hurt transfer in its setup. Start with a single trainable block and a frozen control after reviewed field examples are available. [Frozen versus fine-tuned transfer study](https://doi.org/10.1016/j.atech.2026.102531) |
| YOLO or DETR for leaf detection | Measure whether the detected leaf contains the relevant symptoms, then test disease names separately. The M-TLD paper describes a field tomato dataset. Its repository provides code and says to contact the authors for images and annotations. [M-TLD study](https://pmc.ncbi.nlm.nih.gov/articles/PMC13211076/) · [Authors' repository](https://github.com/zhuojiaxiong6/DETR#-dataset) |

### Reproduce the cross-collection comparison

Download `taiwan.7z` from the publisher's v1 record and extract only `taiwan/Preprocessed data` into a local `taiwan` folder. The runner verifies the archive checksum and the size of the unaugmented inventory. It screens the evaluation input against the development manifest, fitting sources, and available publisher fingerprints. [Taiwan archive](https://data.mendeley.com/datasets/ngdgg79rzb/1)

```powershell
$env:PYTHONPATH = 'vriksha/src;scratch/encoder-study-deps;scratch/foundation-4.46.3'
$env:HF_HOME = (Resolve-Path 'scratch/collection-baseline-hf').Path
$env:HF_HUB_OFFLINE = '1'
$refs = (Get-ChildItem 'scratch/tomato-recovery' -Recurse -Filter '*publisher-fingerprints.csv').FullName
$out = 'scratch/tomato-classifier-options'
python vriksha/scripts/run_tomato_classifier_options.py --manifest cropcare/artifacts/bangladesh-maize-v2/development.csv --nazirpur scratch/new-source-training/nazirpur.json --boxes scratch/tomato-leaf-classifier/plantdoc-boxes.json --baseline scratch/tomato-leaf-classifier/results.json --full-baseline scratch/tomato-full-catalog/results.json --reference $refs --cache scratch/tomato-plantseg/baseline-features.npy --taiwan "$out/taiwan" --taiwan-archive "$out/taiwan-v1.7z" --output "$out/results.json" --fusion
```

The output includes each predicted label and the cohort confusion matrices. SVM, nearest neighbors, and the neural head are evaluated by their highest-ranked label. This comparison fits no score calibration or disease release policy.

## Compare pretrained SigLIP 2 Base and DINOv2-Base

21 November 2026. SigLIP 2 Base uses the pretrained vision encoder from the pinned `timm` checkpoint. Freeze both encoders and fit identical ten-class logistic heads on the same groups with the previous source and class weights. Both fresh runs use the same selected-leaf inputs at 224 pixels and each encoder's own preprocessing and pooling. The prior DINOv2-Base result at 336 pixels stays in the comparison. Taiwan and Nazirpur remain entirely outside their respective fitting runs. The protected publisher splits stay reserved. [SigLIP 2 vision checkpoint](https://huggingface.co/timm/vit_base_patch16_siglip_224.v2_webli/tree/4c3661e5ac879a276ddc5ddc6d3f0ecc78fd5d82) · [SigLIP 2 paper](https://arxiv.org/abs/2502.14786)

| Model | PlantDoc and Bangladesh | Nazirpur | Taiwan |
|---|---:|---:|---:|
| DINOv2-Base at 336 pixels | 100/183, F1 0.276 | 123/403, F1 0.261 | 135/250, F1 0.625 |
| DINOv2-Base at 224 pixels | 106/183, F1 0.298 | 89/403, F1 0.208 | 133/250, F1 0.618 |
| SigLIP 2 Base at 224 pixels | 50/183, F1 0.132 | 149/403, F1 0.297 | 77/250, F1 0.379 |

SigLIP 2 improved Nazirpur by 26 correct answers over the saved DINOv2 baseline. It caught 13/57 bacterial spot cases and 1/77 Septoria cases. The baseline got 11/57 and 0/77. Most of the overall gain came from 23 additional correct healthy calls out of 269. Across PlantDoc and Bangladesh, all 44 SigLIP bacterial spot predictions were wrong. Across the three cohorts the baseline made 12/80, 157/269, and 23/84 false disease calls on healthy photos. SigLIP made 53/80, 134/269, and 76/84. Keep DINOv2-Base at 336 pixels as the control for the next experiment. The lower DINOv2 resolution helped the PlantDoc and Bangladesh cohort, with a larger regression on Nazirpur.

Both frozen encoders processed 2,256 selected-leaf inputs locally on the 6 GB RTX 3050 with eight images per batch. SigLIP 2 used 569 MiB peak allocated GPU memory. Extraction including input preparation took 177 seconds. DINOv2 at 224 pixels used 583 MiB and took 237 seconds in this run. These timings are for local feature extraction.

Download `model.safetensors` from the pinned revision and run with the same environment, manifest, references, and Taiwan extract as the cross-collection comparison above. The runner verifies the checkpoint SHA-256 and exact evaluation group and label order against the previous results.

```powershell
$prior = 'scratch/tomato-classifier-options'
$out = 'scratch/tomato-siglip2'
python vriksha/scripts/run_tomato_siglip2.py --manifest cropcare/artifacts/bangladesh-maize-v2/development.csv --nazirpur scratch/new-source-training/nazirpur.json --boxes scratch/tomato-leaf-classifier/plantdoc-boxes.json --baseline scratch/tomato-leaf-classifier/results.json --reference $refs --taiwan "$prior/taiwan" --taiwan-archive "$prior/taiwan-v1.7z" --previous "$prior/results.json" --checkpoint "$out/model.safetensors" --output "$out/results.json"
```

The report at `scratch/tomato-siglip2/results.json` contains group-level predictions and confusion counts. These are development results without a calibrated answer policy.

## Compare DINOv2-Base and DINOv2-Large

21 November 2026. Freeze the pretrained Base and Large encoders and share the same 336-pixel selected-leaf tensors, source weights, ten labels, fitting sets, and held-out photos. Verify the Large config and checkpoint hashes before loading. Use the saved Base predictions to check the replay. [DINOv2 model card](https://github.com/facebookresearch/dinov2/blob/main/MODEL_CARD.md) · [Pinned Large weights](https://huggingface.co/facebook/dinov2-large/tree/47b73eefe95e8d44ec3623f8890bd894b6ea2d6c)

The existing feature recipe splits the concatenated image token and mean patch token at coordinate 384. That matches the width of DINOv2-Small. Base uses 768 coordinates per token and Large uses 1,024. Run both models with the historical split and with each complete token block normalized separately. This provides a comparison of size for each feature recipe using one shared image pass per encoder.

| Model and feature recipe | PlantDoc and Bangladesh | Nazirpur | Taiwan |
|---|---:|---:|---:|
| Saved Base with the 384-coordinate split | 100/183, F1 0.276 | 123/403, F1 0.261 | 135/250, F1 0.625 |
| Base replay with the 384-coordinate split | 100/183, F1 0.268 | 123/403, F1 0.261 | 135/250, F1 0.625 |
| Base with separate token normalization | 105/183, F1 0.277 | 105/403, F1 0.244 | 145/250, F1 0.662 |
| Large with the 384-coordinate split | 86/183, F1 0.258 | 172/403, F1 0.308 | 143/250, F1 0.646 |
| Large with separate token normalization | 86/183, F1 0.252 | 154/403, F1 0.318 | 154/250, F1 0.695 |

The Base replay matched the saved totals on all three collections. Two PlantDoc and Bangladesh cases changed labels and their changes canceled in the total. With both models using separate token normalization, Large changed accuracy by −10.4 percentage points on PlantDoc and Bangladesh, +12.2 on Nazirpur, and +3.6 on Taiwan. The paired 95% intervals were −15.8 to −5.5, +7.7 to +16.6, and −1.2 to +8.8 points respectively. The intervals reflect variation across these development image groups.

Large with separate token normalization caught 28/57 bacterial spot cases on Nazirpur, compared with 11/57 for the saved Base, and 30/88 on Taiwan, compared with 22/88 for the saved Base. On Nazirpur only 28 of Large's 96 bacterial spot calls matched the reference label, and it still missed all 77 Septoria cases. On PlantDoc and Bangladesh it called 27/80 healthy photos diseased, compared with 8/80 for Base with separate normalization. Keep Large as a research candidate and compare it with the normalized Base on reviewed field groups. The current field evidence supports keeping the pilot's qualified disease labels off.

Both models processed 2,256 shared inputs at batch size eight on the RTX 3050. Peak allocated GPU memory with both loaded was 2,274 MiB. Shared preprocessing and feature extraction took 204 seconds. Encoder work and descriptor copies accounted for 32 seconds for Base and 88 for Large. On eight identical preprocessed photos and two CPU threads, median warm FP32 forward time was 711 ms for Base and 2,287 ms for Large, about 3.2 times slower. These timings describe local model work and exclude HTTP serving.

Use the same environment and references as the classifier comparison above. Download `config.json` and `model.safetensors` from the pinned revision and place them in the output directory.

```powershell
$prior = 'scratch/tomato-classifier-options'
$out = 'scratch/tomato-dinov2-large'
python vriksha/scripts/run_tomato_dinov2_large.py --manifest cropcare/artifacts/bangladesh-maize-v2/development.csv --nazirpur scratch/new-source-training/nazirpur.json --boxes scratch/tomato-leaf-classifier/plantdoc-boxes.json --baseline scratch/tomato-leaf-classifier/results.json --reference $refs --taiwan "$prior/taiwan" --taiwan-archive "$prior/taiwan-v1.7z" --previous "$prior/results.json" --checkpoint $out --output "$out/results.json"
```

The output stores per-group predictions, confusion counts, and the local timing samples.

### Test both tomato encoders on PlantCity

PlantCity v4 reports original tomato photos collected in Charsadda, Pakistan. Its `test.zip` contains 10,667 files, matching the published original-photo count across all crops. Use the original archive and leave the augmented archive out. Select 30 files each for bacterial spot, Septoria, and healthy, and 10 each for early blight, late blight, and leaf mold, by filename hash before scoring. Verify each member's CRC. The photo sample has no original EXIF timestamps, so plant and capture-group independence remain unverified. [PlantCity v4](https://data.mendeley.com/datasets/w8kh2xkspx/4) · [Dataset paper](https://doi.org/10.1016/j.dib.2025.112130)

Use the same 1,420 training groups as the earlier Taiwan comparison. This includes 900 PlantVillage, 430 PlantDoc, and 90 healthy Bangladesh examples. Refit both heads with all ten tomato classes, separate token normalization, and the same weights, images, and 336-pixel input. Screen PlantCity against the development manifest, rebuilt publisher overlap references, and the earlier tomato comparison rows before fitting or scoring.

All 120 sampled groups passed the available overlap check. Both models tested six of their ten trained classes.

| Encoder | Correct / tested | Macro F1 | Bacterial spot correct | Septoria correct | Healthy leaves called diseased |
|---|---:|---:|---:|---:|---:|
| DINOv2-Base | 38/120 | 0.291 | 3/30 | 5/30 | 9/30 |
| DINOv2-Large | 46/120 | 0.352 | 8/30 | 6/30 | 8/30 |

Large corrected 16 of Base's mistakes and introduced eight new ones. The paired accuracy change was +6.7 percentage points, with a 95% image-group interval of −1.7 to +14.2 points. Large called nine bacterial spot cases Septoria and 14 Septoria cases early blight. It missed all ten reference early blight cases. Keep Large as a research candidate. These results still support gathering better evidence for look-alike diseases before enabling any label.

With the PlantCity v4 publisher file inventory in `scratch/tomato-plantcity/publisher-images.json`, use the same environment and `$refs`, `$prior`, and `$out` paths as above.

```powershell
$plantcity = 'scratch/tomato-plantcity'
python vriksha/scripts/stage_plantcity.py --crop tomato --publisher "$plantcity/publisher-images.json" --output $plantcity
python vriksha/scripts/run_tomato_dinov2_large.py --manifest cropcare/artifacts/bangladesh-maize-v2/development.csv --nazirpur scratch/new-source-training/nazirpur.json --boxes scratch/tomato-leaf-classifier/plantdoc-boxes.json --baseline scratch/tomato-leaf-classifier/results.json --reference $refs --taiwan "$prior/taiwan" --taiwan-archive "$prior/taiwan-v1.7z" --previous "$prior/results.json" --checkpoint $out --external "$plantcity/test.json" --output "$plantcity/results.json"
```

## Pool training collections with Taiwan held out

21 November 2026. Hold the DINOv2-Base encoder, selected-leaf input, ten-class logistic head, and total fitting weight fixed. Score the same 250 Taiwan development groups in every arm. The publisher's Taiwan test split remains reserved. The earlier fit has 900 PlantVillage, 430 PlantDoc, and 90 healthy Bangladesh groups. The full pool adds the 403 previously screened Nazirpur groups. In the size-matched arm, keep the 900 PlantVillage groups and the original field count per label. Replace some field examples by alternating between the available sources for bacterial spot, Septoria, and healthy-looking leaves. Choose the groups with seed 42 before scoring.

| Training pool | Training groups | Correct out of 250 | Macro F1 | Bacterial spot found | False disease calls on healthy leaves |
|---|---:|---:|---:|---:|---:|
| Existing field pool | 1,420 | 135 | 0.625 | 22/88 | 23/84 |
| Mix in Nazirpur at the same class counts | 1,420 | 125 | 0.597 | 20/88 | 31/84 |
| Add all screened Nazirpur groups | 1,823 | 127 | 0.600 | 20/88 | 29/84 |

The control reproduced all 250 saved predictions. Both pools with Nazirpur got fewer cases right, and late-blight recall stayed at 52/78. Adding all eligible groups made the bacterial spot calls more precise, from 22 correct among 33 calls to 20 correct among 23 calls, while missing two more bacterial spot cases and increasing false disease calls on healthy leaves. The Taiwan cohort has no Septoria examples, so this run cannot measure whether pooling helps Septoria recall. The result applies to this source mix and the existing encoder and weighting recipe.

Keep the original source mix as the control. The next field comparison needs reviewed bacterial spot, Septoria, healthy-looking, and look-alike leaves from more than one site, plus a separate site for testing. That comparison can show whether a gain in disease recognition persists across capture conditions.

Use the same setup as the earlier cross-collection benchmark. The runner reuses verified Base descriptors where available and writes group predictions and fitting counts to `scratch/tomato-source-pool/results.json`.

```powershell
$prior = 'scratch/tomato-classifier-options'
python vriksha/scripts/run_tomato_source_pool.py --manifest cropcare/artifacts/bangladesh-maize-v2/development.csv --nazirpur scratch/new-source-training/nazirpur.json --boxes scratch/tomato-leaf-classifier/plantdoc-boxes.json --baseline scratch/tomato-leaf-classifier/results.json --full-baseline scratch/tomato-full-catalog/results.json --cache scratch/tomato-plantseg/baseline-features.npy --reference $refs --taiwan "$prior/taiwan" --taiwan-archive "$prior/taiwan-v1.7z" --previous "$prior/results.json" --output scratch/tomato-source-pool/results.json
```

## Test camera variation and cross-source learning

21 November 2026. Use the same ten tomato labels, 336-pixel selected leaf, and complete collection holdouts as the pretrained encoder comparisons. Test two changes on the development data.

1. Add one view of each training leaf with varied brightness and contrast and a horizontal flip or 180-degree turn. Split each original's fitting weight equally across its two views. Compare the head on the original test view and with scores averaged across both test views. Repeat the paired comparisons with the historical descriptor and with separate token normalization.
2. Fit two identical small neural heads on the original DINOv2-Base features with separate token normalization. Give one head an auxiliary loss that encourages matching features for the same disease across different training sources. Any label present in only one source still trains with the ten-class classification loss. Fit both arms using seeds 42, 43, and 44 and average their scores before evaluating. [Supervised contrastive learning](https://proceedings.neurips.cc/paper_files/paper/2020/hash/d89a66c7c80a29b1bdbab0f2a1a94af8-Abstract.html)

| DINOv2-Base with separate token normalization | PlantDoc and Bangladesh | Nazirpur | Taiwan |
|---|---:|---:|---:|
| Original views in training and evaluation | 105/183, F1 0.277 | 105/403, F1 0.244 | 145/250, F1 0.662 |
| Augmented training, original test view | 96/183, F1 0.252 | 119/403, F1 0.269 | 153/250, F1 0.688 |
| Augmented training, scores averaged across test views | 102/183, F1 0.274 | 114/403, F1 0.271 | 149/250, F1 0.677 |

Training augmentation improved bacterial spot recall from 13/57 to 17/57 on Nazirpur and from 27/88 to 31/88 on Taiwan. False disease calls on healthy photos fell from 177/269 to 167/269 and from 13/84 to 11/84. On PlantDoc and Bangladesh, bacterial spot fell from 2/21 to 1/21 and false disease calls rose from 8/80 to 16/80. Septoria stayed at 0/77 on Nazirpur and 22/23 on PlantDoc. Averaging two test views added a second encoder pass and had mixed effects. Keep the single-check training augmentation as an option for a matched field trial with new groups.

### Test camera augmentation on PlantCity

22 November 2026. Reuse the same 1,420 training groups and 120 screened PlantCity test groups as the Base and Large comparison. The cached Base control reproduced all 120 prior predictions. Fit all ten classes with the same total weight in the clean and augmented arms.

| Base recipe | Correct / tested | Macro F1 | Bacterial spot correct | Septoria correct | Healthy called diseased |
|---|---:|---:|---:|---:|---:|
| Clean train and test views | 38/120 | 0.291 | 3/30 | 5/30 | 9/30 |
| Augmented training, original test view | 46/120 | 0.340 | 6/30 | 8/30 | 8/30 |
| Augmented training, two test views | 44/120 | 0.329 | 5/30 | 7/30 | 8/30 |

Using augmented training with one original test view corrected eight errors and introduced none. The paired gain was 6.7 percentage points with a 95% image-group interval of 2.5 to 11.7 points. It matched Large's overall correct count on these groups. Large caught two more bacterial spot cases and augmented Base caught two more Septoria cases.

### Check target spot and spider mite photos

22 November 2026. An extension gallery added two target spot panels and two tomato images with documented two-spotted spider mite damage. The overlap check included fingerprints of the earlier gallery cases. All four passed screening. Keep them outside fitting with `--evaluation-only`. Two panels come from the same Florida publication, and plant and site independence remain unverified. [Florida figure captions](https://ask.ifas.ufl.edu/publication/pp351) · [North Carolina tomato photographs](https://entomology.ces.ncsu.edu/biological-control-of-spider-mites-in-tomatoes/) · [Maryland figure 2](https://extension.umd.edu/resource/expect-see-two-spotted-spider-mites-vegetables)

| Reference | Clean and training-only augmentation predictions |
|---|---|
| Florida target spot, figure 1 upper right | Early blight |
| Florida target spot, figure 3 left | Septoria leaf spot |
| North Carolina two-spotted spider mite damage | Tomato yellow leaf curl virus |
| Maryland two-spotted spider mite damage, tomato panel | Healthy |

Both heads missed all four cases, as did the two-view check. This is a small failure-case replay. It leaves the rare-condition field test open. The local manifest records the cropped panels and original byte hashes. With the `$studyArgs` below, append the earlier gallery fingerprints and use the separate test cache.

```powershell
$rare = 'scratch/finish-check/tomato-gallery'
python vriksha/scripts/run_external_tomato_camera.py @studyArgs "$rare/earlier-gallery-fingerprints.csv" --external "$rare/test.json" --test-cache "$rare/features.npz" --output "$rare/final-results.json" --evaluation-only
```

### Add screened PlantCity photos to tomato training

In a separate experiment, move the 120 screened PlantCity groups into fitting and evaluate on the earlier Nazirpur and Taiwan cohorts. Keep Base, camera augmentation, and total fitting weight fixed. Keep both test collections out of fitting. Taiwan has no reference Septoria examples in these folds.

| Held-out collection | Correct, without → with PlantCity | Macro F1, without → with | Bacterial spot, without → with | Septoria, without → with |
|---|---:|---:|---:|---:|
| Nazirpur | 119/403 → 140/403 | 0.269 → 0.318 | 17/57 → 26/57 | 0/77 → 0/77 |
| Taiwan | 153/250 → 148/250 | 0.688 → 0.655 | 31/88 → 27/88 | No reference cases |

PlantCity supplementation improved one collection and regressed on the other. Keep the original fitting pool as the reference for the next matched comparison. All three collections have informed development.

The external augmentation and supplementation results share one report. Run with the same `$studyArgs` defined below and the screened PlantCity manifest.

```powershell
$plantcity = 'scratch/tomato-plantcity'
python vriksha/scripts/run_external_tomato_camera.py @studyArgs --external "$plantcity/test.json" --test-cache "$plantcity/camera-features.npz" --output "$plantcity/camera-transfer-results.json"
```

| Neural head with separate token normalization | PlantDoc and Bangladesh | Nazirpur | Taiwan |
|---|---:|---:|---:|
| Standard ten-class loss | 103/183, F1 0.278 | 96/403, F1 0.235 | 143/250, F1 0.659 |
| Same-disease pairs across fitting sources | 91/183, F1 0.319 | 86/403, F1 0.214 | 140/250, F1 0.656 |

The cross-source loss correctly classified one additional bacterial spot case on PlantDoc and two on Taiwan. It reduced bacterial spot recall on Nazirpur from 16/57 to 13/57 and increased false disease calls on healthy photos in each cohort. The other benefits did not persist across collections. The report retains all three seed results and per-group predictions.

Use the same environment, checkpoints, and protected references as the earlier matched study. The first command saves both feature versions. The second verifies and reuses the feature cache.

```powershell
$prior = 'scratch/tomato-classifier-options'
$camera = 'scratch/tomato-camera-augmentation'
$studyArgs = @('--manifest', 'cropcare/artifacts/bangladesh-maize-v2/development.csv', '--nazirpur', 'scratch/new-source-training/nazirpur.json', '--boxes', 'scratch/tomato-leaf-classifier/plantdoc-boxes.json', '--baseline', 'scratch/tomato-leaf-classifier/results.json', '--taiwan', "$prior/taiwan", '--taiwan-archive', "$prior/taiwan-v1.7z", '--previous', "$prior/results.json", '--cache', "$camera/features.npz", '--reference') + $refs
python vriksha/scripts/run_tomato_camera_augmentation.py @studyArgs --output "$camera/results.json"
python vriksha/scripts/run_tomato_cross_source_head.py @studyArgs --output scratch/tomato-cross-source/results.json
```
