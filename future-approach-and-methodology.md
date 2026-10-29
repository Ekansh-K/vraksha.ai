# Future approach and methodology

Recorded on 29 October 2026 from the methodology review and existing experiment
reports. The results below are historical evidence. This document does not record
a new training run, model promotion, or independent field evaluation.

## Assessment

The approach has been valid for exploratory classification research. It remains
incomplete for the farmer-facing application originally proposed. The next work
should revise the problem statement, data strategy, and evaluation design before
another training campaign. The existing code, models, and completed experiments
remain useful.

The main unresolved question is whether the system distinguishes the supported
conditions on photographs from genuinely different collections and farms.
Training changes and teacher retention received too much attention relative to
that question. Small, repeatedly inspected development cohorts cannot settle it.

Use the [project setup guide](README.md) for installation and data restoration.
The [research history](cropcare/docs/research-history.md) records completed studies.
The [aggregate evidence](cropcare/reports/evidence-summary.json) and
[condition report](cropcare/reports/condition-summary.csv) preserve the results
behind this assessment.

## Define a claim the inputs can support

The revised research objective is:

> Develop and evaluate a system that recognizes visible leaf conditions across
> tomato, potato, maize, and bell pepper, using the existing 19-condition catalogue,
> and identifies cases where the photographs do not support a reliable
> classification.

All four crops and 19 conditions remain in scope. Catalogue membership does not
mean field performance has been demonstrated for a condition. Northern India
remains the intended application region, with regional reliability still unproven.

The original application combined several tasks:

- Recognizing the crop.
- Recognizing visible disease or pest symptoms.
- Identifying the underlying cause.
- Deciding whether the evidence is sufficient.
- Recommending treatment.

A labelled-image classifier directly addresses visible-condition recognition.
Its output does not establish a confirmed pathogen diagnosis, an early infection,
or an appropriate treatment. Different pathogens, insects, and environmental
problems can produce similar symptoms. Diagnostic guidance recommends close
photographs, whole-plant views, surrounding conditions, and supporting information.
Some cases require examination or laboratory testing. [Plant-diagnosis photography
guidance](https://cto.extension.msstate.edu/publications/taking-photos-plant-disease-problems)

Interpret a healthy prediction as no visible symptoms of supported conditions in
the supplied photograph. A normal-looking leaf cannot establish that the whole
plant is disease-free. Claims about early detection require separately labelled
early-stage evidence and an appropriate reference diagnosis.

## What the current evidence establishes

### Overall accuracy hides important weaknesses

The teacher achieves 86.54% accuracy and 0.7348 macro F1 on 743 original
field-development duplicate groups. Only 16 of the 19 conditions have support in
that cohort. Duplicate groups do not establish independent captures or farms.

| Evidence | Interpretation |
| --- | --- |
| Maize supplies 453 of 743 development cases | About 61% of the overall accuracy comes from maize |
| Diseased tomato accuracy is 58.77% | Several tomato distinctions remain weak |
| Diseased potato accuracy is 51.28% | Healthy-case performance hides disease errors |
| Healthy-case accuracy is 99.18% across represented crops | This does not fill missing healthy bell-pepper evidence |
| Bell pepper has 10 bacterial-spot cases and no healthy cases | The two-condition bell-pepper task is not validated |
| Target spot and spider mites lack original field-development support | Their field recall cannot be estimated from this cohort |

Only 12 of the teacher's 100 development errors select the wrong crop. The other
88 select an incorrect condition within the correct crop. Supplied crop input is
worth evaluating, but improving crop recognition alone leaves most current errors
unresolved.

### Collection transfer is a central weakness

An existing frozen-DINO experiment compares source-inclusive heads with heads
fitted after withholding an entire collection and touching duplicate groups.

| Collection evaluated | Collection included in fitting | Collection withheld |
| --- | ---: | ---: |
| Bangladesh maize | 91.79% | 22.49% |
| PlantDoc | 59.38% | 22.40% |
| Bangladesh healthy tomato | 95.00% | 0.00% |

These results describe an earlier frozen representation and matched heads. They
do not measure the current teacher or a new-farm trial. The local detailed report
is `cropcare/artifacts/adaptation-pilot/source-generalization.json`.

The original field-training inventory has strong source associations:

- Healthy tomato examples come from one collection.
- Healthy potato examples come from another collection.
- Maize northern-leaf-blight examples come from one collection.
- Most tomato disease examples come from PlantDoc.

This structure allows collection-specific backgrounds, cameras, framing, or other
acquisition characteristics to correlate with condition labels. The existing
results do not identify which shortcuts the model uses. They justify testing
collection transfer explicitly.

Published results explain why this matters. The original PlantVillage study
reported 99.35% held-out accuracy and 31.4% on separately collected online images.
A later study achieved 49% classification accuracy using only eight background
pixels. High within-collection accuracy can therefore coexist with poor transfer.
[PlantVillage study](https://arxiv.org/abs/1604.03169),
[background-bias investigation](https://arxiv.org/abs/2206.04374)

More photographs from one source may add useful variation. They do not
automatically provide independent captures or resolve collection dependence.

### Completed experiments provide useful, limited findings

- All 16 nonzero fixed-replay checkpoints failed existing checks. More replay or
  a lower learning rate did not solve continued-training stability in that campaign.
- Frozen DINOv2-base improved macro F1 over matched frozen-small. Representation
  quality remains a plausible source of improvement.
- A whole-head comparison with added potato data reached 92.56% on 121 new potato
  development groups, while causing regressions in existing conditions.
- The preserved conditional potato correction reached 77.69% on those groups,
  versus the teacher's 74.38%. It retained only part of the whole-head improvement
  and still reduced late-blight recall from 42/47 to 40/47.
- The provisional leaf diagnostic classified 40/44 eligible cases correctly with
  current views and 37/44 with manual crops. It excluded ambiguous scenes and used
  one AI visual reviewer. It does not justify a localization rewrite.

These findings do not prove that all further training is harmful or that the
encoder has reached its limit. Consult the research history for controls,
uncertainty intervals, rejections, and verification records.

### External evidence has important limits

The teacher's saved PlantWild accuracy is approximately 59.67% on one representative
per retained duplicate group. Its class mixture differs from the original
development cohort, so the headline percentages are not a matched comparison.
PlantWild is now an inspected regression benchmark, not a fresh final test.

The reserved 509 CD&S photographs cover two maize diseases from an existing
collection. They do not establish new-farm or northern India reliability. Neither
benchmark covers the complete intended application.

Unknown overlap with foundation-model pretraining also limits claims based on
web-image benchmarks. No current report establishes independent performance
across all 19 conditions in northern India.

## Preserve the controls that already work

Retain duplicate checks, protected-data isolation, matched controls, per-condition
metrics, explicit regression reporting, frozen experiment identities, checkpoint
reuse, and real-image export-parity checks.

Preserve the teacher, potato correction, protected datasets, historical reports,
and user edits. Create new experiment identities for intentional changes. Keep
protected images out of fitting, including unlabelled encoder adaptation, and out
of model selection.

Use three-seed confirmation for promising stochastic fine-tuning candidates before
further frozen regression evaluation. Repeating an identical deterministic head
fit adds no independent seed evidence. Training seeds assess optimization
variability, while new collections assess a different source of uncertainty.

Strong controlled baselines remain useful. DomainBed found that carefully
implemented standard training competes with more elaborate domain-generalization
methods under matched evaluation. [DomainBed study](https://arxiv.org/abs/2007.01434)

## Reconsider teacher retention and evidence reuse

The teacher is a reference with known weaknesses, not ground truth. Retention
checks protect against regressions, but preserving teacher predictions cannot
become the final objective.

Small supports make existing checks sensitive to individual cases. One changed
prediction among 19 potato late-blight cases changes recall by 5.26 percentage
points. That exceeds the current five-point tolerance without establishing a
population-level difference.

Preserve historical gate outcomes and rejected candidates. Future decision rules
need larger, separately collected cohorts, uncertainty estimates, and criteria
specified before candidate results are observed. Borderline evidence can remain
inconclusive. This proposal does not relax current checks or promote rejected
models.

Repeated architecture, threshold, and correction decisions against the same
development cases can overfit the research process. Bootstrap intervals on those
cases do not capture the full uncertainty from model selection or unseen farms.
[Research on adaptive holdout reuse](https://arxiv.org/abs/1506.02629)

Treat the current development set as development evidence. Keep inspected
regression cohorts separate from a genuinely reserved final cohort.

## Compare input and model designs through specific questions

One photograph with one dominant condition is a reasonable starting assumption
for a clear symptomatic leaf. It is less suitable for several leaves, mixed
symptoms, or a problem with no visible evidence in that photograph.

| Comparison | Question |
| --- | --- |
| Current automatic classifier | What can the photograph alone support? |
| Same system with recorded crop input | Does information actually available from a user improve decisions? |
| Close-up plus whole-leaf or plant view | Does additional context resolve specific confusions? |
| A complementary frozen representation | Does another representation recover consistent encoder errors? |

Known-crop diagnostics use reference crop metadata and are optimistic input
experiments. They do not measure farmer behavior. Evaluate genuinely recorded crop
inputs, retaining missing and incorrect inputs. A wrong crop must not silently
exclude the true label and then count as a successful accepted prediction.

A Nuru field study found that assessing multiple leaves improved recognition of
cassava symptoms. That supports testing multiple views, without assuming the same
benefit for these four crops. Related views must remain in one capture group.
[Nuru field-validation study](https://pmc.ncbi.nlm.nih.gov/articles/PMC7775399/)

Keep detector and segmentation changes conditional on a diagnostic showing that
localization is a meaningful failure mode. The existing provisional diagnostic
does not establish that benefit.

A stronger or complementary encoder remains a candidate experiment after the
evaluation design improves. PlantWild research documents both similar appearances
across diseases and substantial visual variation within a disease. Better
representations may help, while missing labels and independent evidence remain
separate requirements. [PlantWild paper](https://arxiv.org/abs/2408.03120)

## Evaluate uncertainty as part of the task

Accepted-diagnosis coverage is currently zero under the preserved threshold of
1.01. That describes the saved acceptance policy. It does not prove that every
photograph is impossible to classify usefully.

Separate classification errors, incorrect confidence estimates, unsupported
conditions, insufficient photographs, and missing acceptance evidence.
Temperature scaling can improve confidence estimates but preserves class ranking.
It cannot correct a bacterial-spot versus Septoria decision.
[Calibration research](https://proceedings.mlr.press/v70/guo17a.html)

Future cohorts need supported conditions alongside other diseases, nutrient or
environmental damage, mixed symptoms, and unsuitable images. Measure accepted
accuracy, coverage, unsupported-input acceptance, and results by crop and condition.
An accepted unsupported case counts as an error.

Define the evaluation unit before collecting data. If several photographs produce
one prediction about a plant, evaluate that plant assessment as one case. Group
related views for partitioning and uncertainty calculations.

Keep calibration fitting, acceptance-policy selection, and final evaluation
separate. Seek the highest coverage passing existing error and evidence checks,
without a fixed percentage floor. A system that always abstains has no demonstrated
diagnostic utility. Confidence scores alone do not establish reliability under a
new collection's distribution.

## Revised work sequence

1. Freeze the evaluation contract. Retain all four crops and 19 target conditions.
   Mark measured, weakly supported, and unmeasured conditions. Specify permitted
   inputs, reference-label standards, evaluation units, and success criteria.
2. Make collection transfer a primary development experiment. Reuse
   `cropcare/src/cropcare/generalization.py` and compatible caches. Exclude a
   withheld collection from every relevant fitting stage, including encoder
   adaptation. Use collection-held-out development folds where farm identities
   are unavailable, and state that limitation.
3. Acquire qualified data for the priorities below. Verify mappings, provenance,
   rights, duplicate relatives, and capture information before admission. Source
   dates or export families are weaker guards than verified plant or farm IDs.
4. Run one bounded comparison of qualified field-data expansion against a matched
   control. Where class support permits, compare mixed laboratory and field
   training with field-focused training. Declare conditions without comparable
   support. Change one major factor at a time and report all 19 conditions.
5. Reserve distinct calibration-fit, policy-selection, and final cohorts before
   scoring. Use reference diagnoses appropriate to the claim. Public source
   labels can support exploratory research, while stronger diagnostic claims need
   stronger reference evidence. Resolve uncertain labels rather than inferring
   them from model agreement.
6. Confirm promising stochastic candidates across three seeds. Freeze the selected
   model, preprocessing, crop-input behavior, and acceptance policy before final
   scoring. Keep historical regression checks separate from final evidence.
7. Evaluate the frozen candidate on the reserved cohort. Report per-condition
   support, precision, recall, F1, major confusions, healthy and diseased subsets,
   acceptance behavior, and uncertainty at the declared group level. Report actual
   crop-input errors and every regression. Further model selection using that
   cohort makes it development or regression evidence for subsequent work.

### Data priorities across the four crops

| Crop | Priority and reason |
| --- | --- |
| Tomato | Verify bacterial spot versus Septoria, early and late blight, and leaf mold. Resolve target-spot IDs and obtain spider-mite evidence. Several conditions have low recall or no measurable field support. |
| Bell pepper | Obtain authoritative healthy field data and broader bacterial-spot evidence. Ten positive development cases cannot validate the two-condition task. |
| Maize | Test transfer across collections, particularly northern leaf blight. Original development recall is 100%, while inspected PlantWild recall is approximately 36.5%. |
| Potato | Preserve the correction and test early/late-blight trade-offs on independent capture groups. Keep this work proportionate to the wider project. |

Do not force equal effort across crops. Allocate effort according to evidence
gaps, error severity, and the ability of a proposed experiment to resolve them.
More photographs, augmented derivatives, or arbitrary per-file group IDs do not
establish additional independent capture groups.

## Current status and boundaries

| Category | Status at this review |
| --- | --- |
| Implementation completed | Training, inference, source auditing, matched comparisons, calibration infrastructure, protected-data guards, and published team asset subsets exist. Proposed methodology changes are not automatically implemented by this document. |
| Improvements demonstrated on development data | Some representation and potato-data comparisons show gains with limits and regressions recorded. No candidate is promoted. |
| Independent field performance demonstrated | Reliability across all 19 conditions on new farms or in northern India remains unproven. Existing inspected benchmarks do not establish it. |
| Work blocked by missing evidence | Healthy bell-pepper provenance, tomato target-spot mapping, sparse spider-mite coverage, independent capture identities, actual user crop inputs, and separate reviewed calibration and final cohorts remain unresolved. |

The project remains worthwhile as a reproducible investigation of field
generalization and useful uncertainty across four crops. Farmer-facing diagnostic
claims depend on stronger evidence than the current development results provide.

Mobile, AWS, compression, and app photo-submission or expert-correction features
remain deferred or excluded. Prefer local experiments. Kaggle compute is an option
only when necessary. This document starts no training, changes no data roles,
and authorizes no external communication or model promotion.
