# Train and evaluate vriksha.ai

vriksha.ai supports leaf-condition classification for seven crops: tomato, potato,
maize, rice, bell pepper, chilli and cassava.
The package contains training, inference, source auditing, calibration and evaluation
code. Model readiness remains unproven across the full scope.

See the [repository README](../README.md) for setup and the
[aggregate evidence](reports/evidence-summary.json) for current results.
The long experiment narrative is preserved in
[research history](docs/research-history.md).

## Local paths

Run the commands below from `vriksha/` after installing the package in `.venv`.

| Path | Contents | Git |
| --- | --- | --- |
| `src/vriksha` | Package implementation | Included |
| `tests` | Software and integration checks | Included |
| `scripts` | Research runners and verification tools | Included |
| `reports` | Aggregate support and metrics, without photographs | Included |
| `data` | Downloaded datasets and candidate-source links | Excluded |
| `artifacts` | Frozen manifests, models, caches and study records | Excluded |
| `.venv` | Active workstation environment | Excluded |

Use [datasets.json](datasets.json), [models.json](models.json) and the
[data guide](docs/data-layout.md) to locate preserved local material. Do not move
or regenerate frozen inputs merely to update a path.

## Inspect commands and run tests

Install the `foundation` extra in the test environment. The DINOv2 preprocessing
test checks pixel-level agreement with the Transformers version pinned in that extra.

```bash
.venv/bin/vriksha --help
.venv/bin/python -m pytest -q
```

The tests use temporary synthetic fixtures. They do not require downloading field
photographs or the teacher weights and do not demonstrate field classification
accuracy. Python 3.10 is the tested workstation version.

## Prepare a new dataset manifest

These commands create new data or outputs. Retain existing frozen manifests and
give any intentional new study a separate output path.

```bash
.venv/bin/vriksha fetch-plantdoc --destination data/plantdoc
.venv/bin/vriksha prepare --village data/plantvillage \
    --plantdoc data/plantdoc --output artifacts/new-study/manifest.csv
.venv/bin/vriksha check artifacts/new-study/manifest.csv
```

PlantVillage must be obtained separately. Exact mappings are in `catalog.py`.
Broad disease labels, fruit target-spot labels and unverified numeric mappings are
not substitutes for supported leaf diagnoses. Duplicate grouping does not certify
independent plants, capture sessions or farms.

## Use an existing local model

```bash
.venv/bin/vriksha predict --bundle artifacts/team/models/teacher.pt --image /path/to/leaf.jpg
```

The current acceptance threshold is 1.01. The command can report uncertainty rather
than accept a diagnosis. Model weights are local research artifacts, absent from
a source-only clone. Known-crop diagnostic results are not measured farmer-input
reliability. Missing and incorrect observed crop inputs must remain in evaluation.

## Continue research

Prioritize verified weak tomato conditions, healthy bell-pepper data and maize
generalization while retaining independent potato confirmation. Compare candidates
against matched controls on every crop and condition. Record regressions, including
the retained potato model's late-blight trade-off.

Use three-seed confirmation for stochastic fine-tuning before further frozen
regression evaluation. Keep calibration fitting, acceptance-policy selection and
final photographs separate. Maximize coverage passing the existing checks without
a fixed percentage floor. Current accepted coverage remains zero.

Runner copies in `scripts` preserve historical source code. Frozen studies still
refer to original local runners in `../scratch/cropcare`; changing the entry-point
path can change a protocol identity. Follow the recorded protocol for an existing
study, or create a new output identity. Several runners intentionally reject
changed inputs and do not provide general-purpose command-line overrides.

Dataset terms vary by source. The repository does not include or redistribute
downloaded image collections, protected cohort images, private correspondence or
model binaries. Mobile, AWS, compression and app feedback features remain deferred
or excluded from this work.
