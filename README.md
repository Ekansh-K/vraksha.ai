# CropCare

Research software for classifying 19 leaf conditions across tomato, potato,
maize and bell pepper. The current work focuses on field-image generalization,
verified data and evaluation. Mobile, AWS and compression are deferred. User photo
submission and expert-correction app features are excluded.

This is a research prototype. No model is promoted for operational diagnosis.
Accepted-diagnosis coverage remains zero under the current evidence checks.

## Repository layout

```text
cropcare/
  src/cropcare/       Classification, training, inference and data/evaluation tools
  tests/             Software and integration tests
  scripts/           Versioned research runners and audits
  docs/              Data organization and preserved experiment history
  reports/           Aggregate evidence suitable for Git
  datasets.json      Local data locations, source roles and protected cohorts
  models.json        Model identities and local paths, without weights
archive/notebooks/   Two historical SVM notebook variants with outputs removed
tools/               Research-summary export and Git-readiness checks
```

Datasets, downloaded archives, checkpoints, feature arrays, private source-owner
records and environments are local files excluded from Git. Existing frozen
experiments remain under `cropcare/artifacts`; datasets are grouped under
`cropcare/data`. Ignored compatibility links preserve historical local paths.
See [data organization](cropcare/docs/data-layout.md) before moving evidence.

## Set up a fresh clone

Python 3.10 is the tested environment. The existing workstation environment is
already in `cropcare/.venv`; retain it when continuing local work.

```bash
python3.10 -m venv cropcare/.venv
cropcare/.venv/bin/python -m pip install -e './cropcare[baseline,foundation,dev]'
cropcare/.venv/bin/python -m pytest cropcare/tests -q
cropcare/.venv/bin/cropcare --help
```

Model fitting and inference need separately obtained data and model files.
A source-only clone can run the software tests without the local datasets.
Use the [package guide](cropcare/README.md) for data preparation and inference.

## Download shared research assets

The [public asset registry](cropcare/public-assets.json) records Kaggle package
versions, publication checks and file hashes. Images and model weights stay outside
Git. The source licenses are preserved in separate packages.

Kaggle can expose a new version's individual files before its whole-download ZIP.
If a download reports `No gcs url found`, retry after Kaggle supplies that archive.
The registry records file-level checks separately from full-download verification.

After installing the Kaggle CLI and configuring your own account, download the
data packages into ignored local directories:

```bash
kaggle datasets download -d ekanshkhullar/cropcare-plantvillage-19-development/2 -p cropcare/data/team/plantvillage --unzip
kaggle datasets download -d ekanshkhullar/cropcare-field-training-development/2 -p cropcare/data/team/field --unzip
python3 tools/restore_public_data.py cropcare/data/team/plantvillage --output cropcare/artifacts/team/plantvillage-local.csv
python3 tools/restore_public_data.py cropcare/data/team/field --output cropcare/artifacts/team/field-local.csv
```

The restore tool checks package and image hashes, extracts the image archives and
writes new machine-local manifests. It preserves the published relative manifests
and the original study identities. Existing files with different bytes are rejected.
The two manifests can be read together for a new study, retaining their existing
training/development roles and duplicate groups. They are not exact replacements
for the original teacher's training manifest.

Download the preserved research models separately:

```bash
kaggle datasets download -d ekanshkhullar/cropcare-preserved-research-models/2 -p cropcare/artifacts/team/models --unzip
cropcare/.venv/bin/cropcare predict --bundle cropcare/artifacts/team/models/teacher.pt --image /path/to/photo.jpg
```

The public data excludes protected cohorts, test rows, quarantined candidates and
sources with unresolved redistribution permission. Rejected checkpoints, feature
caches and machine-bound calibration specifications remain local. See
[data organization](cropcare/docs/data-layout.md) for the boundaries.

## Current evidence and priorities

The [condition table](cropcare/reports/condition-summary.csv) covers every supported
condition. [Source support](cropcare/reports/condition-support.csv) distinguishes
file records from duplicate groups and the teacher's actual sampling.
[Detailed metrics](cropcare/reports/condition-metrics.csv) separate automatic crop
classification from known-crop diagnostics. The
[evidence summary](cropcare/reports/evidence-summary.json) records limitations.

The teacher's original field development accuracy is 86.54%, with macro F1 0.7348
over 16 represented conditions. Healthy bell pepper, tomato target spot and
spider mites have no original field development support. These are repeatedly
inspected development results, not independent northern India field reliability.

Prioritize weak tomato conditions, verified healthy bell-pepper data and maize
generalization. Preserve the potato correction and independently confirm its
gains, including the remaining late-blight regression. Separate calibration fitting,
policy selection and final evaluation. Choose the highest coverage passing the
error and evidence checks without a fixed coverage floor.

The [research history](cropcare/docs/research-history.md) preserves completed
experiments and their rejected results. Historical potato gains and passing tests
do not establish readiness across all crops.

## Check the files before a Git upload

```bash
python3 tools/check_repository.py
```

This inspects the prospective Git snapshot with a temporary index. It checks for
local data, model binaries, nested repositories, oversized files, notebook outputs
and common credential formats. It does not commit, upload or change the real index.
The report is saved locally in `scratch/cleanup/git-readiness.json`.

To refresh aggregate reports from verified local evidence:

```bash
python3 tools/export_research_summary.py
```

The exporter copies aggregate metrics and model/data fingerprints. It does not
export photographs, model weights, per-photo review records or correspondence.
