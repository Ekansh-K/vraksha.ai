# vriksha.ai

vriksha.ai supports leaf-condition classification for seven crops: tomato, potato,
maize, rice, bell pepper, chilli and cassava. The mobile app supports photo capture,
leaf framing, classification results, care guidance and multilingual voice help.
The Python package provides model fitting, inference and evaluation tools.

See the [project checklist](PROJECT_STATUS.md) for completed work, open tasks,
and what each release still needs.

The [Android app](android/README.md) saves photo drafts locally and sends images
to the hosted crop-specific DINOv2 classifiers. DINOv3-Small belongs to an earlier
model comparison and benchmark, rather than the current crop-classification path.
See the [field-photo pilot](vriksha/field-photo-pilot.md) for the crop and clarity
comparisons.

## Choose how to work

| What you want to do | What you need |
| --- | --- |
| Read code, change code or run software tests | Git repository and Python environment |
| Run the preserved classifier on your photographs | Code and the model package |
| Train or compare models locally | Code and both image packages; models for reference comparisons |
| Experiment in a Kaggle notebook | Code and attached Kaggle inputs; no local image download required |

The Git repository contains code, tests, research runners and aggregate reports.
Datasets, weights, environments and experiment outputs are excluded from Git.

## Set up the code locally

Accept your repository invitation and authenticate Git with your GitHub account.
The repository is private. These commands use Bash on Linux or macOS. On Windows,
use WSL for these commands.

```bash
git clone https://github.com/Ekansh-K/vraksha.ai.git vriksha.ai
cd vriksha.ai
python3.10 -m venv vriksha/.venv
vriksha/.venv/bin/python -m pip install --upgrade pip
vriksha/.venv/bin/python -m pip install -e './vriksha[baseline,foundation,dev]'
vriksha/.venv/bin/python -m pytest vriksha/tests tools/tests -q
vriksha/.venv/bin/vriksha --help
```

Python 3.10 is the tested project environment. Keep an existing working environment
when resuming local research. Software tests use synthetic fixtures, so you can run
them before downloading images or weights. They do not measure field accuracy.

## Choose the Kaggle packages

Use version 2 of the packages below. They preserve source licenses separately.

| Public package | Contents |
| --- | --- |
| [PlantVillage development](https://www.kaggle.com/datasets/ekanshkhullar/cropcare-plantvillage-19-development/versions/2) | 21,083 unique images, labels and training/development roles |
| [Field training/development](https://www.kaggle.com/datasets/ekanshkhullar/cropcare-field-training-development/versions/2) | 4,448 unique images from qualified PlantDoc, Bangladesh maize/tomato, Indonesian potato and Irish potato subsets |
| [Preserved research models](https://www.kaggle.com/datasets/ekanshkhullar/cropcare-preserved-research-models/versions/2) | Teacher, potato correction and supplied-crop head |

The two image packages cover the original four-crop, 19-condition scope. They contain 25,531 unique
image files. Manifest row counts are higher because some rows share image bytes.

These are qualified sharing subsets, not every dataset or artifact used in past
experiments. Protected evaluation data, quarantined candidates and sources with
unresolved redistribution permission are excluded. The packages cannot reproduce
the teacher's exact training collection. See the
[asset registry](vriksha/public-assets.json) for hashes and verification status.

## Download and verify assets locally

### Install and authenticate the Kaggle CLI

The current [official Kaggle CLI](https://github.com/Kaggle/kaggle-cli/blob/main/docs/README.md)
requires Python 3.11 or newer. Install it in a separate environment so the project's
Python 3.10 environment stays intact. Substitute `python3.12` or another supported
version if needed. Run these commands from the repository root:

```bash
python3.11 -m venv scratch/kaggle-cli-env
scratch/kaggle-cli-env/bin/python -m pip install --upgrade kaggle
KAGGLE="$PWD/scratch/kaggle-cli-env/bin/kaggle"
"$KAGGLE" --help
"$KAGGLE" auth login
```

Sign in to your own Kaggle account when the browser opens. For a terminal without
a browser, use `"$KAGGLE" auth login --no-launch-browser` and open the printed link.
See [Kaggle authentication](https://github.com/Kaggle/kaggle-cli/blob/main/skills/references/auth.md)
for token-file and legacy `kaggle.json` alternatives. Keep credentials outside the
repository and never paste them into notebook cells or commit them.

The `KAGGLE` variable lasts for the current shell session. Set it again after
opening a new terminal, and run the following commands from the repository root.

### Download the image packages

Skip this step if you only need prediction with an existing model.

```bash
"$KAGGLE" datasets download -d ekanshkhullar/cropcare-plantvillage-19-development/2 -p vriksha/data/team/plantvillage --unzip
"$KAGGLE" datasets download -d ekanshkhullar/cropcare-field-training-development/2 -p vriksha/data/team/field --unzip
vriksha/.venv/bin/python tools/restore_public_data.py vriksha/data/team/plantvillage --output vriksha/artifacts/team/plantvillage-local.csv
vriksha/.venv/bin/python tools/restore_public_data.py vriksha/data/team/field --output vriksha/artifacts/team/field-local.csv
```

Each restore command must report `"verified": true`. The helper verifies package
and image hashes and writes a new manifest with paths for your computer. It handles
Kaggle's expanded image directories as well as original source ZIPs. It preserves
the published manifest and rejects an existing output manifest. Use a new output
name for another restore.

If Kaggle returns `No gcs url found`, its whole-download ZIP is unavailable. Do not
treat a partial download as complete. Retry later or use the notebook input method
below. The registry distinguishes individual-file checks from full ZIP verification.
Allow several GB for the downloaded and extracted images.

### Download models and try prediction

```bash
"$KAGGLE" datasets download -d ekanshkhullar/cropcare-preserved-research-models/2 -p vriksha/artifacts/team/models --unzip
vriksha/.venv/bin/vriksha predict --bundle vriksha/artifacts/team/models/teacher.pt --image /path/to/leaf.jpg
```

Replace `/path/to/leaf.jpg` with an existing photograph. The preserved model's
acceptance threshold is 1.01, so it abstains from accepted diagnoses. Successful
inference does not establish that the model is ready for farmers.

## Work in a Kaggle notebook instead

You do not need the local Kaggle CLI for this route. Kaggle mounts attached inputs
under `/kaggle/input`; save new manifests, checkpoints and outputs under
`/kaggle/working`.

### Put the code in the notebook

Because GitHub access is private, one option is to export the committed code from
your local clone:

```bash
mkdir -p scratch
git archive --format=zip --output=scratch/vriksha-ai-source.zip HEAD
```

Create a private Kaggle dataset from this source ZIP and attach it to a private
notebook through **Add Input**. Kaggle expands the uploaded ZIP. The archive contains
committed files only, so commit intended changes before exporting. An authorized
private GitHub checkout is another option. Never put a token in a clone URL or cell.

Enable notebook Internet access for dependency installation. In a Python cell,
copy the expanded source into the writable working directory:

```python
from pathlib import Path
import shutil
import subprocess
import sys

roots = [
    p.parent.parent
    for p in Path("/kaggle/input").rglob("pyproject.toml")
    if p.parent.name == "vriksha"
    and (p.parent.parent / "tools/restore_public_data.py").is_file()
]
assert len(roots) == 1, "Attach exactly one expanded vriksha.ai source package"
code = Path("/kaggle/working/vriksha.ai")
shutil.copytree(roots[0], code)
subprocess.run(
    [sys.executable, "-m", "pip", "install", "-e", f"{code}/vriksha[foundation,dev]"],
    check=True,
)
```

Run this setup once in a fresh session. If pip requests a kernel restart, restart
before continuing and reimport the modules. Kaggle's Python and GPU environment can
differ from the locally tested environment. Check dependencies before a long run.

### Attach images and create notebook-local manifests

In **Add Input**, search for the two image packages listed above and select version
2. You can also attach them programmatically with the
[official KaggleHub integration](https://github.com/Kaggle/kagglehub/blob/main/README.md),
which mounts inputs inside Kaggle instead of downloading them to your computer:

```python
from pathlib import Path
import subprocess
import sys
import kagglehub

code = Path("/kaggle/working/vriksha.ai")
packages = {
    "plantvillage": "cropcare-plantvillage-19-development",
    "field": "cropcare-field-training-development",
}
for name, slug in packages.items():
    package = kagglehub.dataset_download(f"ekanshkhullar/{slug}/versions/2")
    subprocess.run(
        [sys.executable, str(code / "tools/restore_public_data.py"), package,
         "--no-extract", "--output",
         f"/kaggle/working/vriksha-manifests/{name}-local.csv"],
        check=True,
    )
```

`--no-extract` verifies Kaggle's already expanded, read-only images without writing
to the input mount. Both commands must report `"verified": true`. Output manifests
must have new names if you rerun restoration in the same session.

For a reference-model comparison or prediction, attach the model package too:

```python
models = Path(kagglehub.dataset_download(
    "ekanshkhullar/cropcare-preserved-research-models/versions/2"
))
print(models / "teacher.pt")
```

Keep the notebook private if it contains private code or research outputs. Use
Kaggle's saved notebook outputs or download your working outputs to retain a run.
This guide does not start a training job or reserve a GPU.

## Start a new experiment

Read the [future approach and methodology](future-approach-and-methodology.md)
before planning new experiments. It explains the revised research objective,
evidence limits, and priorities across tomato, potato, maize, and bell pepper.
Treat the proposed approach as a research direction to test. Review the saved
results and independently research relevant primary papers before deciding which
method best addresses the remaining problem. Explain why a proposed change is
appropriate, cite its supporting evidence, and define a matched comparison that
could demonstrate its benefit or failure. Published benchmark accuracy alone does
not establish suitability for our data or intended field use.

Use the generated manifests as inputs for a new study. Retain their `train` and
`val` roles, labels, source attribution and duplicate groups. Choose a new output
directory under `vriksha/artifacts` locally or `/kaggle/working` in a notebook.
Do not overwrite historical studies or combine protected data with training data.

The [training and evaluation guide](vriksha/README.md) documents commands and
research requirements. Its examples run from `vriksha/`, while this README's
local commands run from the repository root. Historical SVM notebooks in
`archive/notebooks` are predecessors, not the current 19-condition pipeline.

For further context, use the [data guide](vriksha/docs/data-layout.md),
[model registry](vriksha/models.json), [condition reports](vriksha/reports/condition-summary.csv)
and [research history](vriksha/docs/research-history.md). Current results are
repeatedly inspected development evidence, not independent field reliability.

Before committing changes, run:

```bash
python3 tools/check_repository.py
git status --short
```

The guard inspects files without committing or uploading them. Keep datasets in
`vriksha/data`, models and experiment outputs in `vriksha/artifacts`, and temporary
files in `scratch`. Those directories are ignored by Git. Never add them with
`git add -f`.
