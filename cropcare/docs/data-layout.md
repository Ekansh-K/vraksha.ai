# Data and experiment organization

All paths here are relative to the repository root. `datasets.json` is the location
index and `models.json` identifies the preserved research models. These indexes do
not grant dataset rights or certify disease labels and capture identities.

## Files included in Git

The repository includes package source, tests, research runners, aggregate reports
and the two historical notebook sources. Notebook outputs and execution counts are
removed. Third-party repositories and old notebook results remain local.

`reports` contains aggregate condition/source counts and metrics. It omits images,
per-photo manifest rows, participant identifiers, emails and source-owner replies.
CSV empty values mean unavailable or unmeasured; they are not performance claims.
Image-file counts and hash duplicate groups do not establish independent captures.

## Local datasets

| Location | Purpose |
| --- | --- |
| `cropcare/data/plantvillage` | Original PlantVillage tree, including its supplied variants and helper files |
| `cropcare/data/plantdoc` | Pinned PlantDoc import |
| `cropcare/data/field` | Imported source collections used under declared manifests |
| `cropcare/data/plantwild_v2` | Protected, inspected regression images |
| `cropcare/data/candidates/source-research` | Link to existing source archives, candidate images and provenance evidence |
| `cropcare/data/candidates/four-crop-intake` | Link to the current tomato/maize source audit inputs |

Candidate links collect access without changing the original evidence locations.
Candidates stay quarantined. Folder proximity does not admit data or change roles.

Training, development and reserved CD&S files share an imported source tree.
Their roles are defined by the manifests, not by treating the whole tree as one
partition. Keep PlantWild, reserved CD&S and the prospective Digital Green holdout
outside training and model selection. Preserve publisher holdouts and relatives.

PlantVillage now lives under `cropcare/data/plantvillage`. The root
`PlantVillage-Dataset` link preserves older paths embedded in frozen manifests.
Manifest bytes, row order and roles remain unchanged. Rebuilding a manifest using
a different resolved location creates a different identity; use a new output when
intentionally creating a new study.

## Local models and saved experiments

`cropcare/artifacts` retains all completed studies, rejected candidates, feature
caches, protected manifests and verification records. No checkpoint is deleted
because an experiment failed. Current model aliases are grouped under
`cropcare/artifacts/current`:

- `teacher.pt` is the automatic 19-condition research reference.
- `potato-correction.npz` is the preserved conditional correction.
- `supplied-crop-head.npz` is the known-crop research head.
- `supplied-crop-model.json` is the machine-bound calibration specification.

The original files and their paths remain authoritative. Aliases do not promote
models. A machine-bound specification cannot be made portable by editing its paths
while keeping its old identity. Data, model, implementation and cohort fingerprints
must be bound explicitly for a new machine or study.

## Research runners and frozen history

Maintained runner copies are versioned in `cropcare/scripts`. Byte-identical
historical originals remain in ignored `scratch/cropcare` because completed
protocols record those exact paths and hashes. Old versioned backups and private
correspondence helpers remain local rather than becoming public entry points.

For existing frozen studies, use the recorded original runner. For new studies,
use the versioned copy with a new output identity. Several historical runners use
fixed output directories and intentionally reject changes. Copying or relocating
a runner does not authorize overwriting that study.

Downloads, partial archives, contact sheets, specialist extraction tools and logs
remain in ignored `scratch/cropcare`. They are distinct from source code and from
admitted training data. A fresh clone does not contain this local research bundle.
Acquire sources through the documented imports and their provenance checks.

## Team dataset sharing

A fresh clone includes code and aggregate evidence. Photographs and model weights
are distributed separately through the packages recorded in `../public-assets.json`.
The registry distinguishes verified publication from processing or failed uploads.
The original local manifests retain their workstation paths. Public manifests have
relative paths, their own identities and explicit omissions. They do not replace
frozen studies or allow exact reproduction of the teacher's training collection.

A team export must retain labels, source versions, train/development roles, file
hashes and duplicate groups. Verified capture groups and weaker source/day guards
must remain distinct. Preserve original image bytes and source attribution. Use the
[Kaggle metadata format](https://github.com/Kaggle/kaggle-cli/blob/main/docs/datasets_metadata.md)
with the applicable source license. Existing admission does not establish permission
to redistribute a source.

Keep PlantWild, reserved CD&S, publisher test rows and the prospective Digital Green
holdout out of the team training export. Keep quarantined candidates and private
correspondence out as well. CD&S redistribution permission is unresolved, including
its training rows. Mixed-provenance tomato data needs a separate rights review.
An export containing only qualified sources will therefore be incomplete for exact
reproduction of the current teacher. List omissions rather than changing labels or
silently replacing training inputs.

The user requested public sharing. PlantVillage and the qualified field-source
subset use separate packages to retain CC BY-SA 3.0 and CC BY 4.0 respectively.
The model package retains the original teacher and head bytes under Apache 2.0,
with DINOv2 attribution and a research-only model description. Publication does not
promote the models or change their complete-abstention policy.

The source subset excludes entire duplicate groups touching held-out fingerprints.
Consequently, its counts differ from the original manifests. `summary.json` reports
those omissions. Package file checksums cover downloadable payload files. Kaggle's
`dataset-metadata.json` descriptor is consumed by the service and is not a payload
file. The root README describes download and restore steps for teammates.

## Preserved legacy work

`scratch/legacy/svm` contains the separate `gpu-svm` and `thundersvm` repositories,
including their own histories and uncommitted work. Ignored root compatibility
links retain older references. These repositories are not submodules or package
dependencies of the current CropCare implementation.

`scratch/legacy/tomato_svm_project` and `scratch/legacy/notebooks` retain original
notebooks, saved outputs and supporting files. The obsolete Windows environment
was removed; the active Linux environment in `cropcare/.venv` remains intact.
Unused Specify-template files are preserved under `scratch/legacy/spec-kit`.
Local editor settings remain unchanged and are excluded from version control.

The local Git object database has older unreferenced objects. Cleanup does not
prune them or rewrite history. Only files in the checked prospective snapshot
belong to the proposed upload; working-directory size is not the upload size.
