# Bangladesh maize collection holdout

Compare two 19-condition linear heads over the same pinned, frozen DINOv2
features. The control can fit Bangladesh maize training rows. The withheld
head excludes the entire Bangladesh maize collection and rows linked to it by
duplicate group, recorded image hash, or capture guard. Both use the same
source/class weighting, regularization, sampling cap, and seed.

Score both heads on the same Bangladesh maize development groups. The verified
version 2 manifests contain 190 gray leaf spot, 22 common rust, and 117 healthy
validation groups. Northern leaf blight and the other crops have zero
validation support in this fold. Duplicate groups are the evaluation unit.
Farm and session independence remain unverified.

Compare macro F1 over the three measured conditions, per-condition recall and
support, and the confusion matrix. Use the report's label order to read the
matrix. Record the paired accuracy change. Keep the output as development
evidence and keep protected photos outside the input packages.

Install CropCare with the foundation extra. From the repository root in WSL
or Kaggle, run the following with the two version 2 package roots. Each root
must have its original `manifest.csv`. Use a fresh output directory.

```bash
python cropcare/scripts/run_collection_baseline.py \
  --plantvillage /path/to/plantvillage-v2 \
  --field /path/to/field-v2 \
  --output cropcare/artifacts/bangladesh-maize-v2
```

Use `--no-extract` for expanded Kaggle inputs. Use `--inventory-only` with just
the pinned CSV manifests to verify source coverage and fold eligibility
without downloading images. The complete run checks every image hash before
extracting features. Outputs include `source-condition-support.csv`,
`audit.json`, and, after fitting both heads, `results.json`.
