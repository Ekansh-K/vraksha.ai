# Historical SVM notebooks

These are distinct predecessors of the current vriksha.ai package:

- `tomato-svm.ipynb` targets ten tomato conditions.
- `multicrop-svm.ipynb` targets 38 PlantVillage conditions across fourteen crops.

Both retain their source cells. Saved outputs, execution counts and machine-specific
dataset paths have been removed from these Git copies. Original notebook bytes
and outputs remain in local `scratch/legacy`. These notebooks are historical
experiments, not the current 19-condition field-evaluation pipeline.

Run from this repository or a notebook subdirectory. Dataset paths locate
`cropcare/data/plantvillage/raw/color`; generated output goes to ignored
`scratch/legacy/notebook-output`. Historical dependencies are listed in
`requirements.txt`. ThunderSVM and the appropriate GPU environment require separate
setup. The notebooks are not executed during repository cleanup or package tests.
