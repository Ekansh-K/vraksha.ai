"""Plot the three target tomato rows from the matched development folds."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a fresh chart path")
    labels = json.loads((args.study / "protocol.json").read_bytes())["labels"]
    report = json.loads((args.study / "results.json").read_bytes())
    names = ["Bacterial spot", "Septoria", "No visible symptoms"]
    columns = [labels.index(f"Tomato___{c}") for c in ("Bacterial_spot", "Septoria_leaf_spot", "healthy")]
    sources = ["plantdoc", "plantdoc", "field_tomato_bd"]
    fig, panels = plt.subplots(1, 2, figsize=(12, 4.9), layout="constrained")
    for ax, model in zip(panels, ("dinov3-small", "dinov2-base")):
        counts = []
        for source, truth in zip(sources, columns):
            row = np.asarray(report[model]["sources"][source]["confusion_matrix"][truth])
            shown = [int(row[index]) for index in columns]
            counts.append(shown + [int(row.sum()) - sum(shown)])
        matrix = np.asarray(counts)
        totals = matrix.sum(1, keepdims=True)
        ax.imshow(matrix / totals, vmin=0, vmax=1, cmap="Greens", aspect="auto")
        for (row, column), value in np.ndenumerate(matrix):
            ax.text(column, row, str(value), ha="center", va="center",
                    color="white" if value / totals[row, 0] > .55 else "#132a20", fontweight="bold")
        ax.set_xticks(range(4), names[:2] + ["No symptoms", "Other label"], rotation=25, ha="right")
        ax.set_yticks(range(3), [f"{name} ({total})" for name, total in zip(names, totals[:, 0])])
        ax.set_xlabel("Predicted label")
        ax.set_title(model)
    panels[0].set_ylabel("Dataset reference (support)")
    fig.suptitle("Tomato errors on withheld development collections\nPlantDoc leaf spots and Bangladesh healthy tomato", fontweight="bold")
    fig.savefig(args.output, dpi=180)


if __name__ == "__main__":
    main()
