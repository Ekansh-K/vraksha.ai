"""Notebook feature recipe with redundant LBP histogram bins removed."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from skimage.feature import hog, local_binary_pattern


def features(path):
    image = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
    image = cv2.resize(image, (224, 224))
    gradients = hog(
        image,
        orientations=9,
        pixels_per_cell=(16, 16),
        cells_per_block=(2, 2),
        channel_axis=2,
        block_norm="L2-Hys",
    )
    texture = local_binary_pattern(
        cv2.cvtColor(image, cv2.COLOR_RGB2GRAY), P=8, R=1, method="uniform"
    )
    histograms = []
    for i in range(8):
        for j in range(8):
            hist = np.histogram(
                texture[i * 28 : (i + 1) * 28, j * 28 : (j + 1) * 28],
                bins=10,
                range=(0, 10),
            )[0].astype("float32")
            histograms.append(hist / max(hist.sum(), 1))
    for space in (image, cv2.cvtColor(image, cv2.COLOR_RGB2HSV)):
        for channel in range(3):
            hist = np.histogram(space[:, :, channel], bins=32, range=(0, 256))[
                0
            ].astype("float32")
            histograms.append(hist / max(hist.sum(), 1))
    return np.concatenate([gradients, *histograms]).astype("float32")


def extract_traditional(rows, target):
    dimensions = len(features(rows[0]["path"]))
    temporary = Path(target).with_suffix(".partial.npy")
    values = np.lib.format.open_memmap(
        temporary, mode="w+", dtype="float32", shape=(len(rows), dimensions)
    )
    with ProcessPoolExecutor(max_workers=4) as pool:
        for i, result in enumerate(
            pool.map(features, (r["path"] for r in rows), chunksize=32)
        ):
            values[i] = result
            if i % 2000 == 0:
                print(f"Traditional features {i}/{len(rows)}", flush=True)
    values.flush()
    del values
    temporary.replace(target)
