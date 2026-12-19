# position_figure.py: visual effect of the position features on TEST images (final k and lambda)
# Shows the images with the largest, median and smallest mIoU gain from position (not cherry-picked).
# Saves: results/test_position_effect.png

import json
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data import load_image
from segment import SEED, segment

METHODS = ["kmeans", "gmm", "agglo"]
config = json.loads(Path("configs/hw3_config.json").read_text())
K, LAMBDA = config["selected"]["k"], config["selected"]["lambda"]
random.seed(SEED)
np.random.seed(SEED)
df = pd.read_csv("results/test_per_image.csv", dtype={"image_id": str})


def mean_color(img, seg):
    """Paint every region with its mean color."""
    out = np.zeros(img.shape, dtype=float)
    for lab in np.unique(seg):
        out[seg == lab] = img[seg == lab].mean(axis=0)
    return out.astype(np.uint8)


# Mean gain from position over the three methods, per test image
pos = df[df["variant"] == "color+position"].pivot(index="image_id", columns="method", values="miou")
col = df[df["variant"] == "color only"].pivot(index="image_id", columns="method", values="miou")
gain = (pos[METHODS] - col[METHODS]).mean(axis=1).sort_values()
picks = [("largest gain", gain.index[-1]), ("median gain", gain.index[len(gain) // 2]),
         ("smallest gain", gain.index[0])]

fig, axes = plt.subplots(3, 7, figsize=(21, 7.5))
for row, (label, image_id) in enumerate(picks):
    img = load_image("test", image_id)
    print(f"{label:13s}: image {image_id}, mean mIoU gain {gain[image_id]:+.3f}")
    panels = [(f"{image_id} ({label})", img)]
    for m in METHODS:
        for variant, lam in [("color only", 0.0), ("color+position", LAMBDA[m])]:
            seg, _ = segment(img, m, K, lam, SEED)
            score = df[(df["image_id"] == image_id) & (df["method"] == m)
                       & (df["variant"] == variant)]["miou"].item()
            panels.append((f"{m}, {variant}\nmIoU {score:.2f}", mean_color(img, seg)))
    for c, (title, im) in enumerate(panels):
        axes[row, c].imshow(im, interpolation="nearest")
        axes[row, c].set_title(title, fontsize=9)
        axes[row, c].axis("off")
fig.tight_layout()
fig.savefig("results/test_position_effect.png", dpi=150)
print("Saved: results/test_position_effect.png")