# scene_analysis.py: relate per-image TEST scores to scene properties (analysis only, nothing is tuned)
#   color_var      - mean standard deviation of the L, a, b channels (how much color varies)
#   texture        - mean gradient magnitude of the L channel (amount of texture and edges)
#   human_regions  - mean number of regions in the human annotations (many regions = small regions)
#   human_miou     - agreement between annotators (ambiguity of human boundaries)
# Spearman rank correlation of each factor with each method's mIoU and with the gain from position.
# Saves: results/scene_factors.csv, results/scene_correlations.csv, results/scene_factors.png

import random

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from data import load_image, load_annotations
from segment import SEED

METHODS = ["kmeans", "gmm", "agglo"]
FACTORS = ["color_var", "texture", "human_regions", "human_miou"]
random.seed(SEED)
np.random.seed(SEED)
df = pd.read_csv("results/test_per_image.csv", dtype={"image_id": str})


def scene_factors(img, refs):
    """Color variation, texture and human region count of one image."""
    lab = cv2.cvtColor(img.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)
    gx = cv2.Sobel(lab[..., 0], cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(lab[..., 0], cv2.CV_32F, 0, 1, ksize=3)
    return {"color_var": float(lab.reshape(-1, 3).std(axis=0).mean()),
            "texture": float(np.sqrt(gx ** 2 + gy ** 2).mean()),
            "human_regions": float(np.mean([len(np.unique(r)) for r in refs]))}


# 1. Scene factors for every test image
rows = [{"image_id": i, **scene_factors(load_image("test", i), load_annotations("test", i))}
        for i in df["image_id"].unique()]
factors = pd.DataFrame(rows).set_index("image_id")
factors["human_miou"] = df[df["method"] == "human"].set_index("image_id")["miou"]

# 2. Targets: mIoU of each method (color+position) and the gain from adding position
pos = df[df["variant"] == "color+position"].pivot(index="image_id", columns="method", values="miou")
col = df[df["variant"] == "color only"].pivot(index="image_id", columns="method", values="miou")
targets = {f"miou_{m}": pos[m] for m in METHODS}
targets["miou_mean"] = pos[METHODS].mean(axis=1)
targets["position_gain"] = (pos[METHODS] - col[METHODS]).mean(axis=1)
for name, values in targets.items():
    factors[name] = values
factors.to_csv("results/scene_factors.csv")

# 3. Spearman correlations (rank-based, robust to outliers)
corr = []
for f in FACTORS:
    for t in targets:
        rho, p = spearmanr(factors[f], factors[t])
        corr.append({"factor": f, "target": t, "rho": rho, "p": p})
corr = pd.DataFrame(corr)
corr.to_csv("results/scene_correlations.csv", index=False)
print("Spearman rho (p-value) between scene factors and test scores:\n")
table = corr.assign(cell=corr["rho"].round(2).astype(str) + " (" + corr["p"].map("{:.3f}".format) + ")")
print(table.pivot(index="factor", columns="target", values="cell").loc[FACTORS].to_string())

# 4. Scatter plots: each factor vs the mean mIoU of the three methods
fig, axes = plt.subplots(1, 4, figsize=(16, 3.8))
for ax, f in zip(axes, FACTORS):
    rho = corr[(corr["factor"] == f) & (corr["target"] == "miou_mean")]["rho"].item()
    ax.scatter(factors[f], factors["miou_mean"], s=12, alpha=0.6)
    ax.set(xlabel=f, ylabel="mean mIoU (3 methods)", title=f"{f}: Spearman rho = {rho:.2f}")
    ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig("results/scene_factors.png", dpi=150)
print("\nSaved: results/scene_factors.csv, results/scene_correlations.csv, results/scene_factors.png")