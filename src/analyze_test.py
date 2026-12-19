# analyze_test.py: results table, significance tests and figures from results/test_per_image.csv
# Saves: results/test_summary.csv, results/significance_tests.csv, results/best_worst.csv,
#        results/test_boxplot.png, results/test_examples.png

import json
import random
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from data import load_image, load_annotations
from segment import SEED, segment

METHODS = ["kmeans", "gmm", "agglo"]
METRICS = ["miou", "ari", "bf"]
config = json.loads(Path("configs/hw3_config.json").read_text())
K, LAMBDA = config["selected"]["k"], config["selected"]["lambda"]
random.seed(SEED)
np.random.seed(SEED)
df = pd.read_csv("results/test_per_image.csv", dtype={"image_id": str})

# 1. Results table: mean ± std over the test images
cols = METRICS + ["runtime", "n_regions", "n_pieces"]
g = df.groupby(["method", "variant"], sort=False)[cols]
summary = g.mean().round(3).astype(str) + " ± " + g.std().round(3).astype(str)
summary.to_csv("results/test_summary.csv")
print("TEST RESULTS (mean ± std over images)\n", summary.to_string(), "\n")

# 2. Significance: paired Wilcoxon signed-rank test on per-image scores,
#    Bonferroni correction inside each family of 3 comparisons
tests = []
for metric in METRICS:
    main = df[df["variant"] == "color+position"].pivot(index="image_id", columns="method", values=metric)
    for a, b in combinations(METHODS, 2):
        p = wilcoxon(main[a], main[b]).pvalue
        tests.append({"metric": metric, "comparison": f"{a} vs {b}",
                      "mean_diff": (main[a] - main[b]).mean(), "p": p, "p_bonf": min(1.0, 3 * p)})
    for m in METHODS:
        sub = df[df["method"] == m].pivot(index="image_id", columns="variant", values=metric)
        p = wilcoxon(sub["color+position"], sub["color only"]).pvalue
        tests.append({"metric": metric, "comparison": f"{m}: position vs color only",
                      "mean_diff": (sub["color+position"] - sub["color only"]).mean(),
                      "p": p, "p_bonf": min(1.0, 3 * p)})
tests = pd.DataFrame(tests)
tests.to_csv("results/significance_tests.csv", index=False)
print("SIGNIFICANCE (paired Wilcoxon, Bonferroni x3)\n",
      tests.round({"mean_diff": 4, "p": 5, "p_bonf": 5}).to_string(index=False), "\n")

# 3. Best and worst test images (mean mIoU of the three methods, color+position)
main = df[df["variant"] == "color+position"]
per_image = main.groupby("image_id")["miou"].mean().sort_values()
best_worst = pd.concat([per_image.tail(2)[::-1], per_image.head(2)])
best_worst.to_csv("results/best_worst.csv", header=["mean_miou"])
print("Best images :", list(per_image.tail(2)[::-1].round(3).items()))
print("Worst images:", list(per_image.head(2).round(3).items()))

# 4. Box plot of per-image mIoU
groups = [(m, v) for m in METHODS for v in ["color only", "color+position"]] + [("human", "reference")]
data = [df[(df["method"] == m) & (df["variant"] == v)]["miou"] for m, v in groups]
fig, ax = plt.subplots(figsize=(10, 4))
ax.boxplot(data, tick_labels=[f"{m}\n{v}" for m, v in groups])
ax.set(ylabel="mIoU per test image", title=f"Test mIoU distribution (k = {K})")
ax.grid(alpha=0.3, axis="y")
fig.tight_layout()
fig.savefig("results/test_boxplot.png", dpi=150)


# 5. Visual examples: each region painted with its mean color (easy to read)
def mean_color(img, seg):
    out = np.zeros(img.shape, dtype=float)
    for lab in np.unique(seg):
        out[seg == lab] = img[seg == lab].mean(axis=0)
    return out.astype(np.uint8)


fig, axes = plt.subplots(4, 5, figsize=(15, 10))
for row, image_id in enumerate(best_worst.index):
    img, refs = load_image("test", image_id), load_annotations("test", image_id)
    panels = [("input", img), ("human annotation", mean_color(img, refs[0]))]
    for m in METHODS:
        seg, _ = segment(img, m, K, LAMBDA[m], SEED)
        score = main[(main["image_id"] == image_id) & (main["method"] == m)]["miou"].item()
        panels.append((f"{m} (mIoU {score:.2f})", mean_color(img, seg)))
    tag = "BEST" if row < 2 else "WORST"
    for col, (title, im) in enumerate(panels):
        axes[row, col].imshow(im, interpolation="nearest")
        axes[row, col].set_title(f"{tag} {image_id}: {title}" if col == 0 else title, fontsize=9)
        axes[row, col].axis("off")
fig.tight_layout()
fig.savefig("results/test_examples.png", dpi=150)
print("\nSaved: test_summary.csv, significance_tests.csv, best_worst.csv, test_boxplot.png, test_examples.png")