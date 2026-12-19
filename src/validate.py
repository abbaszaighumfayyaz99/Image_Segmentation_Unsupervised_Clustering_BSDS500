# validate.py: choose k (shared by all methods) and lambda (per method) on the VALIDATION split only.
# Selection criterion: mean validation mIoU. The test split is never used here.
# Saves: splits/*.txt, results/validation_grid.csv, results/validation_curves.png, configs/hw3_config.json
# Usage: python src/validate.py --quick   (5 images, only to check that everything runs)
#        python src/validate.py           (full grid search on the 100 validation images, about 50 min)
#        python src/validate.py --reuse   (rebuild selection, plot and config from the saved grid, seconds)

import json
import platform
import random
import sys
from pathlib import Path

import cv2
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
import sklearn
from tqdm import tqdm

from data import SCALE, list_images, load_image, load_annotations
from segment import SEED, GMM_SAMPLE, AGGLO_SAMPLE, segment
from metrics import BOUNDARY_TOL, evaluate

METHODS = ["kmeans", "gmm", "agglo"]
K_VALUES = [4, 8, 12, 16]
LAMBDAS = [0.0, 0.5, 1.0, 2.0, 3.0, 4.0]

random.seed(SEED)
np.random.seed(SEED)
QUICK = "--quick" in sys.argv
REUSE = "--reuse" in sys.argv
TAG = "_quick" if QUICK else ""          # the quick test never overwrites the real outputs

# 1. Save the official split lists (image IDs) for reproducibility
Path("splits").mkdir(exist_ok=True)
for split in ["train", "val", "test"]:
    Path(f"splits/{split}.txt").write_text("\n".join(map(str, list_images(split))) + "\n")

# 2. Grid search on the validation images (or reuse the saved grid)
Path("results").mkdir(exist_ok=True)
if REUSE:
    df = pd.read_csv("results/validation_grid.csv", dtype={"image_id": str})
    val_ids = df["image_id"].unique()
else:
    val_ids = list_images("val")[:5] if QUICK else list_images("val")
    rows = []
    for image_id in tqdm(val_ids, desc="validation images"):
        img, refs = load_image("val", image_id), load_annotations("val", image_id)
        for method in METHODS:
            for k in K_VALUES:
                for lam in LAMBDAS:
                    seg, runtime = segment(img, method, k, lam, SEED)
                    rows.append({"image_id": image_id, "method": method, "k": k, "lam": lam,
                                 "runtime": runtime, **evaluate(seg, refs)})
    df = pd.DataFrame(rows)
    df.to_csv(f"results/validation_grid{TAG}.csv", index=False)

# 3. Selection: best lambda per (method, k), then the k with the best mIoU averaged over methods
summary = df.groupby(["method", "k", "lam"])[["miou", "ari", "bf"]].mean().reset_index()
best_lam = summary.loc[summary.groupby(["method", "k"])["miou"].idxmax()]
k_score = best_lam.groupby("k")["miou"].mean()
best_k = int(k_score.idxmax())
chosen = best_lam[best_lam["k"] == best_k].set_index("method")

print("\nMean validation mIoU (best lambda for each method and k):")
print(best_lam.pivot(index="k", columns="method", values="miou").round(3))
print(f"\nChosen k (same for all methods): {best_k}")
print(chosen[["lam", "miou", "ari", "bf"]].round(3))

# 4. Validation curves for the report
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for method in METHODS:
    m = best_lam[best_lam["method"] == method]
    axes[0].plot(m["k"], m["miou"], marker="o", label=method)
    s = summary[(summary["method"] == method) & (summary["k"] == best_k)]
    axes[1].plot(s["lam"], s["miou"], marker="o", label=method)
axes[0].set(xlabel="k (number of regions)", ylabel="mean validation mIoU", title="Best lambda for each k")
axes[1].set(xlabel="lambda (position weight)", ylabel="mean validation mIoU", title=f"Effect of lambda at k = {best_k}")
for ax in axes:
    ax.grid(alpha=0.3)
    ax.legend()
fig.tight_layout()
fig.savefig(f"results/validation_curves{TAG}.png", dpi=150)

# 5. Configuration file: everything needed to reproduce the test run
config = {
    "dataset": "BSDS500, official train/val/test splits (image IDs in splits/)",
    "preprocessing": {
        "resize_scale": SCALE,
        "image_interpolation": "INTER_AREA",
        "annotation_interpolation": "INTER_NEAREST",
        "color_features": "CIELAB, standardized per image",
        "position_features": "centered (x, y), one shared scale, multiplied by lambda",
    },
    "method_settings": {
        "kmeans": "k-means++ init, n_init=4, stop at max_iter=300 or tol=1e-4, fitted on all pixels",
        "gmm": (f"full covariance, k-means init, n_init=1, reg_covar=1e-6, stop at max_iter=100 or tol=1e-3, "
                f"fitted on {GMM_SAMPLE} random pixels, every pixel gets its most likely component"),
        "agglo": (f"Ward linkage on {AGGLO_SAMPLE} random pixels (merging stops at k clusters), "
                  f"other pixels join the nearest cluster mean"),
        "labels_to_regions": "cluster id = region label (a region may consist of several connected pieces)",
    },
    "search_space": {"k": K_VALUES, "lambda": LAMBDAS},
    "selection": "mean validation mIoU; one k for all methods, lambda chosen per method",
    "selected": {"k": best_k,
                 "lambda": {m: float(chosen.loc[m, "lam"]) for m in METHODS}},
    "metrics": {
        "miou_matching": "one-to-one Hungarian matching, sum of matched IoU / max(#pred, #ref)",
        "boundary_tolerance_px": BOUNDARY_TOL,
        "multiple_annotations": "each metric vs every human annotation, averaged per image",
    },
    "seeds": {"python_random": SEED, "numpy": SEED, "sklearn_random_state": SEED,
              "pixel_sampling": f"numpy default_rng({SEED})"},
    "nondeterminism": "k-means and agglomerative gave identical labels in a repeated run; GMM changed a few "
                      "near-tie pixels (mean pieces per image changed by < 0.2, all scores identical to 3 decimals), "
                      "due to multithreaded floating-point operations; runtimes depend on the machine and load",
    "versions": {"python": platform.python_version(), "numpy": np.__version__,
                 "scikit-learn": sklearn.__version__, "scipy": scipy.__version__,
                 "opencv-python": cv2.__version__, "pandas": pd.__version__,
                 "matplotlib": matplotlib.__version__, "platform": platform.platform()},
    "validation_images": int(len(val_ids)),
}
Path("configs").mkdir(exist_ok=True)
Path(f"configs/hw3_config{TAG}.json").write_text(json.dumps(config, indent=2))
print(f"\nSaved: splits/, results/validation_grid{TAG}.csv, "
      f"results/validation_curves{TAG}.png, configs/hw3_config{TAG}.json")