# explore_data.py: describe BSDS500 (image sizes, annotations per image, regions per annotation)
# Output: results/dataset_stats.csv, results/example_annotations.png
#
# Run from the Homework_3 folder:  python src/explore_data.py

from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.io import loadmat

ROOT = Path("data/BSDS500")
SPLITS = ["train", "val", "test"]


def load_annotations(mat_path):
    """Return a list of 2-D arrays, one per human annotation (pixel value = region number)."""
    gt = loadmat(mat_path)["groundTruth"][0]               # one entry per annotator
    return [gt[i]["Segmentation"][0, 0] for i in range(len(gt))]


# --- 1. Statistics for every image in every split -------------------------------
rows = []
for split in SPLITS:
    for img_path in sorted((ROOT / "images" / split).glob("*.jpg")):
        h, w = cv2.imread(str(img_path)).shape[:2]           # height, width in pixels
        annos = load_annotations(ROOT / "groundTruth" / split / (img_path.stem + ".mat"))
        regions = [len(np.unique(a)) for a in annos]          # regions in each annotation
        rows.append({"split": split, "image": img_path.stem, "height": h, "width": w,
                     "n_annotations": len(annos),
                     "regions_min": min(regions), "regions_max": max(regions),
                     "regions_median": float(np.median(regions))})

df = pd.DataFrame(rows)
df.to_csv("results/dataset_stats.csv", index=False)

# --- 2. Summary in the terminal -------------------------------------------------
print("Images per split:")
print(df["split"].value_counts().reindex(SPLITS).to_string())
print("\nImage sizes (height x width):")
print((df["height"].astype(str) + " x " + df["width"].astype(str)).value_counts().to_string())
print("\nHuman annotations per image: min", df["n_annotations"].min(),
      "| mean", round(df["n_annotations"].mean(), 1), "| max", df["n_annotations"].max())
print("Regions per annotation (median over images): min", df["regions_median"].min(),
      "| median", df["regions_median"].median(), "| max", df["regions_median"].max())

# --- 3. Example figure: one TRAIN image with all its human annotations -----------
example = sorted((ROOT / "images" / "train").glob("*.jpg"))[0]
img = cv2.cvtColor(cv2.imread(str(example)), cv2.COLOR_BGR2RGB)   # OpenCV reads BGR -> RGB
annos = load_annotations(ROOT / "groundTruth" / "train" / (example.stem + ".mat"))

fig, axes = plt.subplots(1, len(annos) + 1, figsize=(3 * (len(annos) + 1), 3))
axes[0].imshow(img)
axes[0].set_title(f"Image {example.stem}")
for ax, a in zip(axes[1:], annos):
    ax.imshow(a, cmap="tab20", interpolation="nearest")      # each region gets a colour
    ax.set_title(f"{len(np.unique(a))} regions")
for ax in axes:
    ax.axis("off")
plt.tight_layout()
plt.savefig("results/example_annotations.png", dpi=120)
print("\nSaved: results/dataset_stats.csv, results/example_annotations.png")