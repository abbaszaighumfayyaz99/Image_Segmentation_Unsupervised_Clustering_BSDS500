# resize_check.py: how much does the 0.5 downscaling change the human annotations?
# For every annotation: number of regions before and after nearest-neighbour resizing,
# and the image area (%) covered by the regions that disappear.
# Descriptive only (preprocessing section of the report); nothing is tuned with it.
# Saves: results/resize_check.csv

import numpy as np
import pandas as pd
from scipy.io import loadmat

from data import ROOT, SCALE, list_images, load_annotations

rows = []
for split in ["train", "val", "test"]:
    for image_id in list_images(split):
        gt = loadmat(ROOT / "groundTruth" / split / f"{image_id}.mat")["groundTruth"][0]
        halves = load_annotations(split, image_id)                    # resized annotations
        for i, half in enumerate(halves):
            full = gt[i]["Segmentation"][0, 0]                       # original annotation
            lost = np.setdiff1d(np.unique(full), np.unique(half))    # labels that vanished
            rows.append({"split": split, "image_id": image_id, "annotator": i,
                         "regions_full": len(np.unique(full)),
                         "regions_half": len(np.unique(half)),
                         "lost_regions": len(lost),
                         "lost_area_pct": 100 * np.isin(full, lost).mean()})

df = pd.DataFrame(rows)
df.to_csv("results/resize_check.csv", index=False)
summary = df.groupby("split", sort=False).agg(
    annotations=("lost_regions", "size"),
    regions_full=("regions_full", "mean"),
    regions_half=("regions_half", "mean"),
    pct_annotations_losing=("lost_regions", lambda s: 100 * (s > 0).mean()),
    lost_area_pct=("lost_area_pct", "mean"))
print(f"Effect of resizing the annotations by {SCALE} (nearest neighbour):")
print(summary.round({"regions_full": 2, "regions_half": 2, "pct_annotations_losing": 2,
                     "lost_area_pct": 4}).to_string())
print("\nSaved: results/resize_check.csv")