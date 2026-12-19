# evaluate_test.py: the SINGLE evaluation on the TEST split, using the settings chosen on validation.
# For each method: the selected (k, lambda), plus the same k with lambda = 0 (color only) as an ablation.
# Each human annotation is also scored against the other humans (upper reference).
# Saves: results/test_per_image.csv

import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from data import list_images, load_image, load_annotations
from segment import SEED, segment
from metrics import evaluate

config = json.loads(Path("configs/hw3_config.json").read_text())
K = config["selected"]["k"]
LAMBDA = config["selected"]["lambda"]          # {"kmeans": 1.0, "gmm": 2.0, "agglo": 2.0}

random.seed(SEED)
np.random.seed(SEED)
test_ids = list_images("test")

# Warm-up: one-time library start-up must not be counted in the runtime
warm = load_image("test", test_ids[0])
for method, lam in LAMBDA.items():
    segment(warm, method, K, lam, SEED)

rows = []
for image_id in tqdm(test_ids, desc="test images"):
    img, refs = load_image("test", image_id), load_annotations("test", image_id)

    # the three methods, with and without position features
    for method, lam in LAMBDA.items():
        for variant, l in [("color+position", lam), ("color only", 0.0)]:
            seg, runtime = segment(img, method, K, l, SEED)
            rows.append({"image_id": image_id, "method": method, "variant": variant,
                         "k": K, "lam": l, "runtime": runtime, **evaluate(seg, refs)})

    # human reference: each annotation vs the other annotations, averaged
    human = [evaluate(refs[i], [r for j, r in enumerate(refs) if j != i]) for i in range(len(refs))]
    rows.append({"image_id": image_id, "method": "human", "variant": "reference",
                 "k": np.nan, "lam": np.nan, "runtime": np.nan,
                 **{m: float(np.mean([h[m] for h in human])) for m in human[0]}})

Path("results").mkdir(exist_ok=True)
pd.DataFrame(rows).to_csv("results/test_per_image.csv", index=False)
print(f"Saved: results/test_per_image.csv ({len(rows)} rows, {len(test_ids)} test images)")