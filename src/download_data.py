# download_data.py: download BSDS500 and check the official train / val / test splits
# Source: Berkeley Segmentation Data Set and Benchmarks 500 (Arbelaez et al., TPAMI 2011)
#         mirror of the official January 2013 release: https://github.com/BIDS/BSDS500
# Output: data/BSDS500/images/{train,val,test}/*.jpg
#         data/BSDS500/groundTruth/{train,val,test}/*.mat   (human annotations)
#
# Run from the Homework_3 folder:  python src/download_data.py

import urllib.request
import zipfile
from pathlib import Path

URL = "https://github.com/BIDS/BSDS500/archive/refs/heads/master.zip"
DATA_DIR = Path("data")
ZIP_PATH = DATA_DIR / "BSDS500_master.zip"
OUT_DIR = DATA_DIR / "BSDS500"
SPLITS = ["train", "val", "test"]

DATA_DIR.mkdir(exist_ok=True)

# 1. Download the zip (only the first time)
if not ZIP_PATH.exists():
    print("Downloading BSDS500 ... (first time only)")
    urllib.request.urlretrieve(URL, ZIP_PATH)
print(f"Zip file: {ZIP_PATH} ({ZIP_PATH.stat().st_size / 1e6:.0f} MB)")

# 2. Extract only images/ and groundTruth/ (the zip also contains benchmark code we don't need)
with zipfile.ZipFile(ZIP_PATH) as z:
    for member in z.namelist():
        # inside the zip, files look like: BSDS500-master/BSDS500/data/images/train/2092.jpg
        if "/BSDS500/data/" not in member or member.endswith("/"):
            continue
        relative = member.split("/BSDS500/data/", 1)[1]      # e.g. images/train/2092.jpg
        if not relative.startswith(("images/", "groundTruth/")):
            continue
        target = OUT_DIR / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(z.read(member))

# 3. Check: number of images and annotation files per split
print("\nSplit   images  annotations")
for split in SPLITS:
    n_img = len(list((OUT_DIR / "images" / split).glob("*.jpg")))
    n_gt = len(list((OUT_DIR / "groundTruth" / split).glob("*.mat")))
    print(f"{split:6s}  {n_img:6d}  {n_gt:11d}")