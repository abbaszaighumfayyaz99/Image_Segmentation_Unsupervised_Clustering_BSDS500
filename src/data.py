# data.py: load BSDS500 images and their human annotations at a consistent size
# Used by all segmentation and evaluation scripts.

from pathlib import Path
import cv2
import numpy as np
from scipy.io import loadmat

ROOT = Path("data/BSDS500")
SCALE = 0.5          # resize factor applied to every image AND its annotations


def list_images(split):
    """Return the sorted image IDs (file names without .jpg) of one split: train, val or test."""
    return sorted(p.stem for p in (ROOT / "images" / split).glob("*.jpg"))


def load_image(split, image_id):
    """Load one image as RGB uint8, resized by SCALE with area interpolation."""
    bgr = cv2.imread(str(ROOT / "images" / split / f"{image_id}.jpg"))
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    size = (round(w * SCALE), round(h * SCALE))                     # OpenCV wants (width, height)
    return cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)


def load_annotations(split, image_id):
    """Load all human annotations of one image, resized by SCALE with nearest-neighbor.
    Returns a list of 2-D int arrays (pixel value = region number), one per annotator."""
    gt = loadmat(ROOT / "groundTruth" / split / f"{image_id}.mat")["groundTruth"][0]
    annos = []
    for i in range(len(gt)):
        seg = gt[i]["Segmentation"][0, 0].astype(np.int32)
        h, w = seg.shape
        size = (round(w * SCALE), round(h * SCALE))
        annos.append(cv2.resize(seg, size, interpolation=cv2.INTER_NEAREST))
    return annos


# Quick test: runs only when this file is executed directly
if __name__ == "__main__":
    ids = list_images("train")
    img = load_image("train", ids[0])
    annos = load_annotations("train", ids[0])
    print("Train images:", len(ids), "| first ID:", ids[0])
    print("Image shape (H, W, 3):", img.shape, img.dtype)
    print("Annotations:", len(annos), "| shape:", annos[0].shape,
          "| regions per annotation:", [len(np.unique(a)) for a in annos])