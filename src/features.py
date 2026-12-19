# features.py: turn an RGB image into one feature vector per pixel
#   color-only:          (L, a, b)                 -> N x 3
#   color + position:    (L, a, b, lam*x, lam*y)   -> N x 5
# N = number of pixels (height * width)

import cv2
import numpy as np


def lab_features(rgb):
    """Lab color of every pixel, each channel standardized within the image (mean 0, std 1)."""
    lab = cv2.cvtColor(rgb.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)   # L 0..100, a/b about -128..127
    lab = lab.reshape(-1, 3)                                                # one row per pixel
    return (lab - lab.mean(axis=0)) / (lab.std(axis=0) + 1e-8)              # +1e-8 avoids division by zero


def position_features(height, width):
    """(x, y) of every pixel, centered and divided by one shared scale (keeps the image's aspect ratio)."""
    ys, xs = np.mgrid[0:height, 0:width]                                    # pixel row / column grids
    xy = np.stack([xs.ravel(), ys.ravel()], axis=1).astype(np.float32)
    xy -= xy.mean(axis=0)                                                   # center on the image middle
    scale = np.sqrt((xy ** 2).sum(axis=1).mean() / 2)                       # one number for both axes
    return xy / scale


def make_features(rgb, lam=0.0):
    """Feature matrix for clustering. lam = 0 -> color only (N x 3); lam > 0 -> color + position (N x 5)."""
    color = lab_features(rgb)
    if lam == 0:
        return color
    h, w = rgb.shape[:2]
    return np.hstack([color, lam * position_features(h, w)]).astype(np.float32)


# Quick test on the first training image
if __name__ == "__main__":
    from data import list_images, load_image
    img = load_image("train", list_images("train")[0])
    f0 = make_features(img, lam=0)
    f1 = make_features(img, lam=1.0)
    print("Image:", img.shape, "-> pixels:", img.shape[0] * img.shape[1])
    print("Color-only features:", f0.shape, "| mean", f0.mean(axis=0).round(2), "| std", f0.std(axis=0).round(2))
    print("Color+position (lam=1):", f1.shape, "| std", f1.std(axis=0).round(2))