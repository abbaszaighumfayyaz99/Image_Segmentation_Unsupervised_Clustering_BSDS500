# segment.py: segment one image into k regions with one of three clustering methods
#   kmeans  - k-means on all pixels
#   gmm     - Gaussian mixture fitted on a pixel sample, then applied to all pixels
#   agglo   - Ward agglomerative clustering on a pixel sample, other pixels join the nearest cluster centre
# The cluster number of each pixel is used directly as its region label (k regions per image).

import time
import numpy as np
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.mixture import GaussianMixture
from features import make_features

SEED = 42
GMM_SAMPLE = 10_000      # pixels used to fit the GMM
AGGLO_SAMPLE = 3_000     # pixels used for agglomerative clustering (memory grows with sample^2)


def cluster(features, method, k, seed=SEED):
    """Return one cluster label (0..k-1) per row of `features`."""
    rng = np.random.default_rng(seed)

    if method == "kmeans":
        km = KMeans(n_clusters=k, init="k-means++", n_init=4, max_iter=300, tol=1e-4, random_state=seed)
        return km.fit_predict(features)

    if method == "gmm":
        idx = rng.choice(len(features), size=min(GMM_SAMPLE, len(features)), replace=False)
        gmm = GaussianMixture(n_components=k, covariance_type="full", init_params="kmeans", n_init=1, max_iter=100, tol=1e-3, reg_covar=1e-6, random_state=seed)
        gmm.fit(features[idx])
        return gmm.predict(features)

    if method == "agglo":
        idx = rng.choice(len(features), size=min(AGGLO_SAMPLE, len(features)), replace=False)
        sample = features[idx]
        sample_labels = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(sample)
        centres = np.stack([sample[sample_labels == c].mean(axis=0) for c in range(k)])
        # every pixel joins the nearest cluster centre (squared Euclidean distance)
        dists = ((features[:, None, :] - centres[None, :, :]) ** 2).sum(axis=2)
        return dists.argmin(axis=1)

    raise ValueError(f"unknown method: {method}")


def segment(rgb, method, k, lam=0.0, seed=SEED):
    """Segment an RGB image. lam = 0 -> color only; lam > 0 -> color + position.
    Returns (label map H x W, runtime in seconds)."""
    start = time.perf_counter()
    feats = make_features(rgb, lam)
    labels = cluster(feats, method, k, seed)
    runtime = time.perf_counter() - start
    return labels.reshape(rgb.shape[:2]), runtime


# Quick test: all methods on the first TRAIN image, with and without position
if __name__ == "__main__":
    import matplotlib.pyplot as plt
    from data import list_images, load_image

    img = load_image("train", list_images("train")[0])
    k = 5
    fig, axes = plt.subplots(2, 4, figsize=(14, 5))
    for row, lam in enumerate([0.0, 1.0]):
        axes[row, 0].imshow(img)
        axes[row, 0].set_title("color only" if lam == 0 else f"color + position (lam={lam})")
        for col, method in enumerate(["kmeans", "gmm", "agglo"], start=1):
            seg, t = segment(img, method, k, lam)
            print(f"{method:6s} lam={lam:3.1f} | regions {len(np.unique(seg))} | {t:.2f} s")
            axes[row, col].imshow(seg, cmap="tab10", interpolation="nearest")
            axes[row, col].set_title(f"{method} ({t:.1f} s)")
    for ax in axes.ravel():
        ax.axis("off")
    plt.tight_layout()
    plt.savefig("results/example_segmentation.png", dpi=110)
    print("Saved: results/example_segmentation.png")