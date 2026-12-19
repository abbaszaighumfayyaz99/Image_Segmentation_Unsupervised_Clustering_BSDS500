# metrics.py: compare a predicted segmentation with the human reference annotations
#   ARI  - Adjusted Rand Index over all pixels (label-invariant)
#   mIoU - one-to-one Hungarian matching of predicted and reference regions;
#          sum of matched IoU / max(number of predicted regions, number of reference regions)
#   BF   - boundary F-score with a fixed pixel tolerance
# Every metric is computed against each human annotation and averaged per image.

import numpy as np
from scipy.ndimage import distance_transform_edt, label as connected_label
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score

BOUNDARY_TOL = 2   # pixels at half resolution, about 0.75 % of the image diagonal (BSDS default)


def ari(pred, ref):
    """Adjusted Rand Index over pixels (cluster numbering does not matter)."""
    return adjusted_rand_score(ref.ravel(), pred.ravel())


def miou(pred, ref):
    """Mean IoU after one-to-one Hungarian matching of regions."""
    p_ids, p = np.unique(pred.ravel(), return_inverse=True)
    r_ids, r = np.unique(ref.ravel(), return_inverse=True)
    inter = np.zeros((len(p_ids), len(r_ids)))
    np.add.at(inter, (p, r), 1)                                   # overlap of every (pred, ref) pair
    union = inter.sum(axis=1, keepdims=True) + inter.sum(axis=0, keepdims=True) - inter
    iou = inter / union
    rows, cols = linear_sum_assignment(-iou)                      # matching with maximum total IoU
    return iou[rows, cols].sum() / max(len(p_ids), len(r_ids))    # unmatched regions count as 0


def boundaries(seg):
    """Boolean map of pixels whose right or lower neighbour has a different label."""
    b = np.zeros(seg.shape, dtype=bool)
    b[:, :-1] |= seg[:, :-1] != seg[:, 1:]
    b[:-1, :] |= seg[:-1, :] != seg[1:, :]
    return b


def boundary_f(pred, ref, tol=BOUNDARY_TOL):
    """Boundary F-score: a boundary pixel is correct if the other boundary is within `tol` pixels."""
    bp, br = boundaries(pred), boundaries(ref)
    if not bp.any() and not br.any():
        return 1.0
    if not bp.any() or not br.any():
        return 0.0
    precision = (distance_transform_edt(~br)[bp] <= tol).mean()   # predicted edges near a reference edge
    recall = (distance_transform_edt(~bp)[br] <= tol).mean()      # reference edges found by the prediction
    return 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)


def region_stats(pred):
    """Number of regions (distinct labels) and of connected pieces (4-connectivity)."""
    labels = np.unique(pred)
    pieces = sum(connected_label(pred == lab)[1] for lab in labels)
    return len(labels), pieces


def evaluate(pred, references):
    """Average every metric over all human annotations of one image."""
    n_regions, n_pieces = region_stats(pred)
    return {"miou": float(np.mean([miou(pred, r) for r in references])),
            "ari": float(np.mean([ari(pred, r) for r in references])),
            "bf": float(np.mean([boundary_f(pred, r) for r in references])),
            "n_regions": n_regions, "n_pieces": n_pieces}


# Quick checks on the first TRAIN image
if __name__ == "__main__":
    from data import list_images, load_image, load_annotations
    from segment import segment

    image_id = list_images("train")[0]
    img, refs = load_image("train", image_id), load_annotations("train", image_id)

    # 1. a human annotation compared with the other humans (a realistic upper reference)
    print("human vs other humans :", {k: round(v, 3) for k, v in evaluate(refs[0], refs[1:]).items()})

    # 2. k-means with and without position (k = 5)
    for lam in [0.0, 1.0]:
        seg, _ = segment(img, "kmeans", 5, lam)
        print(f"kmeans lam={lam}         :", {k: round(v, 3) for k, v in evaluate(seg, refs).items()})

    # 3. label invariance: shuffling the cluster numbers must not change any score
    perm = np.random.default_rng(0).permutation(5)
    same = evaluate(seg, refs) == evaluate(perm[seg], refs)
    print("label-invariant       :", same)