# Image Segmentation with Unsupervised Clustering on BSDS500

Computer Vision, Homework 3 — University of Verona, 2026/27
Author: Abbas Zaighum Fayyaz (VR555433)

Every BSDS500 image is partitioned into k regions with three unsupervised clustering methods
(k-means, Gaussian mixture model, Ward agglomerative clustering), using colour-only features and
colour + position features. The segmentations are evaluated against the multiple human annotations
with mIoU, Adjusted Rand Index and Boundary F-score. Graph cuts (optional) are not used.

## Results (test split, 200 images, mean over images)

| Method        | Features         | mIoU  | ARI   | Boundary F | Runtime / image (s) | Regions | Connected pieces |
|---------------|------------------|-------|-------|------------|---------------------|---------|------------------|
| k-means       | colour + position| 0.152 | 0.328 | 0.485      | 0.195               | 8       | 519              |
| k-means       | colour only      | 0.129 | 0.297 | 0.437      | 0.172               | 8       | 1505             |
| GMM           | colour + position| 0.167 | 0.354 | 0.484      | 0.457               | 8       | 512              |
| GMM           | colour only      | 0.135 | 0.308 | 0.441      | 0.368               | 8       | 1637             |
| Agglomerative | colour + position| 0.150 | 0.319 | 0.462      | 0.223               | 8       | 175              |
| Agglomerative | colour only      | 0.128 | 0.302 | 0.440      | 0.216               | 8       | 1469             |
| Human (each annotator vs the others) | — | 0.344 | 0.694 | 0.763 | — | 20.4 | 27.7 |

Standard deviations: `results/test_summary.csv`. Paired Wilcoxon tests: `results/significance_tests.csv`.
Runtimes were measured on an Intel Core i9 MacBook Pro (CPU only) and depend on the machine.

## Repository structure

```
src/
  download_data.py      download BSDS500 and check the official splits
  explore_data.py       dataset statistics and example annotations
  resize_check.py       effect of the 0.5 resizing on the human annotations
  data.py               image / annotation loading with consistent resizing
  features.py           Lab colour features and normalized position features
  segment.py            k-means, GMM and agglomerative segmentation
  metrics.py            mIoU (Hungarian matching), ARI, Boundary F-score, region counts
  validate.py           selection of k and lambda on the validation split
  evaluate_test.py      single evaluation on the test split
  analyze_test.py       results table, significance tests, example figures
  scene_analysis.py     scores vs colour variation, texture, region count, human agreement
  position_figure.py    colour-only vs colour + position on test images
configs/hw3_config.json selected parameters, preprocessing, method settings, seeds, versions
splits/                 image IDs of the official train / val / test splits
results/                all generated metrics (CSV) and figures (PNG)
logs/                   console output of every step
run_all.sh              runs the whole pipeline in order
requirements.txt        exact package versions
```

## Environment

- Python 3.11.18, macOS (Intel x86_64), CPU only
- numpy 1.26.4, scipy 1.17.1, scikit-learn 1.6.1, opencv-python 4.10.0.84, pandas 2.2.3,
  matplotlib 3.9.4, tqdm 4.67.1 (also in `requirements.txt`)

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Dataset

- **BSDS500** — Berkeley Segmentation Data Set and Benchmarks 500 (Arbelaez et al., 2011),
  official splits: 200 train / 100 validation / 200 test images, 4–9 human annotations per image.
- Source: https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/grouping/resources.html
  (downloaded from the mirror of the official release: https://github.com/BIDS/BSDS500).
- Terms of use: free for non-commercial research and educational purposes; please cite the papers below.
- The dataset is **not** included in this repository. Download it (168 MB) with:

```bash
python src/download_data.py
```

This creates `data/BSDS500/images/{train,val,test}` and `data/BSDS500/groundTruth/{train,val,test}`.

## How to reproduce

All commands are run from the repository folder with the environment active.

**Everything in one command** (about 1 hour; the validation grid search takes most of it):

```bash
bash run_all.sh
```

To reuse the saved validation grid (`results/validation_grid.csv`) and skip the grid search (about 15 minutes):

```bash
bash run_all.sh --reuse
```

**Step by step:**

```bash
python src/download_data.py      # dataset
python src/explore_data.py       # dataset statistics
python src/resize_check.py       # resizing effect on annotations
python src/segment.py            # sanity check of the three methods (train image)
python src/metrics.py            # sanity check of the metrics (train image)
python src/validate.py           # parameter selection on validation (--reuse: from saved grid)
python src/evaluate_test.py      # test evaluation of all methods
python src/analyze_test.py       # tables, significance tests, figures
python src/scene_analysis.py     # analysis of success / failure factors
python src/position_figure.py    # colour-only vs colour + position figure
```

## Method summary

- **Preprocessing:** images resized by 0.5 (area interpolation) to 160 x 240 or 240 x 160 pixels;
  annotations resized with nearest-neighbour interpolation.
- **Features:** CIELAB colour, each channel standardized per image; position = pixel (x, y) centred
  and divided by one shared scale (keeps the aspect ratio), multiplied by the spatial weight lambda.
  lambda = 0 gives colour-only clustering.
- **Methods:** k-means (k-means++, 4 initializations, max 300 iterations, tol 1e-4, all pixels);
  GMM (full covariance, k-means initialization, max 100 iterations, tol 1e-3, fitted on 10,000 random
  pixels); Ward agglomerative clustering on 3,000 random pixels, remaining pixels assigned to the
  nearest cluster mean. The cluster label of each pixel is its region label.
- **Parameter selection (validation only):** k in {4, 8, 12, 16}, lambda in {0, 0.5, 1, 2, 3, 4};
  the best lambda per method and k by mean validation mIoU, then one k for all methods.
  Selected: k = 8; lambda = 1 (k-means), 2 (GMM), 2 (agglomerative). The colour-only variant uses
  the same k = 8.
- **Metrics:** mIoU with one-to-one Hungarian matching of regions (sum of matched IoU divided by
  max(#predicted, #reference) regions); ARI over all pixels; Boundary F-score with a 2-pixel tolerance
  (about 0.75% of the image diagonal). Each metric is computed against every human annotation and
  averaged per image, then averaged over images.

## Reproducibility

- Seeds: Python `random`, NumPy and scikit-learn `random_state` are all set to 42; pixel sampling
  uses `numpy.random.default_rng(42)`.
- All parameters, preprocessing settings, seeds and package versions are saved in `configs/hw3_config.json`.
- The test split is used only once, in `evaluate_test.py`, after the parameters were fixed on validation.
- Nondeterminism: in a repeated run, k-means and agglomerative clustering gave identical labels; GMM
  changed a few pixels lying almost exactly between two components (scores identical to 3 decimals),
  due to multithreaded floating-point operations. Runtimes depend on the machine and its load.

## References

- P. Arbelaez, M. Maire, C. Fowlkes, J. Malik. Contour Detection and Hierarchical Image Segmentation.
  IEEE TPAMI, 33(5):898–916, 2011.
- D. Martin, C. Fowlkes, D. Tal, J. Malik. A Database of Human Segmented Natural Images and its
  Application to Evaluating Segmentation Algorithms and Measuring Ecological Statistics. ICCV 2001.