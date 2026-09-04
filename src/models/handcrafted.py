"""Handcrafted LBP + SVM baseline (CLAUDE.md rule #5): if a trained CNN
can't beat this simple texture-feature baseline, that's a real finding
worth reporting, not a step to skip past on the way to the "real" model.

Local Binary Patterns capture local texture -- for each pixel, compare it
to its ring of neighbors and encode the pattern of "brighter/darker" as a
small code. Morphing blends two different people's skin texture and
lighting through an affine warp, which tends to leave faint smoothing and
blending artifacts a human eye glosses over but a texture histogram can
pick up -- hence LBP as a from-scratch signal for this problem, independent
of a CNN having "seen" a similar face before.
"""

from __future__ import annotations

import cv2
import numpy as np
from skimage.feature import local_binary_pattern


def extract_lbp_histogram(gray_image: np.ndarray, radius: int = 2, n_points: int = 16, grid_size: int = 8) -> np.ndarray:
    """gray_image: 2D uint8 array. Returns a 1D feature vector: the image
    is split into a grid_size x grid_size grid of cells, each cell gets its
    own normalized "uniform" LBP histogram, and all cells are concatenated.

    Splitting into a grid (rather than one histogram for the whole face) is
    what makes this a *face* descriptor rather than a generic texture
    descriptor -- it keeps coarse spatial information (this histogram came
    from the region around the nose, that one from the cheek), which
    matters because morphing artifacts aren't uniform across the face.
    """
    if gray_image.ndim != 2:
        raise ValueError("gray_image must be a single-channel (grayscale) 2D array")

    codes = local_binary_pattern(gray_image, P=n_points, R=radius, method="uniform")
    n_bins = n_points + 2  # "uniform" LBP: n_points+1 uniform patterns, plus 1 bin for all non-uniform patterns

    h, w = gray_image.shape
    cell_h, cell_w = h // grid_size, w // grid_size
    if cell_h == 0 or cell_w == 0:
        raise ValueError(f"image ({h}x{w}) too small for a {grid_size}x{grid_size} grid")

    histograms = []
    for row in range(grid_size):
        for col in range(grid_size):
            cell = codes[row * cell_h:(row + 1) * cell_h, col * cell_w:(col + 1) * cell_w]
            hist, _ = np.histogram(cell, bins=n_bins, range=(0, n_bins))
            hist = hist.astype(np.float64)
            hist /= hist.sum() + 1e-8  # normalize so cell size doesn't bias the histogram
            histograms.append(hist)

    return np.concatenate(histograms)


def extract_features(image_bgr: np.ndarray, radius: int = 2, n_points: int = 16, grid_size: int = 8, margin: float = 0.15) -> np.ndarray:
    """image_bgr: HxWx3 uint8 array, BGR order (as cv2.imread returns).
    Grayscale conversion, center-crop, then extract_lbp_histogram.

    margin=0.15 excludes the outer 15% of each edge (background, hair,
    ears) before computing LBP. This isn't cosmetic: landmark_morph.py
    warps the ENTIRE canvas, border points included, so background pixels
    near the edge of a morphed image carry faint warp artifacts that have
    nothing to do with facial identity blending. An early version of this
    baseline used the whole image and scored suspiciously well (D-EER
    ~2%, including on StyleGAN morphs it never trained on) -- cropping to
    the face-only region and re-running showed scores got moderately worse
    (~4.5%), confirming part of that signal was the background artifact,
    not genuine morph detection. Restricting to the face region is the
    more honest measurement, even though the number looks worse.
    """
    h, w = image_bgr.shape[:2]
    m_h, m_w = int(h * margin), int(w * margin)
    cropped = image_bgr[m_h:h - m_h, m_w:w - m_w]
    gray = cv2.cvtColor(cropped, cv2.COLOR_BGR2GRAY)
    return extract_lbp_histogram(gray, radius=radius, n_points=n_points, grid_size=grid_size)
