"""Unit tests for src/models/handcrafted.py."""

import numpy as np
import pytest

from src.models.handcrafted import extract_features, extract_lbp_histogram


def test_flat_image_concentrates_in_one_bin():
    """A perfectly flat region has no texture -- every pixel's neighbors
    equal itself, which "uniform" LBP encodes as a single specific code.
    Border pixels see slightly different neighbor windows, so this checks
    the histogram is dominated by one bin, not perfectly pure."""
    image = np.full((64, 64), 120, dtype=np.uint8)
    hist = extract_lbp_histogram(image, radius=2, n_points=16, grid_size=1)

    assert hist.shape == (18,)  # n_points + 2 bins
    assert hist.sum() == pytest.approx(1.0)
    assert hist.max() > 0.8


def test_feature_length_matches_grid_and_bins():
    image = np.random.default_rng(0).integers(0, 256, size=(224, 224), dtype=np.uint8)
    hist = extract_lbp_histogram(image, radius=2, n_points=16, grid_size=8)
    assert hist.shape == (8 * 8 * 18,)


def test_each_cell_histogram_is_normalized():
    """Every one of the 64 per-cell histograms must independently sum to 1
    -- if cell size varied and normalization used the wrong denominator, a
    downstream classifier would see cell position leaking into feature
    magnitude instead of pure texture content."""
    image = np.random.default_rng(1).integers(0, 256, size=(224, 224), dtype=np.uint8)
    hist = extract_lbp_histogram(image, radius=2, n_points=16, grid_size=8)
    cells = hist.reshape(64, 18)
    np.testing.assert_allclose(cells.sum(axis=1), np.ones(64), atol=1e-6)


def test_rejects_non_2d_input():
    color_image = np.zeros((32, 32, 3), dtype=np.uint8)
    with pytest.raises(ValueError):
        extract_lbp_histogram(color_image)


def test_rejects_image_too_small_for_grid():
    tiny = np.zeros((4, 4), dtype=np.uint8)
    with pytest.raises(ValueError):
        extract_lbp_histogram(tiny, grid_size=8)


def test_flat_and_noisy_images_produce_different_histograms():
    """Sanity check that the descriptor actually responds to texture: a
    flat region and heavy noise should not land on the same feature
    vector."""
    flat = np.full((64, 64), 120, dtype=np.uint8)
    noisy = np.random.default_rng(2).integers(0, 256, size=(64, 64), dtype=np.uint8)

    hist_flat = extract_lbp_histogram(flat, grid_size=1)
    hist_noisy = extract_lbp_histogram(noisy, grid_size=1)

    assert not np.allclose(hist_flat, hist_noisy, atol=0.05)


def test_extract_features_wraps_bgr_image():
    image_bgr = np.random.default_rng(3).integers(0, 256, size=(224, 224, 3), dtype=np.uint8)
    features = extract_features(image_bgr)
    assert features.shape == (8 * 8 * 18,)


def test_extract_features_excludes_the_border_margin():
    """margin=0.15 must actually crop out the border, not just be a
    documented intention -- verify by changing only a strip inside the
    excluded margin (15% of 224 ~= 33px) and confirming the feature vector
    is unaffected. This is the fix for a real early bug: whole-image LBP
    was picking up morph-warp artifacts near the canvas edge, not just
    facial texture, and inflating the baseline's apparent accuracy."""
    size = 224
    base = np.random.default_rng(4).integers(0, 256, size=(size, size, 3), dtype=np.uint8)
    modified = base.copy()
    modified[:10, :, :] = 255  # well inside the ~33px excluded margin

    np.testing.assert_allclose(extract_features(base), extract_features(modified))
