"""Unit tests for src/data/robustness.py."""

import numpy as np
import pytest

from src.data.robustness import jpeg_compress, resize_round_trip


def _textured_image(size=128, seed=0):
    """Random noise compresses/resizes poorly (unlike a flat image), which
    makes the effect of each perturbation clearly measurable rather than
    hidden by JPEG/resize handling flat regions perfectly either way."""
    return np.random.default_rng(seed).integers(0, 256, size=(size, size, 3), dtype=np.uint8)


def test_jpeg_compress_preserves_shape_and_dtype():
    image = _textured_image()
    out = jpeg_compress(image, quality=50)
    assert out.shape == image.shape
    assert out.dtype == image.dtype


def test_jpeg_compress_lower_quality_means_more_distortion():
    image = _textured_image()
    diffs = []
    for quality in [90, 50, 10]:
        out = jpeg_compress(image, quality)
        diffs.append(np.abs(out.astype(int) - image.astype(int)).mean())
    assert diffs[0] < diffs[1] < diffs[2], f"expected distortion to increase as quality drops: {diffs}"


@pytest.mark.parametrize("bad_quality", [0, 101, -5])
def test_jpeg_compress_rejects_out_of_range_quality(bad_quality):
    with pytest.raises(ValueError):
        jpeg_compress(_textured_image(), quality=bad_quality)


def test_resize_round_trip_preserves_original_dimensions():
    image = _textured_image(size=100)
    out = resize_round_trip(image, scale=0.5)
    assert out.shape == image.shape


def test_resize_round_trip_smaller_scale_means_more_detail_loss():
    image = _textured_image()
    diffs = []
    for scale in [1.0, 0.5, 0.2]:
        out = resize_round_trip(image, scale)
        diffs.append(np.abs(out.astype(int) - image.astype(int)).mean())
    assert diffs[0] < diffs[1] < diffs[2], f"expected detail loss to increase as scale drops: {diffs}"


@pytest.mark.parametrize("bad_scale", [0.0, 1.5, -0.1])
def test_resize_round_trip_rejects_out_of_range_scale(bad_scale):
    with pytest.raises(ValueError):
        resize_round_trip(_textured_image(), scale=bad_scale)
