"""Unit tests for src/data/landmark_morph.py.

No MediaPipe here -- landmarks are hand-built numpy arrays, same philosophy
as test_align.py. morph_triangle and morph_faces are pure functions of
images + point arrays, so they're tested with small synthetic images where
the correct answer can be reasoned about directly (solid colors, known
triangles) rather than eyeballed.
"""

import numpy as np
import pytest

from src.data.landmark_morph import (
    add_border_points,
    delaunay_triangles,
    morph_faces,
    morph_triangle,
)


def test_add_border_points_appends_corners_and_midpoints():
    landmarks = np.zeros((5, 2))
    result = add_border_points(landmarks, width=100, height=200)
    assert result.shape == (5 + 8, 2)
    border = result[5:]
    assert [0, 0] in border.tolist()
    assert [99, 199] in border.tolist()
    assert [99, 0] in border.tolist()
    assert [0, 199] in border.tolist()


def test_delaunay_triangles_cover_every_point():
    # A simple 5-point set: 4 corners of a square plus its center.
    points = np.array([[0, 0], [10, 0], [0, 10], [10, 10], [5, 5]], dtype=np.float64)
    triangles = delaunay_triangles(points)

    assert triangles.shape[1] == 3
    used_indices = set(triangles.flatten().tolist())
    assert used_indices == set(range(len(points))), "every point should belong to at least one triangle"


def test_morph_triangle_blends_two_solid_colors():
    """image_a is solid red, image_b is solid blue, same triangle shape in
    both. At alpha=0.5 the blended triangle should read as their average
    (purple), and pixels outside the triangle should be untouched."""
    size = 60
    image_a = np.zeros((size, size, 3), dtype=np.float64)
    image_a[:, :] = [255, 0, 0]  # red
    image_b = np.zeros((size, size, 3), dtype=np.float64)
    image_b[:, :] = [0, 0, 255]  # blue

    triangle = np.array([[10, 10], [50, 10], [30, 50]], dtype=np.float64)
    output = np.zeros((size, size, 3), dtype=np.float64)

    morph_triangle(image_a, triangle, image_b, triangle, triangle, alpha=0.5, output=output)

    # Centroid of the triangle is safely interior -- check it landed on the average color.
    centroid = triangle.mean(axis=0).astype(int)
    pixel = output[centroid[1], centroid[0]]
    np.testing.assert_allclose(pixel, [127.5, 0, 127.5], atol=5)

    # A far corner, well outside the triangle, must be untouched (still zero).
    assert np.allclose(output[0, 0], [0, 0, 0])


def test_morph_triangle_clips_a_triangle_extending_past_the_canvas_edge():
    """Regression test: hit during a real batch run on 224px faces.
    cv2.boundingRect on floating-point points can round outward by a pixel,
    so a triangle touching the canvas edge can produce a rect that pokes
    past it -- this must clip and paint the in-bounds portion, not crash."""
    size = 10
    image_a = np.full((size, size, 3), 100.0)
    image_b = np.full((size, size, 3), 200.0)
    triangle = np.array([[5, 5], [15, 5], [5, 15]], dtype=np.float64)  # deliberately extends past the canvas
    output = np.zeros((size, size, 3), dtype=np.float64)

    morph_triangle(image_a, triangle, image_b, triangle, triangle, alpha=0.5, output=output)  # must not raise

    assert output[6, 6].sum() > 0, "the in-bounds portion of the triangle should still get painted"


@pytest.mark.parametrize("bad_shape_b", [(10, 10, 3)])
def test_morph_faces_rejects_mismatched_shapes(bad_shape_b):
    image_a = np.zeros((20, 20, 3), dtype=np.uint8)
    image_b = np.zeros(bad_shape_b, dtype=np.uint8)
    landmarks = np.array([[5, 5], [15, 5], [10, 15]], dtype=np.float64)
    with pytest.raises(ValueError):
        morph_faces(image_a, landmarks, image_b, landmarks)


@pytest.mark.parametrize("bad_alpha", [-0.1, 1.1])
def test_morph_faces_rejects_invalid_alpha(bad_alpha):
    image = np.zeros((20, 20, 3), dtype=np.uint8)
    landmarks = np.array([[5, 5], [15, 5], [10, 15]], dtype=np.float64)
    with pytest.raises(ValueError):
        morph_faces(image, landmarks, image, landmarks, alpha=bad_alpha)


def _solid_image_with_landmarks(size, color):
    image = np.zeros((size, size, 3), dtype=np.uint8)
    image[:, :] = color
    # A handful of interior points is enough to give Delaunay something to
    # triangulate; add_border_points covers the rest of the canvas.
    landmarks = np.array(
        [[size * 0.3, size * 0.3], [size * 0.7, size * 0.3], [size * 0.5, size * 0.7]],
        dtype=np.float64,
    )
    return image, landmarks


def test_morph_faces_clamps_out_of_bounds_landmarks():
    """Regression test: hit for real generating morphs from FRLL photos --
    MediaPipe extrapolated a chin landmark to y=234 on a 224px-tall aligned
    image (alignment had cropped part of that subject's chin out of frame).
    morph_faces must clamp landmarks to the canvas, not crash trying to
    read pixels that don't exist there."""
    size = 80
    image_a, landmarks_a = _solid_image_with_landmarks(size, color=(200, 20, 20))
    image_b, landmarks_b = _solid_image_with_landmarks(size, color=(20, 20, 200))
    landmarks_a = np.vstack([landmarks_a, [[size * 0.5, size * 0.6]]])
    landmarks_b = np.vstack([landmarks_b, [[size * 0.5, size + 20]]])  # off-canvas, like the real chin point

    output = morph_faces(image_a, landmarks_a, image_b, landmarks_b, alpha=0.5)  # must not raise
    assert output.shape == (size, size, 3)


def test_morph_faces_alpha_zero_is_approximately_image_a():
    """At alpha=0 the target shape equals image_a's own landmarks, so every
    triangle warps image_a onto itself (an identity transform) -- the
    output should reconstruct image_a, not blend in any of image_b."""
    size = 80
    image_a, landmarks_a = _solid_image_with_landmarks(size, color=(200, 20, 20))
    image_b, landmarks_b = _solid_image_with_landmarks(size, color=(20, 20, 200))

    output = morph_faces(image_a, landmarks_a, image_b, landmarks_b, alpha=0.0)

    mean_abs_diff = np.abs(output.astype(int) - image_a.astype(int)).mean()
    assert mean_abs_diff < 3.0


def test_morph_faces_alpha_one_is_approximately_image_b():
    size = 80
    image_a, landmarks_a = _solid_image_with_landmarks(size, color=(200, 20, 20))
    image_b, landmarks_b = _solid_image_with_landmarks(size, color=(20, 20, 200))

    output = morph_faces(image_a, landmarks_a, image_b, landmarks_b, alpha=1.0)

    mean_abs_diff = np.abs(output.astype(int) - image_b.astype(int)).mean()
    assert mean_abs_diff < 3.0


def test_morph_faces_alpha_half_is_between_the_two_colors():
    size = 80
    image_a, landmarks_a = _solid_image_with_landmarks(size, color=(200, 20, 20))
    image_b, landmarks_b = _solid_image_with_landmarks(size, color=(20, 20, 200))

    output = morph_faces(image_a, landmarks_a, image_b, landmarks_b, alpha=0.5)

    center = size // 2
    pixel = output[center, center].astype(float)
    np.testing.assert_allclose(pixel, [110, 20, 110], atol=15)
