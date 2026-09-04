"""Unit tests for src/data/align.py.

No images and no MediaPipe here on purpose -- alignment_transform and
eye_centers are pure functions of landmark coordinates, so they're tested
directly with hand-built coordinate arrays. align_face (which actually
warps pixels) gets one end-to-end test using a synthetic image with two
marker dots standing in for eyes, checked with an actual MediaPipe photo
separately as a visual smoke test, not a unit test.
"""

from pathlib import Path

import numpy as np
import pytest

from src.data.align import (
    IMAGE_LEFT_EYE_CORNERS,
    IMAGE_RIGHT_EYE_CORNERS,
    align_face,
    alignment_transform,
    eye_centers,
)


def _landmarks_with_eyes(left_eye_point, right_eye_point, n=468):
    """Build a landmark array where every IMAGE_LEFT_EYE_CORNERS index sits
    at left_eye_point and every IMAGE_RIGHT_EYE_CORNERS index sits at
    right_eye_point -- makes eye_centers() land exactly on those two
    points."""
    landmarks = np.zeros((n, 2))
    for idx in IMAGE_LEFT_EYE_CORNERS:
        landmarks[idx] = left_eye_point
    for idx in IMAGE_RIGHT_EYE_CORNERS:
        landmarks[idx] = right_eye_point
    return landmarks


def test_eye_centers_reads_the_right_indices():
    landmarks = _landmarks_with_eyes(left_eye_point=[10, 20], right_eye_point=[50, 22])
    left, right = eye_centers(landmarks)
    np.testing.assert_allclose(left, [10, 20])
    np.testing.assert_allclose(right, [50, 22])


@pytest.mark.parametrize("tilt_degrees", [0, 15, -30, 90])
def test_alignment_transform_levels_and_spaces_the_eyes(tilt_degrees):
    """Whatever the input tilt, after the transform: eyes are level (same y),
    the eyes are exactly the target distance apart, and they're centered
    horizontally in the output canvas. This must hold for any starting
    angle -- that's the whole point of the transform."""
    output_size = 224
    eye_distance_fraction = 0.35
    eye_y_fraction = 0.4

    # A pair of points `radius` apart, tilted by tilt_degrees, centered at (100, 120).
    radius = 40
    theta = np.radians(tilt_degrees)
    center = np.array([100.0, 120.0])
    left_eye = center - radius * np.array([np.cos(theta), np.sin(theta)])
    right_eye = center + radius * np.array([np.cos(theta), np.sin(theta)])

    M = alignment_transform(
        left_eye, right_eye,
        output_size=output_size,
        eye_distance_fraction=eye_distance_fraction,
        eye_y_fraction=eye_y_fraction,
    )

    def apply(point):
        x, y = point
        return np.array([M[0, 0] * x + M[0, 1] * y + M[0, 2], M[1, 0] * x + M[1, 1] * y + M[1, 2]])

    new_left = apply(left_eye)
    new_right = apply(right_eye)

    assert new_left[1] == pytest.approx(new_right[1], abs=1e-6), "eyes should be level after alignment"
    assert new_left[1] == pytest.approx(output_size * eye_y_fraction, abs=1e-6)

    new_distance = np.hypot(*(new_right - new_left))
    assert new_distance == pytest.approx(eye_distance_fraction * output_size, abs=1e-6)

    midpoint_x = (new_left[0] + new_right[0]) / 2
    assert midpoint_x == pytest.approx(output_size / 2, abs=1e-6)


def test_alignment_transform_rejects_coincident_eyes():
    with pytest.raises(ValueError):
        alignment_transform(np.array([5.0, 5.0]), np.array([5.0, 5.0]))


def test_align_face_moves_marker_dots_to_expected_positions():
    """End-to-end check: draw two colored dots on a blank image standing in
    for eyes, run align_face, and confirm the dots land where the geometry
    predicts -- this exercises the actual pixel warp (cv2.warpAffine), not
    just the matrix math."""
    output_size = 224
    source_size = 300
    image = np.zeros((source_size, source_size, 3), dtype=np.uint8)

    left_eye_src = np.array([100.0, 140.0])
    right_eye_src = np.array([180.0, 140.0])
    # Paint small squares at the eye positions so we can find them after warping.
    for point, color in [(left_eye_src, (255, 0, 0)), (right_eye_src, (0, 255, 0))]:
        x, y = int(point[0]), int(point[1])
        image[y - 2:y + 3, x - 2:x + 3] = color

    landmarks = _landmarks_with_eyes(left_eye_src, right_eye_src)
    aligned = align_face(image, landmarks, output_size=output_size)

    red_ys, red_xs = np.where(aligned[:, :, 0] > 200)
    green_ys, green_xs = np.where(aligned[:, :, 1] > 200)

    assert red_xs.size > 0 and green_xs.size > 0, "both marker dots should survive the warp"

    red_center = np.array([red_xs.mean(), red_ys.mean()])
    green_center = np.array([green_xs.mean(), green_ys.mean()])

    expected_distance = 0.35 * output_size
    actual_distance = np.hypot(*(green_center - red_center))
    assert actual_distance == pytest.approx(expected_distance, abs=2.0)
    assert red_center[1] == pytest.approx(green_center[1], abs=2.0)
    # Orientation, not just relative geometry: a 180-degree-rotated solution
    # would also satisfy "level and correctly spaced" (same distance, same
    # y), just with left/right swapped. Pin down which side is which so a
    # future change to alignment_transform's math can't silently flip the
    # image and still pass the checks above.
    assert red_center[0] < green_center[0], "left-marked eye should land left of the right-marked eye"


def test_real_mediapipe_eye_indices_match_screen_side():
    """Regression test for the actual bug this alignment code shipped with
    once: MediaPipe names landmarks by the SUBJECT's own left/right, which
    is mirrored on screen for someone facing the camera. IMAGE_LEFT_EYE_CORNERS
    and IMAGE_RIGHT_EYE_CORNERS must be assigned so eye_centers() returns
    screen-left before screen-right for an upright frontal photo -- the
    synthetic tests above can't catch this, because they choose their own
    coordinates and are self-consistent regardless of which real MediaPipe
    index means what. Only a real detector run against a real, known-upright
    photo can verify that mapping.
    """
    sample = Path(__file__).resolve().parents[1] / "data" / "raw" / "frll" / "neutral_front" / "neutral_front" / "001_03.jpg"
    if not sample.exists():
        pytest.skip("FRLL sample not downloaded (run: python -m src.data.download)")

    cv2 = pytest.importorskip("cv2")
    from src.data.landmarks import LandmarkDetector

    bgr = cv2.imread(str(sample))
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    landmarks = LandmarkDetector().detect(rgb)
    assert landmarks is not None, "expected a face in the FRLL sample photo"

    left, right = eye_centers(landmarks)
    assert left[0] < right[0], (
        "IMAGE_LEFT_EYE_CORNERS / IMAGE_RIGHT_EYE_CORNERS are mapped to the wrong "
        "MediaPipe indices -- eye_centers() returned screen-left eye further right "
        "than screen-right eye on an upright frontal photo"
    )
