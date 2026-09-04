"""Unit tests for src/metrics.py.

The strategy here is layered, the way you'd want a student to test any
numerical function:

1. Hand-computed toy cases -- worked out on paper (see comments), small
   enough to trust by inspection. These catch off-by-one and direction
   (< vs <=) bugs, which are the errors most likely to silently invert a
   metric.
2. Degenerate extremes -- perfect separation and complete overlap. These
   are the two ends of the possible-score-distribution spectrum and have
   analytically known answers (D-EER = 0 and D-EER = 0.5 respectively).
3. A property check (monotonicity) that must hold for ANY input, not just
   the toy cases -- this catches bugs the hand-picked examples happen not
   to trigger.
4. A cross-check of the fast, vectorized compute_det_curve against a
   deliberately naive, obviously-correct O(n*m) reimplementation, on random
   data. This is the strongest test in the file: it doesn't rely on anyone
   having hand-computed the right answer, it relies on two independently
   written implementations agreeing.
5. Input validation -- empty arrays and out-of-range arguments should raise,
   not silently return garbage.
"""

import numpy as np
import pytest

from src.metrics import apcer, bpcer, bpcer_at_apcer, compute_deer, compute_det_curve


# ---------------------------------------------------------------------------
# 1. Hand-computed toy cases
# ---------------------------------------------------------------------------

def test_apcer_bpcer_hand_computed():
    """bonafide=[1,2,3,4,5], attack=[3,4,5,6,7], threshold=4.
    Classify as attack iff score >= 4.
    apcer = fraction of attack scores < 4 = {3} / 5 = 0.2
    bpcer = fraction of bonafide scores >= 4 = {4,5} / 5 = 0.4
    """
    bonafide = [1, 2, 3, 4, 5]
    attack = [3, 4, 5, 6, 7]
    assert apcer(attack, threshold=4) == pytest.approx(0.2)
    assert bpcer(bonafide, threshold=4) == pytest.approx(0.4)


def test_deer_hand_computed():
    """bonafide=[0,1,2,3], attack=[1,2,3,4].
    Worked out by hand (see PR description / module docstring for the
    threshold-by-threshold table): APCER and BPCER cross between
    threshold=2 (apcer=0.25, bpcer=0.5) and threshold=3 (apcer=0.5,
    bpcer=0.25), interpolating to D-EER = 0.375.
    """
    bonafide = [0, 1, 2, 3]
    attack = [1, 2, 3, 4]
    assert compute_deer(bonafide, attack) == pytest.approx(0.375)


def test_bpcer_at_apcer_hand_computed():
    """Same bonafide/attack pair as test_deer_hand_computed.
    Achievable APCER values along the curve are {0, 0.25, 0.5, 0.75, 1.0}.
    - target 0.25 is achieved exactly at threshold=2, where bpcer=0.5.
    - target 0.1 is not achievable; the strictest threshold still under it
      is threshold=1 (apcer=0), where bpcer=0.75.
    - target 1.0 is achieved at the loosest threshold (+inf), bpcer=0.
    """
    bonafide = [0, 1, 2, 3]
    attack = [1, 2, 3, 4]
    assert bpcer_at_apcer(bonafide, attack, 0.25) == pytest.approx(0.5)
    assert bpcer_at_apcer(bonafide, attack, 0.1) == pytest.approx(0.75)
    assert bpcer_at_apcer(bonafide, attack, 1.0) == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# 2. Degenerate extremes
# ---------------------------------------------------------------------------

def test_perfect_separation_gives_zero_deer():
    """Non-overlapping score ranges: some threshold gets both errors to
    zero simultaneously, so D-EER must be exactly 0."""
    bonafide = [0.1, 0.15, 0.2, 0.3]
    attack = [0.7, 0.8, 0.85, 0.9]
    assert compute_deer(bonafide, attack) == pytest.approx(0.0)
    assert bpcer_at_apcer(bonafide, attack, target_apcer=0.0) == pytest.approx(0.0)


def test_complete_overlap_gives_half_deer():
    """Identical score distributions for both classes: the detector carries
    no information, so no threshold can beat a coin flip -- D-EER = 0.5."""
    bonafide = [0, 1]
    attack = [0, 1]
    assert compute_deer(bonafide, attack) == pytest.approx(0.5)


# ---------------------------------------------------------------------------
# 3. Property check: the DET curve must be monotonic for any input
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("seed", range(5))
def test_det_curve_is_monotonic(seed):
    """As the threshold rises, classifying something as 'attack' gets
    stricter: APCER (missed attacks) can only go up, BPCER (false alarms
    on genuine users) can only go down. This must hold no matter what the
    score distributions look like."""
    rng = np.random.default_rng(seed)
    bonafide = rng.normal(loc=0.0, scale=1.0, size=200)
    attack = rng.normal(loc=0.5, scale=1.0, size=200)

    _, apcer_values, bpcer_values = compute_det_curve(bonafide, attack)

    assert np.all(np.diff(apcer_values) >= 0)
    assert np.all(np.diff(bpcer_values) <= 0)
    assert apcer_values[0] == pytest.approx(0.0)
    assert bpcer_values[0] == pytest.approx(1.0)
    assert apcer_values[-1] == pytest.approx(1.0)
    assert bpcer_values[-1] == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# 4. Cross-check against an independent, deliberately naive implementation
# ---------------------------------------------------------------------------

def _naive_det_curve(bonafide_scores, attack_scores):
    """Textbook O(n*m) reimplementation used only to check compute_det_curve
    against a second, independently-written source of truth. Written from
    the same definitions but without any of the sorting/searchsorted
    cleverness, so a bug in that cleverness won't be replicated here."""
    bonafide_scores = np.asarray(bonafide_scores, dtype=float)
    attack_scores = np.asarray(attack_scores, dtype=float)
    thresholds = np.concatenate((
        [-np.inf],
        np.unique(np.concatenate([bonafide_scores, attack_scores])),
        [np.inf],
    ))
    apcer_values = np.array([np.mean(attack_scores < t) for t in thresholds])
    bpcer_values = np.array([np.mean(bonafide_scores >= t) for t in thresholds])
    return thresholds, apcer_values, bpcer_values


@pytest.mark.parametrize("seed", range(5))
def test_det_curve_matches_naive_reference(seed):
    rng = np.random.default_rng(seed)
    bonafide = rng.normal(loc=0.0, scale=1.0, size=150)
    attack = rng.normal(loc=0.3, scale=1.2, size=150)

    thresholds, apcer_values, bpcer_values = compute_det_curve(bonafide, attack)
    _, naive_apcer, naive_bpcer = _naive_det_curve(bonafide, attack)

    np.testing.assert_allclose(apcer_values, naive_apcer)
    np.testing.assert_allclose(bpcer_values, naive_bpcer)


# ---------------------------------------------------------------------------
# 5. Input validation
# ---------------------------------------------------------------------------

def test_empty_scores_raise():
    with pytest.raises(ValueError):
        compute_det_curve([], [1, 2, 3])
    with pytest.raises(ValueError):
        compute_det_curve([1, 2, 3], [])
    with pytest.raises(ValueError):
        apcer([], threshold=0.5)
    with pytest.raises(ValueError):
        bpcer([], threshold=0.5)


def test_invalid_target_apcer_raises():
    with pytest.raises(ValueError):
        bpcer_at_apcer([0, 1], [0, 1], target_apcer=1.5)
    with pytest.raises(ValueError):
        bpcer_at_apcer([0, 1], [0, 1], target_apcer=-0.1)
