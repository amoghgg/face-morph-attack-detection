"""ISO/IEC 30107-3 presentation attack detection metrics.

This file exists before any model does, on purpose (see CLAUDE.md). If the
evaluation code is wrong, every result produced later is wrong too, and a
bug here is much easier to hide than a bug in a model -- it just quietly
makes the detector look better or worse than it is. So: read this file
slowly, and trust the tests over intuition.

Score convention (get this backwards and every number below is inverted)
--------------------------------------------------------------------------
A detector outputs one real number per face image: how "morph-like" it
looks. We fix the convention that HIGHER SCORE MEANS MORE LIKELY TO BE AN
ATTACK (a morph). Given a decision threshold t, a presentation is classified
as an attack if score >= t, and as bona fide otherwise.

Two populations of scores come out of an evaluation run:
- bonafide_scores: scores for genuine, unmorphed face images.
- attack_scores:   scores for morphed face images.

The ISO/IEC 30107-3 standard (presentation attack detection, part 3:
testing and reporting) defines the two error rates a biometric system
operator actually cares about, at a chosen threshold t:

- APCER(t) -- Attack Presentation Classification Error Rate.
  Fraction of ATTACK presentations that fooled the detector, i.e. were
  scored below t and therefore accepted as bona fide. This is the "how
  many morphs slipped through" number.

- BPCER(t) -- Bona fide Presentation Classification Error Rate.
  Fraction of BONA FIDE presentations that were wrongly scored at or
  above t and therefore rejected as attacks. This is the "how many real
  passengers get pulled aside at the gate" number.

These trade off against each other as t moves: raise the threshold (stricter
about calling something an attack) and BPCER falls but APCER rises, and vice
versa. Bare "accuracy" hides this trade-off behind a single threshold choice
and a class balance assumption, which is exactly why CLAUDE.md bans it.

Two numbers get reported from this trade-off:

- D-EER (Detection Equal Error Rate): the threshold where APCER == BPCER,
  and the common value there. A single number that summarizes the whole
  curve, useful for comparing models but not directly an operating point.

- BPCER at a fixed APCER (e.g. APCER = 5% or 10%): "if we insist on
  catching at least 95% of morphs, how many genuine users pay for it with a
  false rejection?" This is the operationally meaningful number -- it is
  what a border-control deployment would actually configure the system to.

Every function below takes 1-D arrays of scores, never labels-and-scores or
a fitted classifier object -- that keeps this module dependency-free from
whatever model code eventually produces the scores.
"""

from __future__ import annotations

import numpy as np


def _validate_scores(bonafide_scores, attack_scores):
    bonafide_scores = np.asarray(bonafide_scores, dtype=float)
    attack_scores = np.asarray(attack_scores, dtype=float)
    if bonafide_scores.ndim != 1 or attack_scores.ndim != 1:
        raise ValueError("scores must be 1-D arrays")
    if bonafide_scores.size == 0 or attack_scores.size == 0:
        raise ValueError("need at least one bona fide score and one attack score")
    if not np.all(np.isfinite(bonafide_scores)) or not np.all(np.isfinite(attack_scores)):
        raise ValueError("scores must be finite (no NaN/inf)")
    return bonafide_scores, attack_scores


def apcer(attack_scores, threshold: float) -> float:
    """Fraction of attack presentations scored below `threshold` (missed morphs)."""
    attack_scores = np.asarray(attack_scores, dtype=float)
    if attack_scores.size == 0:
        raise ValueError("attack_scores is empty")
    return float(np.mean(attack_scores < threshold))


def bpcer(bonafide_scores, threshold: float) -> float:
    """Fraction of bona fide presentations scored at/above `threshold` (false alarms)."""
    bonafide_scores = np.asarray(bonafide_scores, dtype=float)
    if bonafide_scores.size == 0:
        raise ValueError("bonafide_scores is empty")
    return float(np.mean(bonafide_scores >= threshold))


def compute_det_curve(bonafide_scores, attack_scores):
    """Compute (thresholds, apcer_values, bpcer_values) over every threshold
    that changes the classification of at least one sample.

    This is the DET curve: for each candidate threshold t, apcer_values[i]
    and bpcer_values[i] are apcer(attack_scores, t) and bpcer(bonafide_scores, t).
    Only the unique observed scores matter as candidate thresholds -- between
    two consecutive scores nothing about the classification changes, so
    sweeping a continuous grid would just repeat the same few points. Two
    sentinel thresholds (-inf, +inf) are added so the curve covers the full
    range: at -inf everything is called an attack (APCER=0, BPCER=1), at
    +inf nothing is (APCER=1, BPCER=0).

    Implementation note: rather than comparing every threshold against every
    score (O(n*m)), the scores are sorted once and each threshold's counts
    come from a binary search (O((n+m) log(n+m)) total). This matters once
    an eval set has more than a few thousand images.
    """
    bonafide_scores, attack_scores = _validate_scores(bonafide_scores, attack_scores)

    sorted_bonafide = np.sort(bonafide_scores)
    sorted_attack = np.sort(attack_scores)
    n_bonafide = bonafide_scores.size
    n_attack = attack_scores.size

    thresholds = np.concatenate((
        [-np.inf],
        np.unique(np.concatenate([bonafide_scores, attack_scores])),
        [np.inf],
    ))

    # classified as attack iff score >= threshold, so:
    #   apcer(t) = P(attack_score < t)  = (# attack scores below t) / n_attack
    #   bpcer(t) = P(bonafide_score >= t) = (# bonafide scores at/above t) / n_bonafide
    n_attack_below = np.searchsorted(sorted_attack, thresholds, side="left")
    n_bonafide_below = np.searchsorted(sorted_bonafide, thresholds, side="left")

    apcer_values = n_attack_below / n_attack
    bpcer_values = (n_bonafide - n_bonafide_below) / n_bonafide

    return thresholds, apcer_values, bpcer_values


def compute_deer(bonafide_scores, attack_scores) -> float:
    """Detection Equal Error Rate: the value where APCER == BPCER.

    apcer_values is non-decreasing and bpcer_values is non-increasing along
    the threshold sweep, so (apcer - bpcer) crosses zero at most once. Since
    both are step functions, that crossing usually falls between two
    candidate thresholds rather than exactly on one, so it is found by
    linear interpolation between the bracketing points -- the standard
    approach for reporting EER on a finite sample.
    """
    _, apcer_values, bpcer_values = compute_det_curve(bonafide_scores, attack_scores)
    diff = apcer_values - bpcer_values

    sign_change = np.where(diff[:-1] * diff[1:] <= 0)[0]
    if sign_change.size == 0:
        # No exact crossing (can happen on tiny/degenerate samples); fall back
        # to the closest point on the curve rather than raising.
        i = int(np.argmin(np.abs(diff)))
        return float((apcer_values[i] + bpcer_values[i]) / 2)

    i = int(sign_change[0])
    d0, d1 = diff[i], diff[i + 1]
    alpha = 0.0 if d1 == d0 else d0 / (d0 - d1)
    eer = apcer_values[i] + alpha * (apcer_values[i + 1] - apcer_values[i])
    return float(eer)


def bpcer_at_apcer(bonafide_scores, attack_scores, target_apcer: float) -> float:
    """BPCER at the operating point where APCER is held at (at most) `target_apcer`.

    This answers: "configured to miss no more than `target_apcer` of the
    morphs, what false-rejection rate do genuine users see?" Because APCER
    is a step function, it can rarely hit `target_apcer` exactly, so this
    picks the strictest threshold whose APCER does not exceed the target
    (the largest threshold with apcer_values <= target_apcer) -- i.e. the
    best (lowest) BPCER achievable while still guaranteeing the attack-catch
    requirement. If no threshold gets under the target, the BPCER at the
    lowest achieved APCER is returned instead of raising, since the loosest
    possible threshold is still the closest available approximation.
    """
    if not 0.0 <= target_apcer <= 1.0:
        raise ValueError("target_apcer must be in [0, 1]")

    _, apcer_values, bpcer_values = compute_det_curve(bonafide_scores, attack_scores)
    within_target = apcer_values <= target_apcer
    if not np.any(within_target):
        return float(bpcer_values[np.argmin(apcer_values)])

    idx = np.where(within_target)[0][-1]
    return float(bpcer_values[idx])
