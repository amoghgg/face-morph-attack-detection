"""Shared result reporting for every model trained in this project --
handcrafted baseline and deep detector alike report through these two
functions, so a results table compares like with like instead of each
model's script rolling its own printout.
"""

from __future__ import annotations

import numpy as np

from src.metrics import bpcer_at_apcer, compute_deer


def report(bonafide_scores: np.ndarray, attack_scores: np.ndarray, indent: str = "  ") -> None:
    if len(attack_scores) == 0 or len(bonafide_scores) == 0:
        print(f"{indent}(insufficient samples to compute metrics)")
        return
    deer = compute_deer(bonafide_scores, attack_scores)
    bpcer5 = bpcer_at_apcer(bonafide_scores, attack_scores, target_apcer=0.05)
    bpcer10 = bpcer_at_apcer(bonafide_scores, attack_scores, target_apcer=0.10)
    print(f"{indent}D-EER: {deer:.3f}   BPCER@APCER=5%: {bpcer5:.3f}   BPCER@APCER=10%: {bpcer10:.3f}")


def report_by_source(scores: np.ndarray, labels: np.ndarray, sources: list[str]) -> None:
    """scores/labels: full test-set arrays. sources: parallel list, the
    generator name for attacks or "frll_bonafide" for bona fide items."""
    sources = np.array(sources)
    bonafide_scores = scores[labels == 0]
    attack_scores_all = scores[labels == 1]

    print(f"\noverall (all test attacks pooled, {len(attack_scores_all)} morphs across every source):")
    report(bonafide_scores, attack_scores_all)

    print("\nbroken down by attack source (own train-time generator vs each held-out FRLL-Morphs generator):")
    for source in sorted(set(sources) - {"frll_bonafide"}):
        mask = (sources == source) & (labels == 1)
        source_scores = scores[mask]
        if len(source_scores) == 0:
            continue
        print(f"  {source} (n={len(source_scores)}):")
        report(bonafide_scores, source_scores, indent="    ")
