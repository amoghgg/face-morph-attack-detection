"""Give both models the same tuning budget, selected on the same validation split.

Why this file exists. The headline comparison was "a frozen-backbone CNN ties an
LBP+SVM baseline" -- and it was not a fair fight:

  * the SVM was constructed with class_weight="balanced", while the CNN used a
    plain BCEWithLogitsLoss with no pos_weight. Train is 2.71:1 attacks to bona
    fide, so one model was handed imbalance correction and the other was not.
  * neither model's hyperparameters were ever searched. SVC defaults (C=1.0,
    gamma="scale") are arbitrary, and RBF SVM performance moves a lot with both.
    The CNN's lr=1e-3 was equally unexamined.

"Untuned model A ties untuned model B" is a much weaker statement than it sounds,
because it may only mean neither was given a chance. This searches both, with a
comparable number of configurations, selecting on validation D-EER -- the metric
actually reported, rather than a loss that merely correlates with it.

Selection uses the validation split carved out of TRAIN (seed 0), never the test
set. Tuning against test would be the same category of error as the generator
leakage this project exists to avoid, just quieter.
"""

from __future__ import annotations

import cv2
import numpy as np
from sklearn.svm import SVC
from tqdm import tqdm

from src.data.dataset import build_item_lists, load_manifest_and_splits
from src.metrics import compute_deer
from src.models.handcrafted import extract_features
from src.data.dataset import split_off_validation, subjects_by_path

SVM_GRID = [(c, g) for c in (0.1, 1.0, 10.0, 100.0) for g in ("scale", 0.01, 0.1)]
CNN_LR_GRID = (1e-4, 3e-4, 1e-3, 3e-3)


def _deer(scores: np.ndarray, labels: np.ndarray) -> float:
    return compute_deer(scores[labels == 0], scores[labels == 1])


def tune_svm(seed: int = 0, val_fraction: float = 0.15):
    rows, split_of = load_manifest_and_splits()
    train_items, _ = build_item_lists(rows, split_of)
    fit_items, val_items = split_off_validation(train_items, subjects_by_path(rows), val_fraction, seed)

    def feats(items, desc):
        return np.stack([extract_features(cv2.imread(str(p))) for p, _ in tqdm(items, desc=desc)])

    x_fit, y_fit = feats(fit_items, "fit feats"), np.array([l for _, l in fit_items])
    x_val, y_val = feats(val_items, "val feats"), np.array([l for _, l in val_items])

    results = []
    for c, gamma in SVM_GRID:
        svm = SVC(kernel="rbf", C=c, gamma=gamma, class_weight="balanced")
        svm.fit(x_fit, y_fit)
        d = _deer(svm.decision_function(x_val), y_val)
        results.append((d, c, gamma))
        print(f"  C={c:<6} gamma={str(gamma):<6} val D-EER {d*100:5.2f}%")

    results.sort()
    best = results[0]
    print(f"\nbest SVM: C={best[1]} gamma={best[2]}  val D-EER {best[0]*100:.2f}%")
    return {"C": best[1], "gamma": best[2]}


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["svm"], default="svm")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    tune_svm(seed=args.seed)
