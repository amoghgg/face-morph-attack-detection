"""Robustness study: how much does each model's detection performance
degrade under JPEG re-compression and a resize round-trip? CLAUDE.md rule
#4 -- a required eval axis, not a nice-to-have.

This is the model comparison, not just the LBP+SVM study: LBP+SVM was
already shown to collapse catastrophically under compression (D-EER 4.8%
clean -> 67.7% at JPEG quality 10, on the earlier 355-image dataset) --
mechanistically because LBP is a high-frequency differencing operator and
JPEG's whole design is to discard high-frequency content first. The open
question this file actually answers: does a learned CNN representation
share that same weakness, or does it degrade less? That comparison, not
either model's clean-data number alone, is the actual differentiator this
project has going for it (see the "resource-constrained playbook" framing
discussed for the write-up).

Both models train once on CLEAN images (same train set, same
leakage-safe filtering as train_baseline.py / train.py), then get
re-evaluated on the identical test set with each perturbation applied
before scoring. Train stays pristine; only the test-time image degrades --
that mirrors deployment: a detector is built once, and it's the image
arriving at inference time (after whatever compression/printing/scanning
it went through) that's degraded, not the training data.

Simulation, not real print-scan hardware -- see src/data/robustness.py.
"""

from __future__ import annotations

import cv2
import numpy as np
import torch
from sklearn.svm import SVC
from tqdm import tqdm

from src.data.dataset import build_item_lists, load_manifest_and_splits, preprocess_bgr
from src.data.robustness import jpeg_compress, resize_round_trip
from src.metrics import compute_deer
from src.models.handcrafted import extract_features
from src.train import DEVICE, train as train_cnn

JPEG_QUALITIES = [90, 70, 50, 30, 10]
RESIZE_SCALES = [0.75, 0.5, 0.25]


def _svm_scores(svm, items: list[tuple], perturb=None, desc: str = "") -> np.ndarray:
    features = []
    for item in tqdm(items, desc=desc):
        image = cv2.imread(str(item[0]))
        if perturb is not None:
            image = perturb(image)
        features.append(extract_features(image))
    return svm.decision_function(np.stack(features))


def _cnn_scores(model, items: list[tuple], perturb=None, desc: str = "") -> np.ndarray:
    model.eval()
    scores = []
    with torch.no_grad():
        for item in tqdm(items, desc=desc):
            image = cv2.imread(str(item[0]))
            if perturb is not None:
                image = perturb(image)
            # Same preprocess_bgr() the model was trained with in train.py
            # -- a second, independently-written normalization here would
            # risk silently drifting from what the model actually learned.
            tensor = preprocess_bgr(image, augment=False).unsqueeze(0).to(DEVICE)
            scores.append(model(tensor).item())
    return np.array(scores)


def _train_svm(train_items: list[tuple]) -> SVC:
    x_train = np.stack([extract_features(cv2.imread(str(p))) for p, _ in tqdm(train_items, desc="extracting train features")])
    y_train = np.array([label for _, label in train_items])
    svm = SVC(kernel="rbf", class_weight="balanced")
    svm.fit(x_train, y_train)
    return svm


def main() -> None:
    rows, split_of = load_manifest_and_splits()
    train_items, test_items = build_item_lists(rows, split_of)
    y_test = np.array([label for _, label, _ in test_items])

    print(f"=== training LBP+SVM on {len(train_items)} clean train items ===")
    svm = _train_svm(train_items)

    print("\n=== training CNN (reuses src/train.py -- prints its own clean-data report) ===")
    cnn = train_cnn()

    perturbations = (
        [("clean", None)]
        + [(f"jpeg_q{q}", (lambda img, q=q: jpeg_compress(img, q))) for q in JPEG_QUALITIES]
        + [(f"resize_{s}", (lambda img, s=s: resize_round_trip(img, s))) for s in RESIZE_SCALES]
    )

    deer_by_model = {"svm": {}, "cnn": {}}
    for name, perturb in perturbations:
        svm_scores = _svm_scores(svm, test_items, perturb, desc=f"SVM {name}")
        cnn_scores = _cnn_scores(cnn, test_items, perturb, desc=f"CNN {name}")
        deer_by_model["svm"][name] = compute_deer(svm_scores[y_test == 0], svm_scores[y_test == 1])
        deer_by_model["cnn"][name] = compute_deer(cnn_scores[y_test == 0], cnn_scores[y_test == 1])

    print(f"\n=== D-EER across the degradation ladder ({len(test_items)} test items, {int((y_test == 1).sum())} attacks) ===")
    print(f"{'condition':<12} {'LBP+SVM':>10} {'CNN':>10}")
    for name, _ in perturbations:
        svm_deer = deer_by_model["svm"][name] * 100
        cnn_deer = deer_by_model["cnn"][name] * 100
        print(f"{name:<12} {svm_deer:>9.1f}% {cnn_deer:>9.1f}%")

    svm_clean, cnn_clean = deer_by_model["svm"]["clean"], deer_by_model["cnn"]["clean"]
    svm_worst = max(v for k, v in deer_by_model["svm"].items() if k != "clean")
    cnn_worst = max(v for k, v in deer_by_model["cnn"].items() if k != "clean")
    print(f"\nLBP+SVM: {svm_clean*100:.1f}% clean -> {svm_worst*100:.1f}% worst-case (+{(svm_worst-svm_clean)*100:.1f}pp)")
    print(f"CNN:     {cnn_clean*100:.1f}% clean -> {cnn_worst*100:.1f}% worst-case (+{(cnn_worst-cnn_clean)*100:.1f}pp)")


if __name__ == "__main__":
    main()
