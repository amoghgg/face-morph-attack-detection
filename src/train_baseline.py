"""Train the handcrafted LBP+SVM baseline and evaluate it with the ISO/IEC
30107-3 metrics from src/metrics.py -- the first real use of that module
since it was written, and the whole reason it was built first.

Train set: FRLL bona fide (train-split subjects) + our own landmark morphs
(generate_own_morphs.py -- built exclusively from train-split subjects).

Test set: FRLL bona fide (test-split subjects) + FRLL-Morphs (test-split
items only, i.e. both contributing subjects fell in the test partition) --
this is the unseen-generator benchmark CLAUDE.md's data strategy calls for:
the detector never sees AMSL/FaceMorpher/OpenCV/StyleGAN/WebMorph morphs
during training, only our own from-scratch landmark morphs.

This is a small dataset (a few hundred train images) standing in until SMDD
access comes through -- read the reported numbers as "does the pipeline
work end to end," not as a paper-worthy result.
"""

from __future__ import annotations

import cv2
import numpy as np
from sklearn.svm import SVC
from tqdm import tqdm

from src.data.dataset import build_item_lists, load_manifest_and_splits
from src.eval import report_by_source
from src.models.handcrafted import extract_features


def _extract_all(items: list[tuple], desc: str) -> np.ndarray:
    features = []
    for item in tqdm(items, desc=desc):
        path = item[0]
        image = cv2.imread(str(path))
        features.append(extract_features(image))
    return np.stack(features)


def main() -> None:
    rows, split_of = load_manifest_and_splits()
    train_items, test_items = build_item_lists(rows, split_of)

    n_train_bonafide = sum(1 for _, label in train_items if label == 0)
    n_train_attack = sum(1 for _, label in train_items if label == 1)
    print(f"train: {n_train_bonafide} bona fide, {n_train_attack} attack")
    print(f"test: {sum(1 for *_, s in test_items if s == 'frll_bonafide')} bona fide, "
          f"{sum(1 for *_, s in test_items if s != 'frll_bonafide')} attack")

    x_train = _extract_all(train_items, "extracting train features")
    y_train = np.array([label for _, label in train_items])

    x_test = _extract_all(test_items, "extracting test features")
    sources_test = [source for *_, source in test_items]
    y_test = np.array([label for _, label, _ in test_items])

    svm = SVC(kernel="rbf", class_weight="balanced")
    svm.fit(x_train, y_train)

    # decision_function: signed distance from the separating hyperplane.
    # Positive means "the attack side" for this label convention (fit with
    # 1=attack), which matches metrics.py's convention that a higher score
    # means more attack-like -- no sign flip needed.
    scores_test = svm.decision_function(x_test)

    report_by_source(scores_test, y_test, sources_test)


if __name__ == "__main__":
    main()
