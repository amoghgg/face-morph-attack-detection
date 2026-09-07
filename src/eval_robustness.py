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
from src.seeding import set_seed
from src.train import DEVICE, train as train_cnn
from src.train_probe import train_probe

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


def main(seeds: tuple[int, ...] = (0, 1, 2), only: tuple[str, ...] | None = None,
         probe: bool = False) -> None:
    """Run the degradation ladder, training the CNN once per seed.

    Why several seeds: the CNN's only trainable part is a freshly initialised
    1,281-parameter head, so a single run samples one random starting point.
    Earlier single-run numbers drifted 6.1% -> 8.0% D-EER on clean data with
    no code change, which is larger than several of the effects this table is
    meant to show. Reporting mean +- spread over seeds says how much of a gap
    is real and how much is the coin landing differently.

    The SVM is trained once, not per seed: LBP extraction is deterministic and
    SVC's fit has no stochastic component here, so re-running it would produce
    identical numbers and only cost time.
    """
    rows, split_of = load_manifest_and_splits()
    train_items, test_items = build_item_lists(rows, split_of)
    y_test = np.array([label for _, label, _ in test_items])

    print(f"=== training LBP+SVM on {len(train_items)} clean train items (deterministic, once) ===")
    svm = _train_svm(train_items)

    models = []
    for seed in seeds:
        print(f"\n=== training CNN, seed {seed} ===")
        models.append(train_probe(seed=seed, report=False) if probe
                      else train_cnn(seed=seed, report=False))

    perturbations = (
        [("clean", None)]
        + [(f"jpeg_q{q}", (lambda img, q=q: jpeg_compress(img, q))) for q in JPEG_QUALITIES]
        + [(f"resize_{s}", (lambda img, s=s: resize_round_trip(img, s))) for s in RESIZE_SCALES]
    )

    if only:
        # The resolution experiment runs 'clean' and 'jpeg_q90' only: every other
        # row of the ladder sits above 50% D-EER (chance) for both models, so it
        # carries no information and costs 4.5x to produce. See
        # docs/resolution-experiment.md, "Controls".
        perturbations = [p for p in perturbations if p[0] in only]
        missing = set(only) - {p[0] for p in perturbations}
        if missing:
            raise SystemExit(f"unknown condition(s): {sorted(missing)}")

    svm_deer: dict[str, float] = {}
    cnn_deer: dict[str, list[float]] = {}

    # One pass over the images per condition, shared by both models and every
    # seed: reading and perturbing 1,174 images is the expensive part, and
    # doing it once per model per seed would multiply that cost for nothing.
    for name, perturb in perturbations:
        features, per_seed_scores = [], [[] for _ in models]
        for item in tqdm(test_items, desc=f"{name:<12}"):
            image = cv2.imread(str(item[0]))
            if perturb is not None:
                image = perturb(image)
            features.append(extract_features(image))
            tensor = preprocess_bgr(image, augment=False).unsqueeze(0).to(DEVICE)
            with torch.no_grad():
                for i, model in enumerate(models):
                    per_seed_scores[i].append(model(tensor).item())

        s_scores = svm.decision_function(np.stack(features))
        svm_deer[name] = compute_deer(s_scores[y_test == 0], s_scores[y_test == 1])
        cnn_deer[name] = [
            compute_deer(np.array(sc)[y_test == 0], np.array(sc)[y_test == 1])
            for sc in per_seed_scores
        ]

    n_att = int((y_test == 1).sum())
    print(f"\n=== D-EER across the degradation ladder ({len(test_items)} test items, {n_att} attacks) ===")
    print(f"CNN reported as mean +- sample std over seeds {list(seeds)}\n")
    print(f"{'condition':<12} {'LBP+SVM':>10} {'CNN (mean)':>12} {'+- std':>8} {'range':>14}")
    for name, _ in perturbations:
        vals = np.array(cnn_deer[name]) * 100
        print(f"{name:<12} {svm_deer[name]*100:>9.1f}% {vals.mean():>11.1f}% "
              f"{vals.std(ddof=1):>7.1f} {vals.min():>6.1f}-{vals.max():<6.1f}")

    clean_spread = (max(cnn_deer["clean"]) - min(cnn_deer["clean"])) * 100
    print(f"\nCNN clean-data spread across seeds: {clean_spread:.1f}pp "
          f"-- any gap smaller than this is not evidence of anything.")

    svm_worst = max(v for k, v in svm_deer.items() if k != "clean")
    cnn_worst = max(np.mean(v) for k, v in cnn_deer.items() if k != "clean")
    print(f"LBP+SVM: {svm_deer['clean']*100:.1f}% clean -> {svm_worst*100:.1f}% worst-case")
    print(f"CNN:     {np.mean(cnn_deer['clean'])*100:.1f}% clean -> {cnn_worst*100:.1f}% worst-case (seed means)")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2],
                        help="CNN training seeds; results are reported as mean +- std across them")
    parser.add_argument("--conditions", type=str, nargs="+", default=None,
                        help="restrict the ladder to these conditions, e.g. clean jpeg_q90")
    parser.add_argument("--probe", action="store_true",
                        help="train the head on cached frozen features (src/train_probe.py) "
                             "instead of recomputing the backbone every epoch")
    args = parser.parse_args()
    main(seeds=tuple(args.seeds), only=tuple(args.conditions) if args.conditions else None,
         probe=args.probe)
