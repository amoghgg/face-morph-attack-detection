"""Fine-tune EfficientNet-B0 for morphing attack detection.

Uses the same item lists (src/data/dataset.py) and same reporting
(src/eval.py) as train_baseline.py, so the two models are directly
comparable -- same data, same leakage-safe filtering, same metrics.

Caveat worth stating plainly, not burying: 355 train images (142 bona fide
+ 213 of our own landmark morphs) is very little for a 4-million-parameter
CNN. The backbone is frozen by default and only the classifier head is
fine-tuned, with early stopping on a validation split carved OUT OF train
(never test) -- using the test set itself to decide when to stop would be
its own quieter form of the same leakage build_splits.py exists to prevent:
letting the number you're about to report influence the model that produced
it.
"""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.data.dataset import MorphDataset, build_item_lists, load_manifest_and_splits
from src.eval import report_by_source
from src.models.backbones import build_model
from src.seeding import set_seed

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"


def _split_off_validation(train_items: list[tuple], val_fraction: float, seed: int) -> tuple[list[tuple], list[tuple]]:
    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(train_items))
    n_val = max(1, int(len(train_items) * val_fraction))
    val_idx, fit_idx = indices[:n_val], indices[n_val:]
    return [train_items[i] for i in fit_idx], [train_items[i] for i in val_idx]


def _run_epoch(model, loader, criterion, optimizer=None) -> float:
    is_train = optimizer is not None
    model.train(is_train)
    total_loss = 0.0
    with torch.set_grad_enabled(is_train):
        for images, labels in loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            logits = model(images).squeeze(1)
            loss = criterion(logits, labels)
            if is_train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * images.size(0)
    return total_loss / len(loader.dataset)


def train(
    epochs: int = 30,
    lr: float = 1e-3,
    batch_size: int = 16,
    patience: int = 5,
    val_fraction: float = 0.15,
    freeze_backbone: bool = True,
    seed: int = 0,
    report: bool = True,
):
    # Pin every RNG before anything random happens: the classifier head's
    # weight init, the DataLoader's shuffle order and _augment()'s draws all
    # come from global RNGs that `seed` never used to reach. See src/seeding.py.
    set_seed(seed)

    rows, split_of = load_manifest_and_splits()
    train_items, test_items = build_item_lists(rows, split_of)
    fit_items, val_items = _split_off_validation(train_items, val_fraction, seed)

    fit_loader = DataLoader(MorphDataset(fit_items, augment=True), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(MorphDataset(val_items, augment=False), batch_size=batch_size, shuffle=False)
    test_ds = MorphDataset(test_items, augment=False)

    print(f"fit: {len(fit_items)}  val: {len(val_items)} (carved out of train, never touches test)  test: {len(test_items)}")

    model = build_model(pretrained=True).to(DEVICE)
    if freeze_backbone:
        for name, param in model.named_parameters():
            if "classifier" not in name:
                param.requires_grad = False
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in model.parameters())
        print(f"backbone frozen: training {trainable:,} / {total:,} parameters")

    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)
    # The SVM baseline is built with class_weight="balanced"; without a matching
    # pos_weight here the two models were being trained under different treatments
    # of a 2.71:1 imbalance, which makes "they tie" a claim about the setup rather
    # than about the models. pos_weight = n_negative / n_positive is the direct
    # analogue of sklearn's balanced weighting.
    n_pos = sum(1 for item in fit_items if item[1] == 1)
    n_neg = len(fit_items) - n_pos
    pos_weight = torch.tensor(n_neg / max(n_pos, 1), device=DEVICE)
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    print(f"class balance: {n_neg} bona fide / {n_pos} attack -> pos_weight {pos_weight.item():.4f}")

    best_val_loss = float("inf")
    best_state = None
    epochs_without_improvement = 0

    for epoch in range(1, epochs + 1):
        train_loss = _run_epoch(model, fit_loader, criterion, optimizer)
        val_loss = _run_epoch(model, val_loader, criterion, optimizer=None)
        print(f"epoch {epoch:2d}/{epochs}  train loss {train_loss:.4f}  val loss {val_loss:.4f}")

        if val_loss < best_val_loss - 1e-4:
            best_val_loss = val_loss
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                print(f"stopping early: no val improvement for {patience} epochs")
                break

    model.load_state_dict(best_state)
    print(f"restored best checkpoint (val loss {best_val_loss:.4f})")

    model.eval()
    scores, labels_all, sources_all = [], [], []
    with torch.no_grad():
        for i in range(len(test_ds)):
            image, label = test_ds[i]
            logit = model(image.unsqueeze(0).to(DEVICE)).item()
            scores.append(logit)
            labels_all.append(label.item())
            sources_all.append(test_items[i][2])

    if report:
        report_by_source(np.array(scores), np.array(labels_all), sources_all)
    return model


if __name__ == "__main__":
    train()
