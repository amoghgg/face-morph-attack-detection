"""Linear-probe training: cache the frozen backbone once, then fit the head.

Same model, same data, same split, same metrics as src/train.py -- only the
schedule changes. Because the backbone is frozen, the 1,280 pooled features per
input are constant across epochs, so they are computed once (src/features.py) and
the 1,281-parameter head is fitted on the cached tensors. That is logistic
regression on 1,280 features and it takes seconds.

Returns the FULL model with its trained classifier in place, so downstream test
scoring runs images end to end exactly as before -- nothing about evaluation
changes, and the cached path cannot silently diverge from the eager one.
"""

from __future__ import annotations

import numpy as np
import torch

from src.data.dataset import build_item_lists, load_manifest_and_splits
from src.eval import report_by_source
from src.features import cache_pooled_features, flip_brightness_variants, identity_variant
from src.models.backbones import build_model
from src.seeding import set_seed
from src.data.dataset import split_off_validation, subjects_by_path
from src.train import DEVICE


def train_probe(
    epochs: int = 30,
    lr: float = 1e-3,
    batch_size: int = 16,
    patience: int = 5,
    val_fraction: float = 0.15,
    seed: int = 0,
    variants_fn=flip_brightness_variants,
    report: bool = True,
):
    set_seed(seed)

    rows, split_of = load_manifest_and_splits()
    train_items, test_items = build_item_lists(rows, split_of)
    fit_items, val_items = split_off_validation(train_items, subjects_by_path(rows), val_fraction, seed)

    model = build_model(pretrained=True).to(DEVICE)
    for name, param in model.named_parameters():
        if "classifier" not in name:
            param.requires_grad = False

    x_fit, y_fit = cache_pooled_features(model, fit_items, variants_fn, DEVICE, desc="cache fit ")
    x_val, y_val = cache_pooled_features(model, val_items, identity_variant, DEVICE, desc="cache val ")
    print(f"fit {len(fit_items)} items -> {len(x_fit)} feature rows ({len(x_fit)//max(len(fit_items),1)} variants each); "
          f"val {len(x_val)}; test {len(test_items)}")

    x_fit, y_fit = x_fit.to(DEVICE), y_fit.to(DEVICE)
    x_val, y_val = x_val.to(DEVICE), y_val.to(DEVICE)

    head = model.classifier
    optimizer = torch.optim.Adam(head.parameters(), lr=lr)
    criterion = torch.nn.BCEWithLogitsLoss()

    # Minibatch, not full-batch. The first version of this took ONE full-batch
    # step per epoch and reached 22.0% clean D-EER against the eager path's 4.8%
    # -- identical features fed through a different optimisation schedule is a
    # different model, and the forward-pass equivalence check did not catch it.
    # Match the eager trainer: batch 16, shuffled each epoch, same patience.
    n = len(x_fit)
    best_val, best_state, stale = float("inf"), None, 0
    for epoch in range(1, epochs + 1):
        head.train()
        order = torch.randperm(n, device=DEVICE)
        total = 0.0
        for start in range(0, n, batch_size):
            idx = order[start:start + batch_size]
            optimizer.zero_grad()
            loss = criterion(head(x_fit[idx]).squeeze(1), y_fit[idx])
            loss.backward()
            optimizer.step()
            total += loss.item() * len(idx)

        head.eval()
        with torch.no_grad():
            val_loss = criterion(head(x_val).squeeze(1), y_val).item()

        if val_loss < best_val - 1e-4:
            best_val, stale = val_loss, 0
            best_state = {k: v.detach().clone() for k, v in head.state_dict().items()}
        else:
            stale += 1
            if stale >= patience:
                print(f"  early stop at epoch {epoch}")
                break
        if epoch % 5 == 0:
            print(f"  epoch {epoch:3d}  fit {total/n:.4f}  val {val_loss:.4f}")

    head.load_state_dict(best_state)
    print(f"  probe fitted, best val loss {best_val:.4f} (epoch budget {epochs}, patience {patience})")

    if report:
        model.eval()
        scores, labels_all, sources = [], [], []
        with torch.no_grad():
            for path, label, source in test_items:
                import cv2
                from src.data.dataset import preprocess_bgr
                tensor = preprocess_bgr(cv2.imread(str(path))).unsqueeze(0).to(DEVICE)
                scores.append(model(tensor).item())
                labels_all.append(label)
                sources.append(source)
        report_by_source(np.array(scores), np.array(labels_all), sources)

    return model
