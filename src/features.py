"""Cache the frozen backbone's output once, instead of recomputing it every epoch.

The backbone is frozen: not one of its 4,007,548 weights changes during training.
So for a given input the 1,280 pooled features it emits are IDENTICAL on epoch 1
and epoch 25 -- and the original training loop recomputed them every epoch anyway.
For the 448px arm that meant roughly 57,000 forward passes through a 4M-parameter
network to keep regenerating the same 2,269 vectors.

Caching them turns training into what it actually is: logistic regression on 1,280
features. Only 1,281 parameters are learnable (1,280 weights + bias), so once the
features exist the fit takes seconds.

Augmentation is the one wrinkle. `_augment()` draws a fresh random flip and
brightness each epoch, which cannot be cached as-is. We instead enumerate a FIXED
set of variants per image and cache all of them, then train on the union. Two
honest consequences, both deliberate:

  * brightness jitter becomes discrete (3 levels) rather than continuous. A
    coarser approximation of the same idea.
  * every variant is seen every epoch, rather than one sampled per epoch. This is
    strictly more augmentation signal, not less, and it costs nothing once cached.

The same machinery serves the patch arm: there, "variants" are the 9 crops of a
672px alignment, so the identical code path caches patch features and the head
trains on all of them.
"""

from __future__ import annotations

import cv2
import numpy as np
import torch
from tqdm import tqdm

from src.data.dataset import IMAGENET_MEAN, IMAGENET_STD

BRIGHTNESS_LEVELS = (0.9, 1.0, 1.1)


def _to_tensor(image_rgb01: np.ndarray) -> torch.Tensor:
    normalized = (image_rgb01 - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(normalized.transpose(2, 0, 1).copy()).float()


def flip_brightness_variants(image_rgb01: np.ndarray) -> list[np.ndarray]:
    """6 deterministic variants: {identity, hflip} x {0.9, 1.0, 1.1} brightness.
    Mirrors what _augment() samples from, enumerated instead of drawn."""
    out = []
    for flipped in (image_rgb01, np.ascontiguousarray(image_rgb01[:, ::-1, :])):
        for level in BRIGHTNESS_LEVELS:
            out.append(np.clip(flipped * level, 0.0, 1.0))
    return out


def grid_patches(image_rgb01: np.ndarray, size: int = 224, grid: int = 3) -> list[np.ndarray]:
    """Evenly spaced `grid` x `grid` crops of `size` px, at NATIVE scale -- no
    downsampling. On a 672px alignment with size=224, grid=3 this tiles the face
    exactly, and each crop carries 3x the linear detail of a whole-face 224px
    input while remaining the same 224px input to the network."""
    h, w = image_rgb01.shape[:2]
    ys = np.linspace(0, h - size, grid).round().astype(int)
    xs = np.linspace(0, w - size, grid).round().astype(int)
    return [image_rgb01[y:y + size, x:x + size] for y in ys for x in xs]


def identity_variant(image_rgb01: np.ndarray) -> list[np.ndarray]:
    return [image_rgb01]


@torch.no_grad()
def cache_pooled_features(model, items, variants_fn, device, batch_size: int = 64, desc: str = "caching"):
    """Run every variant of every item through the frozen backbone once.

    Returns (features [N*V, 1280], labels [N*V]). Items are (path, label, ...)
    tuples as produced by build_item_lists().
    """
    model.eval()
    features, labels, batch = [], [], []

    def flush():
        if batch:
            stacked = torch.stack(batch).to(device)
            pooled = model.forward_head(model.forward_features(stacked), pre_logits=True)
            features.append(pooled.cpu())
            batch.clear()

    for item in tqdm(items, desc=desc):
        image_bgr = cv2.imread(str(item[0]))
        image_rgb01 = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        for variant in variants_fn(image_rgb01):
            batch.append(_to_tensor(variant))
            labels.append(item[1])
            if len(batch) == batch_size:
                flush()
    flush()
    return torch.cat(features), torch.tensor(labels, dtype=torch.float32)
