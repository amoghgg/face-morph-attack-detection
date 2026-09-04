"""EfficientNet-B0 backbone (via timm), fine-tuned for binary morphing
attack detection.

CLAUDE.md's hardware section: unified memory is the binding constraint on
Apple Silicon, no CUDA -- prefer 224px + EfficientNet-B0 class backbones
before reaching for anything larger. This runs on the MPS backend.
"""

from __future__ import annotations

import timm
import torch.nn as nn


def build_model(pretrained: bool = True) -> nn.Module:
    """Single-logit output head: matches metrics.py's score convention
    directly (higher raw logit = more attack-like), the same convention
    the SVM baseline's decision_function already uses -- no sigmoid or
    sign-flip needed to compare the two models' scores on equal footing.
    """
    return timm.create_model("efficientnet_b0", pretrained=pretrained, num_classes=1)
