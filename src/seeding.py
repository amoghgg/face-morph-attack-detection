"""One place that pins every source of randomness in a run.

Why this file exists: the robustness study's CNN numbers moved between
runs on identical code and identical data (clean D-EER 6.1% one run, 8.0%
the next). That is not a small thing -- it is large enough to swamp the
effects the study is trying to measure, which means any single-run number
was unciteable until it was fixed.

There were THREE independent sources of that drift, not one:

  1. _augment() in data/dataset.py draws from numpy's GLOBAL RNG, which
     nothing ever seeded -- so every run saw a different sequence of
     horizontal flips and brightness jitters.
  2. DataLoader(shuffle=True) draws from torch's GLOBAL RNG, which nothing
     ever seeded -- so minibatch composition differed every run, and with
     Adam that changes the optimisation path.
  3. Most importantly: build_model() creates a FRESH classifier head whose
     weights are randomly initialised from torch's global RNG. The frozen
     backbone is fixed, but the 1,281 parameters actually being trained
     started from a different random point on every single run.

train()'s `seed` argument previously reached only the validation split, so
it looked seeded while three larger sources of variance ran free.

Seeding makes a run REPRODUCIBLE. It does not make it CORRECT: one seeded
number is still one sample from the distribution over initialisations. The
honest move is to run several seeds and report the spread, which is what
eval_robustness.py --seeds now does.
"""

from __future__ import annotations

import os
import random

import numpy as np
import torch


def set_seed(seed: int) -> None:
    """Pin python, numpy and torch RNGs (including MPS/CUDA) for one run."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)
