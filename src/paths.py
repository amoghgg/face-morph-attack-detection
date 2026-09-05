"""Where the processed dataset lives, and at what resolution.

Both are overridable by environment variable so the resolution experiment
(docs/resolution-experiment.md) can build a second dataset at a different
alignment size without forking the pipeline:

    SMAD_PROCESSED_DIR=data/processed_448 SMAD_OUTPUT_SIZE=448 \
        python -m src.data.prepare

Defaults reproduce the original 224px dataset exactly, so nothing changes
for anyone who does not set them.

One variable is deliberately NOT parameterised here: the train/test split.
The 448 run must reuse the 224 run's splits.csv verbatim, or the comparison
confounds resolution with a different partition of subjects. Copy it, never
regenerate it.
"""

from __future__ import annotations

import os
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]

PROCESSED_DIR = Path(os.environ.get("SMAD_PROCESSED_DIR") or (_ROOT / "data" / "processed"))
if not PROCESSED_DIR.is_absolute():
    PROCESSED_DIR = _ROOT / PROCESSED_DIR

OUTPUT_SIZE = int(os.environ.get("SMAD_OUTPUT_SIZE", "224"))
