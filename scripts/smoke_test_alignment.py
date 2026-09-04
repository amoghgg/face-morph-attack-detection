"""Visual smoke test for the landmark detector + aligner, run on real
photos. This is NOT a pytest test (there's no oracle to assert against for
a real photo) -- it's the "eyeball it" step that has to happen at least
once for any code wrapping a black-box model, because a unit test on
synthetic data can't tell you the real detector is pointed at the right
thing on a real face.

Usage: python -m scripts.smoke_test_alignment <image1> [image2 ...]
"""

import sys
from pathlib import Path

import cv2
import numpy as np

from src.data.align import align_face
from src.data.landmarks import LandmarkDetector

OUT_DIR = Path(__file__).resolve().parents[1] / "data" / "processed" / "smoke_test"


def main(image_paths: list[str]) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    detector = LandmarkDetector()

    panels = []
    for image_path in image_paths:
        bgr = cv2.imread(image_path)
        if bgr is None:
            print(f"  could not read {image_path}, skipping")
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        landmarks = detector.detect(rgb)
        if landmarks is None:
            print(f"  no face found in {image_path}")
            continue

        aligned_rgb = align_face(rgb, landmarks, output_size=224)
        aligned_bgr = cv2.cvtColor(aligned_rgb, cv2.COLOR_RGB2BGR)

        stem = Path(image_path).stem
        out_path = OUT_DIR / f"{stem}_aligned.jpg"
        cv2.imwrite(str(out_path), aligned_bgr)
        print(f"  {image_path} -> {out_path}  (face found, {len(landmarks)} landmarks)")

        # Also build a side-by-side original-vs-aligned panel, resizing the
        # original down to the same height so they sit next to each other.
        h = 224
        w = int(bgr.shape[1] * (h / bgr.shape[0]))
        original_resized = cv2.resize(bgr, (w, h))
        panel = np.hstack([original_resized, aligned_bgr])
        panels.append(panel)

    if panels:
        max_w = max(p.shape[1] for p in panels)
        padded = [
            cv2.copyMakeBorder(p, 0, 0, 0, max_w - p.shape[1], cv2.BORDER_CONSTANT, value=(40, 40, 40))
            for p in panels
        ]
        grid = np.vstack(padded)
        grid_path = OUT_DIR / "before_after.jpg"
        cv2.imwrite(str(grid_path), grid)
        print(f"\nside-by-side comparison written to {grid_path}")


if __name__ == "__main__":
    main(sys.argv[1:])
