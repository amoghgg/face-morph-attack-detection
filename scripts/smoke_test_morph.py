"""Visual smoke test for landmark_morph.py on two real, aligned faces.

Not a pytest test -- same reasoning as smoke_test_alignment.py: there's no
numeric oracle for "does this look like a plausible morphed face," only a
human looking at it. What IS enforced here in code, not just by eye: both
source subjects must come from the `train` split (data/processed/splits.csv)
-- this generator's whole purpose is producing training data, and pulling a
subject reserved for the FRLL-Morphs unseen-generator test set would leak
that identity across the boundary the split file exists to prevent.

Usage: python -m scripts.smoke_test_morph <subject_a_id> <subject_b_id>
Example: python -m scripts.smoke_test_morph 001 002
"""

import csv
import sys
from pathlib import Path

import cv2
import numpy as np

from src.data.landmark_morph import morph_faces
from src.data.landmarks import LandmarkDetector

PROCESSED_DIR = Path(__file__).resolve().parents[1] / "data" / "processed"
OUT_DIR = PROCESSED_DIR / "smoke_test_morph"


def _train_subjects() -> set[str]:
    manifest_path = PROCESSED_DIR / "manifest.csv"
    splits_path = PROCESSED_DIR / "splits.csv"
    with open(splits_path, newline="") as f:
        split_of = {row["item_id"]: row["split"] for row in csv.DictReader(f)}
    with open(manifest_path, newline="") as f:
        subjects = set()
        for row in csv.DictReader(f):
            if row["dataset"] == "frll" and split_of.get(row["dest_path"]) == "train":
                subjects.add(row["subject_ids"])
    return subjects


def main(subject_a: str, subject_b: str) -> None:
    train_subjects = _train_subjects()
    for subject in (subject_a, subject_b):
        if subject not in train_subjects:
            raise SystemExit(
                f"subject {subject!r} is not in the train split -- refusing to use it as morph "
                f"source material (it may be reserved for the FRLL-Morphs test set). "
                f"Train subjects include: {sorted(train_subjects)[:10]}..."
            )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path_a = PROCESSED_DIR / "frll" / "bonafide" / f"{subject_a}_03.jpg"
    path_b = PROCESSED_DIR / "frll" / "bonafide" / f"{subject_b}_03.jpg"

    image_a = cv2.cvtColor(cv2.imread(str(path_a)), cv2.COLOR_BGR2RGB)
    image_b = cv2.cvtColor(cv2.imread(str(path_b)), cv2.COLOR_BGR2RGB)

    detector = LandmarkDetector()
    landmarks_a = detector.detect(image_a)
    landmarks_b = detector.detect(image_b)
    if landmarks_a is None or landmarks_b is None:
        raise SystemExit("face detection failed on one of the aligned inputs -- unexpected, both came from prepare.py's already-verified set")

    morphed = morph_faces(image_a, landmarks_a, image_b, landmarks_b, alpha=0.5)

    panel = np.hstack([
        cv2.cvtColor(image_a, cv2.COLOR_RGB2BGR),
        cv2.cvtColor(morphed, cv2.COLOR_RGB2BGR),
        cv2.cvtColor(image_b, cv2.COLOR_RGB2BGR),
    ])
    out_path = OUT_DIR / f"morph_{subject_a}_{subject_b}.jpg"
    cv2.imwrite(str(out_path), panel)
    print(f"subject {subject_a} | morph | subject {subject_b}  ->  {out_path}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
