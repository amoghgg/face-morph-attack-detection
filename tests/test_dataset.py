"""Unit tests for src/data/dataset.py -- specifically build_item_lists,
which is where a real generator-leakage bug lived once (see its docstring).
Hand-built rows/split_of dicts, no manifest file needed: build_item_lists
takes them as plain arguments precisely so this is testable without I/O.
"""

from pathlib import Path

import numpy as np
import pytest

from src.data.dataset import IMAGENET_MEAN, IMAGENET_STD, MorphDataset, PROCESSED_DIR, build_item_lists


def _row(dataset, label, generator, dest_path, status="aligned"):
    return {"dataset": dataset, "label": label, "generator": generator, "dest_path": dest_path, "status": status}


def test_bonafide_items_go_to_their_assigned_split():
    rows = [
        _row("frll", "bonafide", "", "frll/bonafide/a.jpg"),
        _row("frll", "bonafide", "", "frll/bonafide/b.jpg"),
    ]
    split_of = {"frll/bonafide/a.jpg": "train", "frll/bonafide/b.jpg": "test"}
    train_items, test_items = build_item_lists(rows, split_of)

    assert train_items == [(Path("data/processed/frll/bonafide/a.jpg"), 0)] or train_items[0][1] == 0
    assert len(train_items) == 1 and len(test_items) == 1


def test_own_morphs_only_used_for_train():
    rows = [_row("frll_own_morphs", "attack", "landmark", "frll_own_morphs/attack/landmark/x.jpg")]
    split_of = {"frll_own_morphs/attack/landmark/x.jpg": "train"}
    train_items, test_items = build_item_lists(rows, split_of)
    assert len(train_items) == 1 and train_items[0][1] == 1
    assert test_items == []


def test_own_morphs_assigned_to_test_split_are_discarded_not_reused():
    """Symmetric guard: our own generator must never sneak into the
    "unseen-generator" test set either, even if split_of somehow said test."""
    rows = [_row("frll_own_morphs", "attack", "landmark", "frll_own_morphs/attack/landmark/x.jpg")]
    split_of = {"frll_own_morphs/attack/landmark/x.jpg": "test"}
    train_items, test_items = build_item_lists(rows, split_of)
    assert train_items == [] and test_items == []


def test_frll_morphs_only_used_for_test():
    rows = [_row("frll_morphs", "attack", "amsl", "frll_morphs/attack/amsl/x.jpg")]
    split_of = {"frll_morphs/attack/amsl/x.jpg": "test"}
    train_items, test_items = build_item_lists(rows, split_of)
    assert train_items == []
    assert len(test_items) == 1 and test_items[0][1] == 1 and test_items[0][2] == "amsl"


def test_frll_morphs_assigned_to_train_split_are_discarded_this_is_the_regression_test():
    """THE bug this module exists to prevent: an FRLL-Morphs item whose two
    subjects both happened to fall in the train partition (by subject alone,
    assign_split has no concept of generator identity) must never be used
    for training -- it must be discarded, not silently included. This
    exact scenario shipped once and produced a suspiciously perfect
    "unseen-generator" result that was actually seen-generator in disguise."""
    rows = [_row("frll_morphs", "attack", "stylegan", "frll_morphs/attack/stylegan/x.jpg")]
    split_of = {"frll_morphs/attack/stylegan/x.jpg": "train"}
    train_items, test_items = build_item_lists(rows, split_of)
    assert train_items == [], "an FRLL-Morphs item must never enter the training set, no matter what split_of says"
    assert test_items == []


def test_failed_rows_are_skipped():
    rows = [_row("frll", "bonafide", "", "frll/bonafide/a.jpg", status="failed_no_face")]
    split_of = {"frll/bonafide/a.jpg": "train"}
    train_items, test_items = build_item_lists(rows, split_of)
    assert train_items == [] and test_items == []


def test_excluded_split_items_are_skipped():
    rows = [_row("frll_morphs", "attack", "amsl", "frll_morphs/attack/amsl/x.jpg")]
    split_of = {"frll_morphs/attack/amsl/x.jpg": "excluded"}
    train_items, test_items = build_item_lists(rows, split_of)
    assert train_items == [] and test_items == []


# ---------------------------------------------------------------------------
# MorphDataset
# ---------------------------------------------------------------------------

_SAMPLE_IMAGE = PROCESSED_DIR / "frll" / "bonafide" / "001_03.jpg"


@pytest.mark.skipif(not _SAMPLE_IMAGE.exists(), reason="processed FRLL data not present (run the data pipeline first)")
def test_morph_dataset_returns_normalized_tensor_and_label():
    ds = MorphDataset([(_SAMPLE_IMAGE, 1)], augment=False)
    assert len(ds) == 1

    tensor, label = ds[0]
    assert tensor.shape == (3, 224, 224)
    assert label.item() == 1.0

    # Un-normalize and check the result lands back in valid pixel range --
    # catches a wrong mean/std or a channel-order slip that wouldn't crash
    # but would quietly feed the network garbage.
    chw = tensor.numpy()
    hwc = chw.transpose(1, 2, 0) * IMAGENET_STD + IMAGENET_MEAN
    assert hwc.min() > -0.05 and hwc.max() < 1.05


@pytest.mark.skipif(not _SAMPLE_IMAGE.exists(), reason="processed FRLL data not present (run the data pipeline first)")
def test_morph_dataset_augment_stays_in_valid_range():
    ds = MorphDataset([(_SAMPLE_IMAGE, 0)] * 10, augment=True)
    for i in range(10):
        tensor, _ = ds[i]
        hwc = tensor.numpy().transpose(1, 2, 0) * IMAGENET_STD + IMAGENET_MEAN
        assert hwc.min() > -0.05 and hwc.max() < 1.05
