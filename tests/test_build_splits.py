"""Unit tests for src/data/build_splits.py.

split_subjects and assign_split are pure functions of subject IDs / item ->
subjects dicts -- no manifest, no files, no images needed. The one test
worth calling out specifically is test_verify_subject_disjoint_catches_leak:
it doesn't test that the checker passes on good input, it tests that the
checker actually fails on bad input. A leakage guard that never triggers
(because of a bug in the guard itself, not the split) is worse than no
guard at all -- it looks safe while providing none of the protection.
"""

import pytest

from src.data.build_splits import assign_split, split_subjects, train_subject_pairs, verify_subject_disjoint


# ---------------------------------------------------------------------------
# split_subjects
# ---------------------------------------------------------------------------

def test_split_subjects_is_disjoint_and_covers_everyone():
    subjects = [f"{i:03d}" for i in range(1, 103)]  # 102 subjects, like FRLL
    train, test = split_subjects(subjects, train_fraction=0.7, seed=0)

    assert train & test == set(), "train and test must not overlap"
    assert train | test == set(subjects), "every subject must land somewhere"
    assert len(train) == round(102 * 0.7)


def test_split_subjects_deterministic_given_same_seed():
    subjects = [f"{i:03d}" for i in range(1, 51)]
    train_a, test_a = split_subjects(subjects, train_fraction=0.6, seed=42)
    train_b, test_b = split_subjects(subjects, train_fraction=0.6, seed=42)
    assert (train_a, test_a) == (train_b, test_b)


def test_split_subjects_different_seeds_usually_differ():
    subjects = [f"{i:03d}" for i in range(1, 51)]
    train_a, _ = split_subjects(subjects, train_fraction=0.6, seed=1)
    train_b, _ = split_subjects(subjects, train_fraction=0.6, seed=2)
    assert train_a != train_b


@pytest.mark.parametrize("bad_fraction", [0.0, 1.0, -0.1, 1.5])
def test_split_subjects_rejects_out_of_range_fraction(bad_fraction):
    with pytest.raises(ValueError):
        split_subjects(["001", "002"], train_fraction=bad_fraction, seed=0)


# ---------------------------------------------------------------------------
# assign_split
# ---------------------------------------------------------------------------

def test_assign_split_bonafide_items_by_subject_membership():
    subjects_per_item = {
        "bonafide_001.jpg": {"001"},
        "bonafide_050.jpg": {"050"},
    }
    assignment = assign_split(subjects_per_item, train_subjects={"001"}, test_subjects={"050"})
    assert assignment == {"bonafide_001.jpg": "train", "bonafide_050.jpg": "test"}


def test_assign_split_morph_both_subjects_same_group():
    subjects_per_item = {"morph_001_002.jpg": {"001", "002"}}
    assignment = assign_split(subjects_per_item, train_subjects={"001", "002"}, test_subjects={"099"})
    assert assignment == {"morph_001_002.jpg": "train"}


def test_assign_split_morph_excludes_straddling_pair():
    """This is the case CLAUDE.md's rule #1 is actually about: a morph
    built from one train subject and one test subject must not be silently
    assigned to either side."""
    subjects_per_item = {"morph_001_099.jpg": {"001", "099"}}
    assignment = assign_split(subjects_per_item, train_subjects={"001"}, test_subjects={"099"})
    assert assignment == {"morph_001_099.jpg": "excluded"}


# ---------------------------------------------------------------------------
# verify_subject_disjoint -- the safety net itself
# ---------------------------------------------------------------------------

def test_verify_subject_disjoint_passes_on_a_clean_assignment():
    subjects_per_item = {
        "a.jpg": {"001"},
        "b.jpg": {"099"},
        "morph.jpg": {"001", "002"},
    }
    assignment = {"a.jpg": "train", "morph.jpg": "train", "b.jpg": "test"}
    verify_subject_disjoint(subjects_per_item, assignment)  # must not raise


def test_verify_subject_disjoint_catches_leak():
    """Deliberately construct a leaky assignment (subject '001' shows up in
    a train item AND a test item) and confirm the checker actually raises.
    Testing only the pass case would leave a bug in the checker itself
    invisible -- a guard that can't be shown to fail hasn't been shown to
    work."""
    subjects_per_item = {
        "train_item.jpg": {"001"},
        "test_item.jpg": {"001", "099"},  # subject 001 leaked into a test item too
    }
    assignment = {"train_item.jpg": "train", "test_item.jpg": "test"}
    with pytest.raises(AssertionError, match="001"):
        verify_subject_disjoint(subjects_per_item, assignment)


# ---------------------------------------------------------------------------
# train_subject_pairs
# ---------------------------------------------------------------------------

def test_train_subject_pairs_never_pairs_a_subject_with_itself():
    subjects = [f"{i:03d}" for i in range(1, 21)]
    pairs = train_subject_pairs(subjects, k=3)
    assert all(a != b for a, b in pairs)


def test_train_subject_pairs_are_unique_and_unordered():
    subjects = [f"{i:03d}" for i in range(1, 21)]
    pairs = train_subject_pairs(subjects, k=3)
    assert len(pairs) == len(set(pairs)), "no duplicate pairs"
    assert all(a < b for a, b in pairs), "each pair stored in one canonical (sorted) order"


def test_train_subject_pairs_every_subject_appears():
    subjects = [f"{i:03d}" for i in range(1, 21)]
    pairs = train_subject_pairs(subjects, k=3)
    used = {s for pair in pairs for s in pair}
    assert used == set(subjects)


def test_train_subject_pairs_deterministic():
    subjects = [f"{i:03d}" for i in range(1, 21)]
    assert train_subject_pairs(subjects, k=2) == train_subject_pairs(subjects, k=2)


def test_train_subject_pairs_rejects_fewer_than_two_subjects():
    with pytest.raises(ValueError):
        train_subject_pairs(["001"], k=3)


def test_validation_split_is_subject_disjoint():
    """Regression: the validation split used to permute ITEMS, so a morph of
    (A,B) could sit in fit while a morph of (A,C) sat in validation. Validation
    then saturated -- five SVM configs tied at 0.00% D-EER and could not be
    ranked -- and the CNN's early stopping watched a signal that no longer
    tracked test performance."""
    from pathlib import Path

    from src.data.dataset import split_off_validation

    items = [
        (Path("a_b.jpg"), 1), (Path("a_c.jpg"), 1), (Path("b_c.jpg"), 1),
        (Path("a.jpg"), 0), (Path("b.jpg"), 0), (Path("c.jpg"), 0),
        (Path("d.jpg"), 0), (Path("d_e.jpg"), 1), (Path("e.jpg"), 0),
    ]
    subjects_of = {
        Path("a_b.jpg"): frozenset({"a", "b"}), Path("a_c.jpg"): frozenset({"a", "c"}),
        Path("b_c.jpg"): frozenset({"b", "c"}), Path("d_e.jpg"): frozenset({"d", "e"}),
        Path("a.jpg"): frozenset({"a"}), Path("b.jpg"): frozenset({"b"}),
        Path("c.jpg"): frozenset({"c"}), Path("d.jpg"): frozenset({"d"}),
        Path("e.jpg"): frozenset({"e"}),
    }

    for seed in range(8):
        fit, val = split_off_validation(items, subjects_of, val_fraction=0.4, seed=seed)
        fit_subjects = {s for i in fit for s in subjects_of[i[0]]}
        val_subjects = {s for i in val for s in subjects_of[i[0]]}
        assert not (fit_subjects & val_subjects), (
            f"seed {seed}: subjects {fit_subjects & val_subjects} appear on both sides"
        )
