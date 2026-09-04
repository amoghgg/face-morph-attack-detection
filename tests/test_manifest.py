"""Unit tests for src/data/manifest.py -- pure filename parsing, no images."""

from pathlib import Path

import pytest

from src.data.manifest import namespaced_subject, parse_cfd_subject, parse_frll_bonafide_subject, parse_frll_morph_subjects


def test_parse_frll_bonafide_subject():
    assert parse_frll_bonafide_subject(Path("001_03.jpg")) == "001"
    assert parse_frll_bonafide_subject(Path("/some/dir/108_08.jpg")) == "108"


def test_parse_frll_bonafide_subject_rejects_unrecognized_name():
    with pytest.raises(ValueError):
        parse_frll_bonafide_subject(Path("not_a_frll_filename.jpg"))


def test_parse_frll_morph_subjects():
    subject_a, subject_b, generator = parse_frll_morph_subjects(Path("/data/morph_amsl/001_002.jpg"))
    assert (subject_a, subject_b, generator) == ("001", "002", "amsl")


def test_parse_frll_morph_subjects_different_generator():
    _, _, generator = parse_frll_morph_subjects(Path("/data/morph_stylegan/045_090.jpg"))
    assert generator == "stylegan"


def test_parse_frll_morph_subjects_rejects_wrong_parent_dir():
    with pytest.raises(ValueError):
        parse_frll_morph_subjects(Path("/data/not_a_morph_dir/001_002.jpg"))


def test_parse_frll_morph_subjects_rejects_unrecognized_name():
    with pytest.raises(ValueError):
        parse_frll_morph_subjects(Path("/data/morph_amsl/not_a_pair.jpg"))


# ---------------------------------------------------------------------------
# namespaced_subject -- the multi-dataset collision guard
# ---------------------------------------------------------------------------

def test_namespaced_subject_prefixes_by_pool():
    assert namespaced_subject("frll", "001") == "frll:001"
    assert namespaced_subject("cfd", "001") == "cfd:001"


def test_namespaced_subject_shares_one_pool_across_frll_datasets():
    """This is the whole point: frll / frll_morphs / frll_own_morphs all
    draw from the SAME 102 real people, so the same raw subject id from any
    of the three must land on the identical namespaced string -- otherwise
    the literal same person would be treated as two different identities
    and subject-disjointness would silently stop applying to them."""
    assert namespaced_subject("frll", "001") == namespaced_subject("frll_morphs", "001") == namespaced_subject("frll_own_morphs", "001")


def test_namespaced_subject_different_pools_never_collide():
    """The bug this function exists to prevent: two different datasets
    that happen to both use subject id '001' must never produce the same
    namespaced string."""
    assert namespaced_subject("frll", "001") != namespaced_subject("cfd", "001") != namespaced_subject("digiface", "001")


def test_namespaced_subject_rejects_unknown_dataset():
    with pytest.raises(ValueError):
        namespaced_subject("some_future_dataset_not_yet_registered", "001")


# ---------------------------------------------------------------------------
# parse_cfd_subject -- against real filenames from the actual CFD 3.0 archive
# ---------------------------------------------------------------------------

def test_parse_cfd_subject_main_set():
    assert parse_cfd_subject(Path("CFD-WM-040-022-N.jpg")) == "WM-040"


def test_parse_cfd_subject_india_set():
    assert parse_cfd_subject(Path("CFD-IF-601-519-N.jpg")) == "IF-601"


def test_parse_cfd_subject_mr_set():
    assert parse_cfd_subject(Path("CFD-MF-300-002-N.jpg")) == "MF-300"


def test_parse_cfd_subject_capture_id_is_not_identity():
    """The middle number changes across a subject's own expression shots --
    verified against the real archive (CFD-WM-040-007-A.jpg, -022-N.jpg,
    -023-HO.jpg, -025-HC.jpg, -033-F.jpg are all WM-040). Must not leak
    into the subject id."""
    assert parse_cfd_subject(Path("CFD-WM-040-007-A.jpg"), expression_only="A") == "WM-040"
    assert parse_cfd_subject(Path("CFD-WM-040-023-HO.jpg"), expression_only="HO") == "WM-040"


def test_parse_cfd_subject_rejects_non_neutral_by_default():
    with pytest.raises(ValueError):
        parse_cfd_subject(Path("CFD-WM-040-007-A.jpg"))


def test_parse_cfd_subject_expression_only_none_accepts_anything():
    assert parse_cfd_subject(Path("CFD-WM-040-007-A.jpg"), expression_only=None) == "WM-040"


def test_parse_cfd_subject_rejects_unrecognized_name():
    with pytest.raises(ValueError):
        parse_cfd_subject(Path("not_a_cfd_filename.jpg"))
