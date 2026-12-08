"""A slab's band path is labeled from its deck, and equal gaps are direct (U-368, EXT-06).

CRYSTAL writes placeholder labels into a slab's BAND.DAT ("A", "A", "A"); the labels come from the run's .d3, whose
title line carries the path. The reader understood only a SeeKPath title ("... - SeeKPath (w.I) - GAMMA-X-..."), so
hBN's "hBN - Band Structure - default - M-GAMMA-K" gave nothing and "A-A-A" was stored. And band_gap_is_direct
compared the k indices of the VBM and the CBM (999 and 998 for hBN: the same K point printed twice) while the
direct and the fundamental gap were the same number: it is now "the two gaps agree within 1e-6 eV". Through
mace_cli on the example suite's BAND runs; the labels are read here from each run's own files.
"""
import pytest

from test_uxr2_aa_util import SUITE, suite_rows


def _title_path(parts):
    (d3,) = SUITE.joinpath(*parts).glob("*.d3")
    return d3.read_text().splitlines()[1].rsplit(" - ", 1)[1]


@pytest.mark.parametrize("material", ["hBN", "graphene"])
def test_a_slab_path_from_its_deck(tmp_path, material):
    parts = ("3-slab-2d", material, "BAND")
    assert _title_path(parts) == "M-GAMMA-K"
    got, _ = suite_rows(tmp_path, *parts)
    assert got["band_dat_kpath_labels"] == ["A", "A", "A"]
    assert got["band_kpath_label_string"] == "M-GAMMA-K"
    assert got["band_structure"]["kpath_labels"] == ["M", "GAMMA", "K"]


def test_equal_gaps_are_direct(tmp_path):
    got, _ = suite_rows(tmp_path, "3-slab-2d", "hBN", "BAND")
    assert got["band_direct_gap_ev"] == pytest.approx(got["band_fundamental_gap_ev"], abs=1e-6)
    assert got["band_gap_is_direct"] == 1 and got["band_structure"]["is_direct_gap"] is True


@pytest.mark.parametrize("parts, labels, direct", [
    (("2-dense-3d", "diamond", "BAND"), "GAMMA-X-U|K-GAMMA-L-W-X", 0),
    (("4-polymer-1d", "polyacetylene", "BAND"), "(0,0,0)/2-(1,0,0)/2", 1),
])
def test_the_others_as_before(tmp_path, parts, labels, direct):
    got, _ = suite_rows(tmp_path, *parts)
    assert (got["band_kpath_label_string"], got["band_gap_is_direct"]) == (labels, direct)
