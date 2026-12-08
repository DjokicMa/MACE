"""UXR2-FIX8 row 7: the deck reader takes SCELPHONO's expansion matrix in the form the deck holds.

SCELPHONO's matrix has as many rows as the system has periodic directions, each with that many numbers
(manual p.73, as d12_calc_freq._write_scelphono writes it): three rows of three for a CRYSTAL, two of two for
a SLAB, one integer for a POLYMER. The reader took three rows of three in every case, so a slab or polymer
phonon deck ran into the FREQCALC line and did not parse. Each suite deck is compared with the matrix its own
output prints ("EXPANSION MATRIX OF PRIMITIVE CELL").
"""
import io
import lzma
import re

import pytest

from conftest import REPO_ROOT
from mace.codes.crystal.d12.d12_calc_freq import _write_scelphono
from mace.codes.crystal.d12.d12_input_parser import CrystalInputParser
from mace.codes.crystal.formula_extractor import registration_info

SUITE = REPO_ROOT / "examples" / "suite"
DECKS = {
    "3-slab-2d/hBN/PHONON_BAND/hBN_phonon_band": ("SLAB", 2, [2, 0, 0, 2]),
    "3-slab-2d/hBN/PHONON_DOS/hBN_phonon_dos": ("SLAB", 2, [2, 0, 0, 2]),
    "4-polymer-1d/polyacetylene/PHONON_BAND/polyacetylene_phonon_band": ("POLYMER", 1, [2]),
    "4-polymer-1d/polyacetylene/PHONON_DOS/polyacetylene_phonon_dos": ("POLYMER", 1, [2]),
    "2-dense-3d/diamond/PHONON_BAND/diamond_phonon_band": ("CRYSTAL", 3, [2, 0, 0, 0, 2, 0, 0, 0, 2]),
    "2-dense-3d/diamond/PHONON_DOS/diamond_phonon_dos": ("CRYSTAL", 3, [2, 0, 0, 0, 2, 0, 0, 0, 2]),
}


def _printed_matrix(stem):
    """The n x n leading block of the expansion matrix the run's output prints, by rows."""
    text = lzma.open(SUITE / f"{stem}.out.xz", "rt", errors="replace").read()
    i = text.index("EXPANSION MATRIX OF PRIMITIVE CELL")
    rows = re.findall(r"^ E[123]\s+(\S+)\s+(\S+)\s+(\S+)", text[i:i + 400], re.M)[:3]
    return [[float(v) for v in row] for row in rows]


@pytest.mark.parametrize("stem", sorted(DECKS))
def test_the_matrix_read_is_the_one_the_run_used(stem):
    dim, n, want = DECKS[stem]
    data = CrystalInputParser(str(SUITE / f"{stem}.d12")).parse()
    assert data["dimensionality"] == dim
    got = data["freq_settings"]["scelphono"]
    assert got == want
    printed = _printed_matrix(stem)
    assert [[float(got[r * n + c]) for c in range(n)] for r in range(n)] == [row[:n] for row in printed[:n]]


@pytest.mark.parametrize("stem", sorted(DECKS))
def test_the_matrix_read_is_written_back_as_the_deck_holds_it(stem):
    dim, n, _ = DECKS[stem]
    deck = (SUITE / f"{stem}.d12").read_text().splitlines()
    i = deck.index("SCELPHONO")
    f = io.StringIO()
    _write_scelphono(f, CrystalInputParser(str(SUITE / f"{stem}.d12")).parse()["freq_settings"]["scelphono"], dim)
    assert f.getvalue().splitlines() == deck[i:i + 1 + n]


@pytest.mark.parametrize("material,stem", [
    ("3-slab-2d/hBN", "PHONON_BAND/hBN_phonon_band"),
    ("4-polymer-1d/polyacetylene", "PHONON_DOS/polyacetylene_phonon_dos"),
])
def test_a_phonon_deck_registers_the_formula_of_its_material(material, stem):
    # registration_info reads the deck through this parser only with ase (mace.gui.structures.d12_atoms);
    # without ase it scans the deck's text (extract_formula_from_d12), which is not this reader
    pytest.importorskip("ase")
    sp =registration_info(next((SUITE / material / "SP").glob("*.d12")))
    assert registration_info(SUITE / material / f"{stem}.d12")["formula"] == sp["formula"]
