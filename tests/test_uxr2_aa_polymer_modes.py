"""A polymer's four zero modes are all left out of its vibrations (U-375, EXT2-01).

A chain has four rigid-body motions at Γ: three translations and the turn about its axis (three when every atom
lies on the axis). The rule left out three, so polyacetylene's fourth zero mode was stored as its lowest vibration,
"Lowest frequency 0 cm⁻¹"; its output prints four modes at 0.0000 and then "5- 5 ... 339.6797". A crystal or slab
keeps three, a molecule six (a linear one five). Through mace_cli on the example suite's polyacetylene FREQ; the
modes are read here from the output's own table.
"""
import re

from test_uxr2_aa_util import suite_rows, suite_text


def test_polyacetylene(tmp_path):
    text = suite_text("4-polymer-1d", "polyacetylene", "FREQ")
    table = text[text.index("MODES         EIGV          FREQUENCIES     IRREP  IR"):]
    rows = re.findall(r"^\s*(\d+)-\s*(\d+)\s+\S+\s+(-?\d+\.\d+)", table[:table.index("<RAMAN>")], re.M)
    freqs = [float(f) for a, b, f in rows for _ in range(int(b) - int(a) + 1)]
    assert freqs[:4] == [0.0] * 4 and freqs[4] == 339.6797
    got, _ = suite_rows(tmp_path, "4-polymer-1d", "polyacetylene", "FREQ")
    assert got["lowest_frequency_cm"] == 339.6797
    assert got["highest_frequency_cm"] == max(freqs)
    assert got["num_imaginary_frequencies"] == 0


def test_the_rule():
    from mace.utils.imaginary_modes import count_imaginary, vibrations
    chain = [0.0, 0.0, 0.0, 0.0, 339.68, 1066.29]
    assert vibrations(chain, False, False, polymer=True) == [339.68, 1066.29]
    assert vibrations(chain, False, True, polymer=True) == [0.0, 339.68, 1066.29]     # every atom on the axis
    assert vibrations(chain, False, False) == [0.0, 339.68, 1066.29]                  # a crystal or slab
    assert vibrations([0.0] * 6 + [500.0], True, False) == [500.0]
    assert vibrations([0.0] * 5 + [500.0], True, True) == [500.0]
    # a chain's turn given -30 cm-1 by CRYSTAL is a rigid-body mode, not an imaginary one
    assert count_imaginary([0.0, 0.0, 0.0, -30.0, 339.68], False, False, polymer=True) == 0
    assert count_imaginary([0.0, 0.0, 0.0, -30.0, 339.68], False, False) == 1
