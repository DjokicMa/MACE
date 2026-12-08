"""FIX-P456b: the FREQ reader (F456-88, F456-87), on real CRYSTAL23 outputs.

The outputs, xz-compressed in tests/data/fix_p456b/ (each unchanged):
  snx_hf_B_freq.out, snx_hf_C_freq.out   PB-SYM-c2's C-12 chain FREQ runs
                                         (agents/pb-sym-c2-r8mt/c12/out/; HPCC
                                         ~/mace117/handoff/p6/pb-sym-c2/c12/out/)
  co2_def_B_freq.out                     PB-SYM-c1's C-12 CO2 FREQ run
                                         (agents/pb-sym-c1-q7vd/c12/out/)
  DEC_MOLECULE_..._temp.out              the corpus' test/FREQ/ molecule output

F456-88: the frequency table ended at the first IR intensity CRYSTAL prints
as "(*********)" (the lookahead for a line of asterisks matched inside the
row), so 3 of 12 modes of snx_hf_C were read and no imaginary mode was
stored. Every number below is the output's own line (its MODES table).

F456-87: a molecule's geometry ("ATOMS IN THE ASYMMETRIC UNIT", columns
X(ANGSTROM) Y(ANGSTROM) Z(ANGSTROM)) was not read, so the linear-molecule rule
(3N - 5 vibrations) never applied to CO2.
"""
import contextlib
import io
import lzma

import pytest

from conftest import REPO_ROOT

DATA = REPO_ROOT / "tests" / "data" / "fix_p456b"
DEC = "DEC_MOLECULE_OPT_symm_HSESOL3C_SOLDEF2MSVP_opt_HSESOL3C_optimized_freq_HSESOL3C_optimized_temp.out"


def _text(name):
    return lzma.decompress((DATA / f"{name}.xz").read_bytes()).decode()


def _x():
    from mace.utils.property_extractor import CrystalPropertyExtractor
    return CrystalPropertyExtractor(db_path=None, enable_tracking=False)


def _freq(name):
    with contextlib.redirect_stdout(io.StringIO()):
        return _x()._extract_frequency_properties(_text(name))


# snx_hf_C_freq.out lines 827-838; snx_hf_B_freq.out lines 832-843
SNX = {
    "snx_hf_C_freq.out": ([-8408.2306, -3934.6799, -706.6021, 0.0, 0.0, 0.0, 33.6469, 261.2132, 974.4314,
                           1644.3157, 1710.7914, 3355.5759], {3, 5, 7, 9, 11}),
    "snx_hf_B_freq.out": ([-8561.2787, -3273.2224, -2014.8267, 0.0, 0.0, 0.0, 0.0, 621.0543, 1051.6324,
                           1141.6044, 2257.6793, 3268.5168], {1, 2, 3, 5, 6, 8, 9, 10, 11, 12}),
}


@pytest.mark.parametrize("name", sorted(SNX))
def test_the_table_is_read_past_an_asterisk_intensity(name):
    freqs, starred = SNX[name]
    props = _freq(name)
    rows = props["vibrational_frequencies"]
    assert [r["frequency_cm"] for r in rows] == freqs
    assert props["num_vibrational_modes"] == 12
    # three imaginary modes, the lowest the output's first row
    assert props["num_imaginary_frequencies"] == 3
    assert props["lowest_frequency_cm"] == freqs[0]
    for r in rows:
        if r["mode_start"] in starred:
            assert r["ir_intensity"] is None, r     # printed as asterisks: missing, never a number
        else:
            assert isinstance(r["ir_intensity"], float), r
        # every row of both outputs prints IR "A" and Raman "A"
        assert r["ir_active"] is True and r["raman_active"] is True, r


def test_the_gui_run_analysis_warns_of_the_imaginary_modes(tmp_path):
    from mace.gui import runinfo
    out = tmp_path / "snx_hf_C_freq.out"
    out.write_text(_text("snx_hf_C_freq.out"))
    rows = [r for r in runinfo.problems(out, {}, dim=1) if r["code"] == "imaginary"]
    assert len(rows) == 1, rows
    assert rows[0]["message"].startswith("3 imaginary modes"), rows
    assert rows[0]["lowest_cm"] == -8408.2306


def test_a_numeric_intensity_is_unchanged():
    rows = _freq("co2_def_B_freq.out")["vibrational_frequencies"]
    # co2_def_B_freq.out lines 836-844
    assert [r["ir_intensity"] for r in rows] == [0.0] * 5 + [38.19, 38.19, 0.03, 612.39]


def test_a_molecules_positions_are_read():
    with contextlib.redirect_stdout(io.StringIO()):
        pos = _x()._extract_atomic_positions(_text("co2_def_B_freq.out"))
    # co2_def_B_freq.out lines 97-99
    assert [(p["element"], p["z"]) for p in pos] == [("C", 0.0), ("O", -1.1669395296), ("O", 1.1669395296)]
    with contextlib.redirect_stdout(io.StringIO()):
        dec = _x()._extract_atomic_positions(_text(DEC))
    # the corpus output's lines 199-220: 18 atoms, the first C at 44.293262 51.134151 49.89314
    assert len(dec) == 18
    assert (dec[0]["element"], dec[0]["x"], dec[0]["y"], dec[0]["z"]) == ("C", 44.293262, 51.134151, 49.89314)


def test_co2_takes_the_linear_molecule_rule():
    from mace.gui import runinfo
    from mace.utils.imaginary_modes import vibrations
    text = _text("co2_def_B_freq.out")
    assert runinfo._linear_molecule(text) is True
    freqs = [r["frequency_cm"] for r in _freq("co2_def_B_freq.out")["vibrational_frequencies"]]
    # 3N - 5 = 4 vibrations: the bend twice (684.3501), 1370.5170 and 2439.6399; the 5 zero modes left out
    assert sorted(vibrations(freqs, True, True)) == [684.3501, 684.3501, 1370.517, 2439.6399]
