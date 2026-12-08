"""F456-214's rest: a POLYMER deck refused for a bad ``freq_rod_group`` value says
nothing about how it was written. ``mace convert`` of polyethylene (rod group 30 found, written in rod group 1 at
``low_dim_symmetry: NONE``) printed "Rod group 30 (P 21/m 2/m 2/a) found: ... written without symmetry; set
`low_dim_symmetry: AUTO` to use it" and the "POLYMER group 1 from space group" line, then refused the value: the
value is now checked before any line about the chain (F456-214's rule: a refused deck prints none of them)."""
import pytest

pytest.importorskip("ase", reason="CIF reading needs ase")
pytest.importorskip("spglib", reason="the converter's symmetry step needs spglib")

from test_polymer_rod_groups import NONE_TAIL, convert  # noqa: E402


@pytest.mark.parametrize("calc", ["FREQ", "SP"])
def test_a_bad_freq_rod_group_is_refused_before_any_line_about_the_chain(tmp_path, calc):
    from mace.codes.crystal.d12.NewCifToD12 import FREQ_ROD_GROUP, FREQ_ROD_GROUP_BAD
    proc, out, deck = convert(tmp_path, "polyethylene", low_dim_symmetry="NONE", freq_rod_group="sometimes",
                              calculation_type=calc)
    assert deck is None, out
    assert FREQ_ROD_GROUP_BAD.format(values=", ".join(FREQ_ROD_GROUP), value="sometimes") in out, out
    assert "Rod group " not in out and NONE_TAIL not in out and "POLYMER group 1 from space group" not in out, out


def test_a_good_value_still_says_how_the_deck_is_written(tmp_path):
    proc, out, deck = convert(tmp_path, "polyethylene", low_dim_symmetry="NONE", freq_rod_group="keep",
                              calculation_type="FREQ")
    assert proc.returncode == 0 and deck is not None, out
    assert out.count("Rod group ") == 1 and NONE_TAIL in out and "POLYMER group 1 from space group" in out
