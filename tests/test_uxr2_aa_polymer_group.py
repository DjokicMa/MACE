"""A polymer stores no space group number (U-369, EXT-09).

CRYSTAL prints "CORRESPONDING SPACE GROUP : P 1" for a slab, a polymer and a molecule alike; a slab and a molecule
stored no space group, a polymer stored 1 beside its rod group. Its rod group is stored as before. Through mace_cli on
the example suite's outputs.
"""
import pytest

from test_uxr2_aa_util import suite_rows, suite_text


@pytest.mark.parametrize("calc", ["SP", "OPT"])
def test_a_polymer_has_a_rod_group_only(tmp_path, calc):
    assert "POLYMER" in suite_text("4-polymer-1d", "polyacetylene", calc)
    got, _ = suite_rows(tmp_path, "4-polymer-1d", "polyacetylene", calc)
    assert "space_group_number" not in got
    assert (got["rod_group_number"], got["rod_group_symbol"]) == (1, "P 1")


def test_a_crystal_and_a_slab_as_before(tmp_path):
    got, _ = suite_rows(tmp_path / "d", "2-dense-3d", "diamond", "SP")
    assert got["space_group_number"] == 227
    got, _ = suite_rows(tmp_path / "s", "3-slab-2d", "hBN", "SP")
    assert "space_group_number" not in got and got["layer_group_number"] == 78
