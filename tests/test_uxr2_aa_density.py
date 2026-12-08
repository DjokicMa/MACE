"""Every 3D run stores its density and conventional cell (U-366, EXT-02).

Each 3D run prints "PRIMITIVE CELL - CENTRING CODE ... VOLUME= ... - DENSITY 3.579 g/cm^3" and "CRYSTALLOGRAPHIC CELL
(VOLUME= 44.54298604)" with its A B C ALPHA BETA GAMMA row; only an OPT's final geometry was read for them, so an SP,
FREQ or CPHF of diamond stored neither. A slab prints no density and stores none; an OPT keeps its optimized
values. Through mace_cli on the example suite's outputs; the numbers are read here from each output's own text.
"""
import re

import pytest

from test_uxr2_aa_util import suite_rows, suite_text

CELL = ("crystallographic_a", "crystallographic_b", "crystallographic_c", "crystallographic_alpha",
        "crystallographic_beta", "crystallographic_gamma")


def _printed(text):
    dens = re.search(r"PRIMITIVE CELL - CENTRING CODE.*?DENSITY\s+([\d.]+) g/cm\^3", text)
    cell = re.search(r"CRYSTALLOGRAPHIC CELL \(VOLUME=\s*([\d.]+)\)\n.*\n\s*(.+)\n", text)
    return float(dens.group(1)), float(cell.group(1)), [float(x) for x in cell.group(2).split()]


@pytest.mark.parametrize("calc", ["SP", "FREQ", "CPHF"])
def test_a_3d_run_stores_them(tmp_path, calc):
    density, volume, abc = _printed(suite_text("2-dense-3d", "diamond", calc))
    assert density == 3.579
    got, _ = suite_rows(tmp_path, "2-dense-3d", "diamond", calc)
    assert got["density"] == density
    assert got["crystallographic_cell_volume"] == volume
    assert [got[k] for k in CELL] == abc


def test_an_opt_keeps_its_optimized_cell(tmp_path):
    got, _ = suite_rows(tmp_path, "2-dense-3d", "diamond", "OPT")
    text = suite_text("2-dense-3d", "diamond", "OPT")
    final = text[text.index("FINAL OPTIMIZED GEOMETRY"):]
    density, volume, abc = _printed(final)
    assert (got["density"], got["crystallographic_cell_volume"]) == (density, volume) == (3.579, 44.54298617)


def test_a_slab_stores_none(tmp_path):
    got, _ = suite_rows(tmp_path, "3-slab-2d", "hBN", "SP")
    assert "density" not in got and "crystallographic_cell_volume" not in got
