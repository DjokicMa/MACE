"""The Raman intensities of a crystal or slab are stored (U-367, EXT-03).

A molecule or polymer prints "AVERAGED ISOTROPIC INTENSITIES"; a crystal or slab prints the same columns under
"POLYCRYSTALLINE ISOTROPIC INTENSITIES", which was not read: diamond's and hBN's FREQ stored no Raman rows. diamond:
"4- 6 1379.8607 (F2g) 1000.00 571.43 428.57". The rows are read into the keys EC and polyacetylene already store.
Through mace_cli on the example suite's outputs; each table is read here from the output's own text.
"""
import re

import pytest

from test_uxr2_aa_util import suite_rows, suite_text

ROW = re.compile(r"^\s*(\d+)-\s*(\d+)\s+(-?\d+\.\d+)\s+\(\s*(\S+)\s*\)\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)\s*$",
                 re.M)


def _printed(text, head):
    block = text[text.index(head):]
    block = block[:block.index("--\n", block.index("-----\n") + 6)]
    return [{"mode_start": int(a), "mode_end": int(b), "frequency_cm": float(f), "irrep": ir, "i_tot": float(t),
             "i_par": float(p), "i_perp": float(q)} for a, b, f, ir, t, p, q in ROW.findall(block)]


@pytest.mark.parametrize("parts", [("2-dense-3d", "diamond", "FREQ"), ("3-slab-2d", "hBN", "FREQ")])
def test_a_crystal_or_slab(tmp_path, parts):
    table = _printed(suite_text(*parts), "POLYCRYSTALLINE ISOTROPIC INTENSITIES")
    assert table
    got, _ = suite_rows(tmp_path, *parts)
    assert got["raman_intensities"] == table and got["num_raman_modes"] == len(table)
    if parts[1] == "diamond":
        assert table == [{"mode_start": 4, "mode_end": 6, "frequency_cm": 1379.8607, "irrep": "F2g",
                          "i_tot": 1000.0, "i_par": 571.43, "i_perp": 428.57}]


def test_a_molecule_as_before(tmp_path):
    table = _printed(suite_text("5-molecule-0d", "EC", "FREQ"), "AVERAGED ISOTROPIC INTENSITIES")
    got, _ = suite_rows(tmp_path, "5-molecule-0d", "EC", "FREQ")
    assert got["raman_intensities"] == table and got["num_raman_modes"] == len(table) > 10
