"""The QHA thermal expansion at 298.15 K and 300 K is read from CRYSTAL's Grüneisen table (U-379, EXT2-05).

The Helmholtz table's last rows are a numerical end effect (diamond: "294.08 ... 0.50281E-07", "300.00 ...
-0.89198E-21", the rows before about 3E-07); the Grüneisen table of the same output is smooth ("300.00 0.43112E-06").
qha_thermal_expansion_300k_per_k is that table's 300 K row; the 298.15 K value is the same linear interpolation as
before, between the Grüneisen table's two rows that bracket it (294.08 and 300.00). The volume and the bulk modulus
stay the Helmholtz table's. A run whose Grüneisen table has no row near 300 K keeps the Helmholtz values and says
so in its provenance notes. Through mace_cli on the example suite's diamond QHA; the rows are read here from the
output's own text.
"""
import re

import pytest

from test_uxr2_aa_util import suite_rows, suite_text

ROW = r"^\s*{t:.2f}\s+(\S+)"


def _table(text, head):
    block = text[text.index(head):]
    return block[:block.index("*****", 200)]


def test_diamond(tmp_path):
    text = suite_text("2-dense-3d", "diamond", "QHA")
    grun = _table(text, "THERMAL PROPERTIES FROM GRUNEISEN PARAMETERS")
    helm = _table(text, "THERMAL PROPERTIES FROM HELMHOLTZ FREE ENERGY\n")
    a294, a300 = (float(re.search(ROW.format(t=t), grun, re.M).group(1)) for t in (294.08, 300.00))
    assert (a294, a300) == (0.39257e-06, 0.43112e-06)
    assert re.search(r"^\s*300\.00\s+(\S+)\s+(\S+)\s+(\S+)", helm, re.M).group(3) == "-0.89198E-21"
    got, _ = suite_rows(tmp_path, "2-dense-3d", "diamond", "QHA")
    assert got["qha_thermal_expansion_300k_per_k"] == a300
    w = (298.15 - 294.08) / (300.00 - 294.08)
    assert got["qha_thermal_expansion_298k_per_k"] == pytest.approx(a294 + (a300 - a294) * w, rel=1e-12)
    # the volume and the bulk modulus are the Helmholtz table's, as before
    v300, b300 = (float(x) for x in re.search(r"^\s*300\.00\s+(\S+)\s+(\S+)", helm, re.M).groups())
    assert (got["qha_volume_300k_ang3"], got["qha_bulk_modulus_300k_gpa"]) == (v300, b300)


def test_without_a_300_k_row():
    from mace.codes.crystal.properties.extractor import CrystalPropertyExtractor
    text = suite_text("2-dense-3d", "diamond", "QHA")
    at = text.index("THERMAL PROPERTIES FROM GRUNEISEN PARAMETERS")
    end = text.index("THERMAL PROPERTIES FROM HELMHOLTZ FREE ENERGY", at)
    grun = re.sub(r"^\s*(2[5-9]\d|300)\.\d\d\s+.*\n", "", text[at:end], flags=re.M)   # rows from 250 K cut
    props = CrystalPropertyExtractor(enable_tracking=False)._extract_mechanical_properties(text[:at] + grun + text[end:])
    assert props["qha_thermal_expansion_300k_per_k"] == -0.89198e-21                 # the Helmholtz table's
    assert "Grüneisen" in props["_qha_298k_note"]
