"""LAMMPS's supercell rule (LK12) at an exact ratio: a millionth of a copy is not one copy more.

``supercell_rule`` takes ``ceil(2 k r_max s / w)`` per periodic axis. For the suite's hBN at
``lammps.supercell_stretch`` 1.0 the ratio is 4.0000000008: the excess comes from the CIF's printed digits (its
B-N distance and its cell length are each given to 4 decimals), not from a real need for a fifth copy, and the rule
asked for 5 x 5. It now takes the ceiling of the ratio less a millionth (``write.SUPERCELL_SLACK``): 4 x 4. A ratio
that is not within a millionth of an integer is unchanged (the conventional diamond cell at 1.1: 3 3 3; the suite's
structures at the default stretch as ``tests/test_codes_lammps_write.py`` pins them).
"""
import pytest

from test_codes_lammps_write import diamond, hbn, lammps, polyacetylene, sidecar, sod, write  # noqa: F401


def _rule(structure, stretch):
    from mace.codes.lammps import uff_types
    from mace.codes.lammps.write import supercell_rule
    return supercell_rule(structure, uff_types.topology(structure, "UFF4MOF"), stretch)


def _ratio(structure, stretch):
    from mace.codes.lammps import uff_types
    from mace.codes.lammps.write import bonded_extent, widths
    r_max, k = bonded_extent(structure, uff_types.topology(structure, "UFF4MOF"))
    return [None if w is None else 2.0 * k * r_max * stretch / w for w in widths(structure)]


def test_hbn_at_stretch_one_is_four_by_four(lammps, tmp_path):
    s = hbn()
    a, b, _ = _ratio(s, 1.0)
    assert 4.0 < a < 4.0 + 1e-6 and 4.0 < b < 4.0 + 1e-6, (a, b)     # 4.0000000008: the CIF's digits
    assert _rule(s, 1.0) == (4, 4, 1)
    work, _ = write(lammps, tmp_path, s, values={"lammps.supercell_stretch": 1.0}, tag="hbn")
    assert sidecar(work)["lammps"]["supercell"] == [4, 4, 1]


def test_a_ratio_off_an_integer_is_unchanged():
    pytest.importorskip("ase")
    from ase.build import bulk
    from mace.core.structure import Structure
    conv = Structure.from_ase(bulk("C", "diamond", a=3.5668, cubic=True), pbc=(True, True, True))
    assert _rule(conv, 1.1) == (3, 3, 3)
    assert _rule(diamond(), 1.1) == (5, 5, 5) and _rule(hbn(), 1.1) == (5, 5, 1)
    assert _rule(polyacetylene(), 1.1)[1:] == (1, 1) and _rule(sod(), 1.1) == _rule(sod(), 1.1 + 1e-12)
