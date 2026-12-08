"""The names join's rule decides (round 275): two cells are one structure when the finite strain between them is at
most ``STRAIN_TOL`` (2e-4) and every atom is within ``_DISTANCE_TOL`` (2e-3 Å) of its place; ``_match`` is that rule.
A cheap check before it may only reject what the rule rejects too:

1. A strain within 2e-4 that lowers the symmetry (diamond Si, diag(1.9e-4, -1.9e-4, 0): space groups 227 and 70)
   joins, in the 2-atom cell and in the 216-atom supercell; 4e-4 stays another structure.
2. One atom of the 2-atom cell moved 1.5e-3 Å (groups 227 and 74) joins; 2.5e-3 Å stays another structure.
3. Two atoms moved 1.2e-3 Å apart (each within the rule, their distance 2.4e-3 Å longer) join; 2.5e-3 Å each does
   not.
"""
import math

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("spglib")

from mace.core.structure import Structure
from mace.database import names_join as J


def S(numbers, positions, vectors):
    return Structure.from_cell(list(numbers), [tuple(float(x) for x in p) for p in positions],
                               [tuple(float(x) for x in v) for v in vectors], pbc=(True, True, True))


def parts(s):
    return list(s.numbers), np.array(s.positions, float), np.array(s.lattice, float)


def deformed(s, F):
    """``s`` carried by the deformation ``F``: every atom keeps its fractional position."""
    z, p, L = parts(s)
    return S(z, p @ np.asarray(F).T, L @ np.asarray(F).T)


def moved(s, shifts):
    """``s`` with atom ``i`` moved by the vector ``d`` (Å) for each ``i: d`` of ``shifts``."""
    z, p, L = parts(s)
    p = p.copy()
    for i, d in shifts.items():
        p[i] += np.asarray(d, float)
    return S(z, p, L)


A = 5.431
SI2 = S([14, 14], [(0, 0, 0), (A / 4, A / 4, A / 4)], [A / 2 * np.array(v) for v in ((0, 1, 1), (1, 0, 1), (1, 1, 0))])
_CONV = [(0, 0, 0), (0, .5, .5), (.5, 0, .5), (.5, .5, 0)]
_CONV = _CONV + [(x + .25, y + .25, z + .25) for x, y, z in _CONV]
SI216 = S([14] * 216, [A * (np.array(f) + np.array((i, j, k))) for i in range(3) for j in range(3) for k in range(3)
                       for f in _CONV], np.eye(3) * 3 * A)
#: a 6 Å cubic cell, Ca at the corner and an O2 molecule (1.2 Å) in the middle along x
DIMER = S([20, 8, 8], [(0, 0, 0), (2.4, 3, 3), (3.6, 3, 3)], np.eye(3) * 6)


def strain(e):
    return np.diag([1 + e, 1 - e, 1.0])


def eigen(F):
    """The largest |eigenvalue| of the finite strain (FᵀF − I)/2."""
    F = np.asarray(F, float)
    return float(np.abs(np.linalg.eigvalsh((F.T @ F - np.eye(3)) / 2)).max())


def test_the_rule_s_tolerances():
    assert (J.STRAIN_TOL, J._tolerances()[1]) == (2e-4, 2e-3)
    assert eigen(strain(1.9e-4)) <= J.STRAIN_TOL < eigen(strain(4e-4))


@pytest.mark.parametrize("cell", [SI2, SI216], ids=["Si2", "Si216"])
@pytest.mark.parametrize("e,want", [(1.9e-4, True), (4e-4, False)])
def test_a_strain_within_the_rule_that_lowers_the_symmetry_joins(cell, e, want):
    assert J.same_structure(cell, deformed(cell, strain(e))) is want


@pytest.mark.parametrize("d,want", [(1.5e-3, True), (2.5e-3, False)])
def test_one_atom_of_the_2_atom_cell_moved(d, want):
    assert J.same_structure(SI2, moved(SI2, {1: (d, 0, 0)})) is want


@pytest.mark.parametrize("d,want", [(1.2e-3, True), (2.5e-3, False)])
def test_two_atoms_moved_apart_each_within_the_rule(d, want):
    assert J.same_structure(DIMER, moved(DIMER, {1: (-d, 0, 0), 2: (d, 0, 0)})) is want


def test_the_rule_itself_takes_the_joined_pairs():
    """``_match`` on the primitive cells answers "same" for each joined pair: the join's verdict is the rule's."""
    s, t = J._tolerances()
    pairs = ((SI2, deformed(SI2, strain(1.9e-4))), (SI216, deformed(SI216, strain(1.9e-4))),
             (SI2, moved(SI2, {1: (1.5e-3, 0, 0)})), (DIMER, moved(DIMER, {1: (-1.2e-3, 0, 0), 2: (1.2e-3, 0, 0)})))
    for a, b in pairs:
        ga, gb = J.geometry(a), J.geometry(b)
        assert J._match(J._primitive(ga, t, 0.0), J._primitive(gb, t, 0.0), s, t, math.inf)
