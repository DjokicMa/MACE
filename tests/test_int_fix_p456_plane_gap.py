"""F456-212 (F456-194's cause): the free gap along a cell vector does not depend on the order of atoms at one height.

The free gap is the widest empty slab along a cell face's normal minus the radii of what bounds it. Atoms at one
height (a plane perpendicular to the normal) tie in the sort; the gap used to subtract the radii of whichever two
atoms the sort put next to it, so it moved with the tie order (numpy version and CPU: KNbO3_l0 along c gave 0.71 Å
on one node and 0.0 on another). Each plane now reaches out by its largest radius, at the three places that measure
the gap: the GUI's dimensionality hint, the dimensionality verdict and the pre-optimizer's gaps.
"""
import itertools

import numpy as np
import pytest

from mace.core.dimensionality import detect
from mace.gui.structures import _covalent, dimensionality_hint

# KNbO3_l0 (examples/suite/2-dense-3d/KNbO3/SPOLBP/KNbO3_l0_sp.out): along c, K and O at 2.0315 Å; O, O and Nb at 0
CELL = np.diag([3.997, 3.997, 4.063])
CART = np.array([[1.9985, 1.9985, -2.0315], [0.0, 0.0, -2.0315], [1.9985, 0.0, 0.0], [0.0, 1.9985, 0.0],
                 [0.0, 0.0, 0.0]])
NUMBERS = [19, 8, 8, 8, 41]


def _orders():
    return list(itertools.permutations(range(len(NUMBERS))))


def test_the_hint_s_gap_is_the_same_in_every_atom_order():
    got = set()
    for p in _orders():
        p = list(p)
        got.add(dimensionality_hint(CELL, CART[p], numbers=[NUMBERS[i] for i in p])["vacuum"]["c"])
    # K reaches 2.03 Å and Nb 1.64 Å into the 2.03 Å between the planes: no empty space along c
    assert got == {0.0}


def test_the_verdict_is_the_same_in_every_atom_order():
    rad = _covalent(NUMBERS)
    got = {detect(CELL, CART[list(p)], [rad[i] for i in p], 0.5) for p in _orders()}
    assert got == {(True, True, True)}


def test_the_pre_optimizer_s_gap_is_the_same_in_every_atom_order():
    ase = pytest.importorskip("ase")
    from mace.preopt.core import _gaps
    got = set()
    for p in _orders():
        p = list(p)
        atoms = ase.Atoms(numbers=[NUMBERS[i] for i in p], positions=CART[p], cell=CELL, pbc=True)
        got.add(tuple(round(free, 6) for free, _ in _gaps(atoms)))
    assert len(got) == 1
    assert next(iter(got))[2] == 0.0


def test_a_planar_molecule_s_plane_reaches_out_by_its_largest_radius():
    # water in a 15 Å box, flat in the a-b plane: along c its three atoms are one plane, and O (0.66 Å) bounds the
    # vacuum on both sides of it (before: whichever two atoms the sort put at the ends, O and H here, 14.03 Å)
    cell = np.diag([15.0, 15.0, 15.0])
    cart = np.array([[7.5, 7.5, 7.5], [8.257, 8.086, 7.5], [6.743, 8.086, 7.5]])
    hint = dimensionality_hint(cell, cart, numbers=[8, 1, 1])
    assert hint["dim"] == "MOLECULE"
    rad = _covalent([8, 1, 1])
    # along c the three atoms share one plane: the slab is the box minus that plane's largest radius twice
    assert hint["vacuum"]["c"] == round(15.0 - 2 * max(rad), 2)
