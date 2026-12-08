"""The cell CRYSTAL's SLAB, POLYMER and MOLECULE decks need, in one place for GUI Setup and `mace convert`.

`mace.codes.crystal.orient` holds the orienter (`standardize_for_dim` and its helpers, moved whole from
`mace.gui.structures`, which re-exports them under their old names: the GUI and every old import keep working).
`mace.core.dimensionality.gaps` gives the surface gap per lattice vector that `detect` reads; it is the computation of
`mace.preopt.core._gaps` bit for bit (compared with ==, never approx), and `detect` and the GUI's
`dimensionality_hint` read it. The moved orienter finds the vacuum axes with `detect` itself: the same axes as the
hint on the five structures of tests/gui/test_dimensionality.py and on the suite's four CIFs.

Before: `standardize_for_dim` lived in the GUI module only, and the gap loop was written out in `detect`,
`dimensionality_hint` and `preopt.core._gaps`.
"""
import numpy as np
import pytest

from helpers import REPO_ROOT

ase = pytest.importorskip("ase")

SUITE = REPO_ROOT / "examples" / "suite"
SUITE_CIFS = {"hBN": (SUITE / "3-slab-2d/hBN/structure/hBN.cif", (True, True, False)),
              "polyacetylene": (SUITE / "4-polymer-1d/polyacetylene/structure/polyacetylene.cif", (True, False, False)),
              "EC": (SUITE / "5-molecule-0d/EC/OPT/EC_opt.cif", (False, False, False)),
              "diamond": (SUITE / "2-dense-3d/diamond/OPT/diamond_opt.cif", (True, True, True))}


def water_monoclinic():
    from ase import Atoms
    from ase.geometry import cellpar_to_cell
    cell = cellpar_to_cell([15.0, 16.0, 17.0, 90, 100, 90])
    pos = np.array([[0.0, 0.0, 0.0], [0.9572, 0.0, 0.0], [-0.2399872, 0.927, 0.0]]) + [6.0, 7.0, 8.0]
    return Atoms("OH2", positions=pos, cell=cell, pbc=True)


def chain_triclinic():
    """A zig-zag CH2 chain along c of a triclinic cell, vacuum along a and b."""
    from ase import Atoms
    from ase.geometry import cellpar_to_cell
    c_len = 2.55
    cell = cellpar_to_cell([18.0, 19.0, c_len, 80, 85, 75])
    cdir = cell[2] / np.linalg.norm(cell[2])
    side = np.cross(cdir, [1.0, 0.0, 0.0])
    side /= np.linalg.norm(side)
    up = np.cross(cdir, side)
    o = 0.5 * cell[0] + 0.5 * cell[1]
    pts = [o + 0.0 * cdir + 0.42 * side, o + 0.5 * c_len * cdir - 0.42 * side]
    hs = []
    for k, p in enumerate(pts):
        s = 1 if k == 0 else -1
        hs += [p + s * 0.63 * side + 0.89 * up, p + s * 0.63 * side - 0.89 * up]
    return Atoms("C2H4", positions=np.array(pts + hs), cell=cell, pbc=True)


def layer_vacuum_along_a():
    """A graphene-like layer spanning b and c, with 20 Å of vacuum along a (skewed)."""
    from ase import Atoms
    a_g = 2.46
    b = np.array([0.0, a_g, 0.0])
    c = np.array([0.0, -a_g / 2, a_g * np.sqrt(3) / 2])
    a = np.array([20.0, 1.5, 0.7])
    cell = np.array([a, b, c])
    frac = np.array([[0.5, 1 / 3, 2 / 3], [0.5, 2 / 3, 1 / 3]])
    return Atoms("C2", positions=frac @ cell, cell=cell, pbc=True)


def water_wrapped():
    """A water molecule stored wrapped across the faces of a 15 Å box."""
    from ase import Atoms
    water = np.array([[0.0, 0.0, 0.1], [0.757, 0.0, -0.486], [-0.757, 0.0, -0.486]])
    return Atoms("OH2", positions=np.mod(water, 15.0), cell=np.eye(3) * 15.0, pbc=True)


def chain_wrapped():
    """A zig-zag carbon chain along a, wrapped across b."""
    from ase import Atoms
    chain = np.array([[0.0, 0.2, 7.0], [1.25, -0.6, 7.0]])
    return Atoms("C2", positions=np.mod(chain, [2.5, 15.0, 15.0]), cell=np.diag([2.5, 15.0, 15.0]), pbc=True)


FIXTURES = {"water_monoclinic": (water_monoclinic, (False, False, False)),
            "chain_triclinic": (chain_triclinic, (False, False, True)),
            "layer_vacuum_along_a": (layer_vacuum_along_a, (False, True, True)),
            "water_wrapped": (water_wrapped, (False, False, False)),
            "chain_wrapped": (chain_wrapped, (True, False, False))}


def _structures():
    from ase.io import read
    out = [(name, make(), flags) for name, (make, flags) in FIXTURES.items()]
    out += [(name, read(str(path)), flags) for name, (path, flags) in SUITE_CIFS.items()]
    return out


STRUCTURES = _structures()
IDS = [name for name, _, _ in STRUCTURES]


def test_the_gui_names_are_the_moved_objects():
    from mace.codes.crystal import orient
    from mace.gui import structures
    for name in ("standardize_for_dim", "OrientError", "DIM_GAP", "_rotation_to", "_unwrap_through_vacuum"):
        assert getattr(structures, name) is getattr(orient, name), name
    assert orient.DIM_GAP == 8.0


@pytest.mark.parametrize("name, atoms, flags", STRUCTURES, ids=IDS)
def test_gaps_is_preopts_gap_bit_for_bit_and_detect_reads_it(name, atoms, flags):
    from mace.core.dimensionality import detect, gaps
    from mace.preopt import core
    from mace.preopt.structure_util import _covalent
    radii = _covalent(atoms.numbers)
    got = gaps(atoms.cell.array, atoms.positions, radii)
    assert got == tuple(g[0] for g in core._gaps(atoms)), name
    assert all(type(g) is float for g in got)
    assert detect(atoms.cell.array, atoms.positions, radii) == flags, (name, got)
    assert detect(atoms.cell.array, atoms.positions, radii) == tuple(not g >= 5.0 for g in got)


@pytest.mark.parametrize("name, atoms, flags", STRUCTURES, ids=IDS)
def test_the_hint_shows_the_gaps_and_the_orienter_finds_the_hints_axes(name, atoms, flags):
    from mace.codes.crystal import orient
    from mace.core.dimensionality import gaps
    from mace.gui import structures
    from mace.preopt.structure_util import _covalent
    hint = structures.dimensionality_hint(atoms.cell.array, atoms.positions, numbers=atoms.numbers)
    got = gaps(atoms.cell.array, atoms.positions, _covalent(atoms.numbers))
    assert hint["vacuum"] == {axis: round(g, 2) for axis, g in zip("abc", got)}
    axes = orient._vacuum_axes(atoms.cell.array, atoms.positions, atoms.numbers, None)
    assert axes == ["abc".index(a) for a in hint["vacuum_axes"]], name
    assert axes == [i for i in range(3) if not flags[i]]


def test_the_empty_cell_and_the_refusals_are_kept():
    from mace.core.dimensionality import detect, gaps
    cell = np.diag([3.0, 4.0, 12.0])
    assert gaps(cell, [], []) == (3.0, 4.0, 12.0)
    assert detect(cell, [], []) == (True, True, False)
    with pytest.raises(ValueError, match="singular"):
        gaps(np.zeros((3, 3)), [], [])
    with pytest.raises(ValueError, match="one radius per atom"):
        gaps(cell, [[0, 0, 0]], [])
    with pytest.raises(ValueError, match="vacuum_A"):
        detect(cell, [], [], vacuum_A=0)
