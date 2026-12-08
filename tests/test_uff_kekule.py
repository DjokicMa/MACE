"""UFF typing places a conjugated chain's double bonds on its shorter bonds (``uff_typing.bond_orders``).

When an sp2 atom could take its double bond on more than one neighbor, the shorter bond takes it; only an exact
tie (equal to 1e-6 Å) falls back to the sorted ``(j, shift)`` order, so a shuffled neighbor list never moves a
double bond. Cases: polyacetylene as the LAMMPS writer types it, the same chain at the final frame of a LAMMPS MD
run (the writer's bonds, read from the run's own ``bond_coeff`` rest lengths), a zigzag chain with one bond
stretched either way and with both bonds equal, and the corpus's 4LG_FSI_TopMiddleBottom cells, whose two
candidate C-C bonds at C4 differ by 7e-5 Å.
"""
import random

import pytest

pytest.importorskip("numpy", reason="UFF typing needs numpy")
pytest.importorskip("ase", reason="UFF typing finds bonds with ASE's neighbor list")

import numpy as np  # noqa: E402

from helpers import require_corpus  # noqa: E402
from mace.calculators import uff_typing as T  # noqa: E402
from mace.codes.lammps import uff_types  # noqa: E402
from test_codes_lammps_write import polyacetylene  # noqa: E402


def _typed(atoms, mode, nbrs=None):
    """(types, bond orders) of ``atoms`` the way ``uff_typing.build`` computes them, from ``nbrs`` if given."""
    z = [int(x) for x in atoms.numbers]
    nbrs = T.find_bonds(atoms) if nbrs is None else nbrs
    rings = T.find_rings(nbrs, z)
    arom = T.aromatic_rings(atoms, nbrs, rings)
    types, _, carbox = T.assign_types(atoms, nbrs, rings, arom, mode)
    return types, T.bond_orders(atoms, nbrs, types, rings, arom, carbox, mode)


def _cc(atoms, orders):
    """{bond key: (length in Å, order)} of every C-C bond."""
    z = atoms.numbers
    return {k: (float(np.linalg.norm(T._vec(atoms, *k))), o) for k, o in orders.items()
            if z[k[0]] == 6 and z[k[1]] == 6}


def _shuffled(nbrs, seed):
    rng = random.Random(seed)
    out = [list(x) for x in nbrs]
    for x in out:
        rng.shuffle(x)
    return out


def _assert_doubles_are_the_short_bonds(atoms, orders):
    cc = _cc(atoms, orders)
    doubles = [d for d, o in cc.values() if o == 2.0]
    singles = [d for d, o in cc.values() if o == 1.0]
    assert doubles and singles and len(doubles) + len(singles) == len(cc), cc
    assert max(doubles) < min(singles), cc
    per_atom = {}
    for (i, j, _), (_, o) in cc.items():
        for a in (i, j):
            per_atom[a] = per_atom.get(a, 0) + (o == 2.0)
    assert set(per_atom.values()) == {1}, per_atom          # one double bond on every carbon


@pytest.mark.parametrize("mode", ["uff", "uff4mof"])
def test_polyacetylene_as_the_writer_types_it(mode):
    # examples/suite/4-polymer-1d/polyacetylene: C-C 1.36 Å and 1.44 Å; the double bond is the 1.36 Å one
    atoms = uff_types.atoms_for_typing(polyacetylene())
    _, orders = _typed(atoms, mode)
    _assert_doubles_are_the_short_bonds(atoms, orders)
    d = sorted((round(length, 2), o) for length, o in _cc(atoms, orders).values())
    assert d == [(1.36, 2.0), (1.44, 1.0)], d


def test_polyacetylene_at_a_thermal_geometry_keeps_the_bonds_lammps_ran(tmp_path):
    # the final frame of the LAMMPS MD run started from the writer's polyacetylene: its short C-C bonds
    # (1.337-1.352 Å) carry the writer's C=C rest length, its long ones (1.467-1.502 Å) the C-C one
    import test_lammps_uff_parity as P
    rid = "h5-polyacetylene-md-finalsp"
    out = P.folder(rid, tmp_path)
    atoms = P.dump_system(out.parent / "job_final.lammpstrj")[0]
    mode = P.sidecar(out)["lammps"]["mode"]
    _, orders = _typed(atoms, mode)
    _assert_doubles_are_the_short_bonds(atoms, orders)
    r0 = dict(P.lammps_bonds(out.parent))
    z = atoms.numbers
    cc_r0 = sorted({v for (i, j), v in r0.items() if z[i] == 6 and z[j] == 6})
    assert len(cc_r0) == 2, cc_r0                           # one C=C and one C-C rest length
    ran = {(i, j): v == cc_r0[0] for (i, j), v in r0.items() if z[i] == 6 and z[j] == 6}
    ours = {(i, j): o == 2.0 for (i, j, _), (_, o) in _cc(atoms, orders).items()}
    assert ours == ran
    # and the neighbor order still decides nothing
    nbrs = T.find_bonds(atoms)
    for seed in range(5):
        assert _typed(atoms, mode, _shuffled(nbrs, seed))[1] == orders, seed


def _zigzag(x1, a=2.46):
    """A planar (CH)x zigzag chain along x, two C per cell: C0 at x = 0, C1 at x = ``x1``, so C0-C1 in the cell
    is sqrt(x1² + 0.71²) Å and C1-C0 in the next cell sqrt((a - x1)² + 0.71²) Å; C-H 1.09 Å."""
    from ase import Atoms
    return Atoms("C2H2", positions=[[0.0, 5.0, 5.0], [x1, 5.71, 5.0], [0.0, 3.91, 5.0], [x1, 6.80, 5.0]],
                 cell=[a, 10.0, 10.0], pbc=(True, False, False))


@pytest.mark.parametrize("x1,double", [(1.20, (0, 1, (0, 0, 0))), (1.26, (0, 1, (-1, 0, 0)))])
def test_the_shorter_bond_takes_the_double_bond(x1, double):
    atoms = _zigzag(x1)
    types, orders = _typed(atoms, "uff")
    assert types[:2] == ["C_2", "C_2"], types
    cc = _cc(atoms, orders)
    assert set(cc) == {(0, 1, (0, 0, 0)), (0, 1, (-1, 0, 0))}, cc
    assert cc[double][1] == 2.0 and cc[double][0] == min(d for d, _ in cc.values()), cc
    nbrs = T.find_bonds(atoms)
    for seed in range(5):
        assert _typed(atoms, "uff", _shuffled(nbrs, seed))[1] == orders, seed


@pytest.mark.parametrize("dx", [0.0, 1e-9, -1e-9])
def test_an_exact_tie_keeps_the_sorted_neighbor_order(dx):
    # x1 = a / 2: both C-C bonds sqrt(1.23² + 0.71²) = 1.42021125 Å, 2.5e-7 Å from a rounding boundary at 1e-6 Å,
    # so a 1e-9 Å change keeps the tie and the bond to the lower (j, shift), C1 in the cell before, takes the
    # double bond every time
    atoms = _zigzag(1.23 + dx)
    lengths = [float(np.linalg.norm(T._vec(atoms, 0, 1, s))) for s in ((0, 0, 0), (-1, 0, 0))]
    assert round(lengths[0], 6) == round(lengths[1], 6) == 1.420211, lengths
    _, orders = _typed(atoms, "uff")
    cc = _cc(atoms, orders)
    assert cc[(0, 1, (-1, 0, 0))][1] == 2.0 and cc[(0, 1, (0, 0, 0))][1] == 1.0, cc
    nbrs = T.find_bonds(atoms)
    for seed in range(8):
        assert _typed(atoms, "uff", _shuffled(nbrs, seed))[1] == orders, seed


@pytest.mark.parametrize("rel", ["CIFs/4LG_FSI_TopMiddleBottom_2x2_ABAB_opt.cif",
                                 "OPT/4LG_FSI_TopMiddleBottom_2x2_ABAB_opt.cif",
                                 "SP/4LG_FSI_TopMiddleBottom_2x2_ABAB_opt_sp.cif"])
@pytest.mark.parametrize("mode", ["uff", "uff4mof"])
def test_4lg_fsi_top_middle_bottom_takes_the_shorter_bond(rel, mode):
    # atoms 4, 6 and 28 (0-based 3, 5, 27) are C: C4-C6 1.415194 Å, C4-C28 1.415123 Å in the optimized cell;
    # the shorter C4-C28 is the double bond (C6 types C_2 and C28 C_R; the sorted neighbor order gave the
    # double bond to C4-C6 and the two types the other way round)
    from mace.utils.cif_symbols import read_cif
    path = require_corpus() / rel
    if not path.is_file():
        pytest.skip(f"{rel} is not in this corpus")
    atoms = read_cif(path)
    top = T.build(atoms, mode)
    orders = {(i, j, s): o for i, j, s, o in top.bonds}
    a, b = (3, 5, (0, 0, 0)), (3, 27, (0, 0, 0))
    da, db = (float(np.linalg.norm(T._vec(atoms, *k))) for k in (a, b))
    assert db < da < db + 1e-4 and abs(da - 1.4152) < 1e-3, (da, db)
    assert (orders[a], orders[b]) == (1.0, 2.0)
    assert (top.types[5], top.types[27]) == ("C_2", "C_R")
