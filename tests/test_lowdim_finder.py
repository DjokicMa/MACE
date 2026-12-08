"""The finder of molecular point groups and rod groups (mace/utils/lowdim_groups.py).

Sources of the expected numbers:
  S3  CRYSTAL23's printed atoms: tests/data/lowdim_groups/crystal/*.txt (geometry-test runs, public 1.0.1)
  S7  the orders of the 32 crystallographic point groups (International Tables A, table 10.1.2.2:
      C1 1, Ci 2, C2 2, Cs 2, C2h 4, D2 4, C2v 4, D2h 8, C4 4, S4 4, C4h 8, D4 8, C4v 8, D2d 8, D4h 16,
      C3 3, C3i 6, D3 6, C3v 6, D3d 12, C6 6, C3h 6, C6h 12, D6 12, C6v 12, D3h 12, D6h 24, T 12, Th 24,
      O 24, Td 24, Oh 48) and of the icosahedral groups (I 60, Ih 120)
  A3  the CRYSTAL23 manual's Appendix A.3 (99 rod-group rows; its front matter: "75 rod groups") as
      mace/codes/crystal/d12/d12_constants.py ROD_GROUP_ROWS holds it
"""
import json
import math
import re
from pathlib import Path

import numpy as np
import pytest

from mace.utils import lowdim_groups as lg

DATA = Path(__file__).parent / "data" / "lowdim_groups"
A_CHAIN = 5.0       # the cell of the rr_ decks (Å)

# S7
ORDER = {"C_1": 1, "C_i": 2, "C_2": 2, "C_s": 2, "C_2h": 4, "D_2": 4, "C_2v": 4, "D_2h": 8, "C_4": 4, "S_4": 4,
         "C_4h": 8, "D_4": 8, "C_4v": 8, "D_2d": 8, "D_4h": 16, "C_3": 3, "C_3i": 6, "D_3": 6, "C_3v": 6,
         "D_3d": 12, "C_6": 6, "C_3h": 6, "C_6h": 12, "D_6": 12, "C_6v": 12, "D_3h": 12, "D_6h": 24, "T": 12,
         "T_h": 24, "O": 24, "T_d": 24, "O_h": 48, "I": 60, "I_h": 120}


def crystal_atoms(name):
    """(atomic numbers, Cartesian Å) of the table "COORDINATES OF THE EQUIVALENT ATOMS" of a recorded run."""
    lines = (DATA / "crystal" / f"{name}.txt").read_text().splitlines()
    start = next(i for i, ln in enumerate(lines) if "COORDINATES OF THE EQUIVALENT ATOMS" in ln)
    z, pos = [], []
    for ln in lines[start + 1:]:
        if "NUMBER OF SYMMETRY OPERATORS" in ln:
            break
        p = ln.split()
        if len(p) == 8 and p[0].isdigit():
            z.append(int(p[3]))
            pos.append([float(x) for x in p[5:8]])
    return np.array(z), np.array(pos)


def crystal_operator_count(name):
    text = (DATA / "crystal" / f"{name}.txt").read_text()
    return int(re.search(r"NUMBER OF SYMMETRY OPERATORS\s*:\s*(\d+)", text).group(1))


def no_move(found):
    return np.abs(found.move - np.eye(3)).max() < 1e-12 and np.abs(found.offset).max() < 1e-12


def rotation(seed):
    rng = np.random.default_rng(seed)
    q, r = np.linalg.qr(rng.normal(size=(3, 3)))
    q = q * np.sign(np.diag(r))
    if np.linalg.det(q) < 0:
        q[:, 0] = -q[:, 0]
    return q


def same_set(a, b, za, zb, tol, period=None):
    """Every point of a has a point of b of its species within tol, and the other way round."""
    if len(a) != len(b):
        return False
    d = a[:, None, :] - b[None, :, :]
    if period:
        d[:, :, 0] -= period * np.round(d[:, :, 0] / period)
    dist = np.linalg.norm(d, axis=2)
    dist[np.asarray(za)[:, None] != np.asarray(zb)[None, :]] = 1e9
    return dist.min(axis=1).max() <= tol and dist.min(axis=0).max() <= tol


# ------------------------------------------------------------------------------------------------- tables
def test_the_tables_have_crystals_rows():
    assert sorted(lg._POINT_ROWS) == list(range(1, 48))        # A.4: 47 rows
    assert sorted(lg._ROD_ROWS) == list(range(1, 100))         # A.3: 99 rows
    # the group found is used by default for molecules; a chain's line is set with the chains' own decks
    assert lg.LOW_DIM_SYMMETRY_DEFAULT == {"MOLECULE": "AUTO", "POLYMER": "NONE"}
    assert lg.PROVED_WITH == "CRYSTAL23 public 1.0.1 (October 2022)"
    assert lg.POINT_GROUPS_ONLY_WHEN_NAMED == {46, 47}


@pytest.mark.parametrize("n", range(1, 48))
def test_point_group_order_is_the_class_order(n):
    ops = lg.point_group_operations(n)
    assert len(ops) == ORDER[lg.group_symbols("point", n)[1]]                       # S7
    assert np.abs(ops @ np.transpose(ops, (0, 2, 1)) - np.eye(3)).max() < 1e-12     # orthogonal
    assert lg.schoenflies(list(ops)) == lg.group_symbols("point", n)[1]


def test_rod_rows_agree_with_the_manuals_table():
    """A3: the Schoenflies class and the space-group number of each row, read independently of this module."""
    spglib = pytest.importorskip("spglib")
    from mace.codes.crystal.d12.d12_constants import ROD_GROUP_ROWS
    assert len(ROD_GROUP_ROWS) == 99
    for number, _symbol, sch, sg in ROD_GROUP_ROWS:
        _mine_symbol, mine_sch, hall = lg._ROD_ROWS[number]
        assert mine_sch.replace("_", "") == sch.split("^")[0], number
        kind = spglib.get_spacegroup_type(hall)
        got = kind.number if hasattr(kind, "number") else kind["number"]
        assert got == int(sg.strip("()")), number
        mats, shifts = lg.rod_group_operations(number)
        assert len(mats) == ORDER[mine_sch]
        assert np.abs(np.abs(mats[:, 0, 0]) - 1.0).max() < 1e-12 and np.abs(mats[:, 0, 1:]).max() < 1e-12


def test_orientation_notes_of_a4():
    """What CRYSTAL does for A.4's notes (S3: these operations reproduce rp_22 … rp_39): a plane "along x"
    holds the x axis, an axis "along x" is the x axis."""
    def axes(n, det, trace):
        return [np.abs(lg._op_axis(o)) for o in lg.point_group_operations(n)
                if (np.linalg.det(o) > 0) == (det > 0) and abs(np.trace(o) - trace) < 1e-9]
    has = lambda vs, v: any(np.abs(a - np.abs(v)).max() < 1e-9 for a in vs)
    r2 = math.sqrt(0.5)
    assert has(axes(22, -1, 1), (r2, r2, 0)) and not has(axes(22, -1, 1), (1, 0, 0))    # sigma_v along x+y, x-y
    assert has(axes(23, -1, 1), (1, 0, 0)) and has(axes(23, -1, 1), (0, 1, 0))          # sigma_v along x and y
    assert has(axes(27, 1, -1), (0, 1, 0)) and not has(axes(27, 1, -1), (1, 0, 0))      # 321: a C2 along y
    assert has(axes(28, 1, -1), (1, 0, 0)) and not has(axes(28, 1, -1), (0, 1, 0))      # 312: a C2 along x
    assert has(axes(29, -1, 1), (0, 1, 0)) and has(axes(31, -1, 1), (0, 1, 0))          # a plane along x: normal y
    assert has(axes(30, -1, 1), (1, 0, 0)) and has(axes(32, -1, 1), (1, 0, 0))          # a plane along y: normal x
    assert has(axes(38, 1, -1), (1, 0, 0)) and has(axes(39, 1, -1), (0, 1, 0))          # -6m2: C2 on x; -62m: on y
    assert has(axes(3, 1, -1), (1, 0, 0)) and has(axes(6, -1, 1), (1, 0, 0))            # 2 (x), m (x)


# --------------------------------------------------------------------------- the proof against CRYSTAL (S3)
@pytest.mark.parametrize("n", range(1, 48))
def test_point_group_is_what_crystal_applied(n):
    z, pos = crystal_atoms(f"rp_{n:02d}")
    order = crystal_operator_count(f"rp_{n:02d}")
    assert order == lg.group_order("point", n) and len(pos) == 3 * order
    seeds = {1: (1.3, 2.9, 4.7), 2: (2.1, -1.7, 3.3), 3: (-3.1, 0.9, 1.9)}       # the deck's three records
    for species, seed in seeds.items():
        got_z, got = lg.expand("point", n, [species], [seed])
        assert same_set(got, pos[z == species], got_z, z[z == species], 1e-5)
    if n == 1:      # three atoms lie in a plane: C1 needs the fourth species of rp_01b
        z, pos = crystal_atoms("rp_01b")
    found = lg.find(pos, z)
    assert (found.number, found.order, found.proved) == (n, order, True)
    assert no_move(found) and found.reason is None or n == 1
    assert found.schoenflies == lg.group_symbols("point", n)[1]
    assert len(found.unique) == (4 if n == 1 else 3) and lg.proof(found, pos, z)
    assert n in lg.POINT_GROUP_PROVED


@pytest.mark.parametrize("n", range(1, 100))
def test_rod_group_is_what_crystal_applied(n):
    z, pos = crystal_atoms(f"rr_{n:02d}")
    order = crystal_operator_count(f"rr_{n:02d}")
    assert order == lg.group_order("rod", n) and len(pos) == 3 * order
    seeds = {1: (0.13 * A_CHAIN, 2.9, 4.7), 2: (0.29 * A_CHAIN, -1.7, 3.3), 3: (0.41 * A_CHAIN, 0.9, 1.9)}
    for species, seed in seeds.items():
        got_z, got = lg.expand("rod", n, [species], [seed], period=A_CHAIN)
        assert same_set(got, pos[z == species], got_z, z[z == species], 1e-5, A_CHAIN)
    found = lg.find(pos, z, pbc=(True, False, False), cell=A_CHAIN)
    assert (found.number, found.order, found.proved) == (n, order, True)
    assert no_move(found)
    assert len(found.unique) == 3 and lg.proof(found, pos, z, period=A_CHAIN)
    assert n in lg.ROD_GROUP_PROVED


def test_proved_sets_are_the_recorded_runs():
    proved = json.loads((DATA / "crystal" / "proved.json").read_text())
    assert proved["crystal"] == lg.PROVED_WITH
    assert {int(k) for k, v in proved["point"].items() if v["find_no_move"]} == set(lg.POINT_GROUP_PROVED)
    assert {int(k) for k, v in proved["rod"].items() if v["find_no_move"]} == set(lg.ROD_GROUP_PROVED)


# ------------------------------------------------------ moved structures: the canonical entry and the move
Z_VARIANT = {3: 5, 4: 5, 6: 8, 7: 8, 9: 11, 10: 11, 13: 15, 14: 15,       # x and y variants -> z
             23: 22, 28: 27, 30: 29, 32: 31, 39: 38}                        # the lower number of a pair


@pytest.mark.parametrize("n", range(2, 48))
def test_a_turned_molecule_is_moved_onto_crystals_axes(n):
    z, pos = crystal_atoms(f"rp_{n:02d}")
    q = rotation(n)
    turned = pos @ q.T + np.array([0.37, -1.21, 2.05])
    found = lg.find(turned, z)
    want = Z_VARIANT.get(n, n)
    assert (found.number, found.order) == (want, lg.group_order("point", n))
    assert not no_move(found)
    assert abs(np.linalg.det(found.move) - 1.0) < 1e-9          # rigid and proper
    moved = lg.moved_positions(found, turned)
    for op in lg.point_group_operations(want):
        assert same_set(moved @ op.T, moved, z, z, 1e-5)
    assert lg.proof(found, turned, z)


def test_the_47_rows_are_34_groups():
    """The manual's front matter: "32 point groups"; with I and Ih, 34 distinct numbers come back."""
    back = {Z_VARIANT.get(n, n) for n in range(1, 48)}
    assert len(back) == 34


# rod rows that are one rod group in two orientations: the finder returns the lower number
ROD_PAIR = {6: 5, 10: 8, 11: 9, 16: 14, 17: 15, 22: 21, 26: 24, 27: 25, 31: 30, 46: 44, 49: 47, 50: 48,
            54: 53, 62: 59, 63: 60, 64: 61, 67: 65, 68: 66, 71: 69, 72: 70, 91: 90, 94: 92, 95: 93, 99: 98}


@pytest.mark.parametrize("n", range(2, 100))
def test_a_turned_and_shifted_chain_is_moved_onto_crystals_axes(n):
    z, pos = crystal_atoms(f"rr_{n:02d}")
    alpha = 0.3 + 0.07 * n
    c, s = math.cos(alpha), math.sin(alpha)
    turn = np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])
    turned = pos @ turn.T + np.array([0.83, 1.7, -0.9])
    found = lg.find(turned, z, pbc=(True, False, False), cell=A_CHAIN)
    want = ROD_PAIR.get(n, n)
    assert (found.number, found.order) == (want, lg.group_order("rod", n))
    moved = lg.moved_positions(found, turned)
    mats, shifts = lg.rod_group_operations(want)
    for m, t in zip(mats, shifts):
        img = moved @ m.T
        img[:, 0] += t * A_CHAIN
        assert same_set(img, moved, z, z, 1e-5, A_CHAIN)
    assert lg.proof(found, turned, z, period=A_CHAIN)


def test_the_99_rows_are_75_rod_groups():
    """A3's front matter: "space group derived symmetry (75 rod groups)"."""
    assert len({ROD_PAIR.get(n, n) for n in range(1, 100)}) == 75


# ------------------------------------------------------------- hand-built molecules of the 32 classes (S7)
def _rz(order):
    a = 2.0 * math.pi / order
    return np.array([[math.cos(a), -math.sin(a), 0.0], [math.sin(a), math.cos(a), 0.0], [0.0, 0.0, 1.0]])


INV = -np.eye(3)
C2X = np.diag([1.0, -1.0, -1.0])
MX = np.diag([-1.0, 1.0, 1.0])        # the mirror normal to x
MZ = np.diag([1.0, 1.0, -1.0])
S4Z = MZ @ _rz(4)
C3D = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])       # the threefold axis on (1, 1, 1)
# class: (generators written here by hand, the CRYSTAL number expected)
CLASSES = {
    "C_1": ([], 1), "C_i": ([INV], 2), "C_2": ([_rz(2)], 5), "C_s": ([MZ], 8), "C_2h": ([_rz(2), INV], 11),
    "D_2": ([_rz(2), C2X], 12), "C_2v": ([_rz(2), MX], 15), "D_2h": ([_rz(2), C2X, INV], 16),
    "C_4": ([_rz(4)], 17), "S_4": ([S4Z], 18), "C_4h": ([_rz(4), INV], 19), "D_4": ([_rz(4), C2X], 20),
    "C_4v": ([_rz(4), MX], 21), "D_2d": ([S4Z, C2X], 22), "D_4h": ([_rz(4), C2X, INV], 24),
    "C_3": ([_rz(3)], 25), "C_3i": ([_rz(3), INV], 26), "D_3": ([_rz(3), C2X], 27), "C_3v": ([_rz(3), MX], 29),
    "D_3d": ([_rz(3), C2X, INV], 31), "C_6": ([_rz(6)], 33), "C_3h": ([_rz(3), MZ], 34),
    "C_6h": ([_rz(6), INV], 35), "D_6": ([_rz(6), C2X], 36), "C_6v": ([_rz(6), MX], 37),
    "D_3h": ([_rz(3), MZ, C2X], 38), "D_6h": ([_rz(6), C2X, INV], 40),
    "T": ([_rz(2), C3D], 41), "T_h": ([_rz(2), C3D, INV], 42), "O": ([_rz(4), C3D], 43),
    "T_d": ([S4Z, C3D], 44), "O_h": ([_rz(4), C3D, INV], 45),
}


def _group(generators):
    ops = [np.eye(3)]
    grew = True
    while grew:
        grew = False
        for a in list(ops):
            for g in generators:
                c = a @ g
                if not any(np.abs(c - o).max() < 1e-9 for o in ops):
                    ops.append(c)
                    grew = True
    return ops


def _molecule(generators, seeds=((1.3, 2.9, 4.7), (2.1, -1.7, 3.3), (-3.1, 0.9, 1.9), (0.7, 1.1, -2.3))):
    ops = _group(generators)
    z, pos = [], []
    for species, seed in enumerate(seeds, 1):
        for op in ops:
            z.append(species)
            pos.append(op @ np.array(seed))
    return np.array(z), np.array(pos), len(ops)


@pytest.mark.parametrize("name", sorted(CLASSES))
def test_hand_built_molecule_of_each_class(name):
    generators, number = CLASSES[name]
    z, pos, order = _molecule(generators)
    assert order == ORDER[name]                                 # the generators give the class (S7)
    q = rotation(len(name) * 7 + order)
    placed = pos @ q.T + np.array([-4.2, 0.6, 1.9])
    found = lg.find(placed, z)
    assert found.order == ORDER[name]
    assert found.schoenflies == name
    assert found.number == number and found.proved
    assert len(found.unique) == 4
    assert lg.proof(found, placed, z)


# ------------------------------------------------------------------------------- the critic's noise probes
def _c4v_inner_outer():
    """C4v: atoms 0.1 Å and 6 Å from the fourfold axis (in its mirror planes) and one on it."""
    z, pos = [8], [[0.0, 0.0, 0.9]]
    for species, (radius, height) in ((1, (0.1, 0.3)), (6, (6.0, -0.2))):
        for k in range(4):
            z.append(species)
            pos.append(_rz(4) @ pos[-1] if k else [radius, 0.0, height])
    return np.array(z), np.array(pos)


@pytest.mark.parametrize("seed", range(6))
def test_noise_of_1e_6_keeps_c4v(seed):
    """Fixing the matrix from two inner atoms misfits the outer ones by 1.2e-4 Å; refitted over all atoms
    the eight operations hold at 1e-5 Å."""
    z, pos = _c4v_inner_outer()
    noisy = pos + np.random.default_rng(seed).uniform(-1e-6, 1e-6, pos.shape)
    found = lg.find(noisy @ rotation(seed).T, z, tolerance=1e-5)
    assert (found.schoenflies, found.order, found.number) == ("C_4v", 8, 21)
    assert found.reason is None and found.nearest is None


def test_noise_of_1e_3_loses_the_group_and_names_the_nearest():
    z, pos = _c4v_inner_outer()
    noisy = pos + np.random.default_rng(3).uniform(-3e-4, 3e-4, pos.shape)
    found = lg.find(noisy, z, tolerance=1e-5)
    assert (found.number, found.order) == (1, 1)
    name, misfit = found.nearest
    assert name == "C_4v" and 1e-5 < misfit <= 1e-3
    assert found.reason == f"no symmetry at 1e-05 Å; C_4v within {misfit:.4f} Å: raise `symmetry_tolerance` to use it"
    assert len(found.unique) == len(z) and no_move(found)
    again = lg.find(noisy, z, tolerance=1e-3)       # the tolerance is the user's: no automatic loosening
    assert (again.schoenflies, again.number) == ("C_4v", 21)


def test_no_symmetry_at_all_has_no_nearest():
    z = [6, 7, 8, 1, 9]
    pos = np.array([[0.1, 0.2, 0.3], [1.3, -0.4, 0.2], [-0.7, 1.1, -0.9], [0.5, 0.6, 1.8], [-1.2, -1.4, 0.4]])
    found = lg.find(pos, z)
    assert (found.number, found.nearest, found.reason) == (1, None, "no symmetry at 1e-05 Å")


# ----------------------------------------------------------------------------- axes, species, special cases
def test_d2d_principal_axis_is_its_s4_axis():
    """D2d has three twofold axes; only the one that is the S4 axis goes on z."""
    generators, _n = CLASSES["D_2d"]
    z, pos, _o = _molecule(generators)
    q = rotation(11)
    found = lg.find(pos @ q.T, z)
    moved = lg.moved_positions(found, pos @ q.T)
    assert found.number == 22
    assert same_set(moved @ S4Z.T, moved, z, z, 1e-5)                       # S4 about z
    x_on_z = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])
    s4_about_x = x_on_z.T @ S4Z @ x_on_z
    assert not same_set(moved @ s4_about_x.T, moved, z, z, 1e-3)


def test_d2_axis_through_the_first_atom_on_an_axis_goes_on_z():
    generators, _n = CLASSES["D_2h"]
    z, pos, _o = _molecule(generators, seeds=((1.3, 2.9, 4.7), (2.1, -1.7, 3.3)))
    z = np.concatenate([[9, 9, 17, 17], z])                                 # F on x first, then Cl on y
    pos = np.concatenate([[[1.1, 0, 0], [-1.1, 0, 0], [0, 1.6, 0], [0, -1.6, 0]], pos])
    found = lg.find(pos @ rotation(5).T, z)
    moved = lg.moved_positions(found, pos @ rotation(5).T)
    assert found.number == 16
    assert np.abs(moved[0, :2]).max() < 1e-9 and abs(abs(moved[0, 2]) - 1.1) < 1e-9


def test_species_are_numbers_and_labels_not_elements():
    r, half = 0.9572, math.radians(104.52) / 2
    pos = np.array([[0, 0, 0], [0, r * math.sin(half), -r * math.cos(half)], [0, -r * math.sin(half), -r * math.cos(half)]])
    water = lg.find(pos, [8, 1, 1])
    assert (water.schoenflies, water.number, len(water.unique)) == ("C_2v", 15, 2)
    labeled = lg.find(pos, [(8, None), (1, "H1"), (1, "H2")])               # two hydrogens with different labels
    assert (labeled.schoenflies, labeled.order, len(labeled.unique)) == ("C_s", 2, 3)
    ecp = lg.find(pos, [8, 1, 201])                                         # another conventional number
    assert ecp.schoenflies == "C_s"


def test_linear_single_atom_fivefold_icosahedral():
    co2 = lg.find(np.array([[0.3, 0.3, 0.3], [0.3 + 1.16, 0.3, 0.3], [0.3 - 1.16, 0.3, 0.3]]), [6, 8, 8])
    assert (co2.number, co2.schoenflies, co2.order, len(co2.unique)) == (16, "D_∞h", 8, 2)
    moved = lg.moved_positions(co2, np.array([[0.3, 0.3, 0.3], [1.46, 0.3, 0.3], [-0.86, 0.3, 0.3]]))
    assert np.abs(moved[:, :2]).max() < 1e-12 and np.abs(moved[0]).max() < 1e-12       # on z, center at 0
    co = lg.find(np.array([[0.0, 0.0, 0.0], [0.8, 0.5, 0.4]]), [6, 8])                 # the manual's CO
    assert (co.number, co.schoenflies, len(co.unique)) == (15, "C_∞v", 2)
    on_z = lg.find(np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.128]]), [6, 8])
    assert on_z.number == 15 and no_move(on_z)
    atom = lg.find(np.array([[0.4, 0.5, 0.6]]), [26])
    assert (atom.number, atom.unique, atom.reason) == (1, (0,), "a single atom is always written without symmetry")
    ring = [[math.cos(2 * math.pi * k / 5), math.sin(2 * math.pi * k / 5), 0.0] for k in range(5)]
    c5v = lg.find(np.array(ring + [[0.0, 0.0, 1.4]]), [6] * 5 + [26])
    assert (c5v.number, c5v.schoenflies, c5v.order) == (1, "C_5v", 10)
    assert c5v.reason == "C_5v has no row in CRYSTAL's table of point groups (an axis of order 5 or above 6)"
    assert len(c5v.unique) == 6 and no_move(c5v)
    t = (1 + math.sqrt(5)) / 2
    ico = np.array([p for a in (1, -1) for b in (t, -t) for p in ((0, a, b), (a, b, 0), (b, 0, a))], float)
    found = lg.find(ico @ rotation(2).T, [5] * 12)
    assert (found.schoenflies, found.order, found.number, len(found.unique)) == ("I_h", 120, 47, 1)
    assert lg.proof(found, ico @ rotation(2).T, [5] * 12)


def test_unique_atoms_sit_exactly_on_their_elements():
    """Methane written with 6 decimals in a turned frame: the carbon goes to the origin and the hydrogen on
    the threefold axis to the last digit (the manual's note on special positions)."""
    h = 0.629
    pos = np.array([[0, 0, 0], [h, h, h], [-h, -h, h], [h, -h, -h], [-h, h, -h]], float)
    placed = np.round(pos @ rotation(9).T + 1.5, 6)
    found = lg.find(placed, [6, 1, 1, 1, 1])
    assert (found.number, found.unique) == (44, (0, 1))
    coords = lg.unique_atoms(found, placed)
    assert np.abs(coords[0]).max() < 1e-12
    assert np.ptp(np.abs(coords[1])) < 1e-12 and abs(abs(coords[1][0]) - h) < 1e-5
    species, full = lg.expand("point", 44, [6, 1], coords)
    assert species == [6, 1, 1, 1, 1] and lg.proof(found, placed, [6, 1, 1, 1, 1])


def test_expand_merges_as_crystal_does():
    """S3 (rx_ runs): methane's hydrogen 5e-5 Å off its axis is still one atom per axis (5 atoms), 6e-5 Å
    off it is three (13 atoms)."""
    for name, atoms in (("rx_fine5", 5), ("rx_fine6", 13), ("rx_tol3", 5), ("rx_tol4", 13)):
        z, pos = crystal_atoms(name)
        assert len(pos) == atoms
    for delta, atoms in ((5e-5, 5), (6e-5, 13)):
        _s, full = lg.expand("point", 44, [6, 1], [[0, 0, 0], [0.629, 0.629, 0.629 + delta]])
        assert len(full) == atoms


# ----------------------------------------------------------------------------------- the 19 real structures
EXPECTED = json.loads((DATA / "expected.json").read_text())["structures"]


@pytest.mark.parametrize("name", sorted(k for k in EXPECTED if k.startswith("rm_")))
def test_molecule_deck_gives_crystals_atoms(name):
    row = EXPECTED[name]
    z, pos = np.array(row["numbers"]), np.array(row["positions"])
    found = lg.find(pos, z)
    assert found.number == row["group"] and no_move(found) and list(found.unique) == row["unique"]
    cz, cpos = crystal_atoms(name)                                          # S3
    assert len(cpos) == row["atoms_crystal_printed"] == len(pos)
    assert same_set(cpos, pos, cz, z, 1e-4)
    got_z, got = lg.expand("point", found.number, z[list(found.unique)], lg.unique_atoms(found, pos))
    assert same_set(got, cpos, got_z, cz, 1e-6)                              # the deck's records give CRYSTAL's atoms


@pytest.mark.parametrize("name,number,symbol,unique", [
    ("rc_snx", 4, "P 21 1 1", 2), ("rc_polyacetylene", 14, "P 1 2/m 1", 2),
    ("rc_polyethylene", 30, "P 21/m 2/m 2/a", 2), ("rc_screw3", 56, "P 31", 2)])
def test_chain_deck_gives_crystals_atoms(name, number, symbol, unique):
    row = EXPECTED[name]
    z, pos, a = np.array(row["numbers"]), np.array(row["positions"]), row["a"]
    found = lg.find(pos, z, pbc=(True, False, False), cell=a)
    assert (found.number, found.symbol, len(found.unique), found.proved) == (number, symbol, unique, True)
    cz, cpos = crystal_atoms(name)                                          # S3
    assert len(cpos) == len(pos) and same_set(cpos, lg.moved_positions(found, pos), cz, z, 1e-4, a)
    assert lg.proof(found, pos, z, period=a)


def test_polyacetylene_shift_along_x():
    """The suite's polyacetylene: its inversion center is 1.1845 / 2 Å along x from the cell origin."""
    row = EXPECTED["rc_polyacetylene"]
    found = lg.find(np.array(row["positions"]), row["numbers"], pbc=(True, False, False), cell=row["a"])
    assert abs(abs(found.offset[0]) - 0.59224) < 1e-4
    assert found.schoenflies == "C_2h" and found.order == 4


# --------------------------------------------------------------------------------------------- chains
def _helix(turns, per_cell, a=6.0):
    z, pos = [], []
    for k in range(per_cell):
        ang = 2 * math.pi * turns * k / per_cell
        for species, (rad, dx, dphi) in ((6, (1.1, 0.0, 0.0)), (1, (1.9, 0.35, 0.4))):
            z.append(species)
            pos.append([k * a / per_cell + dx, rad * math.cos(ang + dphi), rad * math.sin(ang + dphi)])
    return np.array(z), np.array(pos), a


def test_screw_axes_are_told_apart():
    """A right- and a left-handed threefold screw are rod groups 56 and 57 (P 31, P 32)."""
    z, pos, a = _helix(1, 3)
    right = lg.find(pos, z, pbc=(True, False, False), cell=a)
    left = lg.find(pos * np.array([1.0, 1.0, -1.0]), z, pbc=(True, False, False), cell=a)
    assert {right.number, left.number} == {56, 57} and right.order == left.order == 3
    cz, cpos = crystal_atoms("rr_56")
    assert lg.find(cpos, cz, pbc=(True, False, False), cell=A_CHAIN).number == 56


def test_fivefold_helix_has_no_row():
    z, pos, a = _helix(1, 5)
    found = lg.find(pos, z, pbc=(True, False, False), cell=a)
    assert (found.number, found.order, found.schoenflies) == (1, 5, "C_5")
    assert "no row of CRYSTAL's table of rod groups" in found.reason
    assert len(found.unique) == len(z) and no_move(found)


def test_a_doubled_cell_gets_no_rod_group():
    cz, cpos = crystal_atoms("rr_12")
    z = np.concatenate([cz, cz])
    pos = np.concatenate([cpos, cpos + np.array([A_CHAIN, 0.0, 0.0])])
    found = lg.find(pos, z, pbc=(True, False, False), cell=2 * A_CHAIN)
    assert found.number == 1 and "2 repeat units" in found.reason


def test_a_chain_along_another_axis_is_turned_onto_x():
    cz, cpos = crystal_atoms("rr_13")
    q = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])       # x -> z
    cell = np.diag([30.0, 30.0, A_CHAIN])
    found = lg.find(cpos @ q.T, cz, pbc=(False, False, True), cell=cell)
    assert found.number == 13 and not no_move(found)
    assert lg.proof(found, cpos @ q.T, cz, period=A_CHAIN)


def test_a_chain_without_symmetry_and_a_noisy_one():
    z = [6, 7, 8]
    pos = np.array([[0.1, 0.4, 0.2], [1.3, -0.5, 0.9], [2.2, 0.8, -0.6]])
    found = lg.find(pos, z, pbc=(True, False, False), cell=4.0)
    assert (found.number, found.symbol, found.reason) == (1, "P 1", "no symmetry at 1e-05 Å")
    cz, cpos = crystal_atoms("rr_14")
    noisy = cpos + np.random.default_rng(1).uniform(-2e-4, 2e-4, cpos.shape)
    loose = lg.find(noisy, cz, pbc=(True, False, False), cell=A_CHAIN)
    assert loose.number == 1 and loose.nearest[0] == "P 1 2/m 1" and 1e-5 < loose.nearest[1] <= 1e-3


def test_find_refuses_what_it_does_not_read():
    with pytest.raises(ValueError):
        lg.find(np.zeros((2, 3)), [1, 1], pbc=(True, True, False), cell=np.eye(3))
    with pytest.raises(ValueError):
        lg.find(np.zeros((2, 3)), [1])
    with pytest.raises(ValueError):
        lg.point_group_operations(48)
    with pytest.raises(ValueError):
        lg.rod_group_operations(0)


def test_pymatgen_agrees_where_installed():
    """A second opinion (pymatgen's PointGroupAnalyzer, inexact by design) on the hand-built classes."""
    pytest.importorskip("pymatgen")
    from pymatgen.core import Molecule
    from pymatgen.symmetry.analyzer import PointGroupAnalyzer
    for name in ("C_2v", "D_2d", "C_3v", "D_3h", "T_d", "O_h", "C_4h", "D_6h"):
        z, pos, _o = _molecule(CLASSES[name][0])
        theirs = PointGroupAnalyzer(Molecule([int(s) for s in z], pos), tolerance=0.01).sch_symbol
        assert theirs == name.replace("_", ""), name


def test_importing_the_module_needs_only_numpy():
    import subprocess
    import sys
    code = ("import sys; import mace.utils.lowdim_groups as m; "
            "assert 'spglib' not in sys.modules and 'ase' not in sys.modules; print(m.LOW_DIM_SYMMETRY_DEFAULT['MOLECULE'])")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         cwd=str(Path(__file__).parent.parent))
    assert out.returncode == 0 and out.stdout.strip() == "AUTO", out.stderr
