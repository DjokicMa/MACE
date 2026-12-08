"""The cell test of ``names_join.same_structure``: two reduced cells are one cell when the finite strain that
deforms one into the other, (FᵀF − I)/2, has no eigenvalue larger than ``STRAIN_TOL`` (2e-4) in absolute value;
the atoms are then matched within ``_DISTANCE_TOL`` (2e-3 Å) as before.

1. Two relaxations of one material join: the corpus's four diamond members against their chains (skipped without
   the corpus), and built cells in their place (1.14e-4 Å apart in a, strain 7.9e-5); a strain of 4e-4 is another
   structure.
2. One relative step gives one verdict in a 2.5 Å cell and in a 20 Å supercell, turned, with its atoms reordered
   and its cell vectors in another order.
3. Deliberate series stay apart from the bounds measured on these cells upward (diamond volume, one axis, the
   128-atom slab's area); the steps below a bound join, which is the price of joining two relaxations.
4. The atoms still decide: one atom moved 0.005 Å in a fixed cell is another structure; vacuum, a turned chain and
   a moved molecule are not.
"""
import math
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("spglib")

from mace.core.structure import Structure
from mace.database import names_join as J

CORPUS = Path(__file__).resolve().parent.parent / "test"


def S(numbers, positions, vectors):
    lat = [tuple(float(x) for x in v) for v in vectors] + [None] * (3 - len(vectors))
    return Structure.from_cell(list(numbers), [tuple(float(x) for x in p) for p in positions], lat,
                               pbc=tuple(v is not None for v in lat))


def parts(s):
    return (list(s.numbers), np.array(s.positions, float),
            np.array([v for v in s.lattice if v is not None], float).reshape(-1, 3))


def deformed(s, F):
    """``s`` carried by the deformation ``F``: every atom keeps its fractional position."""
    z, p, L = parts(s)
    return S(z, p @ np.asarray(F).T, L @ np.asarray(F).T)


def volume(s, v):
    """``s`` with its volume (a slab: its area; a chain: its length) larger by the fraction ``v``, the same in every
    periodic direction."""
    k = len(parts(s)[2])
    f = (1 + v) ** (1 / k)
    return deformed(s, np.diag([f] * k + [1.0] * (3 - k)))


def one_axis(s, e):
    return deformed(s, np.diag([1 + e, 1, 1]))


def strain(s, eps):
    """``s`` under the isotropic finite strain ``eps`` (every eigenvalue of (FᵀF − I)/2 is ``eps``)."""
    return deformed(s, np.eye(3) * math.sqrt(1 + 2 * eps))


def turned(s, seed=1):
    """``s`` turned (a slab or chain about z), moved, its atoms reordered and its cell vectors in another order (a
    cyclic one: the cell keeps its hand)."""
    r = np.random.default_rng(seed)
    z, p, L = parts(s)
    if len(L) == 3:
        q, _ = np.linalg.qr(r.normal(size=(3, 3)))
        if np.linalg.det(q) < 0:
            q[:, 0] *= -1
    else:
        t = r.uniform(0, 2 * math.pi)
        q = np.array([[math.cos(t), -math.sin(t), 0], [math.sin(t), math.cos(t), 0], [0, 0, 1]])
    order = r.permutation(len(z))
    return S([z[i] for i in order], p[order] @ q.T + r.normal(size=3), np.roll(L @ q.T, 1, axis=0))


def supercell(s, n, swap=None):
    """``s`` repeated ``n`` times along each periodic axis; ``swap`` (atomic number): the first atom replaced, so the
    supercell stays the primitive cell."""
    import itertools
    z, p, L = parts(s)
    zs, ps = [], []
    for idx in itertools.product(range(n), repeat=len(L)):
        zs += z
        ps += list(p + np.array(idx, float) @ L)
    if swap is not None:
        zs[0] = swap
    return S(zs, ps, L * n)


def moved(s, i, d, axis):
    z, p, L = parts(s)
    p = p.copy()
    p[i] += d * np.asarray(axis, float) / np.linalg.norm(axis)
    return S(z, p, L)


def diamond(a_prim=2.522):
    """Diamond's primitive cell (two atoms) with the cell vectors ``a_prim`` Å long."""
    ac = a_prim * math.sqrt(2)
    return S([6, 6], [(0, 0, 0), (ac / 4, ac / 4, ac / 4)],
             [ac / 2 * np.array(v) for v in ((0, 1, 1), (1, 0, 1), (1, 1, 0))])


AC = 3.567
DIAMOND = diamond(AC / math.sqrt(2))
DIAMOND_CONV = S([6] * 8, [AC * np.array(f) for f in ((0, 0, 0), (0, .5, .5), (.5, 0, .5), (.5, .5, 0),
                                                       (.25, .25, .25), (.25, .75, .75), (.75, .25, .75),
                                                       (.75, .75, .25))], np.eye(3) * AC)
#: 216 atoms, a = 10.7 Å, one Si
DIAMOND_216 = supercell(DIAMOND_CONV, 3, swap=14)


def layer(a, z1, z2):
    L = np.array([[a, 0, 0], [-a / 2, a * math.sqrt(3) / 2, 0]])
    return S([z1, z2], np.array([(1 / 3, 2 / 3), (2 / 3, 1 / 3)]) @ L, L)


HBN = layer(2.504, 5, 7)
#: hBN 8x8 with one C: 128 atoms, a = 20.0 Å
HBN_128 = supercell(HBN, 8, swap=6)
#: graphene 8x8 with one B: 128 atoms, a = 19.7 Å
GRAPHENE_128 = supercell(layer(2.46, 6, 6), 8, swap=5)
CHAIN = S([6, 6, 1, 1], [(0, 0, 0), (1.235, 0.7, 0), (0, -1.09, 0), (1.235, 1.79, 0)], [(2.47, 0, 0)])
BENZENE = S([6] * 6 + [1] * 6, [(r * math.cos(k * math.pi / 3), r * math.sin(k * math.pi / 3), 0)
                                for r in (1.39, 2.48) for k in range(6)], [])


def test_the_tolerance_is_a_strain_of_2e_4():
    assert J.STRAIN_TOL == 2e-4


# --- 1. two relaxations of one material -----------------------------------------------------------------------------

def test_two_cells_1_14e_4_angstrom_apart_in_a_are_one_structure():
    """The corpus's 1_dia pair: reduced cells 2.50656 and 2.50667 Å, the atoms on the same fractional positions
    (strain 4.5e-5)."""
    assert J.same_structure(diamond(2.50656), diamond(2.50656 + 1.14e-4)) is True


@pytest.mark.parametrize("eps,want", [(7.9e-5, True), (4e-4, False)])
def test_a_strain_of_7_9e_5_is_one_structure_and_4e_4_another(eps, want):
    """7.9e-5: the largest strain between two relaxations of one material in the corpus (2_dia2's pair)."""
    assert J.same_structure(DIAMOND, turned(strain(DIAMOND, eps))) is want


def _corpus(rel, kind):
    path = CORPUS / rel
    if kind == "final":
        return J._read(path, "final")
    deck = path.with_suffix(".d12")
    return J._start(deck if deck.is_file() else None, path, None)


@pytest.mark.skipif(not (CORPUS / "OPT" / "1_dia_opt_BULK_OPTGEOM.out").is_file(), reason="needs the corpus (test/)")
@pytest.mark.parametrize("member,chain", [
    (("OPT/1_dia_opt_BULK_OPTGEOM.out", "final"), ("OPT/1_dia_opt_rev1.out", "final")),
    (("OPT/2_dia2_opt_BULK_OPTGEOM.out", "final"), ("SP/2_dia2_opt_rev1_sp_B3LYP-D3-D3_optimized.out", "start")),
    (("OPT/3_dia3_opt_BULK_OPTGEOM.out", "final"), ("OPT/3_dia3_opt_rev1.out", "final")),
    (("FAILED_QA/1_dia_b3lyp_fermi_not_in_interval.out", "start"), ("OPT/1_dia_opt_rev1.out", "final")),
], ids=["1_dia second OPT", "2_dia2 second OPT", "3_dia3 second OPT", "1_dia B3LYP run"])
def test_the_corpus_s_second_diamond_relaxations_join_their_chains(member, chain):
    if chain[1] == "start":
        pytest.importorskip("ase")          # a CRYSTAL deck is read through ase
    a, b = _corpus(*member), _corpus(*chain)
    assert a is not None and b is not None
    assert J.same_structure(a, b) is True


# --- 2. the same verdict in any cell size and orientation -----------------------------------------------------------

@pytest.mark.parametrize("cell", ["small", "large"])
@pytest.mark.parametrize("orient", ["as built", "turned"])
@pytest.mark.parametrize("kind,step,want", [
    ("3D volume", 2e-4, True), ("3D volume", 1e-3, False),
    ("2D area", 2e-4, True), ("2D area", 5e-4, False),
])
def test_one_relative_step_gives_one_verdict_in_a_2_5_and_a_20_angstrom_cell(cell, orient, kind, step, want):
    """3D: diamond's two-atom cell (2.52 Å) and a 216-atom supercell with one Si (10.7 Å); 2D: hBN's two-atom cell
    (2.50 Å) and an 8x8 supercell with one C (20.0 Å)."""
    s = {("3D volume", "small"): DIAMOND, ("3D volume", "large"): DIAMOND_216,
         ("2D area", "small"): HBN, ("2D area", "large"): HBN_128}[kind, cell]
    t = volume(s, step)
    if orient == "turned":
        t = turned(t, seed=7)
    assert J.same_structure(s, t) is want


# --- 3. deliberate series: the bounds as measured ------------------------------------------------------------------

@pytest.mark.parametrize("step,want", [(1e-4, True), (2e-4, True), (5e-4, True), (5.9e-4, True),
                                       (6.1e-4, False), (1e-3, False), (2e-3, False)])
def test_a_diamond_volume_series_is_kept_apart_from_0_061_percent(step, want):
    """A volume step of 0.06 % is a strain of 2.0e-4: 0.059 % joins, 0.061 % does not."""
    assert J.same_structure(DIAMOND, turned(volume(DIAMOND, step), seed=2)) is want


@pytest.mark.parametrize("step,want", [(1e-4, True), (1.9998e-4, True), (2e-4, False), (5e-4, False),
                                       (1e-3, False), (2e-3, False)])
def test_a_one_axis_series_is_kept_apart_from_0_02_percent(step, want):
    """One axis longer by e is a strain of e + e²/2: 0.019998 % joins, 0.02 % (2.0002e-4) does not."""
    assert J.same_structure(DIAMOND, turned(one_axis(DIAMOND, step), seed=3)) is want


@pytest.mark.parametrize("step,want", [(1e-4, True), (2e-4, True), (3.9e-4, True), (4.1e-4, False),
                                       (5e-4, False), (1e-3, False), (2e-3, False)])
def test_the_128_atom_slab_s_area_series_is_kept_apart_from_0_04_percent(step, want):
    """An area step of 0.04 % is a strain of 2.0e-4 on both periodic axes: 0.039 % joins, 0.041 % does not."""
    assert J.same_structure(GRAPHENE_128, turned(volume(GRAPHENE_128, step), seed=4)) is want


# --- 4. the atoms still decide --------------------------------------------------------------------------------------

@pytest.mark.parametrize("d,want", [(0.001, True), (0.005, False)])
def test_one_atom_moved_in_a_fixed_cell(d, want):
    assert J.same_structure(DIAMOND_CONV, turned(moved(DIAMOND_CONV, 4, d, (1, 1, 1)), seed=5)) is want


def test_vacuum_a_turned_chain_and_a_moved_molecule_are_the_same():
    def as_3d(s, c):
        z, p, L = parts(s)
        return S(z, p + (0, 0, c / 2), np.vstack([L, (0, 0, c)]))
    graphene = layer(2.46, 6, 6)
    assert J.same_structure(as_3d(graphene, 15.0), as_3d(graphene, 30.0)) is True
    assert J.same_structure(HBN, as_3d(HBN, 25.0)) is True
    for deg in (37, 90):
        t = math.radians(deg)
        R = np.array([[1, 0, 0], [0, math.cos(t), -math.sin(t)], [0, math.sin(t), math.cos(t)]])
        z, p, L = parts(CHAIN)
        assert J.same_structure(CHAIN, S(z, p @ R.T + (0.3, -1.1, 2.0), L @ R.T)) is True
    assert J.same_structure(BENZENE, turned(BENZENE, seed=6)) is True
