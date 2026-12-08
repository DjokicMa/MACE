"""MAG-a row 4: orderings (MAG-SPEC §3.3 to §3.6), against the worked results of §3.8.

Every expected value is read from ``tests/data/mag_golden/enumeration.json``, written by hand from the SPEC before
the code was compared with it. The structures are those of ``briefs/MAG/expected/magenum.py``.
"""
import itertools
import json
import math
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from mace.core.structure import Structure
from mace.magnetic import cells, orderings, sites, symmetry

GOLDEN = json.loads((Path(__file__).parent / "data" / "mag_golden" / "enumeration.json").read_text(encoding="utf-8"))
CLASSES = ("ferromagnetic", "antiferromagnetic", "ferrimagnetic")
A = 4.17


# --- the structures -------------------------------------------------------------------------------------------

def fcc_rows(a=A):
    return [[0.0, a / 2, a / 2], [a / 2, 0.0, a / 2], [a / 2, a / 2, 0.0]]


def fill(rows, prim_rows, basis):
    """Every atom of the crystal (primitive rows + basis of (Z, Cartesian)) inside the cell ``rows``."""
    rows = np.asarray(rows, float)
    prim = np.asarray(prim_rows, float)
    inv = np.linalg.inv(rows)
    seen, nums, carts = set(), [], []
    for z, b in basis:
        for n in itertools.product(range(-6, 7), repeat=3):
            p = np.asarray(n, float) @ prim + np.asarray(b, float)
            f = p @ inv
            if np.all(f > -1e-9) and np.all(f < 1 - 1e-9):
                key = tuple(np.round(f, 6))
                if key not in seen:
                    seen.add(key)
                    nums.append(z)
                    carts.append(p.tolist())
    return Structure.from_cell(nums, carts, rows.tolist(), pbc=(True, True, True))


def nio(kind, metal=28):
    p = np.asarray(fcc_rows())
    rows = {"primitive": p.tolist(),
            "conventional": [[A, 0, 0], [0, A, 0], [0, 0, A]],
            "conventional_doubled_c": [[A, 0, 0], [0, A, 0], [0, 0, 2 * A]],
            "conventional_1x2x2": [[A, 0, 0], [0, 2 * A, 0], [0, 0, 2 * A]],
            "conventional_1x1x5": [[A, 0, 0], [0, A, 0], [0, 0, 5 * A]],
            "rhombohedral": [(p[1] + p[2]).tolist(), (p[0] + p[2]).tolist(), (p[0] + p[1]).tolist()],
            "tetragonal": [[A / 2, A / 2, 0], [-A / 2, A / 2, 0], [0, 0, A]],
            "primitive_2x2x2": (2 * p).tolist(),
            "primitive_2x2x4": [(2 * p[0]).tolist(), (2 * p[1]).tolist(), (4 * p[2]).tolist()]}[kind]
    return fill(rows, p, [(metal, [0, 0, 0]), (8, [A / 2, A / 2, A / 2])])


def spinel():
    """Fe3O4 primitive cell (origin choice 1, x = 0.3799): atoms 1-4 Fe on 16d, 5-6 Fe on 8a, then 8 O."""
    a = 8.397
    prim = np.asarray(fcc_rows(a))
    x = 0.3799
    b_sites = [[.625, .625, .625], [.625, .875, .875], [.875, .625, .875], [.875, .875, .625]]
    a_sites = [[0, 0, 0], [.25, .25, .25]]
    o_sites = [[x, x, x], [x, -x, -x], [-x, x, -x], [-x, -x, x], [.25 - x, .25 - x, .25 - x],
               [.25 - x, .25 + x, .25 + x], [.25 + x, .25 - x, .25 + x], [.25 + x, .25 + x, .25 - x]]
    nums, carts = [], []
    for z, group in ((26, b_sites), (26, a_sites), (8, o_sites)):
        for c in group:
            f = (np.asarray(c, float) * a) @ np.linalg.inv(prim)
            f = f - np.floor(f + 1e-9)
            nums.append(z)
            carts.append((f @ prim).tolist())
    return Structure.from_cell(nums, carts, prim.tolist(), pbc=(True, True, True))


def cri3(nx=1, ny=1):
    a = 6.867
    rows = np.asarray([[a, 0.0, 0.0], [-a / 2, a * math.sqrt(3) / 2, 0.0], [0.0, 0.0, 1.0]])
    fr = [(24, [1 / 3, 2 / 3, 0.0]), (24, [2 / 3, 1 / 3, 0.0])]
    for f in ([0.318, 0, 1.56], [0, 0.318, 1.56], [-0.318, -0.318, 1.56], [-0.318, 0, -1.56],
              [0, -0.318, -1.56], [0.318, 0.318, -1.56]):
        fr.append((53, f))
    nums, carts = [], []
    for i, j in itertools.product(range(nx), range(ny)):
        for z, f in fr:
            c = np.asarray([f[0] % 1.0 + i, f[1] % 1.0 + j, 0.0]) @ rows
            c[2] = f[2]
            nums.append(z)
            carts.append(c.tolist())
    return Structure.from_cell(nums, carts, [(nx * rows[0]).tolist(), (ny * rows[1]).tolist(), None],
                               pbc=(True, True, False))


def chain():
    return Structure.from_cell([28, 8], [[0, 0, 0], [2.0, 0, 0]], [[4.0, 0, 0], None, None],
                               pbc=(True, False, False))


def dimer(first=29, second=29):
    return Structure.from_cell([first, second, 8, 8], [[0, 0, 1.3], [0, 0, -1.3], [1.4, 0, 0], [-1.4, 0, 0]],
                               None, pbc=(False, False, False))


# --- helpers ----------------------------------------------------------------------------------------------------

def counts(res):
    return [res.counts.get(k, 0) for k in CLASSES]


def groups(entries):
    return [[o["symmetry"]["number"], o["operations"]] for o in entries]


def of_class(res, cls, multiple=None):
    return [o for o in res.orderings if o["cls"] == cls and (multiple is None or o["multiple"] == multiple)]


def same_up_to_ties(got, want):
    """Equal as lists of [number, operations] except that entries with equal operations may come in either order:
    the operations sequence must be equal and the multisets equal."""
    assert [g[1] for g in got] == [w[1] for w in want], (got, want)
    assert sorted(map(tuple, got)) == sorted(map(tuple, want)), (got, want)


@pytest.fixture(scope="module")
def sweep4():
    return orderings.search(nio("primitive"), order="all", cell="4x")


@pytest.fixture(scope="module")
def sweep2():
    return orderings.search(nio("primitive"), order="all", cell="2x")


def _parent(st, moments=None):
    return cells.parent(st, sites.sites(st, moments).marks(), 1e-5)


# --- A: rocksalt sweep -----------------------------------------------------------------------------------------

def test_a_sweep_shapes(sweep4):
    exp = GOLDEN["A_sweep"]
    assert sweep4.search["shapes"] == exp["shapes"]
    assert {str(k): len(cells.hermite_forms(k)) for k in (1, 2, 3, 4)} == exp["hermite_forms"]
    assert sweep4.search["multiples"] == [1, 2, 3, 4] and sweep4.search["skipped"] == []


def test_a_sweep_per_multiple(sweep4):
    exp = GOLDEN["A_sweep"]
    for mult, per in exp["per_multiple"].items():
        for cls in CLASSES:
            got = groups(of_class(sweep4, cls, int(mult)))
            same_up_to_ties(got, per.get(cls, []))
    for mult, per in exp["up_down"].items():
        for cls, (up, down) in per.items():
            assert all((o["up"], o["down"]) == (up, down) for o in of_class(sweep4, cls, int(mult)))
    for mult, comp in exp["compensated"].items():
        assert [o["compensated"] for o in of_class(sweep4, "antiferromagnetic", int(mult))] == comp


def test_a_sweep_totals_and_ids(sweep2, sweep4):
    exp = GOLDEN["A_sweep"]
    assert counts(sweep2) == exp["totals"]["2x"]
    assert counts(sweep4) == exp["totals"]["4x"]
    afm = orderings.search(nio("primitive"), order="antiferromagnetic", cell="2x")
    assert {o["id"]: o["symmetry"]["number"] for o in afm.orderings} == exp["ids_2x"]
    for cls in CLASSES:
        short = [o["key"] for o in of_class(sweep2, cls)]
        assert [o["key"] for o in of_class(sweep4, cls)][:len(short)] == short


def test_a_mno_has_the_same_counts(sweep4):
    mno = orderings.search(nio("primitive", metal=25), order="all", cell="4x")
    assert counts(mno) == counts(sweep4)
    assert [o["fingerprint"] for o in mno.orderings] != [] and groups(mno.orderings) == groups(sweep4.orderings)


# --- A: fixed cells ------------------------------------------------------------------------------------------

@pytest.mark.parametrize("kind", ["primitive", "conventional", "rhombohedral", "tetragonal", "primitive_2x2x2",
                                  "conventional_doubled_c"])
def test_a_fixed_counts(kind):
    exp = GOLDEN["A_fixed"][kind]
    res = orderings.search(nio(kind), order="all")
    assert counts(res) == exp["counts"]
    for cls, want in exp.get("groups", {}).items():
        got = groups(of_class(res, cls))
        if kind == "primitive_2x2x2":
            assert sorted(map(tuple, got)) == sorted(map(tuple, want)), (cls, got)
        else:
            same_up_to_ties(got, want)


def test_a_primitive_blocks_antiferromagnetic():
    res = orderings.search(nio("primitive"), order="antiferromagnetic")
    assert res.orderings == []
    assert [b["reason"] for b in res.blocked] == [GOLDEN["A_fixed"]["primitive"]["blocked"]]
    assert res.blocked[0]["element"] == "Ni"


def test_a_conventional_cell():
    exp = GOLDEN["A_fixed"]["conventional"]
    res = orderings.search(nio("conventional"), order="antiferromagnetic")
    assert res.more_at_2x == exp["more_at_2x"]
    fim = orderings.search(nio("conventional"), order="ferrimagnetic").orderings
    assert [(o["up"], o["down"]) for o in fim] == [tuple(exp["ferrimagnetic_up_down"])]
    assert round(abs(np.linalg.det(np.asarray(_parent(nio("conventional")).M, float)))) == exp["M_det"]
    assert round(abs(np.linalg.det(np.asarray(_parent(nio("conventional_doubled_c")).M, float)))) == \
        exp["doubled_c_M_det"]


def test_a_rhombohedral_cell():
    exp = GOLDEN["A_fixed"]["rhombohedral"]
    res = orderings.search(nio("rhombohedral"), order="antiferromagnetic")
    assert [o["id"] for o in res.orderings] == [exp["afm_id"]]
    assert res.orderings[0]["symmetry"]["number"] == 166
    fm = orderings.search(nio("rhombohedral"), order="ferromagnetic").orderings[0]
    assert fm["operations"] == 48


def test_a_primitive_2x2x2_splits():
    exp = GOLDEN["A_fixed"]["primitive_2x2x2"]
    res = orderings.search(nio("primitive_2x2x2"), order="all")
    got = {}
    for o in of_class(res, "ferrimagnetic"):          # the SPEC counts up and down in the 8-site cell searched
        k = 8 // o["multiple"]
        got[str(o["symmetry"]["number"])] = [o["up"] * k, o["down"] * k]
    assert got == exp["ferrimagnetic_up_down"]


def test_a_doubled_conventional_cell_merges_one_duplicate():
    """CM-01: the first pass alone leaves 8 antiferromagnetic survivors, two of them the same ordering."""
    exp = GOLDEN["A_fixed"]["conventional_doubled_c"]
    st = nio("conventional_doubled_c")
    par = _parent(st)
    first = orderings.first_pass_canons(par, cells.hnf(par.M))
    afm = [c for c in first if orderings.classify(par, c)[0] == "antiferromagnetic"]
    assert len(afm) == exp["first_pass_antiferromagnetic"]
    keys = Counter(c.key for c in afm)
    assert sum(1 for v in keys.values() if v == 2) == exp["first_pass_same_key_pairs"]
    assert all(v <= 2 for v in keys.values())
    listed = orderings.enumerate_cell(par, cells.hnf(par.M), sweep=False)
    assert len([c for c in listed if orderings.classify(par, c)[0] == "antiferromagnetic"]) == exp["counts"][1]


# --- B: spinel -----------------------------------------------------------------------------------------------

def test_b_spinel_all_at_4():
    exp = GOLDEN["B"]["all_4"]
    res = orderings.search(spinel(), order="all")
    assert counts(res) == exp["counts"]
    for cls in CLASSES:
        same_up_to_ties(groups(of_class(res, cls)), exp["groups"][cls])
    assert [o["compensated"] for o in of_class(res, "antiferromagnetic")] == exp["compensated"]
    neel = [o for o in res.orderings if o["id"] == exp["neel"]["id"]][0]
    assert [neel["symmetry"]["number"], neel["operations"]] == exp["neel"]["group"]
    assert abs(neel["net_mub"]) == exp["neel"]["net_mub"]
    assert (neel["up"], neel["down"]) in ((4, 2), (2, 4))


def test_b_spinel_unlike_moments():
    moments = {1: 4.5, 2: 4.5, 3: 4.5, 4: 4.5, 5: 5.0, 6: 5.0}
    res = orderings.search(spinel(), order="all", moments=moments)
    assert counts(res) == GOLDEN["B"]["8a_5_16d_4.5"]["counts"]


# --- C: CrI3 monolayer ---------------------------------------------------------------------------------------

def _boxed_group(o):
    rows, frac, _ = cells.boxed(o["structure"])
    signs = [0 if abs(m) < 1e-9 else (1 if m > 0 else -1) for m in o["structure"].magmoms]
    types = symmetry._typed(o["structure"].numbers, signs, [abs(m) for m in o["structure"].magmoms], None)
    return int(symmetry._dataset(rows, frac, types, 1e-5).number)


def test_c_cri3_this_cell():
    exp = GOLDEN["C"]["this"]
    res = orderings.search(cri3(), order="all")
    assert counts(res) == exp["counts"]
    for cls, ops in exp["operations"].items():
        assert [o["operations"] for o in of_class(res, cls)] == ops
        assert [_boxed_group(o) for o in of_class(res, cls)] == exp["boxed_groups"][cls]
        assert all(o["symmetry"]["number"] is None for o in of_class(res, cls))
    assert [o["compensated"] for o in of_class(res, "antiferromagnetic")] == exp["compensated"]


def test_c_cri3_sweep_and_2x2():
    exp = GOLDEN["C"]["sweep_2x"]
    res = orderings.search(cri3(), order="all", cell="2x")
    assert counts(res) == exp["counts"]
    for cls, ops in exp["added_at_2"].items():
        assert [o["operations"] for o in of_class(res, cls, 2)] == ops
        assert sorted(_boxed_group(o) for o in of_class(res, cls, 2)) == sorted(exp["boxed_groups_added_at_2"][cls])
    res = orderings.search(cri3(2, 2), order="all")
    assert counts(res) == GOLDEN["C"]["fixed_2x2"]["counts"]


# --- D: two centers, a chain ---------------------------------------------------------------------------------

def test_d_symmetric_dimer():
    exp = GOLDEN["D"]["symmetric_dimer"]
    res = orderings.search(dimer(), order="all")
    assert counts(res) == exp["counts"]
    afm = of_class(res, "antiferromagnetic")
    assert [o["compensated"] for o in afm] == exp["compensated"]
    fm = of_class(res, "ferromagnetic")[0]
    assert afm[0]["operations"] / fm["operations"] == exp["afm_operations_fraction"]


def test_d_unlike_centers():
    res = orderings.search(dimer(26, 29), order="all", moments={"Fe": 2, "Cu": 2})
    assert counts(res) == GOLDEN["D"]["unlike_equal"]["counts"]
    assert [o["compensated"] for o in of_class(res, "antiferromagnetic")] == GOLDEN["D"]["unlike_equal"][
        "compensated"]
    res = orderings.search(dimer(26, 29), order="all")
    assert counts(res) == GOLDEN["D"]["unlike_unequal"]["counts"]


def test_d_chain():
    res = orderings.search(chain(), order="antiferromagnetic")
    assert [b["reason"] for b in res.blocked] == [GOLDEN["D"]["chain_this"]["blocked"]]
    assert counts(res) == GOLDEN["D"]["chain_this"]["counts"]
    res = orderings.search(chain(), order="all", cell="2x")
    assert counts(res) == GOLDEN["D"]["chain_2x"]["counts"]


# --- counts --------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("kind", ["primitive_2x2x2", "conventional_doubled_c", "primitive_2x2x4",
                                  "conventional_1x2x2"])
def test_burnside_counts(kind):
    par = _parent(nio(kind))
    assert orderings.count(par, cells.hnf(par.M)) == GOLDEN["burnside"][kind]


def test_count_equals_the_listed_orderings_of_every_sweep_cell():
    par = _parent(nio("primitive"))
    for k in (1, 2, 3, 4):
        for h in cells.shapes(par, k):
            assert orderings.count(par, h) == len(orderings.enumerate_cell(par, h, sweep=False)), h
    par = _parent(cri3())
    for k in (1, 2):
        for h in cells.shapes(par, k):
            assert orderings.count(par, h) == len(orderings.enumerate_cell(par, h, sweep=False)), h


@pytest.mark.parametrize("kind,expected", [("primitive", None), ("conventional", None), ("rhombohedral", None),
                                           ("tetragonal", None), ("primitive_2x2x2", None),
                                           ("conventional_doubled_c", (18, 17))])
def test_count_equals_the_listed_orderings_of_the_fixed_cells(kind, expected):
    par = _parent(nio(kind))
    h = cells.hnf(par.M)
    n, listed = orderings.count(par, h), len(orderings.enumerate_cell(par, h, sweep=False))
    if expected is None:
        assert n == listed
    else:
        assert (n, listed) == expected


def test_stab_equals_the_operations_of_every_listed_ordering(sweep4):
    entries = list(sweep4.orderings)
    for kind in ("conventional", "rhombohedral", "tetragonal", "primitive_2x2x2", "conventional_doubled_c"):
        entries += orderings.search(nio(kind), order="all").orderings
    entries += orderings.search(spinel(), order="all").orderings
    entries += orderings.search(cri3(), order="all", cell="2x").orderings
    entries += orderings.search(cri3(2, 2), order="all").orderings
    bad = [(o["id"], o["stab"], o["operations"]) for o in entries if o["stab"] != o["operations"]]
    assert bad == []


# --- determinism ------------------------------------------------------------------------------------------------

def _shuffled(st, shift):
    order = list(range(st.n_sites))[::-1]
    order = order[1::2] + order[0::2]
    pos = [tuple(float(x) for x in np.asarray(st.positions[i]) + np.asarray(shift)) for i in order]
    return Structure.from_cell([st.numbers[i] for i in order], pos, [list(v) for v in st.lattice],
                               pbc=(True, True, True))


@pytest.mark.parametrize("build,cell", [(lambda: nio("primitive_2x2x2"), "this"), (lambda: nio("primitive"), "4x"),
                                        (spinel, "this")])
def test_atom_order_and_origin_do_not_change_the_list(build, cell):
    st = build()
    a = orderings.search(st, order="all", cell=cell)
    b = orderings.search(_shuffled(st, (0.37, -0.81, 1.13)), order="all", cell=cell)
    assert a.counts == b.counts
    assert [(o["cls"], o["multiple"], o["operations"]) for o in a.orderings] == \
        [(o["cls"], o["multiple"], o["operations"]) for o in b.orderings]
    assert Counter(o["fingerprint"] for o in a.orderings) == Counter(o["fingerprint"] for o in b.orderings)
    assert sorted(o["key"] for o in a.orderings) == sorted(o["key"] for o in b.orderings)
    # an id may differ only between entries tied on every sort key but K
    for x, y in zip(a.orderings, b.orderings):
        if x["key"] != y["key"]:
            assert (x["cls"], x["multiple"], x["operations"], x["down"], x["fractions"]) == \
                (y["cls"], y["multiple"], y["operations"], y["down"], y["fractions"])


def test_keys_agree_across_cells_of_one_crystal(sweep2):
    keys = {o["fingerprint"]: o["key"] for o in sweep2.orderings}
    for kind in ("conventional", "rhombohedral", "tetragonal", "primitive_2x2x2", "conventional_doubled_c"):
        for o in orderings.search(nio(kind), order="all").orderings:
            if o["fingerprint"] in keys:
                assert o["key"] == keys[o["fingerprint"]], (kind, o["id"])


# --- caps ------------------------------------------------------------------------------------------------------

def test_cap_too_many_sites():
    res = orderings.search(nio("conventional_1x1x5"), order="antiferromagnetic")
    assert res.orderings == [] and [c["reason"] for c in res.capped] == ["too_many_sites"]
    par = _parent(nio("conventional_1x1x5"))
    assert res.capped[0]["sites"] == 20 and res.capped[0]["count"] == orderings.count(par, cells.hnf(par.M))
    assert res.capped[0]["count"] > 1000


def test_cap_sweep_cut():
    res = orderings.search(spinel(), order="antiferromagnetic", cell="4x")
    cut = [c for c in res.capped if c["reason"] == "sweep_cut"]
    assert cut and cut[0]["searched"] == 2 and cut[0]["skipped"] == [3, 4]
    assert res.search["multiples"] == [1, 2]


def test_cap_list_cut_and_times():
    t0 = time.perf_counter()
    res = orderings.search(nio("conventional_1x2x2"), order="all")
    wall = time.perf_counter() - t0
    cut = [c for c in res.capped if c["reason"] == "list_cut"]
    assert cut
    for c in cut:
        assert c["count"] == res.counts[c["class"]] and c["count"] > orderings.MAX_LISTED
        assert len(of_class(res, c["class"])) == orderings.MAX_LISTED
    assert sum(res.counts.values()) <= GOLDEN["burnside"]["conventional_1x2x2"]
    print("16-site conventional 1x2x2: tuples %.3f s, K %.3f s, spglib %.3f s (%d listed), wall %.3f s"
          % (res.times["tuples"], res.times["canonical"], res.times["spglib"], len(res.orderings), wall))


# --- find -------------------------------------------------------------------------------------------------------

def test_find_names_the_pattern():
    exp = GOLDEN["find"]
    st = nio("conventional")
    layers = [(1.0 if p[2] < A / 4 else -1.0) * 2.0 if z == 28 else 0.0 for z, p in zip(st.numbers, st.positions)]
    assert list(orderings.find(st, layers)) == exp["conventional_001_layers"]
    st = nio("rhombohedral")
    ni = [i for i, z in enumerate(st.numbers) if z == 28]
    pattern = [0.0] * st.n_sites
    pattern[ni[0]], pattern[ni[1]] = 2.0, -2.0
    assert list(orderings.find(st, pattern)) == exp["rhombohedral_type_II"]
    st = nio("conventional")
    assert list(orderings.find(st, [2.0 if z == 28 else 0.0 for z in st.numbers])) == exp["all_up"]


def test_custom_is_one_ordering_on_the_opened_cell():
    st = nio("conventional")
    ni = [i for i, z in enumerate(st.numbers) if z == 28]
    moments = {ni[0] + 1: -2.0, ni[1] + 1: -2.0, ni[2] + 1: 2.0, ni[3] + 1: 2.0}
    res = orderings.search(st, order="custom", moments=moments)
    (o,) = res.orderings
    assert o["id"] == "CUSTOM" and o["flipped"] is True and o["cls"] == "antiferromagnetic"
    assert o["structure"].n_sites == st.n_sites
    assert o["structure"].magmoms[ni[0]] > 0


# --- time --------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("kind", ["primitive_2x2x2", "conventional_doubled_c"])
def test_time(kind):
    st = nio(kind)
    t0 = time.perf_counter()
    res = orderings.search(st, order="all")
    wall = time.perf_counter() - t0
    print("%s: wall %.3f s, tuples %.3f s, K %.3f s, spglib %.3f s"
          % (kind, wall, res.times["tuples"], res.times["canonical"], res.times["spglib"]))
    assert wall < 2.0


# --- speed at the caps (V1-MAG-a-1) -----------------------------------------------------------------------------

def _p1(n):
    """A P1 cell with ``n`` Fe and one O (the verifier's case: seed 5)."""
    rng = np.random.default_rng(5)
    rows = np.asarray([[9.1, 0, 0], [1.7, 8.3, 0], [1.1, 2.3, 10.4]])
    frac = rng.uniform(0, 1, (n, 3))
    return Structure.from_cell([26] * n + [8], (np.vstack([frac, [[0.5, 0.5, 0.5]]]) @ rows).tolist(), rows.tolist(),
                               pbc=(True, True, True))


def _repeat_c(k):
    """NiO, the primitive cell repeated k times along its third vector."""
    prim = np.asarray(fcc_rows())
    nums, carts = [], []
    for z, f in ((28, [0, 0, 0]), (8, [0.5, 0.5, 0.5])):
        for t in range(k):
            nums.append(z)
            carts.append(((np.asarray(f) + [0, 0, t]) @ prim).tolist())
    rows = prim.copy()
    rows[2] *= k
    return Structure.from_cell(nums, carts, rows.tolist(), pbc=(True, True, True))


def _slab_like():
    """NiO in the 1x1x17 primitive cell, filled only from translations -8 to 8: 9 Ni (8 layers missing), a cell
    whose standardized primitive basis has three 41 Å vectors."""
    prim = np.asarray(fcc_rows())
    rows = np.asarray([[1, 0, 0], [0, 1, 0], [0, 0, 17]], float) @ prim
    inv = np.linalg.inv(rows)
    seen, nums, carts = set(), [], []
    for z, b in ((28, [0, 0, 0]), (8, [A / 2, A / 2, A / 2])):
        for n in itertools.product(range(-8, 9), repeat=3):
            p = np.asarray(n, float) @ prim + np.asarray(b, float)
            f = p @ inv
            if np.all(f > -1e-9) and np.all(f < 1 - 1e-9):
                key = tuple(np.round(f, 6))
                if key not in seen:
                    seen.add(key)
                    nums.append(z)
                    carts.append(p.tolist())
    return Structure.from_cell(nums, carts, rows.tolist(), pbc=(True, True, True))


@pytest.mark.parametrize("name,build,limit", [
    ("16-site conventional 1x2x2", lambda: nio("conventional_1x2x2"), 2.5),
    ("16-site primitive 1x1x16", lambda: _repeat_c(16), 4.0),     # 401 listed: spglib alone takes about 1.5 s
    ("P1 with 12 Fe", lambda: _p1(12), 3.0),
    ("slab-like 9 Ni", _slab_like, 2.0),
])
def test_time_at_the_caps(name, build, limit):
    st = build()
    t0 = time.perf_counter()
    res = orderings.search(st, order="all")
    wall = time.perf_counter() - t0
    print("%s: wall %.3f s, tuples %.3f s, K %.3f s, spglib %.3f s, %d listed"
          % (name, wall, res.times.get("tuples", 0), res.times.get("canonical", 0), res.times.get("spglib", 0),
             len(res.orderings)))
    assert res.orderings and wall < limit


def test_sort_key_three_counts_the_minority_sign():
    """V1-MAG-a-5: key (3) is the count of the minority sign, so an ordering written 7 up 9 down sorts as the
    same split as one written 9 up 7 down (the written signs keep their leading +)."""
    res = orderings.search(nio("conventional_1x2x2"), order="all")
    fim = of_class(res, "ferrimagnetic")
    assert any(o["up"] < o["down"] for o in fim)
    for x, y in zip(fim, fim[1:]):
        kx = (x["multiple"], x["operations"], min(x["up"], x["down"]))
        ky = (y["multiple"], y["operations"], min(y["up"], y["down"]))
        if kx[:2] == ky[:2]:
            assert kx[2] >= ky[2], (x["id"], y["id"])
        if kx == ky:                     # one split: then key (4), the antiparallel fractions, descending
            assert [-round(v, 4) for v in x["fractions"]] <= [-round(v, 4) for v in y["fractions"]], (x["id"], y["id"])


# --- the pins the verifier's mutations named (V1-MAG-a-6) -----------------------------------------------------

def test_cap_constants():
    assert (orderings.MAX_SITES, orderings.MAX_LISTED, orderings.MAX_WRITE) == (16, 200, 24)
    res = orderings.search(nio("conventional_1x2x2"), order="ferrimagnetic")
    assert len(res.orderings) == 200
    assert [c["reason"] for c in res.capped] == ["list_cut"] and res.capped[0]["listed"] == 200


def _feco(fe, co):
    a = 2.86
    st = Structure.from_cell([26, 27], [[0, 0, 0], [a / 2, a / 2, a / 2]], [[a, 0, 0], [0, a, 0], [0, 0, a]],
                             pbc=(True, True, True))
    return orderings.search(st, order="all", moments={"Fe": fe, "Co": co})


def test_the_zero_net_threshold_is_a_hundredth_of_a_mub():
    res = _feco(3.00, 2.99)
    assert counts(res) == [1, 0, 1] and abs(of_class(res, "ferrimagnetic")[0]["net_mub"]) == 0.01
    res = _feco(3.00, 3.00)
    assert counts(res) == [1, 1, 0] and of_class(res, "antiferromagnetic")[0]["compensated"] == "start"


def test_reported_tie_order_and_multiples(sweep4):
    rep = GOLDEN["reported"]["A_sweep_4x_order_of_tied_entries"]
    for cls, order in rep.items():
        tied = [[o["symmetry"]["number"], o["operations"]] for o in of_class(sweep4, cls, 4)
                if o["operations"] == order[0][1]]
        assert tied == order
    want = GOLDEN["A_fixed"]["primitive_2x2x2"]["multiples_derived_in_spec"]
    res = orderings.search(nio("primitive_2x2x2"), order="all")
    for cls, per in want.items():
        assert {str(o["symmetry"]["number"]): o["multiple"] for o in of_class(res, cls)} == per
