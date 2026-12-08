"""MAG-a row 3: operations and the symmetry of an ordering (MAG-SPEC §3.3, §3.6 "Operations")."""
import itertools
import math

import numpy as np

from mace.core.structure import Structure
from mace.magnetic import cells, orderings, sites, symmetry

A = 4.17


def fcc_rows(a=A):
    return [[0.0, a / 2, a / 2], [a / 2, 0.0, a / 2], [a / 2, a / 2, 0.0]]


def fill(rows, prim_rows, basis):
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


def nio(kind):
    p = np.asarray(fcc_rows())
    rows = {"primitive": p.tolist(),
            "conventional": [[A, 0, 0], [0, A, 0], [0, 0, A]],
            "rhombohedral": [(p[1] + p[2]).tolist(), (p[0] + p[2]).tolist(), (p[0] + p[1]).tolist()],
            "tetragonal": [[A / 2, A / 2, 0], [-A / 2, A / 2, 0], [0, 0, A]]}[kind]
    return fill(rows, p, [(28, [0, 0, 0]), (8, [A / 2, A / 2, A / 2])])


def spinel():
    """Fe3O4 primitive cell (origin choice 1, x = 0.3799): atoms 0-3 Fe on 16d, 4-5 Fe on 8a, then 8 O."""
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


def _of(st, signs, size=2.0, code=None):
    sizes = [size if s else 0.0 for s in signs]
    return symmetry.of(st, signs, sizes, code)


def _ni_signs(st, rule):
    return [rule(i, p) if z == 28 else 0 for i, (z, p) in enumerate(zip(st.numbers, st.positions))]


def test_rocksalt_ferromagnetic_is_fm3m():
    st = nio("primitive")
    got = _of(st, [1, 0])
    assert (got["number"], got["symbol"], got["operations"]) == (225, "Fm-3m", 48)


def test_the_two_2x_orderings():
    st = nio("tetragonal")
    ni = [i for i, z in enumerate(st.numbers) if z == 28]
    signs = [0] * st.n_sites
    signs[ni[0]], signs[ni[1]] = 1, -1
    assert (_of(st, signs)["number"], _of(st, signs)["operations"]) == (123, 16)
    st = nio("rhombohedral")
    ni = [i for i, z in enumerate(st.numbers) if z == 28]
    signs = [0] * st.n_sites
    signs[ni[0]], signs[ni[1]] = 1, -1
    assert (_of(st, signs)["number"], _of(st, signs)["operations"]) == (166, 12)


def test_cubic_three_up_one_down_is_pm3m():
    st = nio("conventional")
    ni = [i for i, z in enumerate(st.numbers) if z == 28]
    signs = [0] * st.n_sites
    for k, i in enumerate(ni):
        signs[i] = -1 if k == 3 else 1
    assert (_of(st, signs)["number"], _of(st, signs)["operations"]) == (221, 48)


def test_ferromagnetic_state_on_the_rhombohedral_cell_keeps_48_operations():
    """CM-02: never counted inside the searched cell."""
    st = nio("rhombohedral")
    res = orderings.search(st, order="all")
    fm = [o for o in res.orderings if o["id"] == "FM"][0]
    assert fm["operations"] == 48 and fm["symmetry"]["operations"] == 48 and fm["symmetry"]["number"] == 225
    par = cells.parent(st, sites.sites(st).marks(), 1e-5)
    h = cells.hnf(par.M)
    assert sum(1 for r in par.rotations if cells.rotate(r, h) == h) == 12


def test_spinel_ferromagnetic_and_neel():
    st = spinel()
    fe = [1 if i < 6 else 0 for i in range(st.n_sites)]
    got = _of(st, fe, 4.0)
    assert (got["number"], got["operations"]) == (227, 48)
    neel = [1, 1, 1, 1, -1, -1] + [0] * 8
    got = _of(st, neel, 4.0)
    assert (got["number"], got["operations"]) == (227, 48)


def test_without_moments_of_the_166_cell_is_fm3m():
    st = nio("rhombohedral")
    ni = [i for i, z in enumerate(st.numbers) if z == 28]
    mags = [0.0] * st.n_sites
    mags[ni[0]], mags[ni[1]] = 2.0, -2.0
    import dataclasses
    st = dataclasses.replace(st, magmoms=tuple(mags))
    assert symmetry.without_moments(st)["number"] == 225
    assert symmetry.parent_group(st)["number"] == 166
    assert symmetry.parent_group(st)["tolerance"] == 1e-5


def _per_atom(o):
    mags = o["structure"].magmoms
    return [0 if abs(m) < 1e-9 else (1 if m > 0 else -1) for m in mags], [abs(m) for m in mags]


def _all_a_and_b():
    out = []
    out += orderings.search(nio("primitive"), order="all", cell="4x").orderings
    for kind in ("conventional", "rhombohedral", "tetragonal"):
        out += orderings.search(nio(kind), order="all").orderings
    out += orderings.search(spinel(), order="all").orderings
    return out


def test_crystal_and_qe_typing_agree_on_every_ordering_of_a_and_b():
    entries = _all_a_and_b()
    assert len(entries) > 25
    for o in entries:
        signs, sizes = _per_atom(o)
        c = symmetry.of(o["structure"], signs, sizes, "crystal")
        q = symmetry.of(o["structure"], signs, sizes, "qe")
        n = symmetry.of(o["structure"], signs, sizes, None)
        assert (c["number"], c["operations"]) == (q["number"], q["operations"]) == (n["number"], n["operations"])


def test_crystal_and_qe_typing_differ_for_unlike_sizes_all_up():
    st = nio("conventional")
    ni = [i for i, z in enumerate(st.numbers) if z == 28]
    signs = [1 if z == 28 else 0 for z in st.numbers]
    sizes = [0.0] * st.n_sites
    for k, i in enumerate(ni):
        sizes[i] = 2.0 if k < 2 else 3.0
    c = symmetry.of(st, signs, sizes, "crystal")
    q = symmetry.of(st, signs, sizes, "qe")
    assert c["number"] == 225 and c["operations"] == 48
    assert q["number"] != 225 and q["operations"] < 48


def test_of_lower_compares_with_the_parent():
    st = nio("tetragonal")
    ni = [i for i, z in enumerate(st.numbers) if z == 28]
    signs = [0] * st.n_sites
    signs[ni[0]], signs[ni[1]] = 1, -1
    assert symmetry.of(st, signs, [2.0 if s else 0.0 for s in signs], parent=48)["lower"] is True
    assert symmetry.of(st, [1 if s else 0 for s in signs], [2.0 if s else 0.0 for s in signs],
                       parent=48)["lower"] is False


def test_operations_carry_images_and_shifts():
    st = nio("primitive")
    par = cells.parent(st, sites.sites(st).marks(), 1e-5)
    assert len(par.operations) == 48 and len(par.rotations) == 48
    lat = np.asarray(par.lattice)
    for op in par.operations:
        for i, f in enumerate(par.fractions):
            img = np.asarray(op.rotation) @ np.asarray(f) + np.asarray(op.translation)
            back = np.asarray(par.fractions[op.images[i]]) + np.asarray(op.shifts[i])
            assert np.linalg.norm((img - back) @ lat) < 1e-6


def test_a_slab_keeps_its_box():
    a = 6.867
    rows = np.asarray([[a, 0.0, 0.0], [-a / 2, a * math.sqrt(3) / 2, 0.0], [0.0, 0.0, 1.0]])
    fr = [(24, [1 / 3, 2 / 3, 0.0]), (24, [2 / 3, 1 / 3, 0.0])]
    for f in ([0.318, 0, 1.56], [0, 0.318, 1.56], [-0.318, -0.318, 1.56], [-0.318, 0, -1.56],
              [0, -0.318, -1.56], [0.318, 0.318, -1.56]):
        fr.append((53, f))
    nums, carts = [], []
    for z, f in fr:
        c = np.asarray([f[0] % 1.0, f[1] % 1.0, 0.0]) @ rows
        c[2] = f[2]
        nums.append(z)
        carts.append(c.tolist())
    st = Structure.from_cell(nums, carts, [rows[0].tolist(), rows[1].tolist(), None], pbc=(True, True, False))
    par = cells.parent(st, sites.sites(st).marks(), 1e-5)
    assert len(par.rotations) == 12
    for r in par.rotations:
        assert r[2] in ((0, 0, 1), (0, 0, -1)) and r[0][2] == 0 and r[1][2] == 0
    got = symmetry.of(st, [1, 1] + [0] * 6, [4.0, 4.0] + [0.0] * 6)
    assert (got["number"], got["symbol"], got["operations"]) == (None, None, 12)


def test_a_molecules_operations_keep_the_marks():
    st = Structure.from_cell([29, 29, 8, 8], [[0, 0, 1.3], [0, 0, -1.3], [1.4, 0, 0], [-1.4, 0, 0]], None,
                             pbc=(False, False, False))
    alike = symmetry.molecule_operations(st, [(29, 1.0), (29, 1.0), (8, 0.0), (8, 0.0)], 1e-5)
    unlike = symmetry.molecule_operations(st, [(29, 1.0), (29, 2.0), (8, 0.0), (8, 0.0)], 1e-5)
    assert len(unlike) * 2 == len(alike)
    assert all(op.rotation == ((1, 0, 0), (0, 1, 0), (0, 0, 1)) for op in alike)


def _cri3():
    a = 6.867
    rows = np.asarray([[a, 0.0, 0.0], [-a / 2, a * math.sqrt(3) / 2, 0.0], [0.0, 0.0, 1.0]])
    fr = [(24, [1 / 3, 2 / 3, 0.0]), (24, [2 / 3, 1 / 3, 0.0])]
    for f in ([0.318, 0, 1.56], [0, 0.318, 1.56], [-0.318, -0.318, 1.56], [-0.318, 0, -1.56],
              [0, -0.318, -1.56], [0.318, 0.318, -1.56]):
        fr.append((53, f))
    nums, carts = [], []
    for z, f in fr:
        c = np.asarray([f[0] % 1.0, f[1] % 1.0, 0.0]) @ rows
        c[2] = f[2]
        nums.append(z)
        carts.append(c.tolist())
    return Structure.from_cell(nums, carts, [rows[0].tolist(), rows[1].tolist(), None], pbc=(True, True, False))


def test_a_custom_slab_pattern_on_a_supercell_keeps_its_operations():
    """V1-MAG-a-4: below 3D the operations are counted on the pattern's own cell, not on the supercell given."""
    st = _cri3()
    for cell, supercell in (("this", None), ("supercell", [2, 2, 1]), ("supercell", [3, 1, 1])):
        res = orderings.search(st, order="custom", moments={1: 3, 2: -3}, cell=cell, supercell=supercell)
        (o,) = res.orderings
        assert (o["operations"], o["stab"]) == (6, 6), (cell, supercell)
