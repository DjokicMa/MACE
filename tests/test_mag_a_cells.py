"""MAG-a row 2: the parent and the cells (MAG-SPEC §3.2)."""
import itertools
import math

import numpy as np
import pytest

from mace.core.structure import Structure
from mace.magnetic import cells, sites

A = 4.17


def fcc_rows(a=A):
    return [[0.0, a / 2, a / 2], [a / 2, 0.0, a / 2], [a / 2, a / 2, 0.0]]


def fill(rows, prim_rows, basis, magmoms=None):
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


def nio(rows):
    return fill(rows, fcc_rows(), [(28, [0, 0, 0]), (8, [A / 2, A / 2, A / 2])])


def conventional(c=1):
    return nio([[A, 0, 0], [0, A, 0], [0, 0, c * A]])


def cri3():
    a = 6.867
    rows = np.asarray([[a, 0.0, 0.0], [-a / 2, a * math.sqrt(3) / 2, 0.0], [0.0, 0.0, 1.0]])
    fr = [(24, [1 / 3, 2 / 3, 0.0]), (24, [2 / 3, 1 / 3, 0.0])]
    for f in ([0.318, 0, 1.56], [0, 0.318, 1.56], [-0.318, -0.318, 1.56], [-0.318, 0, -1.56], [0, -0.318, -1.56],
              [0.318, 0.318, -1.56]):
        fr.append((53, f))
    nums, carts = [], []
    for z, f in fr:
        c = np.asarray([f[0] % 1.0, f[1] % 1.0, 0.0]) @ rows
        c[2] = f[2]
        nums.append(z)
        carts.append(c.tolist())
    return Structure.from_cell(nums, carts, [rows[0].tolist(), rows[1].tolist(), None], pbc=(True, True, False))


def chain():
    return Structure.from_cell([28, 8], [[0, 0, 0], [2.0, 0, 0]], [[4.0, 0, 0], None, None],
                               pbc=(True, False, False))


def _parent(st, moments=None):
    return cells.parent(st, sites.sites(st, moments).marks(), 1e-5)


def test_hnf_is_lower_triangular_and_reduced():
    h = cells.hnf([[-1, 1, 1], [1, -1, 1], [1, 1, -1]])
    assert (h[0][1], h[0][2], h[1][2]) == (0, 0, 0)
    for i in range(3):
        for j in range(i):
            assert 0 <= h[i][j] < h[j][j]
    assert cells.det(h) == 4
    assert cells.hnf([[2, 0, 0], [0, 2, 0], [0, 0, 2], [1, 1, 0], [0, 1, 1]]) == cells.hnf(
        [[1, 1, 0], [0, 1, 1], [1, 0, 1]])


def test_rocksalt_shapes_and_hermite_forms():
    par = _parent(nio(fcc_rows()))
    assert [len(cells.hermite_forms(k)) for k in (1, 2, 3, 4)] == [1, 7, 13, 35]
    assert [len(cells.shapes(par, k)) for k in (1, 2, 3, 4)] == [1, 2, 3, 7]
    reps = cells.shapes(par, 2)
    assert reps == sorted(reps, key=cells.flat)


def test_hexagonal_layer_has_one_shape_at_index_two():
    par = _parent(cri3())
    assert par.periodicity == 2
    assert len(cells.shapes(par, 2)) == 1
    assert all(h[2] == (0, 0, 1) for h in cells.hermite_forms(2, 2))


def test_a_chain_has_one_shape_per_index():
    par = _parent(chain())
    assert [len(cells.shapes(par, k)) for k in (1, 2, 3, 4)] == [1, 1, 1, 1]
    assert cells.shapes(par, 3) == [((3, 0, 0), (0, 1, 0), (0, 0, 1))]


def test_conventional_cell_matrix():
    par = _parent(conventional())
    assert round(abs(np.linalg.det(np.asarray(par.M, float)))) == 4
    assert len(par.numbers) == 2 and len(par.magnetic) == 1
    par2 = _parent(conventional(2))
    assert round(abs(np.linalg.det(np.asarray(par2.M, float)))) == 8


def test_marks_act_on_the_parent():
    st = conventional()
    ni = [i for i, z in enumerate(st.numbers) if z == 28]
    moments = {ni[0] + 1: 2.0, ni[1] + 1: 2.0, ni[2] + 1: 3.0, ni[3] + 1: 3.0}
    alike = _parent(st)
    marked = _parent(st, moments)
    assert len(marked.numbers) > len(alike.numbers)
    assert len(marked.magnetic) == 2


def test_supercell_reproduces_the_opened_cell():
    st = conventional()
    par = _parent(st)
    sc, site_map = cells.supercell(par, par.M)
    assert sorted(sc.numbers) == sorted(st.numbers)
    assert [i for i, _ in site_map] == sorted(i for i, _ in site_map)
    # every atom of the opened cell is a site of the supercell, at the same place modulo the cell
    lat = np.asarray(st.lattice)
    inv = np.linalg.inv(lat)
    got = sorted(tuple(np.round((np.asarray(p) @ inv) % 1.0, 6) % 1.0) for p in sc.positions)
    want = sorted(tuple(np.round((np.asarray(p) @ inv) % 1.0, 6) % 1.0) for p in st.positions)
    assert got == want
    # each opened atom is a parent atom plus a lattice vector
    assert len(par.opened) == st.n_sites
    prim = np.asarray(par.lattice)
    for i, (r, t) in enumerate(par.opened):
        cart = (np.asarray(par.fractions[r]) + np.asarray(t)) @ prim - np.asarray(par.shift)
        assert np.allclose(cart, st.positions[i], atol=1e-8)


def test_supercell_site_order_inside_the_hermite_box():
    par = _parent(nio(fcc_rows()))
    h = ((2, 0, 0), (1, 2, 0), (0, 1, 1))
    _, site_map = cells.supercell(par, h)
    assert [t for i, t in site_map if i == 0] == cells.box(h)
    assert cells.box(h) == [(0, 0, 0), (0, 1, 0), (1, 0, 0), (1, 1, 0)]


@pytest.mark.parametrize("cell,supercell,expected", [
    ("this", None, ("this", None, None)),
    ("2x", None, ("sweep", 2, None)),
    ("4x", None, ("sweep", 4, None)),
    ("supercell", [2, 1, 3], ("supercell", None, ((2, 0, 0), (0, 1, 0), (0, 0, 3)))),
    ("supercell", [1, 1, 0, -1, 1, 0, 0, 0, 1], ("supercell", None, ((1, 1, 0), (-1, 1, 0), (0, 0, 1)))),
    ("supercell", [[1, 1, 0], [-1, 1, 0], [0, 0, 1]], ("supercell", None, ((1, 1, 0), (-1, 1, 0), (0, 0, 1)))),
])
def test_parse_cell(cell, supercell, expected):
    got = cells.parse_cell(cell, supercell)
    assert (got.kind, got.multiple, got.matrix) == expected


@pytest.mark.parametrize("cell,supercell", [("3x", None), ("supercell", None), ("supercell", [1, 2]),
                                            ("supercell", [0, 1, 1]), ("supercell", [1.5, 1, 1])])
def test_parse_cell_refuses(cell, supercell):
    with pytest.raises(ValueError):
        cells.parse_cell(cell, supercell)


def test_a_molecule_is_its_own_parent():
    st = Structure.from_cell([29, 29, 8, 8], [[0, 0, 1.3], [0, 0, -1.3], [1.4, 0, 0], [-1.4, 0, 0]], None,
                             pbc=(False, False, False))
    par = _parent(st)
    assert par.periodicity == 0 and par.M == cells.IDENTITY and len(par.numbers) == 4
    assert cells.shapes(par, 1) == [cells.IDENTITY] and cells.shapes(par, 2) == []
    with pytest.raises(ValueError, match="a molecule has no cell to repeat"):
        cells.opened_cell(par, cells.parse_cell("supercell", [2, 1, 1]))
