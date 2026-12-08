"""MAG-a row 5: the descriptions of the orderings (MAG-SPEC §3.6)."""
import itertools
import math

import numpy as np
import pytest

from mace.core.structure import Structure
from mace.magnetic import orderings

A = 4.17
MINUS = "−"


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
            "rhombohedral": [(p[1] + p[2]).tolist(), (p[0] + p[2]).tolist(), (p[0] + p[1]).tolist()]}[kind]
    return fill(rows, p, [(28, [0, 0, 0]), (8, [A / 2, A / 2, A / 2])])


def spinel():
    a = 8.397
    prim = np.asarray(fcc_rows(a))
    x = 0.3799
    b_sites = [[.625, .625, .625], [.625, .875, .875], [.875, .625, .875], [.875, .875, .625]]
    a_sites = [[0, 0, 0], [.25, .25, .25]]
    o_sites = [[x, x, x], [x, -x, -x], [-x, x, -x], [-x, -x, x], [.25 - x, .25 - x, .25 - x],
               [.25 - x, .25 + x, .25 + x], [.25 + x, .25 - x, .25 + x], [.25 + x, .25 + x, .25 - x]]
    nums, carts = [], []
    for z, group in ((26, a_sites), (26, b_sites), (8, o_sites)):
        for c in group:
            f = (np.asarray(c, float) * a) @ np.linalg.inv(prim)
            f = f - np.floor(f + 1e-9)
            nums.append(z)
            carts.append((f @ prim).tolist())
    return Structure.from_cell(nums, carts, prim.tolist(), pbc=(True, True, True))


def cri3():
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


@pytest.fixture(scope="module")
def sweep4():
    return orderings.search(nio("primitive"), order="all", cell="4x")


def _by_id(res):
    return {o["id"]: o for o in res.orderings}


def test_rocksalt_2x_types():
    res = _by_id(orderings.search(nio("primitive"), order="antiferromagnetic", cell="2x"))
    assert res["AFM-1"]["description"] == "ferromagnetic (001) planes, alternating (type I)"
    assert res["AFM-2"]["description"] == "ferromagnetic (111) planes, alternating (type II)"


def test_an_id_is_a_list_position_not_a_type():
    """CM-20: the rhombohedral cell's only antiferromagnetic ordering is AFM-1 and type II."""
    res = orderings.search(nio("rhombohedral"), order="antiferromagnetic")
    assert [(o["id"], o["description"]) for o in res.orderings] == [
        ("AFM-1", "ferromagnetic (111) planes, alternating (type II)")]


def test_a_4x_stacking_is_written_out(sweep4):
    texts = [o["description"] for o in sweep4.orderings if o["cls"] == "antiferromagnetic" and o["multiple"] == 4]
    assert "ferromagnetic (001) planes stacked + + %s %s" % (MINUS, MINUS) in texts


def test_textbook_names_only_at_2x(sweep4):
    named = [(o["id"], o["description"]) for o in sweep4.orderings if "(type" in o["description"]]
    assert named == [("AFM-1", "ferromagnetic (001) planes, alternating (type I)"),
                     ("AFM-2", "ferromagnetic (111) planes, alternating (type II)")]


def test_an_ordering_none_fits_is_empty(sweep4):
    fim = [o for o in sweep4.orderings if o["cls"] == "ferrimagnetic" and o["symmetry"]["number"] == 221]
    assert [o["description"] for o in fim] == [""]
    assert [o["description"] for o in sweep4.orderings if o["id"] == "FM"] == [""]


def _spinel_origin2():
    """The same magnetite in origin choice 2 (every position moved by -1/8 of the cube), O listed first."""
    st = spinel()
    a = 8.397
    prim = np.asarray(fcc_rows(a))
    nums, carts = [], []
    order = list(range(6, 14)) + list(range(6))
    for i in order:
        f = (np.asarray(st.positions[i]) - a / 8) @ np.linalg.inv(prim)
        f = f - np.floor(f + 1e-9)
        nums.append(st.numbers[i])
        carts.append((f @ prim).tolist())
    return Structure.from_cell(nums, carts, prim.tolist(), pbc=(True, True, True))


@pytest.mark.parametrize("build", [spinel, _spinel_origin2], ids=["origin1", "origin2"])
def test_spinel_sublattices(build):
    """The Néel ferrimagnet reads as every text has it, whichever origin the file uses (cells.wyckoffs: of the
    origins spglib gives the parent cell under a shift or the inversion, the one whose letters sort first)."""
    res = orderings.search(build(), order="ferrimagnetic")
    neel = res.orderings[0]
    assert neel["id"] == "FiM-1" and neel["symmetry"]["number"] == 227
    assert neel["description"] == "Fe (8a) down, Fe (16d) up"


@pytest.mark.parametrize("origin", [(0.0, 0.0, 0.0), (A / 2, 0.0, 0.0)], ids=["Ni at 0", "O at 0"])
def test_rocksalt_letters_whichever_atom_is_at_the_origin(origin):
    from mace.magnetic import cells, sites
    st = nio("primitive")
    st = Structure.from_cell(list(st.numbers), [list(np.asarray(p) + np.asarray(origin)) for p in st.positions],
                             [list(v) for v in st.lattice], pbc=(True, True, True))
    par = cells.parent(st, sites.sites(st).marks(), 1e-5)
    letters = {sites.symbol(z): w for z, w in zip(par.numbers, cells.wyckoffs(par))}
    assert letters == {"Ni": "a", "O": "b"}


def test_dimer():
    st = Structure.from_cell([29, 29, 8, 8], [[0, 0, 1.3], [0, 0, -1.3], [1.4, 0, 0], [-1.4, 0, 0]], None,
                             pbc=(False, False, False))
    res = orderings.search(st, order="antiferromagnetic")
    assert [o["description"] for o in res.orderings] == ["Cu1 up, Cu2 down"]


def test_cri3_neel_has_no_type():
    res = orderings.search(cri3(), order="antiferromagnetic")
    assert len(res.orderings) == 1 and "(type" not in res.orderings[0]["description"]
    res = orderings.search(cri3(), order="antiferromagnetic", cell="2x")
    assert not any("(type" in o["description"] for o in res.orderings)


def test_chain():
    st = Structure.from_cell([28, 8], [[0, 0, 0], [2.0, 0, 0]], [[4.0, 0, 0], None, None], pbc=(True, False, False))
    res = orderings.search(st, order="antiferromagnetic", cell="2x")
    assert [o["description"] for o in res.orderings] == ["alternating along the chain"]


def test_textbook_names_need_a_face_centered_lattice():
    """Cubic SrMnO3 (Pm-3m): Mn on a simple cubic lattice. Its 2x orderings are G-type in Fm-3m and two in
    P4/mmm; none is "type I" or "type II" (those names belong to an fcc magnetic lattice)."""
    a = 3.8
    rows = [[a, 0, 0], [0, a, 0], [0, 0, a]]
    frac = [(38, (0, 0, 0)), (25, (.5, .5, .5)), (8, (.5, .5, 0)), (8, (.5, 0, .5)), (8, (0, .5, .5))]
    st = Structure.from_cell([z for z, _ in frac], [(np.asarray(f) * a).tolist() for _, f in frac], rows,
                             pbc=(True, True, True))
    res = orderings.search(st, order="antiferromagnetic", cell="2x")
    got = [(o["id"], o["symmetry"]["number"]) for o in res.orderings]
    assert got == [("AFM-1", 225), ("AFM-2", 123), ("AFM-3", 123)]
    assert res.orderings[0]["description"] == "ferromagnetic (111) planes, alternating"
    assert not any("(type" in o["description"] for o in res.orderings)
