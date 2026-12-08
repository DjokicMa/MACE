"""F456-224: golden item 19's node-own ids. Two orders came from the CPU, not from MACE.

1. The bond table of /api/out/summary (structures.compare): each row is a group of bonds,
   shown by the first bond of the group in bond_pairs' order (its "example" atoms and its
   before/after lengths). bond_pairs kept ASE's neighbor_list order, which ASE sorts by the
   first atom with numpy's argsort (quicksort: not stable). numpy sorts with AVX-512 kernels
   where the CPU has them, and ties come out in another order: SOD's first pairs of atom 1 are
   (0, 6), (0, 15), (0, 8), (0, 13) on dev-amd20 (EPYC 7H12, AVX2), (0, 8), (0, 15), (0, 13),
   (0, 6) on dev-intel18 (Xeon 6148) and (0, 15), (0, 13), (0, 6), (0, 8) on dev-amd24 (EPYC
   9654), so the SOD row read example [1, 7] / [1, 9] / [1, 16] and 4LG_AA's C-C row
   1.416080 / 1.416015 A before (FIX2-P456k probe pnb.py).
2. The Brillouin zone (d3_bz.brillouin_zone): vertices numbered in the order qhull's Voronoi
   met them, faces in its ridge order, each face starting at its first ridge vertex. On
   dev-intel18 the reciprocal basis differs in its last bit (b1.b2/b2.b2 = -0.33333333333333326
   against -0.3333333333333333) and qhull lists diamond's 24 vertices in another order.

The tests give each its input in another order, as the CPUs did, and require the same answer.
"""
import itertools
import lzma
import shutil
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("ase")
pytest.importorskip("scipy")

from conftest import REPO_ROOT  # noqa: E402

SUITE = REPO_ROOT / "examples" / "suite"
CASES = {"SOD": "1-porous/SOD/OPT/SOD_opt.out.xz", "4LG_AA": "3-slab-2d/4LG_AA/OPT/4LG_AA_opt.out.xz"}


def _staged(tmp_path, rel):
    p = tmp_path / Path(rel).name[:-3]
    p.write_bytes(lzma.decompress((SUITE / rel).read_bytes()))
    return p


def _reorder_neighbor_list(monkeypatch, how):
    """ASE's neighbor_list with each first atom's pairs in another order (the same pairs)."""
    import ase.neighborlist as nl
    real = nl.neighbor_list

    def shuffled(quantities, *a, **k):
        res = real(quantities, *a, **k)
        i = np.asarray(res[0])
        key = np.arange(len(i))[::-1] if how == "reversed" else np.random.default_rng(7).permutation(len(i))
        order = np.lexsort((key, i))         # still grouped by the first atom, as ASE returns them
        return tuple(np.asarray(r)[order] for r in res)

    monkeypatch.setattr(nl, "neighbor_list", shuffled)


@pytest.mark.parametrize("name", list(CASES))
def test_the_bond_table_does_not_follow_the_neighbor_list_order(name, tmp_path, monkeypatch):
    from mace.gui import outindex
    path = _staged(tmp_path, CASES[name])

    def summary():
        return outindex.summary(outindex.build(path, size=path.stat().st_size, live=False), path.name)["comparison"]

    ref = summary()["bonds"]
    for how in ("reversed", "random"):
        with monkeypatch.context() as m:
            _reorder_neighbor_list(m, how)
            got = summary()["bonds"]
        assert got == ref, (name, how)
    # each row shown by its first bond in (i, j, image) order: the lowest atom numbers of the group
    from mace.gui import structures as S
    data = S.read_out_frames(path)
    st = data["frames"][0]["structure"]
    pairs = S._neighbor_pairs(np.asarray(st["cell"]), np.asarray(st["cart"]), st["numbers"], st["pbc"])
    assert pairs == sorted(pairs)
    assert ref[0]["example"] == [pairs[0][0] + 1, pairs[0][1] + 1]


def test_bond_pairs_are_the_same_list_in_any_neighbor_list_order(tmp_path, monkeypatch):
    from mace.gui import structures as S
    path = _staged(tmp_path, CASES["SOD"])
    st = S.read_out_frames(path)["frames"][-1]["structure"]
    args = (np.asarray(st["cell"]), np.asarray(st["cart"]), st["numbers"], st["pbc"])
    ref = S.bond_pairs(*args)
    for how in ("reversed", "random"):
        with monkeypatch.context() as m:
            _reorder_neighbor_list(m, how)
            assert S.bond_pairs(*args) == ref
            assert S.bond_pairs(*args, max_pairs=10) == ref[:10]


DIAMOND_CELL = [[0.0, 1.7724977, 1.7724977], [1.7724977, 0.0, 1.7724977], [1.7724977, 1.7724977, 0.0]]
HEX_CELL = [[2.46, 0, 0], [-1.23, 2.130422, 0], [0, 0, 6.7]]


@pytest.mark.parametrize("cell", [DIAMOND_CELL, HEX_CELL], ids=["fcc", "hexagonal"])
def test_the_zone_is_numbered_the_same_whatever_order_qhull_meets_it(cell, monkeypatch):
    from mace.codes.crystal.d3 import d3_bz as B
    ref = B.brillouin_zone(cell, 3)
    real = B._reduced
    for perm in itertools.permutations(range(3)):
        for sign in ((1, 1, 1), (-1, 1, -1)):
            with monkeypatch.context() as m:
                # an equally short basis of the same lattice, in another order: qhull meets the
                # same zone in another order
                m.setattr(B, "_reduced", lambda b, p=perm, s=sign: real(b)[list(p)] * np.array(s)[:, None])
                z = B.brillouin_zone(cell, 3)
            assert np.allclose(z["vertices"], ref["vertices"], atol=1e-12), (perm, sign)
            assert z["faces"] == ref["faces"] and z["edges"] == ref["edges"], (perm, sign)
    v = np.round(np.asarray(ref["vertices"]), 6)
    assert [tuple(x) for x in v] == sorted(tuple(x) for x in v)          # the vertices in coordinate order
    assert all(f[0] == min(f) for f in ref["faces"]) and ref["faces"] == sorted(ref["faces"])
