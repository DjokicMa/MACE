"""The combine kinds: cell.strain (Strain/Deform Cell…), merge.insert (a molecule into a pore) and merge.stack (two 2D
layers).

Sources of the expected values (VERIFY_RULES V2):
- strain: the new cell computed here with numpy from the definition (new rows = cell · (I + ε), ε in Cartesian axes,
  or one lattice vector scaled by 1 + p), volumes by determinant (hydrostatic +2 % on a crystal: × 1.02³), lengths
  and angles from the vectors; fractional coordinates by this file's own inverse of the cell;
- pores: ``mace.analysis.porosity.analyze``'s own accessible features (the shared code path, differential) and, for
  LTA (tests/data/builder_packing/LTA.cif, Pm-3m), the large cage at Wyckoff 1b (1/2, 1/2, 1/2): the two sites of
  site symmetry m-3m of space group 221 are 1a (0, 0, 0) and 1b (1/2, 1/2, 1/2) (International Tables for
  Crystallography Vol. A, space group 221), and this file finds the one whose nearest framework atom is farther;
- overlaps: the minimum-image distances recomputed here over the 27 neighboring images, with ASE's covalent radii
  (``ase.data.covalent_radii``, B. Cordero et al., Dalton Trans. 2008, 2832: the bond rule's radii for H, C, O, Si);
- stacking: the interlayer distance read back from the z coordinates; the AB registry by counting, with this
  file's own loop, the top atoms above a bottom atom and above a hexagon's center; graphene on h-BN: the mismatch
  and the strain computed here from the two suite files' cells (never a number from the brief);
- every refusal text: read from ``mace.builder.combine`` (BK104) or the module it reuses, never copied.
Cases that build need ASE (``importorskip``); the declaration cases do not.
"""
import itertools
import json
import lzma
import math
import os
import subprocess
import sys
from pathlib import Path

import pytest

from mace.core.refusal import RefusedError

REPO = Path(__file__).resolve().parents[1]
SUITE = REPO / "examples" / "suite"
LTA = REPO / "tests" / "data" / "builder_packing" / "LTA.cif"
KIND_IDS = ("cell.strain", "merge.insert", "merge.stack")


def _np():
    import numpy as np
    return np


def _b():
    from mace import builder
    return builder


def _c():
    from mace.builder import combine
    return combine


def _run(kind_id, values, source=None):
    b = _b()
    return b.run(b.get(kind_id), values=values, source=source)


def _refusals(kind_id, values, source=None):
    with pytest.raises(RefusedError) as exc:
        _run(kind_id, values, source)
    return exc.value.refusals


def _reasons(kind_id, values, source=None):
    return [r.reason for r in _refusals(kind_id, values, source)]


def _offer(s):
    from mace.core.selection import OfferContext
    return OfferContext(structure=s)


@pytest.fixture(scope="module")
def suite(tmp_path_factory):
    """The suite's final structures, read by the CRYSTAL reader from the optimizations' outputs."""
    pytest.importorskip("ase")
    from mace.codes.crystal.read import CrystalRead
    tmp = tmp_path_factory.mktemp("bldcomb")
    out = {}
    for d, name in (("2-dense-3d", "diamond"), ("3-slab-2d", "hBN"), ("3-slab-2d", "graphene"),
                    ("4-polymer-1d", "polyacetylene")):
        f = tmp / f"{name}_opt.out"
        f.write_bytes(lzma.decompress((SUITE / d / name / "OPT" / f"{name}_opt.out.xz").read_bytes()))
        s = CrystalRead().final_structure(f)
        assert s is not None
        out[name] = s
        out[name + "_out"] = f
    assert (out["diamond"].periodicity, out["hBN"].periodicity, out["graphene"].periodicity,
            out["polyacetylene"].periodicity) == (3, 2, 2, 1)
    return out


def _file(tmp_path, name, structure):
    from ase.io import write
    p = tmp_path / name
    write(p, structure.to_ase(vacuum=15.0 if structure.periodicity < 3 else None), format="extxyz")
    return p


def _lat(s):
    np = _np()
    return np.array([v for v in s.lattice if v is not None], float)


def _pos(s):
    return _np().asarray(s.positions, float).reshape(-1, 3)


def _full(s):
    """The periodic rows completed by the unit vectors of the non-periodic axes (MACE's frame)."""
    np = _np()
    rows = [list(v) for v in s.lattice if v is not None]
    for i in range(len(rows), 3):
        e = [0.0, 0.0, 0.0]
        e[i] = 1.0
        rows.append(e)
    return np.array(rows, float)


def _angle(u, v):
    np = _np()
    return math.degrees(math.acos(float(u @ v) / (np.linalg.norm(u) * np.linalg.norm(v))))


def _metric(rows):
    """Lengths and angles of the rows (frame-free: a rigid rotation leaves them)."""
    np = _np()
    n = len(rows)
    lengths = [float(np.linalg.norm(r)) for r in rows]
    angles = [_angle(rows[i], rows[j]) for i, j in itertools.combinations(range(n), 2)]
    return lengths, angles


# --- 0. declarations -----------------------------------------------------------------------------------------

DECLARED = {   # id: (title, group, category, order, menu title, accepts, produces, pool, seeded, estimate)
    "cell.strain": ("Strain or deform cell", "cell", "Build", 40, "Strain/Deform Cell…", (1, 2, 3), (1, 2, 3), False,
                    False, "mace.builder.combine:strain_estimate"),
    "merge.insert": ("Merge: molecule into a pore", "packing", "Build: Packing", 40,
                     "Merge Structures: Molecule into a Pore…", (3,), (3,), True, True, None),
    "merge.stack": ("Stack two layers", "surfaces", "Build: Surfaces", 40, "Stack Structures: Two Layers…", (2,), (2,),
                    False, False, "mace.builder.combine:stack_estimate"),
}
PARAMS = {
    "cell.strain": ["strain.mode", "strain.percent", "strain.axis", "strain.plane", "strain.matrix", "strain.atoms"],
    "merge.insert": ["insert.molecule", "insert.at", "insert.pore", "insert.position", "insert.site",
                     "insert.distance", "insert.orient", "insert.probe", "insert.overlap"],
    "merge.stack": ["stack.top", "stack.flip", "stack.distance", "stack.shift_a", "stack.shift_b", "stack.max_strain",
                    "stack.strained"],
}


@pytest.mark.parametrize("kind_id", KIND_IDS)
def test_kind_declaration(kind_id):
    k = _b().get(kind_id)
    title, group, cat, order, menu, acc, prod, pool, seeded, est = DECLARED[kind_id]
    assert (k.title, k.group, k.accepts, k.produces, k.pool, k.seeded, k.estimate) == (
        title, group, acc, prod, pool, seeded, est)
    assert (k.components, k.replay, k.calling, k.fn) == (("ase",), "exact", "structure",
                                                          "mace.builder.combine:" + kind_id.split(".")[1])
    p = k.placement
    assert (p.category, p.order, p.when, p.menu_title) == (cat, order, "structure", menu)
    assert [s.key for s in k.params] == PARAMS[kind_id]
    # Strain acts in place through its small panel (round 98 item 6); the merges use the generic dialog
    assert _b().panel_for(k) == ("builder_strain" if kind_id == "cell.strain" else None)


def test_keys_defaults_and_ranges():
    from mace.builder.kinds import combine as kc, moire as km, packing as kp
    spec = {s.key: s for k in kc.KINDS for s in k.params}
    assert (spec["strain.mode"].default, spec["strain.mode"].choices) == (
        "uniaxial", ("uniaxial", "biaxial", "hydrostatic", "matrix"))
    p = spec["strain.percent"]
    assert (p.default, p.units, p.constraints.min, p.constraints.max) == (1.0, "%", -50.0, 100.0)
    assert spec["strain.axis"].choices == ("a", "b", "c", "x", "y", "z") and spec["strain.axis"].default == "a"
    assert spec["strain.plane"].choices == ("ab", "bc", "ca", "xy", "yz", "zx") and spec["strain.plane"].default == "ab"
    assert spec["strain.matrix"].type == "text" and spec["strain.matrix"].required
    assert (spec["strain.atoms"].default, spec["strain.atoms"].choice_labels, spec["strain.atoms"].advanced) == (
        "follow", ("Follow the cell", "Keep positions"), True)
    assert spec["insert.molecule"].type == "file" and spec["insert.molecule"].required
    assert spec["insert.at"].choice_labels == ("Pore center", "Position", "Selected atom")
    assert (spec["insert.distance"].default, spec["insert.distance"].constraints.min,
            spec["insert.distance"].constraints.max) == (3.0, 1.0, 10.0)
    assert spec["insert.orient"].choices == ("as_is", "best", "random") and spec["insert.orient"].default == "best"
    assert spec["insert.probe"].choices == kp.PROBES and spec["insert.probe"].default == "N2"
    assert (spec["insert.overlap"].default, spec["insert.overlap"].constraints.min,
            spec["insert.overlap"].constraints.max, spec["insert.overlap"].advanced) == (1.15, 0.5, 2.0, True)
    assert spec["insert.site"].constraints.max_items == 1
    assert spec["stack.top"].type == "file" and spec["stack.top"].default is None
    # the sibling moiré kind's unit, default and range (round 78: "consistent with existing stuff")
    assert (spec["stack.distance"].default, spec["stack.distance"].constraints.min,
            spec["stack.distance"].constraints.max) == (km.INTERLAYER_A, 2.0, 10.0)
    assert (spec["stack.max_strain"].default, spec["stack.max_strain"].constraints.max,
            spec["stack.max_strain"].label) == (km.MAX_STRAIN, 0.05, "Strain limit (fraction)")
    assert all((spec[k].default, spec[k].constraints.min, spec[k].constraints.max) == (0.0, -1.0, 1.0)
               for k in ("stack.shift_a", "stack.shift_b"))
    assert spec["stack.strained"].choices == ("top", "both", "bottom") and spec["stack.flip"].default is False


def test_refusals_are_one_sentence():
    from mace.codes.base import lint_reason
    c = _c()
    names = [n for n in dir(c) if n.startswith("R_COMB")]
    assert {"R_COMB_1", "R_COMB_2", "R_COMB_3", "R_COMB_4", "R_COMB_5", "R_COMB_6"} <= set(names)
    for n in names:
        assert lint_reason(getattr(c, n)) == [], n


def test_not_set_lines():
    from mace.codes import labels
    assert labels.BUILDER_NOT_SET["stack.top"] == labels.BUILDER_NOT_SET["moire.top"]
    assert labels.BUILDER_NOT_SET["insert.pore"] == "the largest pore"


def test_each_kind_is_grayed_on_another_periodicity():
    from mace.builder import deps
    from mace.core.structure import Structure
    b = _b()
    sources = {3: Structure.from_cell([6], [[0.0, 0.0, 0.0]], [[3.0, 0, 0], [0, 3.0, 0], [0, 0, 3.0]],
                                      pbc=(True, True, True)),
               2: Structure.from_cell([6], [[0.0, 0.0, 0.0]], [[3.0, 0, 0], [0, 3.0, 0], None], pbc=(True, True, False)),
               1: Structure.from_cell([6], [[0.0, 0.0, 0.0]], [[3.0, 0, 0], None, None], pbc=(True, False, False)),
               0: Structure.from_cell([6], [[0.0, 0.0, 0.0]], None, pbc=(False, False, False))}
    accepted = {"cell.strain": "3D, 2D or 1D", "merge.insert": "3D", "merge.stack": "2D"}
    for kid in KIND_IDS:
        k = b.get(kid)
        for dim, s in sources.items():
            refs = [r for r in b.availability(k, _offer(s)) if r.axis == "source"]
            if dim in k.accepts:
                assert not refs, (kid, dim)
            else:
                want = deps.WRONG_INPUT.format(kind=k.title, accepted=accepted[kid], actual=f"{dim}D")
                assert [r.reason for r in refs] == [want], (kid, dim)


# --- 1. cell.strain ------------------------------------------------------------------------------------------

def test_strain_hydrostatic_on_each_periodicity(suite):
    np = _np()
    for name, n in (("diamond", 3), ("hBN", 2), ("polyacetylene", 1)):
        src = suite[name]
        r = _run("cell.strain", {"strain.mode": "hydrostatic", "strain.percent": 2.0}, src)
        s = r.structure
        assert s.periodicity == n and s.pbc == src.pbc
        assert np.allclose(_lat(s), _lat(src) * 1.02, atol=1e-9)      # every periodic vector × 1.02, no other
        ratio = abs(np.linalg.det(_full(s))) / abs(np.linalg.det(_full(src)))
        assert ratio == pytest.approx(1.02 ** n, rel=1e-12)
        # the non-periodic directions: no lattice vector, and the atoms keep their heights there
        assert all(v is None for v in s.lattice[n:])
        assert np.allclose(_pos(s)[:, n:], _pos(src)[:, n:], atol=1e-9)
        # follow: fractional coordinates kept
        assert np.allclose(_pos(s) @ np.linalg.inv(_full(s)), _pos(src) @ np.linalg.inv(_full(src)), atol=1e-9)
        assert r.modifications == (f"strained: hydrostatic +2 % along {', '.join('abc'[:n])}",)
        assert np.allclose(r.info["strain_tensor"], np.diag([2.0] * n + [0.0] * (3 - n)), atol=1e-9)


def test_strain_uniaxial_lattice_and_cartesian(suite):
    np = _np()
    dia = suite["diamond"]
    s = _run("cell.strain", {"strain.mode": "uniaxial", "strain.percent": 1.0, "strain.axis": "a"}, dia).structure
    (la, lb, lc), angles = _metric(_lat(dia))
    (na, nb, nc), nangles = _metric(_lat(s))
    assert (na, nb, nc) == pytest.approx((la * 1.01, lb, lc), rel=1e-12)
    assert np.allclose(_lat(s)[1:], _lat(dia)[1:], atol=1e-12)            # b and c stay as they are
    # along Cartesian x: ε has one nonzero entry
    eps = np.diag([0.01, 0.0, 0.0])
    s = _run("cell.strain", {"strain.mode": "uniaxial", "strain.percent": 1.0, "strain.axis": "x"}, dia).structure
    assert np.allclose(_lat(s), _lat(dia) @ (np.eye(3) + eps), atol=1e-12)
    # on the sheet: b of h-BN, and y
    hbn = suite["hBN"]
    s = _run("cell.strain", {"strain.mode": "uniaxial", "strain.percent": -3.0, "strain.axis": "b"}, hbn).structure
    lengths, _ = _metric(_lat(s))
    assert lengths == pytest.approx([_metric(_lat(hbn))[0][0], _metric(_lat(hbn))[0][1] * 0.97], rel=1e-12)
    s = _run("cell.strain", {"strain.mode": "uniaxial", "strain.percent": 2.0, "strain.axis": "y"}, hbn).structure
    want = _lat(hbn) @ np.diag([1.0, 1.02, 1.0])
    assert _metric(_lat(s)) == pytest.approx(_metric(want), rel=1e-12)
    # on the chain: a only
    pa = suite["polyacetylene"]
    s = _run("cell.strain", {"strain.mode": "uniaxial", "strain.percent": 5.0, "strain.axis": "x"}, pa).structure
    assert s.lattice[0][0] == pytest.approx(pa.lattice[0][0] * 1.05, rel=1e-12) and s.lattice[1:] == (None, None)


def test_strain_biaxial_keeps_the_hexagonal_angle(suite):
    np = _np()
    hbn = suite["hBN"]
    (la, lb), (gamma,) = _metric(_lat(hbn))
    assert gamma == pytest.approx(120.0, abs=1e-6)
    s = _run("cell.strain", {"strain.mode": "biaxial", "strain.percent": 1.5, "strain.plane": "ab"}, hbn).structure
    (na, nb), (ng,) = _metric(_lat(s))
    assert (na, nb, ng) == pytest.approx((la * 1.015, lb * 1.015, 120.0), rel=1e-10)
    dia = suite["diamond"]
    s = _run("cell.strain", {"strain.mode": "biaxial", "strain.percent": 1.0, "strain.plane": "zx"}, dia).structure
    assert np.allclose(_lat(s), _lat(dia) @ np.diag([1.01, 1.0, 1.01]), atol=1e-12)


def test_strain_refuses_a_non_periodic_direction(suite):
    c = _c()
    hbn, pa = suite["hBN"], suite["polyacetylene"]
    cases = [(pa, {"strain.mode": "biaxial", "strain.plane": "ab"}, "b", "strain.plane"),
             (pa, {"strain.mode": "biaxial", "strain.plane": "xy"}, "y", "strain.plane"),
             (pa, {"strain.mode": "uniaxial", "strain.axis": "y"}, "y", "strain.axis"),
             (hbn, {"strain.mode": "biaxial", "strain.plane": "bc"}, "c", "strain.plane"),
             (hbn, {"strain.mode": "uniaxial", "strain.axis": "z"}, "z", "strain.axis"),
             (hbn, {"strain.mode": "uniaxial", "strain.axis": "c"}, "c", "strain.axis"),
             (hbn, {"strain.mode": "matrix", "strain.matrix": "1 0 0; 0 1 0; 0 0 1"}, "z", "strain.matrix"),
             (pa, {"strain.mode": "matrix", "strain.matrix": "1 0.5 0; 0 0 0; 0 0 0"}, "y", "strain.matrix")]
    for src, values, axis, key in cases:
        refs = _refusals("cell.strain", values, src)
        assert [(r.reason, r.axis) for r in refs] == [(c.R_COMB_2.format(axis=axis), key)], values


def test_strain_atoms_follow_or_keep_their_positions(suite):
    np = _np()
    dia = suite["diamond"]
    s = _run("cell.strain", {"strain.mode": "uniaxial", "strain.percent": 4.0, "strain.atoms": "fixed"}, dia).structure
    assert np.allclose(_pos(s), _pos(dia), atol=1e-12)
    s = _run("cell.strain", {"strain.mode": "uniaxial", "strain.percent": 4.0}, dia).structure
    assert np.allclose(_pos(s) @ np.linalg.inv(_lat(s)), _pos(dia) @ np.linalg.inv(_lat(dia)), atol=1e-12)


def test_strain_matrix_rows_become_v_plus_v_eps(suite):
    np = _np()
    dia = suite["diamond"]
    text = "1 0.5 0; 0 2 0; -0.25 0 3"
    eps = np.array([[1, 0.5, 0], [0, 2, 0], [-0.25, 0, 3]], float) / 100.0
    r = _run("cell.strain", {"strain.mode": "matrix", "strain.matrix": text}, dia)
    rows = _lat(dia)
    assert np.allclose(_lat(r.structure), rows + rows @ eps, atol=1e-12)
    assert np.allclose(r.info["strain_tensor"], eps * 100.0, atol=1e-9)
    assert r.info["symmetric"] is False and "not symmetric" in r.summary
    # a shear on the sheet: put back in MACE's frame (a along x), the lengths and the angle as the algebra gives
    hbn = suite["hBN"]
    eps2 = np.array([[0, 2, 0], [2, 0, 0], [0, 0, 0]], float) / 100.0
    s = _run("cell.strain", {"strain.mode": "matrix", "strain.matrix": "0 2 0\n2 0 0\n0 0 0"}, hbn).structure
    want = _lat(hbn) @ (np.eye(3) + eps2)
    assert s.periodicity == 2 and s.lattice[0][1] == 0.0 and s.lattice[1][1] > 0 and s.lattice[2] is None
    assert _metric(_lat(s)) == pytest.approx(_metric(want), rel=1e-10)
    # the fractional coordinates follow
    assert np.allclose(_pos(s)[:, :2] @ np.linalg.inv(_lat(s)[:, :2]), _pos(hbn)[:, :2] @ np.linalg.inv(_lat(hbn)[:, :2]),
                       atol=1e-9)


def test_strain_matrix_and_percent_refusals(suite):
    c = _c()
    dia = suite["diamond"]
    assert _reasons("cell.strain", {"strain.mode": "matrix", "strain.matrix": "1 0 0; 0 1; 0 0 1"}, dia) == [
        c.R_COMB_1.format(n=2)]
    assert _reasons("cell.strain", {"strain.mode": "matrix", "strain.matrix": "1 0 0; 0 x 0; 0 0 1"}, dia) == [
        c.R_COMB_1.format(n=2)]
    assert _reasons("cell.strain", {"strain.mode": "matrix", "strain.matrix": "1 0 0; 0 1 0"}, dia) == [c.R_COMB_LINES]
    assert _reasons("cell.strain", {"strain.mode": "matrix", "strain.matrix": "-100 0 0; 0 0 0; 0 0 0"}, dia) == [
        c.R_COMB_3.format(p="100")]
    reasons = _reasons("cell.strain", {"strain.mode": "uniaxial", "strain.percent": -100.0}, dia)
    assert len(reasons) == 1 and "strain.percent" in reasons[0] and "-50" in reasons[0], reasons
    assert _reasons("cell.strain", {"strain.mode": "hydrostatic", "strain.percent": 0.0}, dia) == [c.R_COMB_ZERO]
    refs = _refusals("cell.strain", {"strain.mode": "matrix"}, dia)
    assert [r.axis for r in refs] == ["strain.matrix"] and refs[0].reason.endswith("needs a value")


def test_strain_record_info_and_cell_map(suite):
    np = _np()
    hbn = suite["hBN"]
    r = _run("cell.strain", {"strain.mode": "biaxial", "strain.percent": 2.0}, hbn)
    assert r.modifications == ("strained: biaxial +2 % along ab",)
    assert r.info["strain_text"] == "biaxial +2 % along ab" and r.info["atoms_follow"] is True
    # cell_map: new periodic rows = T · old rows (what the GUI applies to the open document in place)
    t = np.array(r.info["cell_map"])
    assert t.shape == (2, 2) and np.allclose(t @ _lat(hbn)[:, :2], _lat(r.structure)[:, :2], atol=1e-12)
    rec = json.loads(r.structure.origin.recipe)
    assert rec["kind"] == "cell.strain" and rec["params"]["strain.mode"] == "biaxial"
    est = _c().strain_estimate(hbn, {"strain.mode": "biaxial", "strain.percent": 2.0})
    assert est.n_atoms == hbn.n_sites and np.allclose(est.cell[:2], _lat(r.structure), atol=1e-12)


# --- 2. merge.insert -----------------------------------------------------------------------------------------

def _lta():
    pytest.importorskip("ase")
    pytest.importorskip("scipy")
    from mace.builder import cli
    return cli.read_structure(LTA)


def _water(tmp_path):
    p = tmp_path / "water.xyz"
    # O-H 0.9572 Å and H-O-H 104.52° (the test's own input geometry)
    h = 0.9572
    t = math.radians(104.52 / 2)
    p.write_text(f"3\nwater\nO 0 0 0\nH {h * math.sin(t):.6f} {h * math.cos(t):.6f} 0\n"
                 f"H {-h * math.sin(t):.6f} {h * math.cos(t):.6f} 0\n")
    return p


def _chain(tmp_path, n=16):
    """A long all-trans carbon chain along x (C-C 1.54 Å, 112°), with no hydrogens: the test's own input."""
    p = tmp_path / f"chain{n}.xyz"
    half = math.radians(112.0 / 2)
    dx, dy = 1.54 * math.sin(half), 1.54 * math.cos(half)
    rows = [f"C {k * dx:.6f} {(k % 2) * dy:.6f} 0" for k in range(n)]
    p.write_text(f"{n}\nchain\n" + "\n".join(rows) + "\n")
    return p


def _covalent(numbers):
    from ase.data import covalent_radii
    return _np().array([covalent_radii[int(z)] for z in numbers], float)


def _min_image(cell, a, b):
    np = _np()
    d = (a[:, None, :] - b[None, :, :]) @ np.linalg.inv(cell)
    d -= np.round(d)
    best = None
    for t in itertools.product((-1, 0, 1), repeat=3):
        r = np.linalg.norm((d + np.array(t, float)) @ cell, axis=2)
        best = r if best is None else np.minimum(best, r)
    return best


def _worst(cell, host, guest):
    """The guest-host pair (and the guest against its own images) with the smallest d / (R_i + R_j), as
    (ratio, guest index, host index or ('self', j), d)."""
    np = _np()
    gp, hp = _pos(guest), _pos(host)
    d = _min_image(cell, gp, hp)
    ratio = d / (_covalent(guest.numbers)[:, None] + _covalent(host.numbers)[None, :])
    i, j = np.unravel_index(int(np.argmin(ratio)), ratio.shape)
    best = (float(ratio[i, j]), int(i), int(j), float(d[i, j]))
    rg = _covalent(guest.numbers)
    for t in itertools.product((-1, 0, 1), repeat=3):
        if not any(t):
            continue
        dd = np.linalg.norm(gp[:, None, :] - (gp[None, :, :] + np.array(t, float) @ cell), axis=2)
        rr = dd / (rg[:, None] + rg[None, :])
        a, b = np.unravel_index(int(np.argmin(rr)), rr.shape)
        if float(rr[a, b]) < best[0]:
            best = (float(rr[a, b]), int(a), ("self", int(b)), float(dd[a, b]))
    return best


def _split(result, host):
    from mace.core.structure import Structure
    n = host.n_sites
    s = result.structure
    guest = Structure.from_cell(list(s.numbers[n:]), [list(p) for p in s.positions[n:]], None,
                                pbc=(False, False, False))
    return s, guest


@pytest.fixture(scope="module")
def lta_pores():
    """porosity.analyze's accessible features for N2, largest included sphere first (the shared code path)."""
    lta = _lta()
    from mace.analysis import porosity
    from mace.builder.packing import _to_analysis
    res = porosity.analyze(_to_analysis(lta), probe="N2", surface_samples=20)
    feats = sorted((f for f in res["features"] if f["accessible"]), key=lambda f: (-f["Di"], f["id"]))
    return lta, feats


def test_the_large_cage_of_lta_is_at_one_half(lta_pores):
    """Pm-3m's two m-3m sites: 1b (1/2, 1/2, 1/2) is farther from every framework atom than 1a (0, 0, 0), so it is
    the large (alpha) cage; the analysis's one accessible feature sits there."""
    np = _np()
    lta, feats = lta_pores
    cell = _lat(lta)
    far = {}
    for name, f in (("1a", (0.0, 0.0, 0.0)), ("1b", (0.5, 0.5, 0.5))):
        far[name] = float(_min_image(cell, np.array([f]) @ cell, _pos(lta)).min())
    assert far["1b"] > far["1a"]
    assert len(feats) == 1
    assert np.allclose(np.array(feats[0]["Di_center_cart"]) @ np.linalg.inv(cell), [0.5, 0.5, 0.5], atol=1e-6)


def test_insert_water_at_the_largest_pore(tmp_path, lta_pores):
    np = _np()
    c = _c()
    lta, feats = lta_pores
    r = _run("merge.insert", {"insert.molecule": str(_water(tmp_path))}, lta)
    s, guest = _split(r, lta)
    assert s.periodicity == 3 and s.n_sites == lta.n_sites + 3
    assert s.numbers[:lta.n_sites] == lta.numbers and np.allclose(_pos(s)[:lta.n_sites], _pos(lta), atol=0)
    assert np.allclose(_pos(guest).mean(axis=0), feats[0]["Di_center_cart"], atol=1e-9)
    ratio, _, _, _ = _worst(_lat(lta), lta, guest)
    assert ratio >= 1.15
    # the pores listed largest first, as the analysis gives them
    assert [p["k"] for p in r.info["pores"]] == list(range(1, len(feats) + 1))
    assert [p["di"] for p in r.info["pores"]] == [f["Di"] for f in feats]
    assert c.FIT_NOTE.format(di=f"{feats[0]['Di']:.2f}") in r.summary
    assert r.summary.endswith(c.MANY_NOTE)
    assert r.modifications == ("inserted H2O at (0.500, 0.500, 0.500)",)
    assert c.PORE_LABEL.format(k=1, di=f"{feats[0]['Di']:.2f}", x="0.50", y="0.50", z="0.50") in r.summary
    assert _reasons("merge.insert", {"insert.molecule": str(_water(tmp_path)), "insert.pore": 2}, lta) == [
        c.R_COMB_PORE.format(k=2, probe="N2", n=1)]


def test_insert_at_a_framework_atom_is_refused_naming_the_pair(tmp_path):
    np = _np()
    c = _c()
    lta = _lta()
    from mace.core.structure import Structure
    j = next(i for i, z in enumerate(lta.numbers) if z == 14)
    frac = _pos(lta)[j] @ np.linalg.inv(_lat(lta))
    water = _water(tmp_path)
    from mace.builder import cli
    w = cli.read_structure(water)
    placed = _pos(w) - _pos(w).mean(axis=0) + _pos(lta)[j]
    guest = Structure.from_cell(list(w.numbers), placed.tolist(), None, pbc=(False, False, False))
    ratio, gi, hj, d = _worst(_lat(lta), lta, guest)
    syms = {1: "H", 8: "O", 14: "Si"}
    want = c.R_COMB_5.format(a=f"{syms[w.numbers[gi]]}{gi + 1}", b=f"{syms[lta.numbers[hj]]}{hj + 1}", d=f"{d:.2f}")
    refs = _refusals("merge.insert", {"insert.molecule": str(water), "insert.at": "position",
                                      "insert.position": [float(x) for x in frac], "insert.orient": "as_is"}, lta)
    assert [(r.reason, r.axis) for r in refs] == [(want, "insert.position")]


def test_a_long_chain_at_the_center_is_refused_or_noted_as_the_geometry_gives(tmp_path, lta_pores):
    np = _np()
    c = _c()
    lta, feats = lta_pores
    path = _chain(tmp_path)
    from mace.builder import cli
    from mace.core.structure import Structure
    w = cli.read_structure(path)
    center = np.array(feats[0]["Di_center_cart"])
    placed = _pos(w) - _pos(w).mean(axis=0) + center
    guest = Structure.from_cell(list(w.numbers), placed.tolist(), None, pbc=(False, False, False))
    ratio, gi, hj, d = _worst(_lat(lta), lta, guest)
    values = {"insert.molecule": str(path), "insert.orient": "as_is"}
    if ratio < 1.15:
        other = f"C{hj[1] + 1}" if isinstance(hj, tuple) else f"{ {8: 'O', 14: 'Si'}[lta.numbers[hj]] }{hj + 1}"
        assert _reasons("merge.insert", values, lta) == [c.R_COMB_5.format(a=f"C{gi + 1}", b=other, d=f"{d:.2f}")]
    else:
        r = _run("merge.insert", values, lta)
        assert c.LARGER_NOTE.format(di=f"{feats[0]['Di']:.2f}") in r.summary


def test_insert_beside_a_selected_atom(tmp_path, lta_pores):
    np = _np()
    lta, feats = lta_pores
    cell = _lat(lta)
    j = next(i for i, z in enumerate(lta.numbers) if z == 8)
    r = _run("merge.insert", {"insert.molecule": str(_water(tmp_path)), "insert.at": "atom", "insert.site": [j],
                              "insert.distance": 3.0}, lta)
    _, guest = _split(r, lta)
    cen = _pos(guest).mean(axis=0)
    assert float(np.linalg.norm(cen - _pos(lta)[j])) == pytest.approx(3.0, abs=1e-9)
    # toward the nearest image of the pore center
    to = np.array(feats[0]["Di_center_cart"]) - _pos(lta)[j]
    f = to @ np.linalg.inv(cell)
    to = (f - np.round(f)) @ cell
    imgs = [(to + np.array(t, float) @ cell) for t in itertools.product((-1, 0, 1), repeat=3)]
    to = min(imgs, key=lambda v: float(np.linalg.norm(v)))
    assert np.allclose((cen - _pos(lta)[j]) / 3.0, to / np.linalg.norm(to), atol=1e-9)


def test_orientations_best_is_deterministic_random_follows_the_seed(tmp_path):
    np = _np()
    lta = _lta()
    v = {"insert.molecule": str(_water(tmp_path)), "insert.at": "position", "insert.position": [0.5, 0.5, 0.5]}
    a = _run("merge.insert", v, lta).structure
    b = _run("merge.insert", v, lta).structure
    assert a.positions == b.positions
    r1 = _run("merge.insert", {**v, "insert.orient": "random", "seed": 7}, lta).structure
    r2 = _run("merge.insert", {**v, "insert.orient": "random", "seed": 7}, lta).structure
    r3 = _run("merge.insert", {**v, "insert.orient": "random", "seed": 8}, lta).structure
    assert r1.positions == r2.positions and r1.positions != r3.positions
    # a rigid motion of the file's molecule: its distances are kept
    from mace.builder import cli
    w = _pos(cli.read_structure(_water(tmp_path)))
    g = _pos(r3)[lta.n_sites:]
    assert np.allclose(np.linalg.norm(g[:, None] - g[None], axis=2), np.linalg.norm(w[:, None] - w[None], axis=2),
                       atol=1e-9)
    assert len(_c().orientations()) == 60


def test_insert_refusals(tmp_path, suite):
    from mace.builder import moire, packing
    c = _c()
    water = _water(tmp_path)
    assert _reasons("merge.insert", {"insert.molecule": str(water)}, suite["diamond"]) == [
        packing.R_PACK_2.format(probe="N2")]
    sheet = _file(tmp_path, "hBN.extxyz", suite["hBN"])
    assert _reasons("merge.insert", {"insert.molecule": str(sheet), "insert.at": "position",
                                     "insert.position": [0.5, 0.5, 0.5]}, _lta()) == [
        c.R_COMB_4.format(name="hBN.extxyz", dim="2D")]
    refs = _refusals("merge.insert", {}, _lta())
    assert [r.axis for r in refs] == ["insert.molecule"] and refs[0].reason.endswith("needs a value")
    assert moire.R_MOIRE_TOP           # the stack's refusal of a top file that is not 2D (below)


# --- 3. merge.stack ------------------------------------------------------------------------------------------

def _hex_sheet(a, pairs, z=None):
    """A hexagonal sheet in a 60° cell (a1 along x, a2 at 60°), atoms (Z, f1, f2[, z])."""
    from mace.core.structure import Structure
    cell = [[a, 0.0, 0.0], [a / 2, a * math.sqrt(3) / 2, 0.0], None]
    pos = []
    for p in pairs:
        f1, f2 = p[1], p[2]
        pos.append([f1 * cell[0][0] + f2 * cell[1][0], f2 * cell[1][1], p[3] if len(p) > 3 else 0.0])
    return Structure.from_cell([p[0] for p in pairs], pos, cell, pbc=(True, True, False))


def _registry(s, n_bottom):
    """(top atoms above a bottom atom, top atoms above a hexagon's center) of a bilayer of honeycomb layers: in-plane
    distances to the bottom atoms and to the third site of the triangular lattice the honeycomb leaves empty."""
    np = _np()
    cell = _lat(s)[:, :2]
    inv = np.linalg.inv(cell)
    p = _pos(s)
    bottom, top = p[:n_bottom, :2], p[n_bottom:, :2]
    fb = bottom @ inv
    # the empty site: the third coset of the honeycomb's two sublattices, 1 - fA - fB modulo the cell (60° or 120°)
    sites = []
    for f in itertools.product(np.arange(0, 1, 1 / 3), repeat=2):
        f = np.array(f)
        d = fb - f
        d -= np.round(d)
        if np.all(np.linalg.norm(d @ cell, axis=1) > 0.5):
            sites.append(f)
    on, hollow = 0, 0
    for t in top @ inv:
        d = fb - t
        d -= np.round(d)
        if np.min(np.linalg.norm(d @ cell, axis=1)) < 1e-6:
            on += 1
        for f in sites:
            e = (f - t) - np.round(f - t)
            if np.linalg.norm(e @ cell) < 1e-6:
                hollow += 1
    return on, hollow


def test_stack_graphene_aa_and_ab(suite):
    np = _np()
    g = suite["graphene"]
    s = _run("merge.stack", {}, g).structure                   # no top file: a homobilayer
    n = g.n_sites
    assert s.periodicity == 2 and s.n_sites == 2 * n and s.numbers == g.numbers * 2
    z = _pos(s)[:, 2]
    assert float(z[n:].min() - z[:n].max()) == pytest.approx(3.35, abs=1e-9)
    assert _registry(s, n) == (2, 0)                             # AA: every top atom above a bottom atom
    assert np.allclose(_pos(s)[:n], _pos(g), atol=0)            # the bottom layer as it was, first
    # AB: the suite's cell has a and b 120° apart, so AB is the offset (2/3, 1/3); a 60° cell's is (1/3, 1/3)
    assert _metric(_lat(g))[1] == pytest.approx([120.0], abs=1e-6)
    s = _run("merge.stack", {"stack.shift_a": 2 / 3, "stack.shift_b": 1 / 3}, g).structure
    assert _registry(s, n) == (1, 1)
    g60 = _hex_sheet(2.46, [(6, 0.0, 0.0), (6, 1 / 3, 1 / 3)])
    s = _run("merge.stack", {"stack.shift_a": 1 / 3, "stack.shift_b": 1 / 3, "stack.distance": 3.4}, g60).structure
    assert _registry(s, 2) == (1, 1)
    assert float(_pos(s)[2:, 2].min() - _pos(s)[:2, 2].max()) == pytest.approx(3.4, abs=1e-12)


def test_stack_graphene_on_hbn_within_the_limit(tmp_path, suite):
    np = _np()
    c = _c()
    g, h = suite["graphene"], suite["hBN"]
    ag, ah = float(np.linalg.norm(g.lattice[0])), float(np.linalg.norm(h.lattice[0]))
    mismatch = abs(ah - ag) / ag
    assert 0.01 < mismatch < 0.02
    top = _file(tmp_path, "hBN.extxyz", h)
    r = _run("merge.stack", {"stack.top": str(top)}, g)
    s = r.structure
    assert s.n_sites == g.n_sites + h.n_sites and s.numbers[g.n_sites:] == h.numbers
    assert np.allclose(_lat(s), _lat(g), atol=1e-12)            # the top layer takes graphene's cell
    assert r.info["mismatch"] == pytest.approx(mismatch, rel=1e-9)
    strain = ag / ah - 1.0                                     # the top layer compressed onto graphene's cell
    assert r.info["strain_top"] == pytest.approx(strain, rel=1e-9) and r.info["strain_bottom"] == 0.0
    assert f"top layer compressed by {100 * -strain:.2f} %" in r.summary.split("; ")
    # the h-BN B-N distance (minimum image in the plane) scaled by ag / ah
    def bn(st, first):
        cell = _lat(st)[:, :2]
        d = (_pos(st)[first, :2] - _pos(st)[first + 1, :2]) @ np.linalg.inv(cell)
        return min(float(np.linalg.norm((d - np.round(d) + np.array(t, float)) @ cell))
                   for t in itertools.product((-1, 0, 1), repeat=2))
    assert bn(s, g.n_sites) == pytest.approx(bn(h, 0) * ag / ah, rel=1e-7)     # the file keeps 8 decimals
    # a tighter limit refuses, with both numbers in percent
    refs = _refusals("merge.stack", {"stack.top": str(top), "stack.max_strain": 0.01}, g)
    assert [(x.reason, x.axis) for x in refs] == [(c.R_COMB_6.format(s=f"{100 * mismatch:.2f}", max="1"),
                                                   "stack.max_strain")]
    # both layers to the mean cell
    r = _run("merge.stack", {"stack.top": str(top), "stack.strained": "both"}, g)
    am = (ag + ah) / 2
    assert float(np.linalg.norm(r.structure.lattice[0])) == pytest.approx(am, rel=1e-9)
    assert r.info["strain_top"] == pytest.approx(am / ah - 1, rel=1e-9)
    assert r.info["strain_bottom"] == pytest.approx(am / ag - 1, rel=1e-9)
    # the bottom layer to the top's cell
    r = _run("merge.stack", {"stack.top": str(top), "stack.strained": "bottom"}, g)
    assert float(np.linalg.norm(r.structure.lattice[0])) == pytest.approx(ah, rel=1e-9)
    est = c.stack_estimate(g, {"stack.top": str(top)})
    assert est.n_atoms == g.n_sites + h.n_sites


def test_stack_turns_a_janus_sheet_over(tmp_path):
    pytest.importorskip("ase")
    np = _np()
    # a Janus sheet written here (the test's own geometry): Se below, Mo in the middle, S above
    j = _hex_sheet(3.25, [(42, 0.0, 0.0, 0.0), (16, 1 / 3, 1 / 3, 1.6), (34, 1 / 3, 1 / 3, -1.7)])
    top = _file(tmp_path, "janus.extxyz", j)
    for flip, order in ((False, (34, 42, 16)), (True, (16, 42, 34))):
        s = _run("merge.stack", {"stack.top": str(top), "stack.flip": flip}, j).structure
        t = list(zip(s.numbers[3:], _pos(s)[3:, 2]))
        assert tuple(z for z, _ in sorted(t, key=lambda x: x[1])) == order, flip
        assert float(_pos(s)[3:, 2].min() - _pos(s)[:3, 2].max()) == pytest.approx(3.35, abs=1e-9)


def test_stack_refuses_a_top_file_that_is_not_2d(tmp_path, suite):
    from mace.builder import moire
    top = _file(tmp_path, "diamond.extxyz", suite["diamond"])
    refs = _refusals("merge.stack", {"stack.top": str(top)}, suite["graphene"])
    assert [(r.reason, r.axis) for r in refs] == [(moire.R_MOIRE_TOP.format(name="diamond.extxyz", dim="3D"),
                                                   "stack.top")]


# --- 4. the real invocation path ---------------------------------------------------------------------------

def _env(tmp_path):
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["MACE_SITE_CONFIG"] = str(tmp_path / "site.toml")
    return env


def _cli(tmp_path, *args, timeout=300):
    return subprocess.run([sys.executable, str(REPO / "mace_cli"), "--no-banner", *args], capture_output=True,
                          text=True, timeout=timeout, env=_env(tmp_path), cwd=str(tmp_path))


def test_cli_strain_hydrostatic_on_the_diamond_cif(tmp_path):
    pytest.importorskip("ase")
    from ase.io import read
    src = SUITE / "2-dense-3d" / "diamond" / "OPT" / "diamond_opt.cif"
    proc = _cli(tmp_path, "build", "run", "cell.strain", "--input", str(src), "--strain-mode", "hydrostatic",
                "--strain-percent", "2", "--no-input", "--out", str(tmp_path / "d.cif"))
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-2000:]
    v0 = read(src).get_volume()
    assert read(tmp_path / "d.cif").get_volume() == pytest.approx(v0 * 1.02 ** 3, rel=1e-6)
    assert "strained hydrostatic +2 % along a, b, c" in proc.stdout


def test_cli_stack_on_the_graphene_output(tmp_path, suite):
    proc = _cli(tmp_path, "build", "run", "merge.stack", "--input", str(suite["graphene_out"]), "--stack-distance",
                "3.4", "--no-input", "--out", str(tmp_path / "bilayer.extxyz"))
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-2000:]
    assert "C4, 4 atoms; two layers 3.4 Å apart" in proc.stdout and "(4 atoms, 2D)" in proc.stdout
    assert (tmp_path / "bilayer.extxyz").is_file() and (tmp_path / "bilayer.build.json").is_file()


def test_cli_list_names_the_three_in_their_groups(tmp_path):
    proc0 = proc = _cli(tmp_path, "build", "list", "--json", timeout=120)
    assert proc.returncode == 0, proc.stderr[-2000:]
    got = {k["id"]: (k["group"], k["placement"]["category"]) for k in json.loads(proc.stdout)["kinds"]
           if k["id"] in KIND_IDS}
    assert got == {"cell.strain": ("cell", "Build"), "merge.insert": ("packing", "Build: Packing"),
                   "merge.stack": ("surfaces", "Build: Surfaces")}
    # the text listing names the kinds this interpreter can run (without ASE the three are grayed and left out)
    available = {k["id"] for k in json.loads(proc0.stdout)["kinds"] if k["id"] in KIND_IDS and k["available"]}
    proc = _cli(tmp_path, "build", "list", timeout=120)
    text = proc.stdout
    for kid, group in (("cell.strain", "Cell"), ("merge.stack", "Surfaces"), ("merge.insert", "Packing")):
        if kid not in available:
            assert kid not in text, kid
            continue
        head = text.index("\n" + group + "\n")
        nxt = text.find("\n\n", head + 1)
        assert kid in text[head:nxt if nxt > 0 else None], (kid, group)


def test_no_ase_at_module_level(tmp_path):
    code = ("import sys; import mace.builder.combine, mace.builder.kinds.combine; "
            "from mace import builder; [builder.get(k) for k in ('cell.strain', 'merge.insert', 'merge.stack')]; "
            "print('ase' in sys.modules, 'mace.analysis.porosity' in sys.modules)")
    env = _env(tmp_path)
    env["PYTHONPATH"] = str(REPO)
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120, env=env,
                          cwd=str(REPO))
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert proc.stdout.split() == ["False", "False"]
