"""The multi-element nanostructure kinds: nano.carve, nano.roll, nano.compose and nano.orderings.

Sources of the expected values (VERIFY_RULES V2):
- tube geometry: the closed forms of a rolled hexagonal sheet with two atoms per cell and (n, m) on the 60° pair
  (R. Saito, G. Dresselhaus and M. S. Dresselhaus, *Physical Properties of Carbon Nanotubes*, Imperial College Press,
  1998, ch. 3): |C| = a √(n² + nm + m²), diameter |C| / π, d_R = gcd(2n + m, 2m + n), period √3 |C| / d_R and
  2N atoms per period with N = 2 (n² + nm + m²) / d_R, written out as hand calculations next to each case; and ASE's
  ``nanotube(n, m)`` as a second implementation (``ase/build/tube.py``: ``ndr``, ``nn = 2 l2 / ndr``, ``c = a l1``,
  ``rs = c / 2π``), compared atom by atom up to a proper rigid motion found by the test's own loop;
- icosahedra: ASE's ``Icosahedron`` positions; the layer sizes 10k² + 2 (12, 42, 92) of Mackay's icosahedra (A. L.
  Mackay, Acta Cryst. 15, 916 (1962)) and the distance shells inside them are counted by this file's own loops over
  ASE's positions (neighbors within 3.2 Å for Au, the brief's step-0 run), never taken from ``mace.builder``;
- carving: the lattice points within the radius counted by a plain loop over translations here; the truncated
  octahedron against ASE's ``Octahedron(length, cutoff)`` with its own layer distances (``ase/cluster/octahedron.py``:
  odd length, center on an atom, (111) at (length - 1)/2 and (100) at length - 1 - cutoff layers; layer spacings
  a/√3 and a/2), hand-written below;
- compositions: the largest-remainder counts computed here;
- every refusal text: read from ``mace.builder.nano_multi`` (BK104), never copied.
Cases that build need ASE (``importorskip``); the declaration and spec cases do not.
"""
import itertools
import json
import lzma
import math
import os
import random
import subprocess
import sys
from pathlib import Path

import pytest

from mace.core.refusal import RefusedError

REPO = Path(__file__).resolve().parents[1]
KIND_IDS = ("nano.carve", "nano.roll", "nano.compose", "nano.orderings")
CC = 1.42                            # Å, graphene's bond (nano.tube's default)
A_G = CC * math.sqrt(3.0)            # graphene's lattice constant, a = √3 × 1.42 = 2.4595 Å


def _b():
    from mace import builder
    return builder


def _nm():
    from mace.builder import nano_multi
    return nano_multi


def _ase():
    return pytest.importorskip("ase")


def _run(kind_id, values, source=None):
    b = _b()
    return b.run(b.get(kind_id), values=values, source=source)


def _reasons(kind_id, values, source=None):
    with pytest.raises(RefusedError) as exc:
        _run(kind_id, values, source)
    return [r.reason for r in exc.value.refusals]


def _structure(atoms, pbc):
    from mace.core.structure import Structure
    return Structure.from_ase(atoms, pbc=pbc)


def _np():
    import numpy as np
    return np


# --- 1. declarations ----------------------------------------------------------------------------------

DECLARED = {   # id: (title, menu title, accepts, produces, order, seeded, pool, enumerates, panel)
    "nano.carve": ("Nanoparticle from a crystal", "Nanoparticle from Crystal…", (3,), (0,), 60, False, False, False,
                   None),
    "nano.roll": ("Nanotube from a 2D sheet", "Nanotube from Sheet…", (2,), (1,), 70, False, False, False, None),
    "nano.compose": ("Set composition", "Set Composition (Alloy, Core-Shell, Janus)…", (0, 1), (0, 1), 80, True,
                     False, False, "builder_compose"),
    "nano.orderings": ("Enumerate ordered arrangements", "Enumerate Ordered Arrangements…", (0, 1), (0, 1), 90,
                       False, True, True, None),
}


@pytest.mark.parametrize("kind_id", KIND_IDS)
def test_kind_declaration(kind_id):
    k = _b().get(kind_id)
    title, menu, accepts, produces, order, seeded, pool, enumerates, panel = DECLARED[kind_id]
    assert (k.title, k.group, k.accepts, k.produces, k.replay, k.components) == (
        title, "nano", accepts, produces, "exact", ("ase", "spglib"))
    assert (k.seeded, k.pool, k.enumerates, k.panel) == (seeded, pool, enumerates, panel)
    name = kind_id.split(".")[1]
    assert k.fn == f"mace.builder.nano_multi:{name}" and k.estimate == f"mace.builder.nano_multi:{name}_estimate"
    assert k.variant_fn == ("mace.builder.nano_multi:ordering" if enumerates else None)
    p = k.placement
    assert (p.category, p.order, p.when, p.menu_title) == ("Build: Nanostructures", order, "structure", menu)


# key -> (type, default, min, max, units, required); the brief's tables (PB-N4 decisions 2-4, 6)
SPECS = {
    "nano.carve": {
        "carve.shape": ("choice", "sphere", None, None, None, False),
        "carve.radius": ("float", 8.0, 2.0, 100.0, "Å", False),
        "carve.facets": ("text", None, None, None, None, True),
        "carve.symmetric": ("bool", True, None, None, None, False),
        "carve.center": ("choice", "atom", None, None, None, False),
        "carve.site": ("atoms", None, None, None, None, False),
        "carve.position": ("vec3f", None, None, None, None, True),
        "carve.stoichiometric": ("bool", False, None, None, None, False),
        "carve.min_neighbors": ("int", 0, 0, 6, None, False),
    },
    "nano.roll": {
        "roll.n": ("int", 10, -100, 100, None, False),
        "roll.m": ("int", 0, -100, 100, None, False),
        "roll.inside": ("choice", "bottom", None, None, None, False),
        "roll.length": ("int", 1, 1, 100, "tube periods", False),
        "roll.max_period": ("int", 50, 1, 500, "cells", False),
    },
    "nano.compose": {
        "compose.mode": ("choice", "random", None, None, None, False),
        "compose.replace": ("elements", None, None, None, None, False),
        "compose.ratio": ("str", None, None, None, None, True),
        "compose.core": ("elements", None, None, None, None, True),
        "compose.shell": ("elements", None, None, None, None, True),
        "compose.shell_by": ("choice", "layers", None, None, None, False),
        "compose.shell_layers": ("int", 1, 1, 50, "layers", False),
        "compose.shell_thickness": ("float", 3.0, 0.5, 100.0, "Å", False),
        "compose.direction": ("vec3f", (0.0, 0.0, 1.0), None, None, None, False),
        "compose.sequence": ("str", None, None, None, None, True),
        "compose.assign": ("text", None, None, None, None, True),
        "compose.atoms": ("atoms", None, None, None, None, True),
        "compose.element": ("elements", None, None, None, None, True),
        "compose.tolerance": ("float", 0.05, 0.001, 1.0, "Å", False),
        "seed": ("seed", None, None, None, None, False),
    },
    "nano.orderings": {
        "orderings.elements": ("elements", None, None, None, None, True),
        "orderings.replace": ("elements", None, None, None, None, False),
        "orderings.fraction_min": ("float", 0.0, 0.0, 1.0, None, False),
        "orderings.fraction_max": ("float", 1.0, 0.0, 1.0, None, False),
        "orderings.tolerance": ("float", 0.05, 0.001, 1.0, "Å", False),
        "jobs.max_candidates": ("int", 10000, 1, None, None, False),
    },
}
CHOICES = {"carve.shape": ("sphere", "facets"), "carve.center": ("atom", "cell", "position"),
           "roll.inside": ("bottom", "top"), "compose.shell_by": ("layers", "thickness"),
           "compose.mode": ("random", "core_shell", "janus", "layers", "shells", "atoms")}
# key -> the modes (or (field, value)) it is shown for
VISIBLE = {"carve.radius": ("carve.shape", ("sphere",)), "carve.facets": ("carve.shape", ("facets",)),
           "carve.symmetric": ("carve.shape", ("facets",)), "carve.site": ("carve.center", ("atom",)),
           "carve.position": ("carve.center", ("position",)),
           "compose.ratio": ("compose.mode", ("random", "janus")), "compose.core": ("compose.mode", ("core_shell",)),
           "compose.shell": ("compose.mode", ("core_shell",)), "compose.shell_by": ("compose.mode", ("core_shell",)),
           "compose.direction": ("compose.mode", ("janus", "layers")),
           "compose.sequence": ("compose.mode", ("layers",)), "compose.assign": ("compose.mode", ("shells",)),
           "compose.atoms": ("compose.mode", ("atoms",)), "compose.element": ("compose.mode", ("atoms",))}


@pytest.mark.parametrize("kind_id", KIND_IDS)
def test_specs(kind_id):
    b = _b()
    specs = b.specs(b.get(kind_id))
    assert [s.key for s in specs] == list(SPECS[kind_id])
    for s in specs:
        typ, default, lo, hi, units, required = SPECS[kind_id][s.key]
        assert (s.type, s.default, s.constraints.min, s.constraints.max, s.units, s.required) == (
            typ, default, lo, hi, units, required), s.key
        if s.key in CHOICES:
            assert s.choices == CHOICES[s.key]
        if s.key in VISIBLE:
            ref, shown = VISIBLE[s.key]
            for value in CHOICES[ref]:
                assert bool(s.visible_when({"field:" + ref: value})) == (value in shown), (s.key, value)
    one = {"carve.site", "compose.core", "compose.shell", "compose.element"}
    for s in specs:
        if s.key in one:
            assert s.constraints.max_items == 1, s.key
    if kind_id == "nano.orderings":
        e = specs[0]
        assert (e.constraints.min_items, e.constraints.max_items) == (2, 3)


def test_shell_fields_follow_shell_by():
    specs = {s.key: s for s in _b().specs(_b().get("nano.compose"))}
    on = {"field:compose.mode": "core_shell"}
    assert specs["compose.shell_layers"].visible_when({**on, "field:compose.shell_by": "layers"})
    assert not specs["compose.shell_layers"].visible_when({**on, "field:compose.shell_by": "thickness"})
    assert specs["compose.shell_thickness"].visible_when({**on, "field:compose.shell_by": "thickness"})
    assert not specs["compose.shell_thickness"].visible_when({"field:compose.mode": "random",
                                                              "field:compose.shell_by": "thickness"})


def test_refusal_texts_are_r1():
    from mace.codes.base import lint_reason
    n = _nm()
    texts = [n.R_NANO_8, n.R_NANO_9.format(n=2), n.R_NANO_10, n.R_NANO_11.format(k=50, n=3, m=1),
             n.R_NANO_12.format(n=2, m=0, r="1.01", t="3.16", n_min=8, m_min=0), n.R_NANO_13.format(s="0.9"),
             n.R_NANO_14.format(el="Pd"), n.R_NANO_15.format(n=1, k=7), n.R_NANO_16, n.R_NANO_17, n.R_NANO_18,
             n.ROLL_ZERO, n.RATIO_TEXT, n.SEQUENCE_TEXT, n.DIRECTION_ZERO, n.WINDOW_TEXT, n.COMPOSE_INPUT]
    for t in texts:
        assert lint_reason(t) == [], t
    assert len(set(texts)) == len(texts)


def _modules(code):
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["PYTHONPATH"] = str(REPO)
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120, env=env,
                          cwd=str(REPO))
    assert proc.returncode == 0, proc.stderr[-2000:]
    return set(proc.stdout.split())


def test_kinds_module_imports_alone():
    """BK3: the kinds module loads no numpy, ASE or mace.builder.nano_multi."""
    loaded = _modules("import mace.builder.kinds.nano_multi, sys; print('\\n'.join(sys.modules))")
    assert not {"numpy", "ase", "spglib", "mace.builder.nano_multi"} & loaded


def test_area_module_is_inline_safe():
    """BK4: importing mace.builder.nano_multi loads no ASE, spglib, scipy or optional package (inside functions)."""
    loaded = _modules("import mace.builder.nano_multi, sys; print('\\n'.join(sys.modules))")
    assert not {"scipy", "pandas", "pyarrow", "ase", "spglib", "rdkit", "pymatgen", "torch"} & loaded


def test_pb_n2_kinds_unchanged():
    """PB-N2's five kinds keep their place before these four (orders 10-50, then 60-90)."""
    b = _b()
    nano = [k.id for k in b.kinds() if k.placement and k.placement.category == "Build: Nanostructures"]
    assert nano == ["nano.tube", "nano.ribbon", "nano.wire", "nano.wulff", "nano.cluster", *KIND_IDS]


# --- shared fixtures and the test's own geometry ----------------------------------------------------------

def _sheet(cell, frac, numbers, z):
    """A 2D Structure from a 2 × 2 xy cell, fractional xy, numbers and heights."""
    from mace.core.structure import Structure
    np = _np()
    c = np.asarray(cell, float)
    pos = [[*(np.asarray(f, float) @ c), h] for f, h in zip(frac, z)]
    return Structure.from_cell(numbers, pos, ((*c[0], 0.0), (*c[1], 0.0), None), pbc=(True, True, False))


def _graphene120():
    """ASE's graphene() cell (γ = 120°) with nano.tube's bond."""
    from ase.build import graphene
    return _structure(graphene(a=A_G, vacuum=None), (True, True, False))


def _graphene60(numbers=(6, 6)):
    """The same lattice written here on the 60° pair: a1 = (a, 0), a2 = (a/2, a√3/2), atoms at (1/3, 1/3) and
    (2/3, 2/3)."""
    return _sheet([[A_G, 0.0], [A_G / 2, A_G * math.sqrt(3) / 2]], [(1 / 3, 1 / 3), (2 / 3, 2 / 3)], numbers,
                  [0.0, 0.0])


def _mos2(top=16):
    """A three-atom MX2 cell written here: a = 3.16 Å (120° cell), M at (1/3, 2/3, 0), X at (2/3, 1/3, ∓1.58)."""
    a = 3.16
    return _sheet([[a, 0.0], [-a / 2, a * math.sqrt(3) / 2]], [(1 / 3, 2 / 3), (2 / 3, 1 / 3), (2 / 3, 1 / 3)],
                  [42, 16, top], [0.0, -1.58, 1.58])


def _cylinder(positions):
    """(axial x, radius, angle) of 1D positions along x, about the line through the mean y and z."""
    np = _np()
    p = np.asarray(positions, float)
    y, z = p[:, 1] - p[:, 1].mean(), p[:, 2] - p[:, 2].mean()
    return p[:, 0], np.hypot(y, z), np.arctan2(z, y)


def _tube_rmsd(a, b, period, mirror=False):
    """The smallest RMS deviation over the proper rigid motions that keep a tube along x (a turn about the axis, a
    shift along it, and the half turn that reverses it) taking the atoms of ``a`` onto those of ``b`` (equal counts;
    each atom to its nearest, the axial coordinate modulo ``period``); ``mirror`` reflects ``a`` first."""
    np = _np()
    xa, ra, pa = _cylinder(a)
    xb, rb, pb = _cylinder(b)
    if mirror:
        pa = -pa
    best = math.inf
    for flip in (False, True):
        x1, p1 = (-xa, -pa) if flip else (xa, pa)
        for k in range(len(x1)):
            dx, dp = xb[0] - x1[k], pb[0] - p1[k]
            x2, p2 = x1 + dx, p1 + dp
            dax = (x2[:, None] - xb[None, :] + period / 2) % period - period / 2
            ang = (p2[:, None] - pb[None, :] + math.pi) % (2 * math.pi) - math.pi
            # the chord between the two angles at the radii
            d2 = dax ** 2 + ra[:, None] ** 2 + rb[None, :] ** 2 - 2 * ra[:, None] * rb[None, :] * np.cos(ang)
            best = min(best, float(np.sqrt(np.mean(np.clip(d2, 0, None).min(axis=1)))))
            if best < 1e-9:
                return best
    return best


def _hex_closed_forms(n, m, a):
    """The hand formulas of the docstring: (atoms per period, diameter, period)."""
    l2 = n * n + n * m + m * m
    dr = math.gcd(2 * n + m, 2 * m + n)
    c = a * math.sqrt(l2)
    return 2 * (2 * l2 // dr), c / math.pi, math.sqrt(3) * c / dr


# --- 2. nano.roll -----------------------------------------------------------------------------------------

# (n, m) -> the hand values for graphene, a = 2.4595 Å: (6, 6): l2 = 108, d_R = 18, 2N = 24, |C| = 25.559 Å,
# d = 8.136 Å, T = √3 |C| / 18 = 2.4595 Å; (10, 0): l2 = 100, d_R = 10, 2N = 40, d = 7.829 Å, T = 4.26 Å;
# (8, 4): l2 = 112, d_R = 4, 2N = 112, d = 8.285 Å, T = 11.271 Å
ROLLS = {(6, 6): (24, 8.136, 2.4595), (10, 0): (40, 7.829, 4.26), (8, 4): (112, 8.285, 11.271)}


@pytest.mark.parametrize("nm", sorted(ROLLS))
def test_roll_graphene_closed_forms_and_ase(nm):
    _ase()
    from ase.build import nanotube
    n, m = nm
    built = _run("nano.roll", {"roll.n": n, "roll.m": m}, _graphene120())
    s = built.structure
    count, diameter, period = _hex_closed_forms(n, m, A_G)
    assert count == ROLLS[nm][0] and abs(diameter - ROLLS[nm][1]) < 1e-3 and abs(period - ROLLS[nm][2]) < 1e-3
    assert s.periodicity == 1 and s.lattice[1:] == (None, None)
    assert len(s.numbers) == count and abs(s.lattice[0][0] - period) < 1e-9
    assert s.lattice[0][1:] == (0.0, 0.0)                     # 1D along +x (BK19)
    _, r, _ = _cylinder(s.positions)
    assert abs(2 * r.mean() - diameter) < 1e-9 and float(r.max() - r.min()) < 1e-9
    ase_tube = _structure(nanotube(n, m, bond=CC), (False, False, True))
    assert len(ase_tube.numbers) == count
    assert _tube_rmsd(s.positions, ase_tube.positions, period) < 1e-6
    if n != m and m != 0:                                     # chiral: the mirror image is not ASE's tube
        assert _tube_rmsd(s.positions, ase_tube.positions, period, mirror=True) > 0.1


def test_roll_equals_nano_tube():
    """The differential: nano.roll of graphene (bond 1.42 Å) equals PB-N2's nano.tube for the same (n, m)."""
    _ase()
    for n, m in ((5, 5), (9, 0), (6, 3)):
        a = _run("nano.roll", {"roll.n": n, "roll.m": m, "roll.length": 2}, _graphene120()).structure
        b = _run("nano.tube", {"tube.kind": "chiral", "tube.n": n, "tube.m": m, "tube.length": 2}).structure
        assert len(a.numbers) == len(b.numbers)
        assert abs(a.lattice[0][0] - b.lattice[0][0]) < 1e-9
        assert _tube_rmsd(a.positions, b.positions, a.lattice[0][0]) < 1e-6, (n, m)


def test_roll_same_tube_from_120_and_60_degree_cells():
    _ase()
    t1 = _run("nano.roll", {"roll.n": 6, "roll.m": 6}, _graphene120()).structure
    t2 = _run("nano.roll", {"roll.n": 6, "roll.m": 6}, _graphene60()).structure
    assert len(t1.numbers) == len(t2.numbers) == 24
    assert _tube_rmsd(t1.positions, t2.positions, t1.lattice[0][0]) < 1e-6


def _suite_sheet(name, tmp_path):
    """The suite's sheet (examples/suite/3-slab-2d/<name>/OPT), read by the CRYSTAL reader."""
    from mace.codes.crystal.read import CrystalRead
    src = REPO / "examples" / "suite" / "3-slab-2d" / name / "OPT" / f"{name}_opt.out.xz"
    out = tmp_path / f"{name}_opt.out"
    out.write_bytes(lzma.decompress(src.read_bytes()))
    s = CrystalRead().final_structure(out)
    assert s is not None and s.periodicity == 2
    return s


def test_roll_suite_graphene_armchair(tmp_path):
    """The suite's graphene (γ = 120°) and the 60° cell written here give the same (6, 6) armchair tube."""
    _ase()
    suite = _suite_sheet("graphene", tmp_path)
    np = _np()
    a = float(np.linalg.norm(suite.lattice[0]))
    t1 = _run("nano.roll", {"roll.n": 6, "roll.m": 6}, suite)
    s = t1.structure
    count, diameter, period = _hex_closed_forms(6, 6, a)
    assert len(s.numbers) == count == 24 and abs(s.lattice[0][0] - period) < 1e-6
    assert "armchair" in t1.summary
    cell = [[a, 0.0], [a / 2, a * math.sqrt(3) / 2]]
    other = _sheet(cell, [(1 / 3, 1 / 3), (2 / 3, 2 / 3)], (6, 6), [0.0, 0.0])
    t2 = _run("nano.roll", {"roll.n": 6, "roll.m": 6}, other).structure
    assert _tube_rmsd(s.positions, t2.positions, period) < 1e-6


def test_roll_hbn_alternates(tmp_path):
    _ase()
    np = _np()
    # three periods, so an atom's three neighbors are three atoms (in one period two are images of one atom)
    s = _run("nano.roll", {"roll.n": 6, "roll.m": 6, "roll.length": 3}, _suite_sheet("hBN", tmp_path)).structure
    nums = np.array(s.numbers)
    assert (nums == 5).sum() == (nums == 7).sum() == 36
    pos = np.asarray(s.positions)
    period = s.lattice[0][0]
    for i in range(len(pos)):                                # each atom's three nearest are the other element
        d = pos - pos[i]
        d[:, 0] = (d[:, 0] + period / 2) % period - period / 2
        near = np.argsort(np.linalg.norm(d, axis=1))[1:4]
        assert set(nums[near]) == {12 - nums[i]}, i


def test_roll_mos2_layers_and_inside():
    """MoS₂: the S layers at R ∓ 1.58 Å around the Mo layer at R = |C| / 2π; on a Janus MoSSe sheet roll.inside
    chooses which element is inside."""
    _ase()
    np = _np()
    n, m = 10, 10
    big_r = 3.16 * math.sqrt(n * n + n * m + m * m) / (2 * math.pi)       # = 8.714 Å
    s = _run("nano.roll", {"roll.n": n, "roll.m": m}, _mos2()).structure
    nums = np.array(s.numbers)
    _, r, _ = _cylinder(s.positions)
    assert np.allclose(r[nums == 42], big_r, atol=1e-9)
    assert sorted(set(np.round(r[nums == 16], 6))) == [round(big_r - 1.58, 6), round(big_r + 1.58, 6)]
    for inside, inner in (("bottom", 16), ("top", 34)):
        t = _run("nano.roll", {"roll.n": n, "roll.m": m, "roll.inside": inside}, _mos2(top=34)).structure
        tn = np.array(t.numbers)
        _, tr, _ = _cylinder(t.positions)
        outer = 34 if inner == 16 else 16
        assert np.allclose(tr[tn == inner], big_r - 1.58) and np.allclose(tr[tn == outer], big_r + 1.58), inside


def test_roll_rectangular_sheet_along_a_and_b():
    _ase()
    sheet = _sheet([[3.0, 0.0], [0.0, 4.0]], [(0.0, 0.0), (0.5, 0.5)], (6, 8), [0.0, 0.3])
    along_a = _run("nano.roll", {"roll.n": 5, "roll.m": 0}, sheet).structure      # C = 15 Å, T = b = 4 Å
    assert len(along_a.numbers) == 10 and abs(along_a.lattice[0][0] - 4.0) < 1e-9
    along_b = _run("nano.roll", {"roll.n": 0, "roll.m": 4}, sheet).structure      # C = 16 Å, T = a = 3 Å
    assert len(along_b.numbers) == 8 and abs(along_b.lattice[0][0] - 3.0) < 1e-9
    _, r, _ = _cylinder(along_b.positions)
    big_r = 16.0 / (2 * math.pi)
    assert sorted(set(round(x, 6) for x in r)) == [round(big_r - 0.15, 6), round(big_r + 0.15, 6)]


def test_roll_oblique_sheet_refused():
    _ase()
    np = _np()
    from mace.builder.moire import LATTICE_TOL
    a, b = np.array([3.0, 0.0]), np.array([1.234567, 3.7])
    # the test's own search: no (p, q) with |p|, |q| <= 5 is within the angle rule of C = a
    tol = math.sin(math.radians(LATTICE_TOL * 90.0))
    for p, q in itertools.product(range(-5, 6), repeat=2):
        t = p * a + q * b
        if (p, q) != (0, 0):
            assert abs(t @ a) / (np.linalg.norm(t) * 3.0) > tol
    sheet = _sheet([a, b], [(0.0, 0.0)], (6,), [0.0])
    got = _reasons("nano.roll", {"roll.n": 1, "roll.m": 0, "roll.max_period": 5}, sheet)
    assert got == [_nm().R_NANO_11.format(k=5, n=1, m=0)]


def test_roll_too_tight_names_a_larger_pair():
    _ase()
    nm = _nm()
    with pytest.raises(RefusedError) as exc:
        _run("nano.roll", {"roll.n": 2, "roll.m": 0}, _mos2())
    text = exc.value.refusals[0].reason
    r = 3.16 * 2 / (2 * math.pi)                               # |C| / 2π = 1.006 Å
    head = nm.R_NANO_12.split("{n_min}")[0].format(n=2, m=0, r=f"{r:.2f}", t="3.16")
    assert text.startswith(head), text
    k = int(text.rsplit("(", 1)[1].split(",")[0])
    assert k > 2 and k % 2 == 0 and text.endswith(f"({k}, 0)")
    _run("nano.roll", {"roll.n": k, "roll.m": 0}, _mos2())      # the named pair builds
    if k > 4:
        with pytest.raises(RefusedError):
            _run("nano.roll", {"roll.n": k - 2, "roll.m": 0}, _mos2())


def test_roll_zero_vector_refused():
    nm = _nm()
    assert [r.reason for r in nm.check_roll({"roll.n": 0, "roll.m": 0}, None, None)] == [nm.ROLL_ZERO]
    assert nm.check_roll({"roll.n": 0, "roll.m": 1}, None, None) == []
    _ase()                                       # without ASE the run's first reason is the missing package
    assert _reasons("nano.roll", {"roll.n": 0, "roll.m": 0}, _graphene60())[0] == nm.ROLL_ZERO


def test_roll_estimate_and_length():
    _ase()
    from mace.builder.nano_multi import roll_estimate
    est = roll_estimate(_graphene120(), {"roll.n": 8, "roll.m": 4, "roll.length": 3})
    built = _run("nano.roll", {"roll.n": 8, "roll.m": 4, "roll.length": 3}, _graphene120()).structure
    assert est.n_atoms == len(built.numbers) == 3 * 112
    assert abs(est.cell[0][0] - built.lattice[0][0]) < 1e-9


# --- 3. nano.carve ----------------------------------------------------------------------------------------

def _cell(name):
    """The crystals written here: fcc Cu (a = 3.61 Å, cubic), rock salt NaCl (a = 5.64 Å, cubic), wurtzite ZnO
    (a = 3.25 Å, c = 5.20 Å)."""
    from ase.build import bulk
    atoms = {"cu": lambda: bulk("Cu", "fcc", a=3.61, cubic=True),
             "nacl": lambda: bulk("NaCl", "rocksalt", a=5.64, cubic=True),
             "zno": lambda: bulk("ZnO", "wurtzite", a=3.25, c=5.20)}[name]()
    return _structure(atoms, (True, True, True))


def _brute_sphere(source, center, radius):
    """The atoms x + n1 a + n2 b + n3 c within radius + 1e-6 Å of center, counted per element by a plain loop."""
    np = _np()
    lat = np.asarray(source.lattice, float)
    n = int(math.ceil(radius / min(np.linalg.norm(lat, axis=1)) * 2)) + 2
    counts = {}
    for n1, n2, n3 in itertools.product(range(-n, n + 1), repeat=3):
        t = n1 * lat[0] + n2 * lat[1] + n3 * lat[2]
        for z, x in zip(source.numbers, source.positions):
            if np.linalg.norm(np.asarray(x) + t - center) <= radius + 1e-6:
                counts[z] = counts.get(z, 0) + 1
    return counts


def _counts(s):
    out = {}
    for z in s.numbers:
        out[z] = out.get(z, 0) + 1
    return out


@pytest.mark.parametrize("name,radius", [("cu", 6.0), ("nacl", 7.0), ("zno", 6.5)])
def test_carve_sphere_equals_loop(name, radius):
    _ase()
    np = _np()
    src = _cell(name)
    s = _run("nano.carve", {"carve.radius": radius}, src).structure
    assert s.periodicity == 0
    assert _counts(s) == _brute_sphere(src, np.asarray(src.positions[0]), radius)
    assert float(np.max(np.linalg.norm(np.asarray(s.positions), axis=1))) <= radius + 1e-6   # centered on atom 1


def test_carve_center_variants():
    _ase()
    np = _np()
    src = _cell("nacl")
    lat = np.asarray(src.lattice)
    cl = next(i for i, z in enumerate(src.numbers) if z == 17)
    # the Python surface ("plan") numbers atoms from 0; the CLI and the GUI from 1
    cases = [({"carve.center": "atom", "carve.site": [cl]}, np.asarray(src.positions[cl])),
             ({"carve.center": "cell"}, 0.5 * lat.sum(axis=0)),
             ({"carve.center": "position", "carve.position": [0.25, 0.25, 0.25]}, 0.25 * lat.sum(axis=0))]
    for vals, center in cases:
        s = _run("nano.carve", {"carve.radius": 6.0, **vals}, src).structure
        assert _counts(s) == _brute_sphere(src, center, 6.0), vals


# ASE's Octahedron(L, c) for odd L is centered on an atom with the (111) planes at (L - 1)/2 × a/√3 and the (100)
# planes at (L - 1 - c) × a/2 (ase/cluster/octahedron.py); a = 3.61 Å:
# L = 5, c = 1: (111) at 2 × 2.0842 = 4.1685 Å, (100) at 3 × 1.805 = 5.415 Å, (2·125 + 5)/3 - 6 = 79 atoms
# L = 7, c = 2: (111) at 3 × 2.0842 = 6.2527 Å, (100) at 4 × 1.805 = 7.22 Å, (2·343 + 7)/3 - 6·5 = 201 atoms
@pytest.mark.parametrize("length,cutoff,count", [(5, 1, 79), (7, 2, 201)])
def test_carve_truncated_octahedron_equals_ase(length, cutoff, count):
    _ase()
    from ase.cluster import Octahedron
    a = 3.61
    d111 = (length - 1) / 2 * a / math.sqrt(3)
    d100 = (length - 1 - cutoff) * a / 2
    facets = f"1 0 0: {d100:.6f}; 1 1 1: {d111:.6f}"
    s = _run("nano.carve", {"carve.shape": "facets", "carve.facets": facets}, _cell("cu")).structure
    ref = Octahedron("Cu", length, cutoff=cutoff, latticeconstant=a)
    assert len(ref) == len(s.numbers) == count
    np = _np()
    p = np.asarray(s.positions)
    q = ref.positions - ref.positions.mean(axis=0)
    assert np.allclose(np.sort(np.linalg.norm(p, axis=1)), np.sort(np.linalg.norm(q, axis=1)), atol=1e-6)


def test_carve_whole_forms_or_single_planes():
    """{100} with whole forms is a cube; the six planes written out without them give the same cube."""
    _ase()
    src = _cell("cu")
    cube = _run("nano.carve", {"carve.shape": "facets", "carve.facets": "1 0 0: 3.7"}, src).structure
    six = "\n".join(f"{h} {k} {l}: 3.7" for h, k, l in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1),
                                                        (0, 0, -1)))
    same = _run("nano.carve", {"carve.shape": "facets", "carve.facets": six, "carve.symmetric": False}, src).structure
    # a cube of half-edge 3.7 Å holds the fcc points with |x|, |y|, |z| <= 3.7: 5 planes of 1.805 Å spacing each way,
    # (5³ + 1)/2 = 63 of the 125 points of a 5 × 5 × 5 grid (those with an even coordinate sum)
    assert len(cube.numbers) == len(same.numbers) == 63


def test_carve_stoichiometric_rock_salt():
    _ase()
    loose = _run("nano.carve", {"carve.radius": 7.0}, _cell("nacl")).structure
    c = _counts(loose)
    assert c[11] != c[17]                                    # the plain sphere is not neutral
    s = _run("nano.carve", {"carve.radius": 7.0, "carve.stoichiometric": True}, _cell("nacl")).structure
    k = _counts(s)
    assert k[11] == k[17] == min(c[11], c[17])


def _own_neighbors(positions, cutoff):
    np = _np()
    p = np.asarray(positions, float)
    d = np.linalg.norm(p[:, None] - p[None], axis=-1)
    return [(row < cutoff).sum() - 1 for row in d]


def test_carve_min_neighbors():
    """Diamond (a = 3.567 Å, written here): bonded within 1.15 × (2 × 0.76 Å covalent) = 1.748 Å (the bond rule),
    nearest neighbors at 1.545 Å; a 4 Å sphere leaves singly bonded atoms, carve.min_neighbors = 2 removes them, and
    again those it leaves with one neighbor, as the test's own loop does."""
    _ase()
    np = _np()
    from ase.build import bulk
    src = _structure(bulk("C", "diamond", a=3.567, cubic=True), (True, True, True))
    plain = _run("nano.carve", {"carve.radius": 4.0}, src).structure
    assert min(_own_neighbors(plain.positions, 1.748)) == 1
    pruned = _run("nano.carve", {"carve.radius": 4.0, "carve.min_neighbors": 2}, src).structure
    assert min(_own_neighbors(pruned.positions, 1.748)) >= 2
    pos = np.asarray(plain.positions)
    alive = np.ones(len(pos), bool)
    while True:
        nb = _own_neighbors(pos[alive], 1.748)
        low = [i for i, c in zip(np.flatnonzero(alive), nb) if c < 2]
        if not low:
            break
        alive[low] = False
    assert alive.sum() == len(pruned.numbers) < len(plain.numbers)


def test_carve_refusals():
    _ase()
    nm = _nm()
    rs = _cell("nacl")
    # the tetrahedral hole of rock salt is √3/4 × 5.64 = 2.442 Å from its nearest atoms
    assert _reasons("nano.carve", {"carve.center": "position", "carve.position": [0.25, 0.25, 0.25],
                                   "carve.radius": 2.0}, rs) == [nm.R_NANO_8]
    bad = _reasons("nano.carve", {"carve.shape": "facets", "carve.facets": "1 0 0: 5\n1 1: 4"}, rs)
    assert nm.R_NANO_9.format(n=2) in bad
    assert _reasons("nano.carve", {"carve.shape": "facets", "carve.facets": "1 0 0: 5", "carve.symmetric": False},
                    rs) == [nm.R_NANO_10]
    assert _reasons("nano.carve", {"carve.shape": "facets", "carve.facets": "0 0 1: 5\n0 0 -1: 5",
                                   "carve.symmetric": False}, rs) == [nm.R_NANO_10]
    # four normals of full rank on one plane (x + y + z = 1): Qhull's flat initial simplex, the same refusal
    assert _reasons("nano.carve", {"carve.shape": "facets", "carve.facets": "1 0 0: 5\n0 1 0: 5\n0 0 1: 5\n2 2 -1: 5",
                                   "carve.symmetric": False}, rs) == [nm.R_NANO_10]


def test_carve_wrong_periodicity():
    _ase()
    with pytest.raises(RefusedError):
        _run("nano.carve", {}, _graphene60())


# --- 4. the groupings and nano.compose ------------------------------------------------------------------

def _ico(n_shells, el="Au"):
    from ase.cluster import Icosahedron
    return _structure(Icosahedron(el, n_shells), (False, False, False))


def _own_layers(positions, cutoff):
    """Peeling by coordination (the brief's decision 5), written here: layer sizes from the center outward."""
    np = _np()
    p = np.asarray(positions, float)
    d = np.linalg.norm(p[:, None] - p[None], axis=-1)
    adj = (d < cutoff) & (d > 0.1)
    ref = adj.sum(axis=1).max()
    alive = np.ones(len(p), bool)
    sizes, layer = [], np.zeros(len(p), int)
    while alive.any():
        c = (adj & alive[None, :]).sum(axis=1)
        low = alive & (c < ref)
        if not low.any() or low.sum() == alive.sum():
            low = alive.copy()
        sizes.append(int(low.sum()))
        layer[low] = len(sizes)
        alive &= ~low
    top = len(sizes)
    return sizes[::-1], top + 1 - layer


def _own_shells(positions, cutoff, tol=0.05):
    """Distance shells from the centroid with equal coordination, written here: [(atoms, distance)] outward."""
    np = _np()
    p = np.asarray(positions, float)
    r = np.linalg.norm(p - p.mean(axis=0), axis=1)
    d = np.linalg.norm(p[:, None] - p[None], axis=-1)
    coord = ((d < cutoff) & (d > 0.1)).sum(axis=1)
    out = []
    for c in sorted(set(coord)):
        rs = sorted(r[coord == c])
        group = [rs[0]]
        for x in rs[1:]:
            if x - group[0] <= tol:
                group.append(x)
            else:
                out.append((len(group), float(np.mean(group))))
                group = [x]
        out.append((len(group), float(np.mean(group))))
    return [k for k, _ in sorted(out, key=lambda t: t[1])]


@pytest.mark.parametrize("shells,layers,distance_shells", [
    (3, [1, 12, 42], [1, 12, 30, 12]),
    (4, [1, 12, 42, 92], [1, 12, 30, 12, 20, 60, 12])])
def test_icosahedron_layers_and_shells(shells, layers, distance_shells):
    """Mackay layers 10k² + 2 (12, 42, 92) and the distance shells inside them, both counted here from ASE's
    positions (Au, neighbors within 3.2 Å), against the report of nano.compose."""
    _ase()
    src = _ico(shells)
    own_sizes, own_layer = _own_layers(src.positions, 3.2)
    assert own_sizes == layers and [10 * k * k + 2 for k in range(1, len(layers))] == layers[1:]
    assert _own_shells(src.positions, 3.2) == distance_shells
    built = _run("nano.compose", {"compose.mode": "random", "compose.ratio": "Au=1"}, src)
    info = built.info
    assert [x["atoms"] for x in info["layers"]] == layers
    assert [x["atoms"] for x in info["shells"]] == distance_shells
    for sh in info["shells"]:                                  # each shell's layer is the peeling's
        assert {int(own_layer[i]) for i in sh["indices"]} == {sh["layer"]}
    assert sum(len(sh["indices"]) for sh in info["shells"]) == len(src.numbers)


def _lr(fractions, n):
    """The largest-remainder counts written here."""
    els = sorted(fractions)
    exact = {e: fractions[e] * n for e in els}
    c = {e: int(math.floor(exact[e])) for e in els}
    for e in sorted(els, key=lambda e: (-(exact[e] - c[e]), e))[:n - sum(c.values())]:
        c[e] += 1
    return c


@pytest.mark.parametrize("ratio,fr", [("Au=0.5, Pd=0.5", {"Au": 0.5, "Pd": 0.5}),
                                      ("Au=0.25 Pd=0.75", {"Au": 0.25, "Pd": 0.75})])
def test_random_alloy_counts_and_seed(ratio, fr):
    _ase()
    src = _ico(4)
    a = _run("nano.compose", {"compose.ratio": ratio, "seed": 11}, src)
    want = {79 if e == "Au" else 46: c for e, c in _lr(fr, 147).items()}
    assert _counts(a.structure) == want
    again = _run("nano.compose", {"compose.ratio": ratio, "seed": 11}, src).structure
    other = _run("nano.compose", {"compose.ratio": ratio, "seed": 12}, src).structure
    assert again.numbers == a.structure.numbers and other.numbers != a.structure.numbers
    assert a.structure.positions == src.positions and a.structure.periodicity == 0


def test_core_shell_by_layers():
    _ase()
    src = _ico(4)
    one = _run("nano.compose", {"compose.mode": "core_shell", "compose.core": ["Au"], "compose.shell": ["Pd"]},
               src).structure
    assert _counts(one) == {79: 55, 46: 92}
    two = _run("nano.compose", {"compose.mode": "core_shell", "compose.core": ["Au"], "compose.shell": ["Pd"],
                                "compose.shell_layers": 2}, src).structure
    assert _counts(two) == {79: 13, 46: 134}


def test_core_shell_by_thickness():
    _ase()
    np = _np()
    from scipy.spatial import ConvexHull
    src = _ico(4)
    p = np.asarray(src.positions)
    hull = ConvexHull(p)
    depth = np.min(-(p @ hull.equations[:, :3].T + hull.equations[:, 3]), axis=1)
    for t in (1.0, 3.0):
        s = _run("nano.compose", {"compose.mode": "core_shell", "compose.core": ["Au"], "compose.shell": ["Pt"],
                                  "compose.shell_by": "thickness", "compose.shell_thickness": t}, src).structure
        assert _counts(s).get(78, 0) == int((depth <= t + 1e-9).sum()), t


def test_core_shell_layers_refused_on_a_single_wall_tube():
    _ase()
    tube = _run("nano.tube", {"tube.n": 5, "tube.length": 2}).structure
    assert _reasons("nano.compose", {"compose.mode": "core_shell", "compose.core": ["C"], "compose.shell": ["Si"]},
                    tube) == [_nm().R_NANO_18]
    by_t = _run("nano.compose", {"compose.mode": "core_shell", "compose.core": ["C"], "compose.shell": ["Si"],
                                 "compose.shell_by": "thickness"}, tube).structure
    assert by_t.periodicity == 1 and set(by_t.numbers) == {14}


@pytest.mark.parametrize("direction,axis", [([0, 0, 1], 2), ([1, 0, 0], 0)])
def test_janus_halves(direction, axis):
    _ase()
    np = _np()
    src = _ico(4)
    s = _run("nano.compose", {"compose.mode": "janus", "compose.ratio": "Au=0.5, Pt=0.5",
                              "compose.direction": direction, "seed": 3}, src).structure
    nums = np.array(s.numbers)
    x = np.asarray(s.positions)[:, axis]
    assert _counts(s) == {79: 74, 78: 73}                    # 73.5 each: the tie goes to Au (alphabetical)
    assert x[nums == 79].max() <= x[nums == 78].min() + 0.05 + 1e-9    # Au below the plane, Pt above


def _carved_cu():
    return _run("nano.carve", {"carve.radius": 6.0}, _cell("cu")).structure


def test_ordered_layers_alternate_001():
    """"Cu Au" along [0, 0, 1] on a carved fcc particle: every (002) plane is one element, alternating (L1₀)."""
    _ase()
    np = _np()
    src = _carved_cu()
    s = _run("nano.compose", {"compose.mode": "layers", "compose.sequence": "Cu Au"}, src).structure
    z = np.round(np.asarray(s.positions)[:, 2], 4)
    planes = sorted(set(z))
    assert len(planes) > 3 and np.allclose(np.diff(planes), 3.61 / 2)
    for k, plane in enumerate(planes):
        assert set(np.array(s.numbers)[z == plane]) == {29 if k % 2 == 0 else 79}, plane


def test_by_shell_and_picked_atoms():
    _ase()
    src = _ico(3)
    s = _run("nano.compose", {"compose.mode": "shells", "compose.assign": "2: Pd\n4: Pt"}, src)
    same = _run("nano.compose", {"compose.mode": "shells", "compose.assign": "2: Pd; 4: Pt"}, src)
    assert same.structure.numbers == s.structure.numbers               # the GUI's one-line form
    shells = s.info["shells"]
    nums = s.structure.numbers
    assert {nums[i] for i in shells[1]["indices"]} == {46} and {nums[i] for i in shells[3]["indices"]} == {78}
    assert {nums[i] for i in shells[0]["indices"] + shells[2]["indices"]} == {79}
    picked = _run("nano.compose", {"compose.mode": "atoms", "compose.atoms": [0, 4], "compose.element": ["Ag"]},
                  src).structure
    assert [i for i, z in enumerate(picked.numbers) if z == 47] == [0, 4]


def test_replace_changes_one_element():
    _ase()
    src = _run("nano.carve", {"carve.radius": 6.0}, _cell("nacl")).structure
    s = _run("nano.compose", {"compose.replace": ["Na"], "compose.ratio": "Na=0.5, K=0.5", "seed": 1}, src).structure
    before, after = _counts(src), _counts(s)
    assert after[17] == before[17] and after[11] + after[19] == before[11]
    assert after == {17: before[17], **{11 if e == "Na" else 19: c
                                        for e, c in _lr({"Na": 0.5, "K": 0.5}, before[11]).items()}}
    assert all(z == 17 for z0, z in zip(src.numbers, s.numbers) if z0 == 17)


def test_wire_and_tube_stay_1d_and_the_janus_rule():
    _ase()
    nm = _nm()
    tube = _run("nano.tube", {"tube.n": 6, "tube.length": 3}).structure
    s = _run("nano.compose", {"compose.mode": "janus", "compose.ratio": "B=0.5, N=0.5"}, tube).structure
    assert s.periodicity == 1 and s.lattice == tube.lattice
    assert _reasons("nano.compose", {"compose.mode": "janus", "compose.ratio": "B=0.5, N=0.5",
                                     "compose.direction": [1, 0, 0]}, tube) == [nm.R_NANO_17]
    from ase.build import bulk
    wire = _run("nano.wire", {"wire.radius": 5.0}, _structure(bulk("Cu", "fcc", a=3.61), (True,) * 3)).structure
    w = _run("nano.compose", {"compose.ratio": "Cu=0.5, Ni=0.5", "seed": 2}, wire).structure
    assert w.periodicity == 1 and _counts(w) == {29: len(wire.numbers) - len(wire.numbers) // 2,
                                                 28: len(wire.numbers) // 2}


def test_compose_refusals():
    _ase()
    nm = _nm()
    src = _ico(3)
    assert _reasons("nano.compose", {"compose.ratio": "Au=0.5, Pd=0.4"}, src) == [nm.R_NANO_13.format(s="0.9")]
    assert _reasons("nano.compose", {"compose.ratio": "Au 0.5"}, src) == [nm.RATIO_TEXT]
    assert _reasons("nano.compose", {"compose.replace": ["Pd"], "compose.ratio": "Au=1"}, src) == [
        nm.R_NANO_14.format(el="Pd")]
    assert _reasons("nano.compose", {"compose.mode": "shells", "compose.assign": "2: Pd\nnine: Pt"}, src) == [
        nm.R_NANO_15.format(n=2, k=4)]
    assert _reasons("nano.compose", {"compose.mode": "shells", "compose.assign": "5: Pd"}, src) == [
        nm.R_NANO_15.format(n=1, k=4)]
    assert _reasons("nano.compose", {"compose.mode": "layers", "compose.sequence": "Cu Qq"}, src) == [
        nm.SEQUENCE_TEXT]
    assert _reasons("nano.compose", {"compose.mode": "janus", "compose.ratio": "Au=1",
                                     "compose.direction": [0, 0, 0]}, src) == [nm.DIRECTION_ZERO]
    assert nm.R_NANO_16 == "Select the atoms to change first"
    with pytest.raises(RefusedError) as exc:
        nm.compose(src, {"compose.mode": "atoms", "compose.element": ["Ag"]})
    assert [r.reason for r in exc.value.refusals] == [nm.R_NANO_16]
    with pytest.raises(RefusedError):                       # a 3D source is the substitution enumeration's
        _run("nano.compose", {"compose.ratio": "Cu=1"}, _cell("cu"))


def test_compose_replay_exact():
    _ase()
    from mace.builder import record
    src = _ico(3)
    built = _run("nano.compose", {"compose.ratio": "Au=0.5, Pd=0.5", "seed": 42}, src)
    assert record.rebuild(built.structure.origin, source=src).verdict == "same"


# --- 5. nano.orderings -----------------------------------------------------------------------------------

@pytest.mark.parametrize("shells,count", [(2, 4), (3, 16)])
def test_orderings_counts_and_order(shells, count):
    """Two elements on the 13-atom (two shells) and 55-atom (four shells) icosahedron: 2² and 2⁴ arrangements, in
    the product order of the elements as given (shell 1 first)."""
    _ase()
    from mace.builder.nano_multi import ordering, orderings, orderings_estimate
    src = _ico(shells)
    vals = {"orderings.elements": ("Au", "Pd")}
    got = list(orderings(src, vals))
    n_shells = {2: 2, 3: 4}[shells]
    assert len(got) == count == 2 ** n_shells
    assert [v["shells"] for _, v in got] == [" ".join(t) for t in itertools.product(("Au", "Pd"), repeat=n_shells)]
    assert [v["shells"] for _, v in orderings(src, vals)] == [v["shells"] for _, v in got]      # stable
    est = orderings_estimate(src, vals)
    assert (est.count, est.count_is_bound) == (count, False)
    for s, v in got:
        assert ordering(src, vals, v).numbers == s.numbers
        assert v["label"].endswith(f"-{[x['shells'] for _, x in got].index(v['shells']) + 1}")


def test_orderings_window():
    _ase()
    from mace.builder.nano_multi import orderings, orderings_estimate
    src = _ico(3)                                            # shells of 1, 12, 30, 12 atoms
    sizes = [1, 12, 30, 12]
    vals = {"orderings.elements": ("Au", "Pd"), "orderings.fraction_min": 0.3, "orderings.fraction_max": 0.6}
    want = [t for t in itertools.product(("Au", "Pd"), repeat=4)
            if 0.3 <= sum(n for n, e in zip(sizes, t) if e == "Au") / 55 <= 0.6]
    got = [v["shells"] for _, v in orderings(src, vals)]
    assert got == [" ".join(t) for t in want] and 0 < len(got) < 16
    assert orderings_estimate(src, vals).count_is_bound is True
    assert _reasons("nano.orderings", {"orderings.elements": ["Au", "Pd"], "orderings.fraction_min": 0.7,
                                       "orderings.fraction_max": 0.2}, src)[0] == _nm().WINDOW_TEXT


def test_orderings_job_and_cap(tmp_path):
    _ase()
    from mace import builder
    from mace.builder import jobs
    src = _ico(3)
    kind = builder.get("nano.orderings")
    full = jobs.run(kind, out=tmp_path / "all", source=src, values={"orderings.elements": ["Au", "Pd"]})
    assert full["count"] == 16 and full["capped"] is False
    capped = jobs.run(kind, out=tmp_path / "cap", source=src,
                      values={"orderings.elements": ["Au", "Pd"], "jobs.max_candidates": 5})
    assert capped["count"] == 5 and capped["capped"] is True


def test_orderings_three_elements_and_replace():
    _ase()
    from mace.builder.nano_multi import orderings
    src = _run("nano.carve", {"carve.radius": 4.0}, _cell("nacl")).structure
    vals = {"orderings.elements": ("Na", "K", "Rb"), "orderings.replace": ("Na",)}
    got = list(orderings(src, vals))
    from mace.builder.nano_multi import shells_of
    na_shells = [sh for sh in shells_of(src, 0.05) if sh["element"] == "Na"]
    assert len(got) == 3 ** len(na_shells)
    for s, _ in got:
        assert all(z == 17 for z0, z in zip(src.numbers, s.numbers) if z0 == 17)


# --- 6. the real invocation path (mace_cli) -------------------------------------------------------------

def _cli(*args, cwd):
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["PYTHONPATH"] = str(REPO)
    return subprocess.run([sys.executable, str(REPO / "mace_cli"), "--no-banner", *args], capture_output=True,
                          text=True, timeout=300, env=env, cwd=str(cwd))


def test_cli_carve_compose_roll_orderings(tmp_path):
    _ase()
    from ase.build import bulk, graphene
    from ase.io import read, write
    write(tmp_path / "nacl.cif", bulk("NaCl", "rocksalt", a=5.64, cubic=True))
    p = _cli("build", "run", "nano.carve", "--input", "nacl.cif", "--carve-radius", "8", "--out", "p.extxyz",
             cwd=tmp_path)
    assert p.returncode == 0, p.stdout + p.stderr
    q = _cli("build", "run", "nano.compose", "--input", "p.extxyz", "--compose-mode", "core_shell",
             "--compose-core", "Na", "--compose-shell", "K", "--compose-replace", "Na", "--out", "q.extxyz",
             cwd=tmp_path)
    assert q.returncode == 0, q.stdout + q.stderr
    for name in ("p.extxyz", "q.extxyz"):
        atoms = read(tmp_path / name)
        assert not any(atoms.pbc), name
    assert "K" in read(tmp_path / "q.extxyz").get_chemical_symbols()
    g = graphene(a=A_G, vacuum=10.0)
    g.pbc = (True, True, False)
    write(tmp_path / "g.extxyz", g)
    r = _cli("build", "run", "nano.roll", "--input", "g.extxyz", "--roll-n", "6", "--roll-m", "6", "--out",
             "t.extxyz", cwd=tmp_path)
    assert r.returncode == 0, r.stdout + r.stderr
    assert len(read(tmp_path / "t.extxyz")) == 24
    o = _cli("build", "run", "nano.orderings", "--input", "p.extxyz", "--orderings-elements", "Na,K",
             "--orderings-replace", "Na", "--jobs-max-candidates", "4", "--out", "job", cwd=tmp_path)
    assert o.returncode == 0, o.stdout + o.stderr
    job = json.loads((tmp_path / "job" / "job.json").read_text())
    assert job["count"] == 4 and job["kind"] == "nano.orderings"


def test_cli_build_list_names_the_four(tmp_path):
    _ase()                                       # the listing groups the kinds whose components are installed
    p = _cli("build", "list", cwd=tmp_path)
    assert p.returncode == 0, p.stderr
    text = p.stdout
    at = text.index("Nanostructures")
    for kid in KIND_IDS:
        assert kid in text[at:], kid


# --- 7. the GUI form (builder_routes._form): the Not-set lines --------------------------------------------

class _State:
    test_hooks = False

    def __init__(self, root):
        self.root = root


class _Handler:
    """What ``builder_routes._form`` reads of a request handler (tests/test_bld_kinds_ux.py's twin)."""

    def __init__(self, root):
        self.state = _State(root)

    def _json(self, obj, status=200):
        assert status == 200, obj
        return json.loads(json.dumps(obj))


def form(tmp_path, kind_id, values=None):
    from mace.gui import builder_routes
    return builder_routes._form(_Handler(tmp_path), kind_id, {"values": values or {}})


def test_form_not_set_lines(tmp_path):
    carve = {x["key"]: x for x in form(tmp_path, "nano.carve")["fields"]}
    assert carve["carve.site"]["default"]["line"] == "Not set: atom 1"
    compose = {x["key"]: x for x in form(tmp_path, "nano.compose")["fields"]}
    assert compose["compose.replace"]["default"]["line"] == "Not set: every atom"
    assert compose["seed"]["default"]["line"] == "Not set: random"
    orders = {x["key"]: x for x in form(tmp_path, "nano.orderings")["fields"]}
    assert orders["orderings.replace"]["default"]["line"] == "Not set: every atom"


def test_summaries_are_the_readout_clauses():
    """The GUI readout shows a summary's clauses after its first (builder_routes._readout): the basis and the tube
    type, the size, the crystal's ratio and the counts with their fractions."""
    _ase()
    roll = _run("nano.roll", {"roll.n": 6, "roll.m": 6}, _graphene60()).summary.split("; ")
    assert roll[1] == "(6, 6) armchair tube, (n, m) as chiral indices" and roll[2].endswith(" Å across")
    assert roll[0] == "C24, 24 atoms, period 2.460 Å"            # the first clause: the readout's own line has it
    rect = _sheet([[3.0, 0.0], [0.0, 4.0]], [(0.0, 0.0)], (6,), [0.0])
    assert _run("nano.roll", {"roll.n": 5, "roll.m": 0}, rect).summary.split("; ")[1] == (
        "(5, 0) tube, (n, m) on the sheet's a and b")
    carve = _run("nano.carve", {"carve.radius": 6.0}, _cell("nacl")).summary.split("; ")
    assert carve[2] == "the crystal's ratio is ClNa" and carve[1].endswith(" Å across")
    comp = _run("nano.compose", {"compose.mode": "core_shell", "compose.core": ["Au"], "compose.shell": ["Pd"]},
                _ico(4)).summary.split("; ")
    # 55 / 147 = 37.4 %, 92 / 147 = 62.6 %
    assert comp == ["Au55Pd92, 147 atoms", "Au 55 (37.4 %), Pd 92 (62.6 %)", "92 atoms changed"]
