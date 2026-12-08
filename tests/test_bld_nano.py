"""The nanostructure kinds (BUILDER §15.7, PB-N2): nano.tube, nano.ribbon, nano.wire, nano.wulff, nano.cluster.

Sources of the expected values (VERIFY_RULES V2):
- atom counts and geometry: the live ASE call with the same arguments (a differential oracle: the same count
  and, up to 200 atoms, the same multiset of interatomic distances to 1e-9 Å, i.e. a rigid motion), and the
  hand calculations written out next to each closed-form case;
- ``MAX_BUILD_ATOMS`` and every refusal text: read from ``mace.builder.cell``/``mace.builder.nano`` (BK104),
  never copied; the size text compared with ``cell``'s own message for the same count;
- ASE's 6,000-atom tube limit: ``ase/build/tube.py`` (``nk = 6000``), pinned by calling the live ASE on both
  sides of it;
- the wire: a brute-force reading of its definition written here (a plain triple loop over translations; no
  helper shared with ``mace.builder.nano``);
- the Wulff ratio bound: the PB-N2 step-0 grid cited in ``test_wulff_ratio_bound``.
Cases that build need ASE (``importorskip``); the declaration, spec, closed-form and refusal-text cases do not.
"""
import itertools
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from mace.core.refusal import RefusedError

REPO = Path(__file__).resolve().parents[1]
KIND_IDS = ("nano.tube", "nano.ribbon", "nano.wire", "nano.wulff", "nano.cluster")


def _b():
    from mace import builder
    return builder


def _nano():
    from mace.builder import nano
    return nano


def _ase():
    return pytest.importorskip("ase")


def _run(kind_id, values, source=None):
    b = _b()
    return b.run(b.get(kind_id), values=values, source=source)


def _refusal(kind_id, values, source=None):
    with pytest.raises(RefusedError) as exc:
        _run(kind_id, values, source)
    return [r.reason for r in exc.value.refusals]


def _dists(positions):
    import numpy as np
    p = np.asarray(positions, float)
    d = np.sqrt(((p[:, None, :] - p[None, :, :]) ** 2).sum(-1))
    return np.sort(d[np.triu_indices(len(p), 1)])


def _same_shape(structure, atoms):
    """Same count, same elements, and up to 200 atoms the same sorted interatomic distances (a rigid motion)."""
    import numpy as np
    assert len(structure.numbers) == len(atoms)
    assert sorted(structure.numbers) == sorted(int(z) for z in atoms.numbers)
    if len(atoms) <= 200:
        assert np.allclose(_dists(structure.positions), _dists(atoms.positions), atol=1e-9, rtol=0)


def test_ase_version_logged():
    ase = _ase()
    print("ASE", ase.__version__)


# --- 1. declarations ----------------------------------------------------------------------------------

DECLARED = {   # BUILDER.md §15.7 rows (:847-851) and PB-N2 §1.1
    "nano.tube": ("Nanotube", (), (1,), "tube", 10, "always"),
    "nano.ribbon": ("Nanoribbon", (), (1,), "ribbon", 20, "always"),
    "nano.wire": ("Nanowire from bulk", (3,), (1,), "wire", 30, "structure"),
    "nano.wulff": ("Wulff nanoparticle", (), (0,), "wulff", 40, "always"),
    "nano.cluster": ("Cluster (icosahedron, octahedron, decahedron)", (), (0,), "cluster", 50, "always"),
}


@pytest.mark.parametrize("kind_id", KIND_IDS)
def test_kind_declaration(kind_id):
    k = _b().get(kind_id)
    title, accepts, produces, name, order, when = DECLARED[kind_id]
    assert (k.title, k.group, k.accepts, k.produces) == (title, "nano", accepts, produces)
    assert (k.components, k.pool, k.seeded, k.replay, k.replay_tol, k.calling) == (
        ("ase",), False, False, "exact", None, "structure")
    assert k.fn == f"mace.builder.nano:{name}" and k.estimate == f"mace.builder.nano:{name}_estimate"
    assert (k.panel, k.mcp_tool, k.cli_command, k.alias, k.action_ids) == (None, None, None, None, ())
    p = k.placement
    assert (p.category, p.order, p.when) == ("Build: Nanostructures", order, when)


# key -> (type, default, min, max, units, visible field/value or None); BUILDER.md :876-899 and PB-N2 §1.7 (c);
# wulff.e* min 0.01 J/m²: PB-N2 decision 2 (strictly positive; a design value); cluster.cutoff max 24 = (50 - 1) // 2
# the order and the counts' units (unit cells, atoms, layers, ...): UX-BLD1 §1.2 (labels and units only)
SPECS = {
    "nano.tube": {
        "tube.element": ("elements", ("C",), None, None, None, None),
        "tube.kind": ("choice", "armchair", None, None, None, None),
        "tube.n": ("int", 6, 1, 50, None, None),
        "tube.m": ("int", 0, 0, 50, None, ("tube.kind", "chiral")),
        "tube.length": ("int", 1, 1, 100, "unit cells", None),
        "tube.bond": ("float", 1.42, 0.5, 4.0, "Å", None),
    },
    "nano.ribbon": {
        "ribbon.edge": ("choice", "zigzag", None, None, None, None),
        "ribbon.width": ("int", 3, 1, 50, None, None),
        "ribbon.length": ("int", 1, 1, 100, "unit cells", None),
        "ribbon.saturated": ("bool", False, None, None, None, None),
    },
    "nano.wire": {
        "wire.direction": ("triple_i", (0, 0, 1), None, None, None, None),
        "wire.radius": ("float", 8.0, 2.0, 50.0, "Å", None),
        "wire.length": ("int", 1, 1, 50, "axis periods", None),
    },
    "nano.wulff": {
        "wulff.element": ("elements", None, None, None, None, None),
        "wulff.structure": ("choice", "fcc", None, None, None, None),
        "wulff.e100": ("float", None, 0.01, None, "J/m²", None),
        "wulff.e110": ("float", None, 0.01, None, "J/m²", None),
        "wulff.e111": ("float", None, 0.01, None, "J/m²", None),
        "wulff.size": ("int", 100, 10, 20000, "atoms", None),
        "wulff.lattice": ("float", None, 1.0, 10.0, "Å", None),
    },
    "nano.cluster": {
        "cluster.element": ("elements", None, None, None, None, None),
        "cluster.shape": ("choice", "icosahedron", None, None, None, None),
        "cluster.shells": ("int", 3, 1, 20, None, ("cluster.shape", "icosahedron")),
        "cluster.length": ("int", 5, 1, 50, "atoms", ("cluster.shape", "octahedron")),
        "cluster.cutoff": ("int", 0, 0, 24, "layers", ("cluster.shape", "octahedron")),
        "cluster.p": ("int", 3, 1, 50, "atoms", ("cluster.shape", "decahedron")),
        "cluster.q": ("int", 2, 1, 50, "atoms", ("cluster.shape", "decahedron")),
        "cluster.r": ("int", 0, 0, 50, "layers", ("cluster.shape", "decahedron")),
        "cluster.lattice": ("float", None, 1.0, 10.0, "Å", None),
    },
}
CHOICES = {"tube.kind": ("armchair", "zigzag", "chiral"), "ribbon.edge": ("zigzag", "armchair"),
           "wulff.structure": ("fcc", "bcc", "sc"), "cluster.shape": ("icosahedron", "octahedron", "decahedron")}


@pytest.mark.parametrize("kind_id", KIND_IDS)
def test_specs(kind_id):
    b = _b()
    specs = b.specs(b.get(kind_id))
    assert [s.key for s in specs] == list(SPECS[kind_id])
    for s in specs:
        typ, default, lo, hi, units, vis = SPECS[kind_id][s.key]
        assert (s.type, s.default, s.constraints.min, s.constraints.max, s.units) == (typ, default, lo, hi, units), s.key
        if s.type == "elements":
            assert s.constraints.max_items == 1
        if s.key in CHOICES:
            assert s.choices == CHOICES[s.key]
        if vis is None:
            assert s.visible_when is None, s.key
        else:
            other = next(v for v in CHOICES[vis[0]] if v != vis[1])
            assert s.visible_when({"field:" + vis[0]: vis[1]}) and not s.visible_when({"field:" + vis[0]: other})
    assert {s.key for s in specs if s.required} == {k for k in SPECS[kind_id] if k.endswith(".element")
                                                     and SPECS[kind_id][k][1] is None}


def test_check_fns_named():
    b = _b()
    checks = {s.key: s.check_fn for k in KIND_IDS for s in b.specs(b.get(k)) if s.check_fn}
    assert checks == {"tube.m": "mace.builder.nano:check_tube_cell",
                      "wire.direction": "mace.builder.nano:check_wire_direction",
                      "wulff.e100": "mace.builder.nano:check_wulff_energies",
                      "wulff.e110": "mace.builder.nano:check_wulff_energies",
                      "wulff.e111": "mace.builder.nano:check_wulff_energies",
                      "cluster.cutoff": "mace.builder.nano:check_cluster_cutoff"}


def test_refusal_texts_are_r1():
    from mace.codes.base import lint_reason
    n = _nano()
    texts = [n.R_NANO_2, n.R_NANO_3, n.R_NANO_4.format(structure="fcc", element="Fe", key="wulff.lattice"),
             n.R_NANO_5.format(n=5, m=36, k=6004), n.R_NANO_6.format(limit=n.WULFF_RATIO_MAX, ratio=12.5),
             n.R_NANO_7.format(key="wulff.e110", value=0.0),
             n.CUTOFF_TEXT.format(length=5, max=2), n.SIZE_TEXT.format(n=300000, max=250000)]
    for t in texts:
        assert lint_reason(t) == [], t
    assert "6,000" in n.R_NANO_5 and n.TUBE_CELL_MAX == 6000


def _subprocess_modules(code):
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["PYTHONPATH"] = str(REPO)
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120, env=env,
                          cwd=str(REPO))
    assert proc.returncode == 0, proc.stderr[-2000:]
    return set(proc.stdout.split())


def test_kinds_module_imports_alone():
    """BK3: the kinds module loads no numpy, ASE or mace.builder.nano."""
    loaded = _subprocess_modules("import mace.builder.kinds.nano, sys; print('\\n'.join(sys.modules))")
    assert not {"numpy", "ase", "mace.builder.nano"} & loaded


def test_discovery_loads_no_nano_module():
    """PB-N2 §5.4: discovering the kinds stays stdlib (no ase, numpy or mace.builder.nano)."""
    loaded = _subprocess_modules("import mace.builder as b, sys; b.kinds(); print('\\n'.join(sys.modules))")
    assert not {"numpy", "ase", "mace.builder.nano"} & loaded


def test_nano_module_is_inline_safe():
    """BK15: importing mace.builder.nano adds no scipy, pandas or optional package (ASE loads inside functions)."""
    loaded = _subprocess_modules("import mace.builder.nano, sys; print('\\n'.join(sys.modules))")
    assert not {"scipy", "pandas", "pyarrow", "ase", "spglib", "rdkit", "pymatgen", "torch"} & loaded


# --- closed forms against hand calculations ---------------------------------------------------------------

def test_closed_forms_hand_values():
    n = _nano()
    # tube: 4(n² + nm + m²)/gcd(2n + m, 2m + n): (6,6) 4·108/18 = 24; (6,0) 4·36/6 = 24; (4,2) 4·28/2 = 56;
    # (5,36) 4·1501/gcd(46, 77) = 6004; (3,37) 4·1489/gcd(43, 77) = 5956; (20,19) 4·1141/gcd(59, 58) = 4564
    assert [n.tube_cell_count(*nm) for nm in ((6, 6), (6, 0), (4, 2), (5, 36), (3, 37), (20, 19))] == [
        24, 24, 56, 6004, 5956, 4564]
    # ribbon per unit: zigzag 2w (+2 H), armchair 4w (+4 H); w = 3: 6, 8, 12, 16
    assert [n.ribbon_cell_count(3, e, s) for e in ("zigzag", "armchair") for s in (False, True)] == [6, 8, 12, 16]
    # icosahedron: shell k adds 10(k - 1)² + 2: 1, 1+12, 13+42, 55+92
    assert [n.icosahedron_count(k) for k in (1, 2, 3, 4)] == [1, 13, 55, 147]
    # octahedron: (2·125 + 5)/3 = 85; one corner cut c = 1 removes 6·1 = 6: 79
    assert (n.octahedron_count(5, 0), n.octahedron_count(5, 1)) == (85, 79)
    # the decahedron count of ASE's site loop: FIX-BRF-W18's and CRT-W18's measured sizes (PB-N2 §0.5)
    assert [n.decahedron_count(*pqr) for pqr in ((20, 20, 5), (30, 30, 10), (50, 50, 50), (18, 18, 18))] == [
        61199, 265404, 4723324, 214796]


# --- 2. frame and periodicity -----------------------------------------------------------------------------

TUBES = [("armchair", 6, 6), ("zigzag", 6, 0), ("chiral", 4, 2)]


@pytest.mark.parametrize("kind,n,m", TUBES)
def test_tube_frame(kind, n, m):
    _ase()
    from ase.build import nanotube
    vals = {"tube.kind": kind, "tube.n": n, "tube.length": 3, "tube.element": ["Si"], "tube.bond": 2.2}
    if kind == "chiral":
        vals["tube.m"] = m
    s = _run("nano.tube", vals).structure
    ref = nanotube(n, m, length=3, bond=2.2, symbol="Si")
    assert s.periodicity == 1 and s.lattice[1] is None and s.lattice[2] is None
    assert s.lattice[0] == pytest.approx((ref.cell[2][2], 0.0, 0.0), abs=1e-9)
    _same_shape(s, ref)
    prov = dict(s.provenance)
    assert prov["frame_permutation"] == "2,0,1" and "frame_rotation" in prov
    assert "vacuum" not in json.dumps(s.origin.recipe_dict())


@pytest.mark.parametrize("edge,saturated", list(itertools.product(("zigzag", "armchair"), (False, True))))
def test_ribbon_frame(edge, saturated):
    _ase()
    from ase.build import graphene_nanoribbon
    s = _run("nano.ribbon", {"ribbon.width": 3, "ribbon.length": 2, "ribbon.edge": edge,
                             "ribbon.saturated": saturated}).structure
    ref = graphene_nanoribbon(3, 2, type=edge, saturated=saturated)
    assert s.periodicity == 1 and s.lattice[1] is None and s.lattice[2] is None
    assert s.lattice[0] == pytest.approx((ref.cell[2][2], 0.0, 0.0), abs=1e-9)
    _same_shape(s, ref)
    assert "frame_rotation" in dict(s.provenance)


def test_wulff_frame():
    _ase()
    from ase.cluster import wulff_construction
    s = _run("nano.wulff", {"wulff.element": ["Cu"], "wulff.e100": 1.0, "wulff.e110": 1.1, "wulff.e111": 0.9}).structure
    ref = wulff_construction("Cu", [(1, 0, 0), (1, 1, 0), (1, 1, 1)], [1.0, 1.1, 0.9], 100, "fcc")
    assert s.periodicity == 0 and s.lattice == (None, None, None)
    _same_shape(s, ref)


CLUSTERS = [({"cluster.shape": "icosahedron", "cluster.shells": 3}, ("Icosahedron", (3,), {})),
            ({"cluster.shape": "octahedron", "cluster.length": 5, "cluster.cutoff": 1},
             ("Octahedron", (5,), {"cutoff": 1})),
            ({"cluster.shape": "decahedron", "cluster.p": 3, "cluster.q": 2, "cluster.r": 1},
             ("Decahedron", (3, 2, 1), {}))]


@pytest.mark.parametrize("vals,ref", CLUSTERS, ids=[c[0]["cluster.shape"] for c in CLUSTERS])
def test_cluster_frame(vals, ref):
    _ase()
    import ase.cluster as ac
    s = _run("nano.cluster", {"cluster.element": ["Cu"], **vals}).structure
    atoms = getattr(ac, ref[0])("Cu", *ref[1], **ref[2])
    assert s.periodicity == 0 and s.lattice == (None, None, None)
    _same_shape(s, atoms)


# --- 3. the wire ------------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def diamond(tmp_path_factory):
    """The suite's diamond (examples/suite/2-dense-3d/diamond), read by the CRYSTAL reader."""
    from mace.codes.crystal.read import CrystalRead
    from mace.examples_suite import copy_suite
    dest = copy_suite(tmp_path_factory.mktemp("suite") / "s", hydrated=True)
    s = CrystalRead().final_structure(dest / "2-dense-3d" / "diamond" / "OPT" / "diamond_opt.out")
    assert s is not None and s.periodicity == 3 and len(s.numbers) == 2
    return s


def _brute_wire(source, direction, radius, length, n_max):
    """The wire's definition read literally: every atom x + n1·a + n2·b + n3·c (|ni| <= n_max) whose distance
    from the line through the origin along t = (u·a + v·b + w·c)/gcd is <= radius + 1e-8 Å and whose
    coordinate along t is in [-1e-9, length - 1e-9) periods."""
    g = math.gcd(math.gcd(*direction[:2]), direction[2])
    a, b, c = source.lattice
    t = [sum(direction[i] // g * (a, b, c)[i][k] for i in range(3)) for k in range(3)]
    tt = sum(x * x for x in t)
    numbers, positions = [], []
    for n1 in range(-n_max, n_max + 1):
        for n2 in range(-n_max, n_max + 1):
            for n3 in range(-n_max, n_max + 1):
                for z, x in zip(source.numbers, source.positions):
                    p = [x[k] + n1 * a[k] + n2 * b[k] + n3 * c[k] for k in range(3)]
                    s = sum(p[k] * t[k] for k in range(3)) / tt
                    if not -1e-9 <= s < length - 1e-9:
                        continue
                    d2 = sum((p[k] - s * t[k]) ** 2 for k in range(3))
                    if d2 <= (radius + 1e-8) ** 2:
                        numbers.append(z)
                        positions.append(p)
    return numbers, positions, [length * x for x in t]


@pytest.mark.parametrize("direction", [(0, 0, 1), (1, 1, 0), (1, 1, 1)])
@pytest.mark.parametrize("radius", [4.0, 6.0])
def test_wire_equals_definition(diamond, direction, radius):
    _ase()
    import numpy as np
    from mace.core.structure import Structure
    length = 2 if direction == (1, 1, 1) else 1
    s = _run("nano.wire", {"wire.direction": list(direction), "wire.radius": radius, "wire.length": length},
             source=diamond).structure
    nums, pos, cell = _brute_wire(diamond, direction, radius, length, n_max=9)
    ref = Structure.from_cell(nums, pos, (None, None, cell), pbc=(False, False, True))
    assert s.periodicity == 1 and s.lattice[1] is None and s.lattice[2] is None
    assert s.lattice[0] == pytest.approx(ref.lattice[0], abs=1e-9)
    assert len(s.numbers) == len(nums) > 0
    key = lambda rows: np.array(sorted(tuple(round(x, 6) for x in r) for r in rows))
    assert np.allclose(key(s.positions), key(ref.positions), atol=1e-8)
    assert "frame_rotation" in dict(s.provenance)
    est = _nano().wire_estimate(diamond, {"wire.direction": list(direction), "wire.radius": radius,
                                          "wire.length": length})
    assert est.n_atoms == len(s.numbers)


def test_wire_no_atom():
    _ase()
    from mace.core.structure import Structure
    # a 10 Å cube with one atom at its center: the nearest atom is 5·√2 = 7.07 Å from the c axis
    src = Structure.from_cell([6], [[5.0, 5.0, 5.0]], ((10.0, 0, 0), (0, 10.0, 0), (0, 0, 10.0)),
                              pbc=(True, True, True))
    assert _refusal("nano.wire", {"wire.radius": 2.0}, src) == [_nano().R_NANO_2]


@pytest.mark.parametrize("direction", [(0, 0, 0), (13, 0, 0)])
def test_wire_direction_rule(diamond, direction):
    from mace.builder.cell import check_hkl
    with pytest.raises(ValueError) as exc:
        check_hkl(direction)
    assert str(exc.value) in _refusal("nano.wire", {"wire.direction": list(direction)}, diamond)


# --- 4. estimates -----------------------------------------------------------------------------------------

def test_tube_estimates_grid():
    _ase()
    from ase.build import nanotube
    n_ = _nano()
    for n in range(1, 11):
        for m in range(0, 11):
            for length in (1, 3):
                est = n_.tube_estimate(None, {"tube.kind": "chiral", "tube.n": n, "tube.m": m, "tube.length": length})
                assert est.n_atoms == len(nanotube(n, m, length=length)), (n, m, length)


def test_ribbon_estimates_grid():
    _ase()
    from ase.build import graphene_nanoribbon
    n_ = _nano()
    for w, edge, sat, length in itertools.product(range(1, 7), ("zigzag", "armchair"), (False, True), (1, 2)):
        est = n_.ribbon_estimate(None, {"ribbon.width": w, "ribbon.length": length, "ribbon.edge": edge,
                                        "ribbon.saturated": sat})
        assert est.n_atoms == len(graphene_nanoribbon(w, length, type=edge, saturated=sat))


def test_cluster_estimates_grid():
    _ase()
    import numpy as np
    from ase.cluster import Decahedron, Icosahedron, Octahedron
    n_ = _nano()
    cases = [({"cluster.shape": "icosahedron", "cluster.shells": k}, lambda k=k: Icosahedron("Cu", k))
             for k in range(1, 7)]
    cases += [({"cluster.shape": "octahedron", "cluster.length": L, "cluster.cutoff": c},
               lambda L=L, c=c: Octahedron("Cu", L, c)) for L in range(1, 9) for c in range((L - 1) // 2 + 1)]
    cases += [({"cluster.shape": "decahedron", "cluster.p": p, "cluster.q": q, "cluster.r": r},
               lambda p=p, q=q, r=r: Decahedron("Cu", p, q, r))
              for p, q, r in itertools.product(range(1, 9), range(1, 9), range(0, 7))]
    for vals, build in cases:
        atoms = build()
        est = n_.cluster_estimate(None, {"cluster.element": ["Cu"], **vals})
        assert est.n_atoms == len(atoms), vals
        ext = atoms.positions.max(0) - atoms.positions.min(0)        # the box to_ase(vacuum=15) would make
        assert np.allclose([est.cell[i][i] for i in range(3)], ext + 15.0, atol=1e-6), vals


def test_decahedron_near_limit():
    _ase()
    from ase.cluster import Decahedron
    from mace.builder.cell import MAX_BUILD_ATOMS
    n_ = _nano()
    est = n_.cluster_estimate(None, {"cluster.element": ["Cu"], "cluster.shape": "decahedron",
                                     "cluster.p": 18, "cluster.q": 18, "cluster.r": 18})
    assert est.n_atoms == len(Decahedron("Cu", 18, 18, 18)) == 214796 <= MAX_BUILD_ATOMS
    with pytest.raises(RefusedError) as exc:
        n_.cluster_estimate(None, {"cluster.element": ["Cu"], "cluster.shape": "decahedron",
                                   "cluster.p": 30, "cluster.q": 30, "cluster.r": 10})
    assert str(exc.value) == n_.SIZE_TEXT.format(n=265404, max=MAX_BUILD_ATOMS)


def test_wulff_estimates():
    _ase()
    n_ = _nano()
    for size in (50, 500, 5000):
        vals = {"wulff.element": ["Cu"], "wulff.e100": 1.0, "wulff.e111": 0.9, "wulff.size": size}
        assert n_.wulff_estimate(None, vals).n_atoms == len(_run("nano.wulff", vals).structure.numbers)


def test_estimate_box_matches_built():
    """The outline cell is the box Structure.to_ase(vacuum=GUI_BOX_VACUUM_A) makes for the built result."""
    _ase()
    import numpy as np
    from mace.builder.base import GUI_BOX_VACUUM_A
    n_ = _nano()
    cases = [("nano.tube", {"tube.kind": "chiral", "tube.n": 4, "tube.m": 2, "tube.length": 2}, n_.tube_estimate),
             ("nano.ribbon", {"ribbon.width": 4, "ribbon.length": 2, "ribbon.edge": "armchair",
                              "ribbon.saturated": True}, n_.ribbon_estimate),
             ("nano.wulff", {"wulff.element": ["Cu"], "wulff.e100": 1.0, "wulff.size": 200}, n_.wulff_estimate)]
    for kind_id, vals, estimate in cases:
        s = _run(kind_id, vals).structure
        box = s.to_ase(vacuum=GUI_BOX_VACUUM_A).cell[:]
        assert np.allclose(np.asarray(estimate(None, vals).cell), box, atol=1e-6), kind_id


def _timed(fn, *args):
    t0 = time.perf_counter()
    try:
        out = fn(*args)
    except RefusedError as exc:
        out = exc
    return out, time.perf_counter() - t0


def test_estimates_at_spec_maxima(diamond):
    """Every count-only estimate answers (or refuses) in < 0.5 s at its spec maxima; they count, they do not
    build (CRT-W18: building Decahedron(50, 50, 50) took 18.6 s). The Wulff estimate builds (ASE's size is a
    target): 0.23 s measured at 20,000 on the workstation, bound 5 s for slow CI runners (CRT-W18b m-b1)."""
    _ase()
    n_ = _nano()
    count_only = [
        (n_.tube_estimate, None, {"tube.kind": "armchair", "tube.n": 50, "tube.length": 100}),
        (n_.tube_estimate, None, {"tube.kind": "chiral", "tube.n": 50, "tube.m": 50, "tube.length": 100}),
        (n_.tube_estimate, None, {"tube.kind": "chiral", "tube.n": 50, "tube.m": 49, "tube.length": 100}),
        (n_.ribbon_estimate, None, {"ribbon.width": 50, "ribbon.length": 100, "ribbon.edge": "armchair",
                                    "ribbon.saturated": True}),
        (n_.cluster_estimate, None, {"cluster.element": ["Cu"], "cluster.shells": 20}),
        (n_.cluster_estimate, None, {"cluster.element": ["Cu"], "cluster.shape": "octahedron", "cluster.length": 50}),
        (n_.cluster_estimate, None, {"cluster.element": ["Cu"], "cluster.shape": "decahedron", "cluster.p": 50,
                                     "cluster.q": 50, "cluster.r": 50}),
        (n_.wire_estimate, diamond, {"wire.direction": [0, 0, 1], "wire.radius": 50.0, "wire.length": 50}),
        (n_.wire_estimate, diamond, {"wire.direction": [12, 11, 7], "wire.radius": 50.0, "wire.length": 50}),
    ]
    for fn, source, vals in count_only:
        out, dt = _timed(fn, source, vals)
        assert dt < 0.5, (fn.__name__, vals, dt)
    out, dt = _timed(n_.wulff_estimate, None, {"wulff.element": ["Cu"], "wulff.e100": 1.0, "wulff.e110": 1.1,
                                               "wulff.e111": 0.9, "wulff.size": 20000})
    print("Wulff estimate at size 20,000: %.2f s, %d atoms" % (dt, out.n_atoms))
    assert dt < 5.0 and out.n_atoms <= 20000 * 1.1      # "closest" rounding: 19,961 atoms measured at step 0


def test_wire_maxima_counts(diamond):
    """[0, 0, 1] at r = 50 Å, length 50 is under the limit and builds; [12, 11, 7] is refused by its count."""
    _ase()
    from mace.builder.cell import MAX_BUILD_ATOMS
    n_ = _nano()
    vals = {"wire.direction": [0, 0, 1], "wire.radius": 50.0, "wire.length": 50}
    est = n_.wire_estimate(diamond, vals)
    assert est.n_atoms <= MAX_BUILD_ATOMS
    assert len(_run("nano.wire", vals, diamond).structure.numbers) == est.n_atoms
    with pytest.raises(RefusedError) as exc:
        n_.wire_estimate(diamond, {"wire.direction": [12, 11, 7], "wire.radius": 50.0, "wire.length": 50})
    assert "builds stop at" in str(exc.value)


def test_wire_estimate_without_source():
    assert _nano().wire_estimate(None, {}).n_atoms is None


# --- 5. refusals ------------------------------------------------------------------------------------------

def test_wulff_needs_an_energy():
    n_ = _nano()
    assert n_.check_wulff_energies({"wulff.e100": None, "wulff.e110": None, "wulff.e111": None}, None, None)[0].reason \
        == n_.R_NANO_3
    assert n_.R_NANO_3 in _refusal("nano.wulff", {"wulff.element": ["Cu"]})


@pytest.mark.parametrize("energy", [0.0, -1.0, float("nan")])
def test_wulff_refuses_a_non_positive_energy_without_dividing(energy):
    """The spec's minimum (0.01 J/m²) refuses these through run(); a direct call of the check or the estimate
    refuses them too instead of raising ZeroDivisionError (REV-W18 40)."""
    n_ = _nano()
    vals = {"wulff.e100": 1.0, "wulff.e110": energy, "wulff.e111": None}
    want = n_.R_NANO_7.format(key="wulff.e110", value=energy)
    (got,) = n_.check_wulff_energies(vals, None, None)
    assert got.reason == want and got.axis == "wulff.e110"
    with pytest.raises(RefusedError) as exc:
        n_.wulff_estimate(None, {"wulff.element": ["Cu"], **vals})
    assert [r.reason for r in exc.value.refusals] == [want]


def test_wulff_ratio_bound():
    """WULFF_RATIO_MAX = 2, from two PB-N2 measurements of ``ase.cluster.wulff_construction`` (ASE 3.25.0,
    2026-11-05, ASE's default rounding "closest").
    Errors: 1,899 calls, 10 s each at most: sizes 10, 100, 1,000; fcc Cu, bcc Fe, sc Po; every pair of the
    three families at energies (1, r) with r in 0.1 … 10 (30 values), and all three at (1, r1, r2) with r in
    0.5 … 2. The only failures were at ratio 10 (12 calls past 10 s at size 1,000), so a ratio <= 5 is safe
    from errors; wider ratios fail outright ((1, 100, 1), (1, 1, 50): "Runaway iteration." at size 100).
    Time (20 s per call; the three lattices; at ratio 5, 17 energy sets per lattice at sizes 1,000, 5,000 and
    20,000; at ratios 2 and 1.5, 10 sets per lattice at 5,000 and 20,000): the worst build at ratio 5 was 3.3 s at size 1,000 and past 20 s at 5,000 (2 calls) and 20,000 (3 calls);
    at ratio 2, 0.94 s at 5,000 and 3.1 s at 20,000; at ratio 1.5, 0.43 s and 1.7 s. Ratio 2 keeps the inline
    build inside the ~5 s bound (orchestrator decision, briefs/W18/README.md end)."""
    n_ = _nano()
    assert n_.WULFF_RATIO_MAX == 2.0
    ok = {"wulff.e100": 1.0, "wulff.e110": 2.0, "wulff.e111": None}
    assert n_.check_wulff_energies(ok, None, None) == []
    bad = {"wulff.e100": 1.0, "wulff.e110": 2.01, "wulff.e111": None}
    assert n_.check_wulff_energies(bad, None, None)[0].reason == n_.R_NANO_6.format(limit=2.0, ratio=2.01)
    assert n_.R_NANO_6.format(limit=2.0, ratio=2.01) in _refusal("nano.wulff", {"wulff.element": ["Cu"], **bad})


def test_wulff_ratio_edges_through_run():
    """A ratio just above 2 is refused before ASE runs; a ratio of exactly 2 builds (size 50, fast)."""
    _ase()
    n_ = _nano()
    assert _refusal("nano.wulff", {"wulff.element": ["Cu"], "wulff.e100": 1.0, "wulff.e111": 2.001,
                                   "wulff.size": 50}) == [n_.R_NANO_6.format(limit=2.0, ratio=2.001)]
    s = _run("nano.wulff", {"wulff.element": ["Cu"], "wulff.e100": 1.0, "wulff.e111": 2.0, "wulff.size": 50}).structure
    assert s.periodicity == 0 and len(s.numbers) > 0


def test_wulff_energy_must_be_positive():
    assert any("wulff.e100" in r for r in _refusal("nano.wulff", {"wulff.element": ["Cu"], "wulff.e100": 0.0}))


def test_lattice_refusals():
    _ase()
    n_ = _nano()
    assert _refusal("nano.wulff", {"wulff.element": ["Fe"], "wulff.e100": 1.0}) == [
        n_.R_NANO_4.format(structure="fcc", element="Fe", key="wulff.lattice")]
    for el in ("Si", "Fe"):        # Si: diamond reference; Fe: bcc, which ASE's clusters would use as fcc
        assert _refusal("nano.cluster", {"cluster.element": [el]}) == [
            n_.R_NANO_4.format(structure="fcc", element=el, key="cluster.lattice")]
    s = _run("nano.cluster", {"cluster.element": ["Fe"], "cluster.lattice": 3.6}).structure
    assert len(s.numbers) == 55          # three shells: 1 + 12 + 42 (closed form above)


def test_tube_cell_limit(monkeypatch):
    """R-nano-5: ASE refuses (5, 36) (6,004 atoms per cell, above nk = 6000) and builds (3, 37) (5,956)."""
    _ase()
    import ase.build
    n_ = _nano()
    with pytest.raises(RuntimeError, match="nk is too small"):
        ase.build.nanotube(5, 36)
    assert len(ase.build.nanotube(3, 37)) == 5956
    calls = []
    real = ase.build.nanotube
    monkeypatch.setattr(ase.build, "nanotube", lambda *a, **k: calls.append(a) or real(*a, **k))
    assert _refusal("nano.tube", {"tube.kind": "chiral", "tube.n": 5, "tube.m": 36}) == [
        n_.R_NANO_5.format(n=5, m=36, k=6004)]
    assert calls == []
    assert len(_run("nano.tube", {"tube.kind": "chiral", "tube.n": 3, "tube.m": 37}).structure.numbers) == 5956


def test_cutoff_check():
    _ase()
    n_ = _nano()
    assert _refusal("nano.cluster", {"cluster.element": ["Cu"], "cluster.shape": "octahedron",
                                     "cluster.length": 5, "cluster.cutoff": 3}) == [
        n_.CUTOFF_TEXT.format(length=5, max=2)]


def test_size_refused_before_build(monkeypatch):
    """A chiral (20, 19) tube of length 100: 4,564 atoms per cell (hand value above) × 100 = 456,400; the
    decahedron (50, 50, 50): 4,723,324. Both above MAX_BUILD_ATOMS and refused before ASE is called."""
    _ase()
    import ase.build
    import ase.cluster
    from mace.builder.cell import MAX_BUILD_ATOMS
    n_ = _nano()
    calls = []
    monkeypatch.setattr(ase.build, "nanotube", lambda *a, **k: calls.append(a))
    monkeypatch.setattr(ase.cluster, "Decahedron", lambda *a, **k: calls.append(a))
    assert _refusal("nano.tube", {"tube.kind": "chiral", "tube.n": 20, "tube.m": 19, "tube.length": 100}) == [
        n_.SIZE_TEXT.format(n=456400, max=MAX_BUILD_ATOMS)]
    assert _refusal("nano.cluster", {"cluster.element": ["Cu"], "cluster.shape": "decahedron", "cluster.p": 50,
                                     "cluster.q": 50, "cluster.r": 50}) == [
        n_.SIZE_TEXT.format(n=4723324, max=MAX_BUILD_ATOMS)]
    assert calls == []


def test_size_text_equals_cell_message():
    """CRT-W18 m4: SIZE_TEXT has cell.py's words; cell's supercell estimate refuses 10 atoms × 30·30·30 = 270,000."""
    _ase()
    from mace.builder import cell
    from mace.core.structure import Structure
    src = Structure.from_cell([6] * 10, [[2.0 * i, 0.0, 0.0] for i in range(10)],
                              ((20.0, 0, 0), (0, 20.0, 0), (0, 0, 20.0)), pbc=(True, True, True))
    with pytest.raises(ValueError) as exc:
        cell.supercell_estimate(src, {"supercell.matrix": ((30, 0, 0), (0, 30, 0), (0, 0, 30))})
    assert str(exc.value) == _nano().SIZE_TEXT.format(n=270000, max=cell.MAX_BUILD_ATOMS)


# --- 6. replay and 7. every param recorded ------------------------------------------------------------------

REPLAY = [("nano.tube", {"tube.kind": "chiral", "tube.n": 4, "tube.m": 2}),
          ("nano.ribbon", {"ribbon.edge": "armchair", "ribbon.saturated": True}),
          ("nano.wulff", {"wulff.element": ["Cu"], "wulff.e100": 1.0, "wulff.e111": 0.9}),
          ("nano.cluster", {"cluster.element": ["Cu"], "cluster.shape": "decahedron", "cluster.r": 1})]


@pytest.mark.parametrize("kind_id,vals", REPLAY, ids=[r[0] for r in REPLAY])
def test_replay_exact(kind_id, vals):
    _ase()
    from mace.builder import record
    built = _run(kind_id, vals)
    rep = record.rebuild(built.structure.origin)
    assert rep.verdict == "same", rep


def test_replay_wire(diamond):
    _ase()
    from mace.builder import record
    built = _run("nano.wire", {"wire.direction": [1, 1, 0], "wire.radius": 5.0}, diamond)
    assert record.rebuild(built.structure.origin, source=diamond).verdict == "same"


NON_DEFAULT = [
    ("nano.tube", {"tube.kind": "chiral", "tube.n": 5, "tube.m": 2, "tube.length": 2, "tube.element": ["B"],
                   "tube.bond": 1.5}),
    ("nano.ribbon", {"ribbon.width": 4, "ribbon.length": 2, "ribbon.edge": "armchair", "ribbon.saturated": True}),
    ("nano.wire", {"wire.direction": [1, 1, 1], "wire.radius": 5.0, "wire.length": 2}),
    ("nano.wulff", {"wulff.element": ["Fe"], "wulff.structure": "bcc", "wulff.e100": 1.0, "wulff.e110": 0.9,
                    "wulff.e111": 1.2, "wulff.size": 150, "wulff.lattice": 2.9}),
    ("nano.cluster", {"cluster.shape": "icosahedron", "cluster.element": ["Ag"], "cluster.shells": 2,
                      "cluster.lattice": 4.0}),
    ("nano.cluster", {"cluster.shape": "octahedron", "cluster.element": ["Ag"], "cluster.length": 6,
                      "cluster.cutoff": 1}),
    ("nano.cluster", {"cluster.shape": "decahedron", "cluster.element": ["Ag"], "cluster.p": 2, "cluster.q": 3,
                      "cluster.r": 1}),
]


@pytest.mark.parametrize("kind_id,vals", NON_DEFAULT, ids=[f"{k}-{i}" for i, (k, _) in enumerate(NON_DEFAULT)])
def test_every_param_recorded(kind_id, vals, diamond):
    """Decision 58 / BK21: a non-default value of each param reaches the record's params."""
    _ase()
    built = _run(kind_id, vals, diamond if kind_id == "nano.wire" else None)
    params = built.structure.origin.recipe_dict()["params"]
    for key, value in vals.items():
        got = params[key]
        assert (list(got) if isinstance(got, (list, tuple)) else got) == value, key
    if kind_id == "nano.cluster" and "cluster.lattice" not in vals:
        from ase.data import atomic_numbers, reference_states
        assert params["cluster.lattice"] == reference_states[atomic_numbers["Ag"]]["a"]    # recorded (X1b-16)
