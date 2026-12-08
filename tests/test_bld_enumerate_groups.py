"""``enumerate.groups`` (BUILDER §15.5, PB-E2a): every symmetry-distinct placement of a set of functional groups on
chosen sites of a molecule, chain, slab or crystal, streamed as a job (BUILDER §8).

Sources of the expected values (VERIFY_RULES V2):
- isomer counts known from chemistry: benzene with one substituent has 1 isomer; with two identical substituents 3
  (ortho, meta, para); with three identical 3 (1,2,3-, 1,2,4-, 1,3,5-); with two different X and Y 3 (1,2-, 1,3-,
  1,4-XY). Benzene is built from SMILES by RDKit here (its six H are atoms 7-12);
- the hexagon's six permutations and six mirrors (the dihedral group D6 on six ring sites) written out by hand;
- the periodic and 0D counts: a brute-force enumerator written here (every assignment; for a cell, spglib's operations
  applied to the coordinates by this file's own code; for a molecule, every element-preserving permutation kept when
  an orthogonal fit maps every atom within ``MOL_SYMPREC``; each class named by its smallest image) against the
  kind's candidates and its estimate;
- atom counts by construction: base atoms - replaced H + the group's atoms (F, Cl, OH: their formulas);
- HKUST-1 (COD 4002052): 156 atoms with 24 H in the primitive cell, one BTC ring has 3 H (test_bld_fragments'
  sources and helpers' rules: the ring's C/H atoms reached from an H without passing a carboxylate carbon);
- graphane, the chair (CH)n sheet of Sofo, Chaudhari and Barber, Phys. Rev. B 75, 153401 (2007): a = 2.54 Å,
  C-C 1.52 Å, C-H 1.10 Å, built here (2 x 2 cells, 8 H);
- diamond's C and hBN's B and N have three or four bonds whose unit vectors sum to about 0 (tetrahedral; planar at
  120°), so PB-F1's attach refuses R-frag-8 there: every candidate is skipped;
- R-enum-1: BUILDER §15.5's text typed here; R-1 from ``mace.codes.base.lint_reason``; BK60's cap text typed;
- diamond's conventional cell built here: Fd-3m 8a, a = 3.567 Å, its eight C at the fractions written below (every
  site saturated, so every candidate is skipped);
- EMBED_TOL from the fragment kinds (BK107: a rebuild compared after a dilation of half and twice it).
The declaration and permutation-arithmetic cases need neither RDKit nor ASE; the rest skip without them.
"""
import itertools
import json
import math
import signal
import subprocess
import sys
import warnings
from pathlib import Path

import pytest

from helpers import MACE_CLI, REPO_ROOT, mace_env

from mace.core.refusal import RefusedError
from mace.core.structure import Structure

SUITE = REPO_ROOT / "examples" / "suite"
HKUST = REPO_ROOT / "tests" / "data" / "analysis" / "HKUST1_COD4002052.cif"
TESTS = REPO_ROOT / "tests"
R_ENUM_1 = "The selected sites have no symmetry-distinct placement for {n} groups per cell"
BK60 = "stopped at the cap of {N} candidates (jobs.max_candidates)"
#: the groups' atoms (their formulas), by atomic number
GROUP_ATOMS = {"F": {9: 1}, "Cl": {17: 1}, "OH": {8: 1, 1: 1}}
BENZENE_H = (6, 7, 8, 9, 10, 11)                 # 0-based: RDKit's AddHs puts the six H after the six C


def _E():
    import mace.builder.enumerate_groups as E
    return E


def _rdkit():
    return pytest.importorskip("rdkit.Chem")


def _ase():
    return pytest.importorskip("ase")


def _spglib():
    return pytest.importorskip("spglib")


def lint(text):
    from mace.codes.base import lint_reason
    return lint_reason(text)


def reasons(exc_info):
    return [r.reason for r in exc_info.value.refusals]


class Recorder:
    """A ctx that keeps its progress lines."""
    canceled = False

    def __init__(self):
        self.calls = []

    def progress(self, fraction, message="", force=False):
        self.calls.append((fraction, message, force))

    def check(self):
        pass


# --- fixtures --------------------------------------------------------------------------------------------

def read_cif(path, pbc):
    _ase()
    from mace.gui.structures import cif_deck_origin
    from mace.utils.cif_symbols import read_cif as read
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        atoms = cif_deck_origin(path, read(path))
    return atoms, Structure.from_ase(atoms, pbc=pbc)


@pytest.fixture(scope="module")
def benzene():
    _rdkit()
    from mace import builder
    s = builder.run(builder.get("molecule.from_smiles"), values={"smiles.text": "c1ccccc1", "seed": 1}).structure
    assert s.numbers == (6,) * 6 + (1,) * 6
    return s


@pytest.fixture(scope="module")
def hkust():
    """HKUST-1's primitive cell: spglib.standardize_cell(to_primitive=True) of the CIF's conventional cell."""
    atoms, _ = read_cif(HKUST, (True, True, True))
    spglib = _spglib()
    from ase import Atoms
    cell, frac, numbers = spglib.standardize_cell((atoms.cell[:], atoms.get_scaled_positions(), atoms.numbers),
                                                  to_primitive=True)
    s = Structure.from_ase(Atoms(numbers=numbers, cell=cell, scaled_positions=frac, pbc=True), pbc=(True,) * 3)
    assert s.n_sites == 156 and s.numbers.count(1) == 24
    return s


def graphane():
    """2 x 2 cells of chair graphane: C up/down by dz = sqrt(1.52² - (a/√3)²), each with its H 1.10 Å outward."""
    a = 2.54
    dz = math.sqrt(1.52 ** 2 - (a / math.sqrt(3)) ** 2) / 2
    a1, a2 = (a, 0.0, 0.0), (a / 2, a * math.sqrt(3) / 2, 0.0)
    numbers, pos = [], []
    for i, j in itertools.product(range(2), repeat=2):
        o = [i * a1[k] + j * a2[k] for k in range(3)]
        for f, sign in ((1 / 3, 1), (2 / 3, -1)):
            c = [o[k] + f * (a1[k] + a2[k]) for k in range(3)]
            numbers += [6, 1]
            pos += [(c[0], c[1], sign * dz), (c[0], c[1], sign * (dz + 1.10))]
    return Structure.from_cell(numbers, pos, [[2 * x for x in a1], [2 * x for x in a2], None],
                               pbc=(True, True, False))


def polyacetylene(repeat=1):
    """The suite's chain (manifest dimensionality 1), its cell repeated ``repeat`` times along the chain."""
    s = read_cif(SUITE / "4-polymer-1d" / "polyacetylene" / "structure" / "polyacetylene.cif",
                 (True, False, False))[1]
    a = s.lattice[0]
    pos = [tuple(p[k] + r * a[k] for k in range(3)) for r in range(repeat) for p in s.positions]
    return Structure.from_cell(list(s.numbers) * repeat, pos, [[repeat * x for x in a], None, None],
                               pbc=(True, False, False))


def suite_ec():
    return read_cif(SUITE / "5-molecule-0d" / "EC" / "OPT" / "EC_opt.cif", (False, False, False))[1]


def hydrogens(structure):
    return [i for i, z in enumerate(structure.numbers) if z == 1]


def btc_ring_h(structure):
    """One BTC ring's three H: from the first H, the C/H atoms reachable without passing a carboxylate carbon."""
    from mace.builder.base import GUI_BOX_VACUUM_A
    from mace.preopt.clean import bonded_pairs
    nb = {i: set() for i in range(structure.n_sites)}
    for i, j, _ in bonded_pairs(structure.to_ase(vacuum=GUI_BOX_VACUUM_A)):
        nb[i].add(j)
        nb[j].add(i)
    carbox = {i for i, z in enumerate(structure.numbers) if z == 6 and any(structure.numbers[j] == 8 for j in nb[i])}
    allowed = {i for i, z in enumerate(structure.numbers) if z in (1, 6) and i not in carbox}
    start = hydrogens(structure)[0]
    seen, todo = {start}, [start]
    while todo:
        i = todo.pop()
        for j in nb[i]:
            if j not in seen and j in allowed:
                seen.add(j)
                todo.append(j)
    return sorted(i for i in seen if structure.numbers[i] == 1)


# --- the oracle (this file's own code) -------------------------------------------------------------------

def box(structure, vacuum=12.0):
    """A 3D cell for spglib: the periodic rows, then a perpendicular vector per open axis, atoms centered there."""
    np = pytest.importorskip("numpy")
    pos = np.asarray(structure.positions, float)
    rows = []
    for k in range(3):
        if structure.pbc[k]:
            rows.append(np.asarray(structure.lattice[k], float))
        else:
            span = pos[:, k].max() - pos[:, k].min()
            v = np.zeros(3)
            v[k] = span + vacuum
            pos[:, k] += v[k] / 2 - (pos[:, k].max() + pos[:, k].min()) / 2
            rows.append(v)
    cell = np.asarray(rows)
    return cell, pos @ np.linalg.inv(cell)


def space_perms(structure):
    """spglib's operations (symprec 1e-3) applied to the fractional coordinates: atom i -> the atom of its element
    within 0.01 Å of its image (every axis wrapped)."""
    spglib = _spglib()
    np = pytest.importorskip("numpy")
    cell, frac = box(structure)
    numbers = list(structure.numbers)
    ds = spglib.get_symmetry_dataset((cell, frac, numbers), symprec=1e-3)
    rots = ds.rotations if hasattr(ds, "rotations") else ds["rotations"]
    trans = ds.translations if hasattr(ds, "translations") else ds["translations"]
    out = set()
    for rot, t in zip(rots, trans):
        perm = []
        for i in range(len(numbers)):
            d = (rot @ frac[i] + t) - frac
            d -= np.round(d)
            dist = np.linalg.norm(d @ cell, axis=1)
            js = [j for j in range(len(numbers)) if numbers[j] == numbers[i] and dist[j] < 0.01]
            perm.append(js[0] if len(js) == 1 else None)
        if None not in perm and len(set(perm)) == len(perm):
            out.add(tuple(perm))
    return sorted(out)


def point_perms(structure, tol):
    """Every element-preserving permutation of a molecule kept when an orthogonal fit (proper or improper) of the
    centered coordinates maps every atom within ``tol``."""
    np = pytest.importorskip("numpy")
    x = np.asarray(structure.positions, float)
    x = x - x.mean(axis=0)
    by_z = {}
    for i, z in enumerate(structure.numbers):
        by_z.setdefault(z, []).append(i)
    zs = sorted(by_z)
    out = []
    for parts in itertools.product(*[itertools.permutations(by_z[z]) for z in zs]):
        perm = [0] * len(x)
        for z, images in zip(zs, parts):
            for i, j in zip(by_z[z], images):
                perm[i] = j
        y = x[perm]
        u, _, vt = np.linalg.svd(x.T @ y)
        if np.abs(x @ (u @ vt) - y).max() <= tol:
            out.append(tuple(perm))
    return sorted(out)


def oracle(perms, sites, names, kmax):
    """Every assignment of k = 1..kmax distinct sites to the groups, classed by its smallest image: {class: k}."""
    classes = {}
    for k in range(1, kmax + 1):
        for combo in itertools.combinations(sorted(sites), k):
            for gs in itertools.product(sorted(names), repeat=k):
                a = tuple(zip(combo, gs))
                key = min(tuple(sorted((p[s], g) for s, g in a)) for p in perms)
                classes.setdefault(key, k)
    return classes


def canonical(perms, variant):
    a = tuple(zip(variant["sites"], variant["groups"]))
    return min(tuple(sorted((p[s], g) for s, g in a)) for p in perms)


def generate(source, sites, groups, kmax, clean=False, seed=3, ctx=None):
    E = _E()
    from mace.builder.base import NOCTX
    values = {"groups.sites": tuple(sites), "groups.set": groups, "groups.max_per_cell": kmax, "groups.clean": clean}
    return list(E.groups(source, values, ctx=ctx or NOCTX, seed=seed)), E.estimate(source, values)


def assert_placed(source, out, perms, sites, names, kmax):
    """The kind's candidates are the oracle's classes, one each, with the estimate's count; every candidate keeps
    the source's periodicity and its atom count is base - replaced H + the groups' atoms."""
    want = oracle(perms, sites, names, kmax)
    built, est = out
    got = [canonical(perms, v) for _, v in built]
    assert len(got) == len(set(got)) == len(want) and set(got) == set(want)
    assert est.count == len(want)
    for s, v in built:
        assert s.periodicity == source.periodicity
        replaced = sum(1 for i in v["sites"] if source.numbers[i] == 1)
        assert s.n_sites == source.n_sites - replaced + sum(sum(GROUP_ATOMS[g].values()) for g in v["groups"])
        assert s.numbers.count(1) == source.numbers.count(1) - replaced + sum(GROUP_ATOMS[g].get(1, 0)
                                                                             for g in v["groups"])
        assert v["k"] == len(v["sites"]) == len(v["groups"]) and v["sites"] == sorted(v["sites"])
        assert v["label"] == "-".join(f"{g}{i + 1}" for i, g in zip(v["sites"], v["groups"]))
    return built


# --- 1. declarations (no RDKit, no ASE) ---------------------------------------------------------------------

def test_the_kind_as_the_contract():
    from mace import builder
    from mace.builder.kinds.fragments import EMBED_TOL
    k = builder.get("enumerate.groups")
    assert (k.title, k.group, k.accepts, k.produces, k.components) == (
        "Enumerate functional groups", "enumerate", (0, 1, 2, 3), (0, 1, 2, 3), ("rdkit", "ase", "spglib"))
    assert (k.pool, k.seeded, k.enumerates, k.replay, k.replay_tol, k.panel) == (
        True, True, True, "tolerance", EMBED_TOL, None)
    target = "mace.builder.enumerate_groups:"
    assert (k.fn, k.estimate) == (target + "groups", target + "estimate")
    assert (k.placement.category, k.placement.order, k.placement.when, k.placement.menu_title) == (
        "Build: Enumerate", 10, "structure", "Enumerate Functional Groups…")
    ps = {s.key: s for s in k.params}
    assert list(ps) == ["groups.sites", "groups.symprec", "groups.set", "groups.max_per_cell", "groups.clean"]
    t = ps["groups.symprec"]                                # REV-P3-B m10: unset is today's pair of values
    assert (t.type, t.default, t.required, t.units, t.advanced, t.constraints.min, t.constraints.max) == (
        "float", None, False, "Å", True, 1e-6, 0.5)
    assert (ps["groups.sites"].type, ps["groups.sites"].default, ps["groups.sites"].required) == ("atoms", None, True)
    assert (ps["groups.set"].type, ps["groups.set"].default, ps["groups.set"].required) == ("str", None, True)
    assert ps["groups.set"].check_fn == "mace.builder.enumerate_groups:check_set"
    m = ps["groups.max_per_cell"]
    assert (m.type, m.default, m.constraints.min, m.constraints.max) == ("int", 1, 1, 12)
    assert (ps["groups.clean"].type, ps["groups.clean"].default) == ("bool", True)
    assert [s.key for s in builder.specs(k)][-2:] == ["seed", "jobs.max_candidates"]
    for s in k.params:
        assert s.label and s.help and s.section and s.key not in s.help


class _State:
    test_hooks = False

    def __init__(self, root):
        self.root = root


class _Handler:
    """What ``builder_routes._form`` reads of a request handler: its state and its JSON answer."""

    def __init__(self, root):
        self.state = _State(root)

    def _json(self, obj, status=200):
        assert status == 200, obj
        return json.loads(json.dumps(obj))


def test_the_form_sections_labels_and_the_seed_row(tmp_path):
    """UX-BLD1's rules as test_bld_kinds_ux checks them: what, then how many, then the treatment; labels never repeat
    their section's heading; the seed is the last, Advanced row of the treatment section."""
    from mace.gui import builder_routes
    f = builder_routes._form(_Handler(tmp_path), "enumerate.groups", {"values": {}})
    secs = {s["id"]: s["label"] for s in f["sections"]}
    got = [(x["key"], secs.get(x["section"], ""), x["label"], x["advanced"]) for x in f["fields"]]
    assert got[:5] == [("groups.sites", "Sites", "Atoms", False),
                       ("groups.symprec", "Sites", "Symmetry tolerance", True),
                       ("groups.set", "Groups", "Library groups", False),
                       ("groups.max_per_cell", "Groups", "Most groups", False),
                       ("groups.clean", "Treatment", "MACE Clean", False)]
    assert ("seed", "Treatment", "Seed", True) in got
    line = next(x["default"]["line"] for x in f["fields"] if x["key"] == "groups.symprec")
    assert line == "Not set: 0.1 Å for a molecule, 0.001 Å for a periodic structure"
    for x in f["fields"]:
        assert x["label"] != secs.get(x["section"]) and x["default"]["line"] != "Not set", x["key"]


def test_the_tolerance_is_the_fragment_kinds():
    import ast
    from mace.builder.kinds import enumerate_groups as ke
    src = Path(ke.__file__).read_text(encoding="utf-8")
    assert "from mace.builder.kinds.fragments import EMBED_TOL" in src
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.keyword) and node.arg == "replay_tol":
            assert isinstance(node.value, ast.Name) and node.value.id == "EMBED_TOL"


def _child(code):
    import os
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["PYTHONPATH"] = str(REPO_ROOT)
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120, env=env,
                          cwd=str(REPO_ROOT))
    assert proc.returncode == 0, proc.stderr[-2000:]
    return proc.stdout.strip().splitlines()[-1]


def test_kinds_module_imports_alone():
    code = ("import sys, mace.builder.kinds.enumerate_groups; print(sorted(m for m in ('rdkit', 'ase', 'numpy', "
            "'spglib', 'mace.builder.enumerate_groups', 'mace.builder.fragments') if m in sys.modules))")
    assert _child(code) == "[]"


def test_the_area_module_declares_itself_and_the_refusal_texts():
    import ast
    path = REPO_ROOT / "mace" / "builder" / "enumerate_groups.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    assert any(isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "BUILDER_AREA"
               and getattr(n.value, "value", None) is True for n in tree.body)
    E = _E()
    assert E.R_ENUM_1 == R_ENUM_1
    for text in (E.R_ENUM_1.format(n=3), E.UNKNOWN_GROUP.format(name="XY"),
                 E.SKIPPED.format(n=2, m=5, why="2 with overlapping atoms")):
        assert lint(text) == [], (text, lint(text))


def test_importing_the_area_module_keeps_the_manifest():
    """Importing a submodule binds its name in the package's namespace, and ``mace.builder``'s own code calls the
    builtin ``enumerate``: after the area module is imported, the manifest still lists every kind."""
    import mace.builder.enumerate_groups  # noqa: F401
    from mace import builder
    assert "enumerate.groups" in [k["id"] for k in builder.manifest()["kinds"]]
    assert callable(vars(builder).get("enumerate", enumerate))


# --- the permutation arithmetic (no RDKit, no ASE) -------------------------------------------------------------

def _hexagon():
    """D6 on ring sites 0-5: six turns i -> i + r and six mirrors i -> r - i (mod 6)."""
    return sorted({tuple((i + r) % 6 for i in range(6)) for r in range(6)}
                  | {tuple((r - i) % 6 for i in range(6)) for r in range(6)})


def test_burnside_and_the_candidates_on_the_hexagon(monkeypatch):
    E = _E()
    perms = _hexagon()
    assert len(perms) == 12 and E.is_invariant(perms, range(6))
    assert [E.burnside(perms, range(6), 1, k) for k in (1, 2, 3)] == [1, 3, 3]
    assert [tuple(c) for c in E.candidates(perms, range(6), ["F"], 2)] == [
        ((0, "F"),), ((0, "F"), (1, "F")), ((0, "F"), (2, "F")), ((0, "F"), (3, "F"))]
    xy = [c for c in E.candidates(perms, range(6), ["F", "Cl"], 2) if sorted(g for _, g in c) == ["Cl", "F"]]
    assert len(xy) == 3                                                  # 1,2-, 1,3- and 1,4-XY
    assert E.count(perms, range(6), 2, 2) == (2 + 3 + 3 + 3, True)
    # a selection the symmetry does not keep: sites 0, 1, 3 are one orbit of single groups (all ring sites are)
    assert E.count(perms, (0, 1, 3), 1, 1) == (1, True) and not E.is_invariant(perms, (0, 1, 3))
    # with two groups: 0-1 ortho, 0-3 para and 1-3 meta, each its own class, named by its smallest member inside
    assert [tuple(c) for c in E.candidates(perms, (0, 1, 3), ["F"], 2)] == [
        ((0, "F"),), ((0, "F"), (1, "F")), ((0, "F"), (3, "F")), ((1, "F"), (3, "F"))]
    assert E.orbits(perms) == [tuple(range(6))] and E.orbits(perms, (1, 3)) == [(1, 3)]
    # past EXACT_LIMIT the count is Burnside's over the selection's orbits (all six sites: 1 + 3), a bound
    monkeypatch.setattr(E, "EXACT_LIMIT", 0)
    assert E.count(perms, (0, 1, 3), 1, 2) == (4, False)


# --- 2. 0D benzene: the isomer counts ---------------------------------------------------------------------

def test_benzene_isomer_counts(benzene):
    E = _E()
    built, est = generate(benzene, BENZENE_H, "F", 3)
    by_k = [sum(1 for _, v in built if v["k"] == k) for k in (1, 2, 3)]
    assert by_k == [1, 3, 3] and est.count == 7 and not est.count_is_bound
    built, est = generate(benzene, BENZENE_H, "F,Cl", 2)
    xy = [v for _, v in built if v["k"] == 2 and sorted(v["groups"]) == ["Cl", "F"]]
    assert len(xy) == 3 and est.count == len(built) == 2 + 3 + 3 + 3
    assert len(E.permutations(benzene)) == 24 // 2         # D6h's 24 operations give 12 permutations of a flat ring


# --- 3. 3D/2D/1D/0D against the brute-force oracle -------------------------------------------------------------

def test_3d_hkust_one_btc_ring(hkust):
    _rdkit()
    ring = btc_ring_h(hkust)
    assert len(ring) == 3
    perms = space_perms(hkust)
    assert len(perms) == 48                                 # Fm-3m's point group on the primitive cell
    out = generate(hkust, ring, "F", 2)
    assert_placed(hkust, out, perms, ring, ["F"], 2)


def test_2d_graphane():
    _rdkit()
    g = graphane()
    hs = hydrogens(g)
    perms = space_perms(g)
    assert_placed(g, generate(g, hs, "F", 2), perms, hs, ["F"], 2)
    assert_placed(g, generate(g, hs, "F,Cl", 2), perms, hs, ["F", "Cl"], 2)


@pytest.mark.parametrize("repeat", [1, 2])
def test_1d_polyacetylene(repeat):
    _rdkit()
    p = polyacetylene(repeat)
    hs = hydrogens(p)
    assert len(hs) == 2 * repeat
    perms = space_perms(p)
    assert_placed(p, generate(p, hs, "F,OH", 2), perms, hs, ["F", "OH"], 2)


def test_0d_ethylene_carbonate():
    _rdkit()
    E = _E()
    ec = suite_ec()
    hs = hydrogens(ec)
    assert len(hs) == 4
    perms = point_perms(ec, E.MOL_SYMPREC)
    assert sorted(E.permutations(ec)) == perms
    assert_placed(ec, generate(ec, hs, "F,Cl", 2), perms, hs, ["F", "Cl"], 2)


@pytest.mark.parametrize("which", ["diamond", "hBN"])
def test_saturated_sites_are_skipped_and_counted(which):
    _rdkit()
    E = _E()
    if which == "diamond":
        s = read_cif(SUITE / "2-dense-3d" / "diamond" / "OPT" / "diamond_opt.cif", (True, True, True))[1]
    else:
        s = read_cif(SUITE / "3-slab-2d" / "hBN" / "structure" / "hBN.cif", (True, True, False))[1]
    sites = list(range(s.n_sites))
    rec = Recorder()
    built, est = generate(s, sites, "F", 1, ctx=rec)
    n = len(E.orbits(space_perms(s), sites))
    assert built == [] and est.count == n == (1 if which == "diamond" else 2)
    why = E._WHY["direction"].format(n=n)
    assert rec.calls == [(1.0, E.SKIPPED.format(n=n, m=n, why=why), True)]          # forced: the CLI prints it


# --- 4. HKUST-1: every H, the estimate against the oracle ---------------------------------------------------------

def test_hkust_estimate_over_every_h(hkust):
    E = _E()
    hs = hydrogens(hkust)
    perms = space_perms(hkust)
    assert E.orbits(E.permutations(hkust), hs) == [tuple(hs)]          # one orbit of 24 H
    est = E.estimate(hkust, {"groups.sites": tuple(hs), "groups.set": "F,Cl", "groups.max_per_cell": 2})
    assert est.count == len(oracle(perms, hs, ["F", "Cl"], 2)) and not est.count_is_bound
    one = E.estimate(hkust, {"groups.sites": tuple(btc_ring_h(hkust)), "groups.set": "F", "groups.max_per_cell": 1})
    assert one.count == len(oracle(perms, btc_ring_h(hkust), ["F"], 1)) == 1


# --- 5. BK59: two processes, then a kill and a resume ---------------------------------------------------------------

BENZENE_JOB = """
from pathlib import Path
from mace import builder
from mace.builder import jobs
bz = builder.run(builder.get("molecule.from_smiles"), values={"smiles.text": "c1ccccc1", "seed": 1}).structure
"""
DETERMINISM = BENZENE_JOB + """
jobs.run(builder.get("enumerate.groups"), out=Path(sys.argv[1]), source=bz,
         values={"groups.sites": (6, 7, 8, 9, 10, 11), "groups.set": "F,Cl,OH", "groups.max_per_cell": 3,
                 "jobs.max_candidates": 50, "seed": 7})
"""
KILL = BENZENE_JOB + """
import os, signal
real = jobs._append_index
seen = []
def append(fh, data):
    if len(seen) == 6:
        os.kill(os.getpid(), signal.SIGKILL)
    seen.append(1)
    real(fh, data)
jobs._append_index = append
jobs.run(builder.get("enumerate.groups"), out=Path(sys.argv[1]), source=bz,
         values={"groups.sites": (6, 7, 8, 9, 10, 11), "groups.set": "F,Cl", "groups.max_per_cell": 2, "seed": 7})
"""


def run_child(tmp_path, code, *args, hashseed="0"):
    env = mace_env(tmp_path, PYTHONPATH=str(TESTS), PYTHONHASHSEED=str(hashseed))
    script = f"import sys\nsys.path.insert(0, {str(REPO_ROOT)!r})\n" + code
    return subprocess.run([sys.executable, "-c", script, *map(str, args)], cwd=str(tmp_path), env=env,
                          capture_output=True, text=True, timeout=1200)


def test_two_processes_with_different_hash_seeds_write_the_same_index(tmp_path):
    _rdkit()
    for name, seed in (("a", 1), ("b", 2)):
        r = run_child(tmp_path, DETERMINISM, tmp_path / name, hashseed=seed)
        assert r.returncode == 0, r.stderr[-3000:]
    a, b = (tmp_path / "a" / "index.jsonl").read_bytes(), (tmp_path / "b" / "index.jsonl").read_bytes()
    assert a == b and a.count(b"\n") == 50


def test_killed_then_resumed_gives_the_uninterrupted_index(tmp_path, benzene):
    from mace import builder
    from mace.builder import jobs
    ref = tmp_path / "ref"
    values = {"groups.sites": BENZENE_H, "groups.set": "F,Cl", "groups.max_per_cell": 2, "seed": 7}
    res = jobs.run(builder.get("enumerate.groups"), out=ref, source=benzene, values=values)
    assert res["status"] == "done" and res["count"] == 2 + 9                # k = 1: F, Cl; k = 2: 3 + 3 + 3
    out = tmp_path / "killed"
    r = run_child(tmp_path, KILL, out)
    assert r.returncode == -signal.SIGKILL, (r.returncode, r.stderr[-2000:])
    assert (out / "index.jsonl").read_bytes().count(b"\n") == 6
    res = jobs.resume(out)
    assert res["status"] == "done" and res["count"] == 11
    assert (out / "index.jsonl").read_bytes() == (ref / "index.jsonl").read_bytes()


# --- 6. replay ---------------------------------------------------------------------------------------------------

def _dilate(s, rmsd):
    """Every position scaled about the centroid by 1 + e with e = rmsd / Rg (PB-S1's helper: the RMSD after the
    best rotation of a pure dilation is e * Rg)."""
    n = s.n_sites
    c = [sum(p[k] for p in s.positions) / n for k in range(3)]
    rg = math.sqrt(sum((p[k] - c[k]) ** 2 for p in s.positions for k in range(3)) / n)
    e = rmsd / rg
    pos = tuple(tuple(c[k] + (1 + e) * (p[k] - c[k]) for k in range(3)) for p in s.positions)
    return Structure(numbers=s.numbers, positions=pos, lattice=s.lattice)


def test_rebuild_a_candidate_within_embed_tol(tmp_path, benzene):
    from mace import builder
    from mace.builder import jobs, record
    from mace.builder.kinds.fragments import EMBED_TOL
    values = {"groups.sites": BENZENE_H, "groups.set": "F,OH", "groups.max_per_cell": 2, "seed": 5}
    out = tmp_path / "job"
    jobs.run(builder.get("enumerate.groups"), out=out, source=benzene, values=values)
    built, _ = generate(benzene, BENZENE_H, "F,OH", 2, clean=True, seed=5)
    i = 4
    rec = jobs.candidate_record_at(out, i)
    s = built[i][0]
    assert json.loads(rec.variant) == built[i][1]
    assert record.rebuild(rec, source=benzene).verdict == "within_tolerance"
    assert record.rebuild(rec, source=benzene, compare_with=_dilate(s, EMBED_TOL / 2)).verdict == "within_tolerance"
    assert record.rebuild(rec, source=benzene, compare_with=_dilate(s, 2 * EMBED_TOL)).verdict == "different"


# --- 7. refusals, the cap and the large-run question through MCP ----------------------------------------------------

def test_r_enum_1_and_an_unknown_group(tmp_path, benzene):
    from mace import builder
    from mace.builder import jobs
    kind = builder.get("enumerate.groups")
    with pytest.raises(RefusedError) as e:
        jobs.run(kind, out=tmp_path / "a", source=benzene,
                 values={"groups.sites": (6, 7), "groups.set": "F", "groups.max_per_cell": 3})
    assert R_ENUM_1.format(n=3) in reasons(e) and not (tmp_path / "a").exists()
    with pytest.raises(RefusedError) as e:
        jobs.run(kind, out=tmp_path / "b", source=benzene, values={"groups.sites": BENZENE_H, "groups.set": "F,XY"})
    assert _E().UNKNOWN_GROUP.format(name="XY") in reasons(e) and not (tmp_path / "b").exists()


def test_the_cap(tmp_path, benzene):
    from mace import builder
    from mace.builder import jobs
    res = jobs.run(builder.get("enumerate.groups"), out=tmp_path / "c", source=benzene,
                   values={"groups.sites": BENZENE_H, "groups.set": "F", "groups.max_per_cell": 2,
                           "jobs.max_candidates": 2, "groups.clean": False})
    assert res["count"] == 2 and res["capped"] is True and res["reason"] == BK60.format(N=2)


def test_the_large_run_through_the_mcp_tool(tmp_path, benzene, monkeypatch):
    _ase()
    from ase.io import write
    from mace.builder import jobs, mcp
    from mace.mcp_server.context import ServerConfig, ToolContext
    for var in (jobs.LARGE_COUNT_ENV, jobs.LARGE_GB_ENV, jobs.LARGE_MINUTES_ENV):
        monkeypatch.delenv(var, raising=False)
    write(str(tmp_path / "bz.extxyz"), benzene.to_ase(), format="extxyz")
    ctx = ToolContext(ServerConfig(root=tmp_path))
    args = {"path": "bz.extxyz", "groups_sites": [7, 8, 9, 10, 11, 12], "groups_set": "F,Cl,Br,I,OH,NH2",
            "groups_max_per_cell": 6, "groups_clean": False}
    E = _E()
    assert E.estimate(benzene, {"groups.sites": BENZENE_H, "groups.set": args["groups_set"],
                                "groups.max_per_cell": 6}).count > jobs.LARGE_COUNT
    with pytest.raises(RefusedError) as e:
        mcp._run_tool(ctx, "enumerate.groups", dict(args, out="big"))
    assert reasons(e)[0].startswith(jobs.LARGE_RUN.split("(")[0]) and not (tmp_path / "big").exists()
    res = mcp._run_tool(ctx, "enumerate.groups", dict(args, out="big", confirm_large=True, jobs_max_candidates=3))
    assert res["count"] == 3 and res["capped"] is True and (tmp_path / "big" / "job.json").is_file()


# --- 8. the CLI end to end ----------------------------------------------------------------------------------------

def test_cli_run_then_jobs(tmp_path, benzene):
    _ase()
    from ase.io import write
    write(str(tmp_path / "bz.extxyz"), benzene.to_ase(), format="extxyz")
    env = mace_env(tmp_path, MACE_SITE_CONFIG=str(tmp_path / "site.toml"), MACE_CONFIG_DIR=str(tmp_path / "cfg"),
                   XDG_CONFIG_HOME=str(tmp_path / "xdgc"), XDG_DATA_HOME=str(tmp_path / "xdgd"))

    def mace(*args):
        return subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", *map(str, args)], cwd=str(tmp_path),
                              env=env, text=True, capture_output=True, timeout=600, stdin=subprocess.DEVNULL)
    r = mace("build", "run", "enumerate.groups", "--input", "bz.extxyz", "--groups-sites", "7,8,9,10,11,12",
             "--groups-set", "F", "--groups-max-per-cell", "2", "--out", "D", "--yes")
    assert r.returncode == 0, (r.stdout[-3000:], r.stderr[-3000:])
    r = mace("build", "jobs", "D")
    assert r.returncode == 0, r.stderr[-3000:]
    listing = json.loads(r.stdout)
    assert listing["total"] == 4 and [line["variant"]["k"] for line in listing["lines"]] == [1, 2, 2, 2]
    assert [line["variant"]["label"] for line in listing["lines"]] == ["F7", "F7-F8", "F7-F9", "F7-F10"]


# --- 9. a walk of skipped candidates can be canceled and is capped (REV-P3-B m5) ---------------------------------

class Stop(Exception):
    pass


class Cancels(Recorder):
    """A ctx canceled after ``after`` checks: its check raises from then on (as a job's ctx does)."""

    def __init__(self, after):
        super().__init__()
        self.checks, self.after = 0, after

    def check(self):
        self.checks += 1
        if self.checks > self.after:
            self.canceled = True
            raise Stop()


def diamond():
    a = 3.567
    frac = [(0, 0, 0), (0, .5, .5), (.5, 0, .5), (.5, .5, 0), (.25, .25, .25), (.25, .75, .75), (.75, .25, .75),
            (.75, .75, .25)]
    return Structure.from_cell([6] * 8, [tuple(a * x for x in f) for f in frac], [(a, 0, 0), (0, a, 0), (0, 0, a)],
                               pbc=(True, True, True))


#: every site of diamond, three groups, up to three per cell: 43 placements, every one skipped (R-frag-8)
SATURATED = {"groups.sites": tuple(range(8)), "groups.set": "F,Cl,OH", "groups.max_per_cell": 3, "groups.clean": False}


def placements(monkeypatch):
    E = _E()
    tried = []
    place = E._place
    monkeypatch.setattr(E, "_place", lambda *a, **k: (tried.append(1), place(*a, **k))[1])
    return tried


def test_a_walk_of_skipped_candidates_is_canceled(monkeypatch):
    _spglib()
    _ase()
    E = _E()
    s = diamond()
    assert E.estimate(s, SATURATED).count == 43
    tried = placements(monkeypatch)
    ctx = Cancels(3)
    with pytest.raises(Stop):
        list(E.groups(s, SATURATED, ctx=ctx))
    assert ctx.canceled and len(tried) == 3


def test_the_cap_stops_a_walk_of_skipped_candidates(monkeypatch):
    _spglib()
    _ase()
    E = _E()
    tried = placements(monkeypatch)
    rec = Recorder()
    assert list(E.groups(diamond(), dict(SATURATED, **{"jobs.max_candidates": 10}), ctx=rec)) == []
    assert len(tried) == 11                                   # the walk stops once it passes the cap
    why = E._WHY["direction"].format(n=11)
    assert rec.calls == [(1.0, E.SKIPPED.format(n=11, m=11, why=why), True), (1.0, BK60.format(N=10), True)]


# --- 10. the symmetry tolerance is a setting (REV-P3-B m10, decision 58) ------------------------------------------

def bent_benzene():
    """A regular hexagon (C-C 1.39 Å, C-H 1.09 Å) whose first hydrogen (atom 7) is moved 0.30 Å in the plane, across
    its C-H line (the bond stays a bond, 1.13 Å): of D6h only the plane's mirror is left, which moves no atom, so
    each of the six H is its own class."""
    pos = []
    for r in (1.39, 1.39 + 1.09):
        for k in range(6):
            t = math.radians(60 * k)
            pos.append((r * math.cos(t), r * math.sin(t), 0.0))
    pos[6] = (pos[6][0], 0.30, 0.0)
    return Structure.from_cell([6] * 6 + [1] * 6, pos, [None, None, None], pbc=(False,) * 3)


def test_the_tolerance_is_a_setting():
    """Hand counts: one F on a regular benzene's six H is 1 placement (one class); on the bent ring 6 at the default
    0.1 Å (six classes), and 1 again at 0.45 Å, where the 0.30 Å step is within the tolerance (D6h's 24 operations
    are 12 permutations of a flat ring)."""
    pytest.importorskip("numpy")
    E = _E()
    values = {"groups.sites": BENZENE_H, "groups.set": "F", "groups.max_per_cell": 1}
    assert E.estimate(bent_benzene(), values).count == 6
    assert E.estimate(bent_benzene(), dict(values, **{"groups.symprec": None})).count == 6
    assert E.estimate(bent_benzene(), dict(values, **{"groups.symprec": 0.45})).count == 1
    assert len(E.permutations(bent_benzene())) == 1 and len(E.permutations(bent_benzene(), symprec=0.45)) == 12


def test_the_tolerance_on_the_cli_and_the_mcp_tool(tmp_path):
    from mace import builder
    from mace.builder import mcp
    from mace.codes import schema
    from mace.core.selection import PartialSelection
    kind = builder.get("enumerate.groups")
    props = schema.to_mcp_schema(builder.specs(kind), PartialSelection(extra={"kind": kind.id}))["properties"]
    assert props["groups_symprec"]["type"] == "number"
    env = mace_env(tmp_path, MACE_SITE_CONFIG=str(tmp_path / "site.toml"), MACE_CONFIG_DIR=str(tmp_path / "cfg"),
                   XDG_CONFIG_HOME=str(tmp_path / "xdgc"), XDG_DATA_HOME=str(tmp_path / "xdgd"))

    def mace(*args):
        return subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", *map(str, args)], cwd=str(tmp_path),
                              env=env, text=True, capture_output=True, timeout=600, stdin=subprocess.DEVNULL)
    r = mace("build", "run", "enumerate.groups", "--help")
    assert r.returncode == 0 and "--groups-symprec" in r.stdout, (r.stdout[-3000:], r.stderr[-3000:])
    _ase()
    from ase.io import write
    write(str(tmp_path / "bent.extxyz"), bent_benzene().to_ase(), format="extxyz")
    run = ("build", "run", "enumerate.groups", "--input", "bent.extxyz", "--groups-sites", "7,8,9,10,11,12",
           "--groups-set", "F", "--no-groups-clean", "--yes")
    r = mace(*run, "--groups-symprec", "0.6", "--out", "X")
    assert r.returncode == 2 and "groups.symprec" in r.stdout + r.stderr and not (tmp_path / "X").exists()
    _rdkit()
    for flag, n in (((), 6), (("--groups-symprec", "0.45"), 1)):
        out = "D%d" % n
        r = mace(*run, *flag, "--out", out)
        assert r.returncode == 0, (r.stdout[-3000:], r.stderr[-3000:])
        assert json.loads(mace("build", "jobs", out).stdout)["total"] == n
    from mace.mcp_server.context import ServerConfig, ToolContext
    ctx = ToolContext(ServerConfig(root=tmp_path))
    args = {"path": "bent.extxyz", "groups_sites": [7, 8, 9, 10, 11, 12], "groups_set": "F", "groups_clean": False}
    assert mcp._run_tool(ctx, "enumerate.groups", dict(args, out="M6"))["count"] == 6
    assert mcp._run_tool(ctx, "enumerate.groups", dict(args, out="M1", groups_symprec=0.45))["count"] == 1

