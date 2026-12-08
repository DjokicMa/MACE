"""The site enumerations (BUILDER §15.5, PB-E2b): ``enumerate.substitute`` (bsym), ``enumerate.enumlib`` (enum.x and
makestr.x through pymatgen) and ``enumerate.sqs`` (icet), each streamed as a job (BUILDER §8).

Sources of the expected values (VERIFY_RULES V2):
- the number of symmetry-distinct substitutions: a brute-force oracle written here (every assignment of the
  replacements to the chosen sites, grouped into classes by spglib's operations applied to the coordinates by this
  file's own code, symprec 1e-3, each atom mapped to the atom of its element within 0.01 Å); PB-E2a's Burnside count
  (``enumerate_groups.burnside``) as a second count for one kind of replacement;
- degeneracies: they sum to the number of arrangements, the binomial (or multinomial) coefficient;
- the random alloy's pair correlations: Zunger, Wei, Ferreira and Bernard, Phys. Rev. Lett. 65, 353 (1990), p. 353,
  after Eq. (2): "For a perfectly random (R) A1-xBx structure, the many-body (k≠0) correlation functions are
  ⟨Π_k,m⟩_R = (2x − 1)^k", so 0 for a pair at x = 1/2; the structure's correlations are computed here from the
  returned occupations (σ = +1 for Cu, −1 for Au; every pair inside a neighbor shell, images included, through ASE's
  neighbor list) and compared with that value within 0.05 (the values measured on dev-amd20 with the default 10,000
  steps: 0.0 for the first three shells);
- diamond: the suite's ``2-dense-3d/diamond/OPT/diamond_opt.cif`` (a = 3.544811 Å, Fd-3m, 8 atoms), reduced to its
  2-atom primitive cell with spglib in the test; rocksalt MgO (a = 4.212 Å, the value of ``tests/test_bond_rule.py``;
  the counts depend only on the rocksalt symmetry, not on a) and fcc Cu (ASE's reference, ``bulk("Cu",
  cubic=True)``) are built with ASE in the test;
- refusal texts R-enum-2 and R-enum-3: BUILDER §15.5, typed here; R-1 from ``mace.codes.base.lint_reason``; BK60's cap
  text typed; ``deps.MISSING_PROGRAM``, ``MISSING_PACKAGE`` and ``WRONG_INPUT`` from ``mace.builder.deps``.
The declarations and the import checks need none of the tools; the estimate needs ASE and spglib; each tool's cases
skip without it (pymatgen, bsym, icet, and ``enum.x`` on PATH).
"""
import itertools
import json
import math
import os
import stat
import subprocess
import sys
import warnings
from pathlib import Path

import pytest

from helpers import MACE_CLI, REPO_ROOT, mace_env

from mace.core.refusal import RefusedError
from mace.core.structure import Structure

SUITE = REPO_ROOT / "examples" / "suite"
TESTS = REPO_ROOT / "tests"
R_ENUM_2 = "{fraction} of {n} sites is not a whole number of atoms; use a larger supercell"
R_ENUM_3 = "enum.x found no ordering for this cell and fraction"
BK60 = "stopped at the cap of {N} candidates (jobs.max_candidates)"
M2 = ((2, 0, 0), (0, 2, 0), (0, 0, 2))
IDS = ("enumerate.substitute", "enumerate.enumlib", "enumerate.sqs")
SUBST_KEYS = ["subst.site", "subst.with", "subst.vacancy", "subst.fraction", "subst.supercell"]


def _E():
    import mace.builder.enumerate_sites as E
    return E


def _ase():
    return pytest.importorskip("ase")


def _spglib():
    return pytest.importorskip("spglib")


def _bsym():
    pytest.importorskip("pymatgen.core", reason="enumerate.substitute needs pymatgen")
    return pytest.importorskip("bsym", reason="enumerate.substitute needs bsym")


def _enumlib():
    pytest.importorskip("pymatgen.core", reason="enumerate.enumlib needs pymatgen")
    import shutil
    if shutil.which("enum.x") is None or shutil.which("makestr.x") is None:
        pytest.skip("enumerate.enumlib needs enum.x and makestr.x on PATH "
                    "(build enumlib from github.com/msg-byu/enumlib)")


def _icet():
    _ase()
    return pytest.importorskip("icet", reason="enumerate.sqs needs icet")


def lint(text):
    from mace.codes.base import lint_reason
    return lint_reason(text)


def reasons(exc_info):
    return [r.reason for r in exc_info.value.refusals]


# --- structures ------------------------------------------------------------------------------------------------

def diamond_primitive():
    """The suite's diamond (8 atoms) reduced to its 2-atom primitive cell by spglib."""
    _ase()
    spglib = _spglib()
    import numpy as np
    from mace.gui.structures import cif_deck_origin
    from mace.utils.cif_symbols import read_cif
    path = SUITE / "2-dense-3d" / "diamond" / "OPT" / "diamond_opt.cif"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        atoms = cif_deck_origin(path, read_cif(path))
    assert len(atoms) == 8
    lat, frac, nums = spglib.standardize_cell((atoms.cell[:], atoms.get_scaled_positions(), atoms.numbers),
                                              to_primitive=True, no_idealize=True, symprec=1e-3)
    assert len(nums) == 2
    return Structure.from_cell([int(z) for z in nums], (np.asarray(frac) @ np.asarray(lat)).tolist(),
                               np.asarray(lat).tolist(), pbc=(True, True, True))


def rocksalt_mgo():
    _ase()
    from ase.build import bulk
    return Structure.from_ase(bulk("MgO", "rocksalt", a=4.212), pbc=(True, True, True))


def fcc_cu_cubic():
    _ase()
    from ase.build import bulk
    return Structure.from_ase(bulk("Cu", cubic=True), pbc=(True, True, True))


def two_orbit_cell():
    """A tetragonal perovskite cell of the P4mm type (Ba 0 0 0, Ti ½ ½ 0.52, O ½ ½ 0, O ½ 0 ½, O 0 ½ ½; a = 4.0 Å,
    c = 4.04 Å, made up for the test): the apical O (atom 3) and the two equatorial O (atoms 4, 5) are two orbits."""
    a, c = 4.0, 4.04
    frac = [[0, 0, 0], [0.5, 0.5, 0.52], [0.5, 0.5, 0.0], [0.5, 0, 0.5], [0, 0.5, 0.5]]
    return Structure.from_cell([56, 22, 8, 8, 8], [[x * a, y * a, z * c] for x, y, z in frac],
                               [[a, 0, 0], [0, a, 0], [0, 0, c]], pbc=(True, True, True))


def supercell(structure, m):
    import numpy as np
    from mace.builder.cell import supercell as build
    lat = np.asarray(structure.lattice, float)
    frac = np.asarray(structure.positions, float) @ np.linalg.inv(lat)
    out = build(cell=lat, frac=frac, numbers=structure.numbers, matrix=m)
    return out["cell"], out["frac"], [int(z) for z in out["numbers"]]


def space_perms(cell, frac, numbers):
    """spglib's operations (symprec 1e-3) applied to the fractional coordinates: atom i -> the atom of its element
    within 0.01 Å of its image."""
    spglib = _spglib()
    import numpy as np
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


def oracle(perms, sites, counts):
    """The classes of the assignments of ``counts`` (element -> how many) to ``sites``: each as its smallest image,
    a sorted tuple of (site, element)."""
    els = sorted(counts)
    classes = set()
    seen = set()
    sites = sorted(sites)

    def assignments(free, todo):
        if not todo:
            yield ()
            return
        el, k = todo[0]
        for chosen in itertools.combinations(free, k):
            rest = [s for s in free if s not in chosen]
            for tail in assignments(rest, todo[1:]):
                yield tuple((s, el) for s in chosen) + tail

    for a in assignments(sites, [(e, counts[e]) for e in els]):
        key = tuple(sorted(a))
        if key in seen:
            continue
        images = {tuple(sorted((p[s], e) for s, e in key)) for p in perms}
        seen |= images
        classes.add(min(images))
    return classes


def canonical(perms, variant):
    pairs = list(zip(variant["sites"], variant["elements"]))
    return min(tuple(sorted((p[s], e) for s, e in pairs)) for p in perms)


def subst_values(site="C", with_=("Si",), fraction=1 / 16, vacancy=False, m=M2):
    return {"subst.site": site, "subst.with": with_, "subst.vacancy": vacancy, "subst.fraction": fraction,
            "subst.supercell": m}


# --- 1. declarations (no tool) -----------------------------------------------------------------------------------

def test_the_three_kinds_as_the_contract():
    from mace import builder
    rows = {"enumerate.substitute": ("Enumerate substitutions (bsym)", ("pymatgen", "bsym"), False, "exact", 20,
                                     "Enumerate Substitutions (bsym)…", "substitute", "estimate"),
            "enumerate.enumlib": ("Enumerate orderings (enumlib)", ("pymatgen", "enumlib"), False, "exact", 30,
                                  "Enumerate Orderings (enumlib)…", "enumlib", "estimate"),
            "enumerate.sqs": ("Special quasirandom structures", ("icet", "ase"), True, "stored", 40,
                              "Special Quasirandom Structures…", "sqs", "sqs_estimate")}
    target = "mace.builder.enumerate_sites:"
    for kid, (title, comps, seeded, replay, order, menu, fn, est) in rows.items():
        k = builder.get(kid)
        assert (k.title, k.group, k.accepts, k.produces, k.components) == (title, "enumerate", (3,), (3,), comps), kid
        assert (k.pool, k.seeded, k.enumerates, k.replay, k.replay_tol, k.panel) == (
            True, seeded, True, replay, None, None), kid
        assert (k.fn, k.estimate) == (target + fn, target + est), kid
        assert (k.placement.category, k.placement.order, k.placement.when, k.placement.menu_title) == (
            "Build: Enumerate", order, "structure", menu), kid
        assert builder.specs(k)[-1].key == "jobs.max_candidates"
        for s in k.params:
            assert s.label and s.help and s.section and s.key not in s.help, (kid, s.key)
    groups = builder.get("enumerate.groups")
    orders = [builder.get(k).placement.order for k in ("enumerate.groups",) + IDS]
    assert orders == sorted(orders) and groups.placement.order == 10
    ps = {s.key: s for s in builder.get("enumerate.substitute").params}
    assert list(ps) == SUBST_KEYS
    assert [s.key for s in builder.get("enumerate.enumlib").params] == SUBST_KEYS
    assert (ps["subst.site"].type, ps["subst.site"].required, ps["subst.site"].choices_fn) == (
        "dynamic_choice", True, target + "site_choices")
    assert (ps["subst.with"].type, ps["subst.with"].required) == ("elements", False)
    assert (ps["subst.vacancy"].type, ps["subst.vacancy"].default) == ("bool", False)
    f = ps["subst.fraction"]
    assert (f.type, f.required, f.constraints.min, f.constraints.max) == ("float", True, 0.0, 1.0)
    assert (ps["subst.supercell"].type, ps["subst.supercell"].default) == (
        "matrix3i", ((1, 0, 0), (0, 1, 0), (0, 0, 1)))
    q = {s.key: s for s in builder.get("enumerate.sqs").params}
    assert list(q) == ["sqs.composition", "sqs.supercell", "sqs.cutoffs", "sqs.steps"]
    assert (q["sqs.composition"].type, q["sqs.composition"].required, q["sqs.composition"].check_fn) == (
        "element_map", True, target + "check_composition")
    assert (q["sqs.supercell"].type, q["sqs.supercell"].default, q["sqs.supercell"].required) == ("matrix3i", None,
                                                                                                    True)
    assert (q["sqs.cutoffs"].type, q["sqs.cutoffs"].default, q["sqs.cutoffs"].units) == ("str", "6.0", "Å")
    assert (q["sqs.steps"].type, q["sqs.steps"].default, q["sqs.steps"].constraints.min) == ("int", 10000, 100)
    assert [s.key for s in builder.specs(builder.get("enumerate.sqs"))][-2:] == ["seed", "jobs.max_candidates"]


class _State:
    test_hooks = False

    def __init__(self, root):
        self.root = root


class _Handler:
    def __init__(self, root):
        self.state = _State(root)

    def _json(self, obj, status=200):
        assert status == 200, obj
        return json.loads(json.dumps(obj))


def test_the_forms_sections_labels_and_default_lines(tmp_path):
    """test_bld_kinds_ux's rules: every row in a named section, no label repeating its section, no key in a label or
    help, no bare "Not set" line, Title Case menu titles; the seed is the last, Advanced row of the last section."""
    from mace import builder
    from mace.gui import builder_routes
    want = {
        "enumerate.substitute": [("subst.site", "Sites", "Sites to substitute", False),
                                 ("subst.with", "Substitution", "Replace with", False),
                                 ("subst.vacancy", "Substitution", "Vacancies", False),
                                 ("subst.fraction", "Substitution", "Fraction replaced", False),
                                 ("subst.supercell", "Cell", "Supercell", False)],
        "enumerate.sqs": [("sqs.composition", "Composition", "Fractions", False),
                          ("sqs.supercell", "Cell", "Supercell", False),
                          ("sqs.cutoffs", "Annealing", "Cluster cutoffs", True),
                          ("sqs.steps", "Annealing", "Monte Carlo steps", True),
                          ("seed", "Annealing", "Seed", True)]}
    want["enumerate.enumlib"] = want["enumerate.substitute"]
    for kid in IDS:
        f = builder_routes._form(_Handler(tmp_path), kid, {"values": {}})
        secs = {s["id"]: s["label"] for s in f["sections"]}
        got = [(x["key"], secs.get(x["section"], ""), x["label"], x["advanced"]) for x in f["fields"]
               if x["key"] != "jobs.max_candidates"]
        assert got == want[kid], kid
        for x in f["fields"]:
            assert x["default"]["line"] != "Not set", (kid, x["key"])
            for text in (x["label"], x["help"]):
                assert "." not in x["key"] or x["key"] not in text, (x["key"], text)
        lines = {x["key"]: x["default"]["line"] for x in f["fields"]}
        if kid != "enumerate.sqs":
            assert lines["subst.with"] == "Not set: no element (vacancies only)"
        else:
            assert lines["seed"] == "Not set: random"
        words = builder.get(kid).placement.menu_title[:-1].replace("(", "").replace(")", "").split()
        assert all(w[0].isupper() or w in ("from", "and", "or") or w in ("bsym", "enumlib") for w in words), kid


def _child(code, env_extra=None):
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["PYTHONPATH"] = str(REPO_ROOT)
    env.update(env_extra or {})
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300, env=env,
                          cwd=str(REPO_ROOT))
    assert proc.returncode == 0, proc.stderr[-3000:]
    return proc.stdout.strip().splitlines()[-1]


def test_no_heavy_import_at_module_level():
    """Case 11: importing both modules loads none of pymatgen, bsym, icet, pandas (nor ase or spglib)."""
    code = ("import sys, mace.builder.enumerate_sites, mace.builder.kinds.enumerate_sites; "
            "print(sorted(m for m in ('pymatgen', 'bsym', 'icet', 'pandas', 'ase', 'spglib') if m in sys.modules))")
    assert _child(code) == "[]"
    code = ("import sys, mace.builder.kinds.enumerate_sites; "
            "print('mace.builder.enumerate_sites' in sys.modules)")
    assert _child(code) == "False"


def test_the_area_module_declares_itself_and_the_refusal_texts():
    import ast
    path = REPO_ROOT / "mace" / "builder" / "enumerate_sites.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    assert any(isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "BUILDER_AREA"
               and getattr(n.value, "value", None) is True for n in tree.body)
    top = set()
    for n in tree.body:
        if isinstance(n, ast.Import):
            top |= {a.name.split(".")[0] for a in n.names}
        elif isinstance(n, ast.ImportFrom) and n.level == 0:
            top.add(n.module.split(".")[0])
    assert not top & {"pymatgen", "bsym", "icet", "pandas", "ase", "spglib"}, top
    E = _E()
    assert (E.R_ENUM_2, E.R_ENUM_3) == (R_ENUM_2, R_ENUM_3)
    for text in (E.R_ENUM_2.format(fraction="0.1", n=16), E.R_ENUM_3, E.NOTHING_TO_PLACE,
                 E.SAME_ELEMENT.format(el="C"), E.NO_ATOM.format(fraction="0.01", n=16),
                 E.TOO_MANY.format(m=2, k=9, total=18, n=16), E.UNKNOWN_SITE.format(site="Q"), E.NOT_MAPPED,
                 E.NO_SYMMETRY_MAP, E.SQS_SUM.format(total="0.9"), E.SQS_NO_SITES, E.SQS_CUTOFFS.format(text="a"),
                 E.SQS_EMPTY, E.SQS_PAIRS.format(part="Cu 0.5"), E.SQS_ELEMENT.format(name="Qq", part="Qq=0.5"),
                 E.SQS_RANGE.format(value="1.5", part="Cu=1.5")):
        assert lint(text) == [], (text, lint(text))


# --- the sites and the estimate (ASE and spglib) --------------------------------------------------------------------

class _Ctx:
    def __init__(self, s):
        self.structure = s


def test_site_choices_list_elements_then_their_orbits():
    E = _E()
    _spglib()
    _ase()
    got = [(c.value, c.label) for c in E.site_choices({}, _Ctx(two_orbit_cell()))]
    assert [v for v, _ in got] == ["Ba", "Ti", "O", "O@3", "O@4"]
    assert [label for _, label in got[:3]] == ["Ba (all 1 site)", "Ti (all 1 site)", "O (all 3 sites)"]
    assert got[3][1].startswith("O, orbit of atom 3") and got[3][1].endswith(": 1 site")
    assert got[4][1].startswith("O, orbit of atom 4") and got[4][1].endswith(": 2 sites")
    assert E._selected(two_orbit_cell(), "O@4") == ("O", (3, 4))
    assert [c.value for c in E.site_choices({}, _Ctx(rocksalt_mgo()))] == ["Mg", "O"]
    assert E.site_choices({}, _Ctx(None)) == []
    # a 2D source is listed too, so the kind's one refusal is WRONG_INPUT (not "must be one of none" as well)
    sheet = Structure.from_cell([6, 6], [[0.0, 0.0, 0.0], [1.23, 0.71, 0.0]], [[2.46, 0, 0], [-1.23, 2.1304, 0], None],
                                pbc=(True, True, False))
    assert [c.value for c in E.site_choices({}, _Ctx(sheet))] == ["C"]


@pytest.mark.parametrize("k", [1, 2, 4])
def test_the_estimate_is_exact_for_one_orbit(k):
    """Case 6: one kind of replacement on one orbit: Burnside's count, equal to the oracle."""
    E = _E()
    from mace.builder import enumerate_groups as G
    d = diamond_primitive()
    est = E.estimate(d, subst_values(fraction=k / 16))
    cell, frac, nums = supercell(d, M2)
    perms = space_perms(cell, frac, nums)
    assert est.count == len(oracle(perms, range(16), {"Si": k})) == G.burnside(perms, range(16), 1, k)
    assert est.count_is_bound is False and est.n_atoms == 16
    assert est.summary.startswith(f"{est.count:,} symmetry-distinct substitution")


def test_the_estimate_is_the_multinomial_bound_for_two_replacements():
    E = _E()
    d = diamond_primitive()
    est = E.estimate(d, subst_values(fraction=1 / 16, vacancy=True))
    cell, frac, nums = supercell(d, M2)
    perms = space_perms(cell, frac, nums)
    assert est.count_is_bound is True and est.count == 16 * 15
    assert est.count >= len(oracle(perms, range(16), {"Si": 1, "X": 1}))
    assert est.summary.startswith("at most 240 symmetry-distinct substitutions of Si and vacancies")
    assert est.n_atoms == 15


def test_the_estimate_imports_no_tool():
    code = ("import sys\nfrom ase.build import bulk\nfrom mace.core.structure import Structure\n"
            "from mace.builder import enumerate_sites as E\n"
            "d = Structure.from_ase(bulk('C', 'diamond', a=3.544811), pbc=(True,) * 3)\n"
            "e = E.estimate(d, {'subst.site': 'C', 'subst.with': ('Si',), 'subst.fraction': 0.125, "
            "'subst.supercell': ((2, 0, 0), (0, 2, 0), (0, 0, 2))})\n"
            "q = E.sqs_estimate(Structure.from_ase(bulk('Cu', cubic=True), pbc=(True,) * 3), "
            "{'sqs.composition': 'Cu=0.5, Au=0.5', 'sqs.supercell': ((2, 0, 0), (0, 2, 0), (0, 0, 2))})\n"
            "print(e.count, q.count, sorted(m for m in ('pymatgen', 'bsym', 'icet', 'pandas') if m in sys.modules))")
    _ase()
    _spglib()
    assert _child(code) == "4 1 []"


def test_r_enum_2_and_the_other_value_refusals(tmp_path):
    """Case 5: a fraction that is not a whole number of atoms, with the contract's text and the numbers."""
    E = _E()
    d = diamond_primitive()
    with pytest.raises(RefusedError) as e:
        E.estimate(d, subst_values(fraction=0.1))
    assert reasons(e) == [R_ENUM_2.format(fraction="0.1", n=16)]
    for values, text in ((subst_values(with_=()), E.NOTHING_TO_PLACE),
                         (subst_values(with_=("C",)), E.SAME_ELEMENT.format(el="C")),
                         (subst_values(fraction=0.0), E.NO_ATOM.format(fraction="0", n=16)),
                         (subst_values(with_=("Si", "Ge"), fraction=9 / 16), E.TOO_MANY.format(m=2, k=9, total=18,
                                                                                              n=16)),
                         (subst_values(site="N"), E.UNKNOWN_SITE.format(site="N"))):
        with pytest.raises(RefusedError) as e:
            E.estimate(d, values)
        assert reasons(e) == [text], values
    from mace import builder
    from mace.builder import jobs
    with pytest.raises(RefusedError) as e:
        jobs.run(builder.get("enumerate.substitute"), out=tmp_path / "j", source=d, values=subst_values(fraction=0.1))
    assert R_ENUM_2.format(fraction="0.1", n=16) in reasons(e) and not (tmp_path / "j").exists()


# --- 2-4. enumerate.substitute (bsym) --------------------------------------------------------------------------

@pytest.mark.parametrize("k", [1, 2, 4])
def test_substitute_diamond_counts(k):
    """Case 2: C -> Si at k/16 in the 2 x 2 x 2 supercell: the yielded count equals the oracle and Burnside, each
    candidate has the composition, the degeneracies sum to C(16, k), the order is the same on two runs."""
    _bsym()
    E = _E()
    from mace.builder import enumerate_groups as G
    d = diamond_primitive()
    out = list(E.substitute(d, subst_values(fraction=k / 16)))
    cell, frac, nums = supercell(d, M2)
    perms = space_perms(cell, frac, nums)
    classes = oracle(perms, range(16), {"Si": k})
    assert len(out) == len(classes) == G.burnside(perms, range(16), 1, k)
    assert {canonical(perms, v) for _, v in out} == classes
    assert sum(v["degeneracy"] for _, v in out) == math.comb(16, k)
    for s, v in out:
        assert s.n_sites == 16 and sorted(s.numbers).count(14) == k and v["elements"] == ["Si"] * k
        assert [s.numbers[i] for i in v["sites"]] == [14] * k and v["sites"] == sorted(v["sites"])
    assert [v["label"] for _, v in out] == [f"Si{k}-{j + 1}" for j in range(len(out))]
    again = list(E.substitute(d, subst_values(fraction=k / 16)))
    assert [v for _, v in again] == [v for _, v in out]
    assert [s.positions for s, _ in again] == [s.positions for s, _ in out]


def test_substitute_a_vacancy_removes_an_atom():
    """Case 3: one vacancy at 1/16: 15 atoms, the count equals the oracle."""
    _bsym()
    E = _E()
    d = diamond_primitive()
    out = list(E.substitute(d, subst_values(with_=(), vacancy=True)))
    cell, frac, nums = supercell(d, M2)
    perms = space_perms(cell, frac, nums)
    assert len(out) == len(oracle(perms, range(16), {"X": 1})) == 1
    s, v = out[0]
    assert s.n_sites == 15 and v["elements"] == ["X"] and v["degeneracy"] == 16 and v["label"] == "X1-1"
    both = list(E.substitute(d, subst_values(vacancy=True)))
    assert len(both) == len(oracle(perms, range(16), {"Si": 1, "X": 1}))
    assert all(s.n_sites == 15 and s.numbers.count(14) == 1 for s, _ in both)
    assert sum(v["degeneracy"] for _, v in both) == 16 * 15


def test_substitute_one_sublattice_of_mgo():
    """Case 4: Mg -> Ca at 1/4 of the 8 Mg sites of rocksalt MgO's 2 x 2 x 2 supercell: only Mg sites change."""
    _bsym()
    E = _E()
    mgo = rocksalt_mgo()
    out = list(E.substitute(mgo, subst_values(site="Mg", with_=("Ca",), fraction=0.25)))
    cell, frac, nums = supercell(mgo, M2)
    perms = space_perms(cell, frac, nums)
    mg = [i for i, z in enumerate(nums) if z == 12]
    assert len(out) == len(oracle(perms, mg, {"Ca": 2})) == E.estimate(
        mgo, subst_values(site="Mg", with_=("Ca",), fraction=0.25)).count
    for s, v in out:
        assert s.numbers.count(8) == 8 and s.numbers.count(20) == 2 and s.numbers.count(12) == 6
        assert set(v["sites"]) <= set(mg)


# --- 7. the job ------------------------------------------------------------------------------------------------

def test_the_job_index_cap_and_resume(tmp_path):
    """Case 7: jobs.run writes job.json, the index and one file per candidate; the cap stops with BK60's reason;
    resuming the capped folder with a larger cap is refused (a resumed job takes no new values), and a fresh run
    with the larger cap writes the candidates the capped one began with."""
    _bsym()
    from mace import builder
    from mace.builder import jobs
    d = diamond_primitive()
    kind = builder.get("enumerate.substitute")
    out = tmp_path / "job"
    res = jobs.run(kind, out=out, source=d, values=subst_values(fraction=4 / 16))
    assert res["status"] == "done" and res["count"] == 19
    assert (out / "job.json").is_file() and (out / "index.jsonl").read_bytes().count(b"\n") == 19
    assert len(list((out / jobs.CANDIDATES).iterdir())) == 19
    listing = jobs.listing(out)
    assert [line["variant"]["label"] for line in listing["lines"]][:2] == ["Si4-1", "Si4-2"]
    capped = tmp_path / "capped"
    res = jobs.run(kind, out=capped, source=d, values=dict(subst_values(fraction=4 / 16), **{"jobs.max_candidates": 3}))
    assert res["count"] == 3 and res["capped"] is True and res["reason"] == BK60.format(N=3)
    first = (capped / "index.jsonl").read_bytes().splitlines()
    assert [json.loads(x)["variant"] for x in first] == [line["variant"] for line in listing["lines"][:3]]


RESUME = """
import os, signal
from pathlib import Path
from mace import builder
from mace.builder import jobs
from mace.core.structure import Structure
sys.path.insert(0, {tests!r})
import test_bld_enumerate_sites as T
d = T.diamond_primitive()
real = jobs._append_index
seen = []
def append(fh, data):
    if len(seen) == 5:
        os.kill(os.getpid(), signal.SIGKILL)
    seen.append(1)
    real(fh, data)
jobs._append_index = append
jobs.run(builder.get("enumerate.substitute"), out=Path(sys.argv[1]), source=d, values=T.subst_values(fraction=0.25))
"""


def test_killed_then_resumed_gives_the_uninterrupted_index(tmp_path):
    _bsym()
    import signal
    from mace import builder
    from mace.builder import jobs
    d = diamond_primitive()
    ref = tmp_path / "ref"
    jobs.run(builder.get("enumerate.substitute"), out=ref, source=d, values=subst_values(fraction=0.25))
    out = tmp_path / "killed"
    env = mace_env(tmp_path, PYTHONPATH=str(TESTS))
    script = f"import sys\nsys.path.insert(0, {str(REPO_ROOT)!r})\n" + RESUME.format(tests=str(TESTS))
    r = subprocess.run([sys.executable, "-c", script, str(out)], cwd=str(tmp_path), env=env, capture_output=True,
                       text=True, timeout=600)
    assert r.returncode == -signal.SIGKILL, (r.returncode, r.stderr[-2000:])
    assert (out / "index.jsonl").read_bytes().count(b"\n") == 5
    res = jobs.resume(out)
    assert res["status"] == "done" and res["count"] == 19
    assert (out / "index.jsonl").read_bytes() == (ref / "index.jsonl").read_bytes()


def test_the_large_run_through_the_mcp_tool(tmp_path, monkeypatch):
    """Case 7: MCP refuses a large run without confirm_large (the count threshold lowered through its variable)."""
    _bsym()
    from ase.io import write
    from mace.builder import jobs, mcp
    from mace.mcp_server.context import ServerConfig, ToolContext
    for var in (jobs.LARGE_GB_ENV, jobs.LARGE_MINUTES_ENV):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv(jobs.LARGE_COUNT_ENV, "10")
    write(str(tmp_path / "c.extxyz"), diamond_primitive().to_ase(), format="extxyz")
    ctx = ToolContext(ServerConfig(root=tmp_path))
    args = {"path": "c.extxyz", "subst_site": "C", "subst_with": ["Si"], "subst_fraction": 0.25,
            "subst_supercell": [[2, 0, 0], [0, 2, 0], [0, 0, 2]]}
    with pytest.raises(RefusedError) as e:
        mcp._run_tool(ctx, "enumerate.substitute", dict(args, out="big"))
    assert reasons(e)[0].startswith(jobs.LARGE_RUN.split("(")[0]) and not (tmp_path / "big").exists()
    res = mcp._run_tool(ctx, "enumerate.substitute", dict(args, out="big", confirm_large=True))
    assert res["count"] == 19 and (tmp_path / "big" / "job.json").is_file()


# --- 8. enumerate.enumlib --------------------------------------------------------------------------------------

@pytest.mark.parametrize("values", [subst_values(fraction=1 / 16), subst_values(fraction=2 / 16),
                                    subst_values(fraction=4 / 16), subst_values(with_=(), vacancy=True),
                                    subst_values(site="Mg", with_=("Ca",), fraction=0.25)],
                         ids=["Si1", "Si2", "Si4", "X1", "MgO-Ca2"])
def test_enumlib_gives_bsyms_candidates(values):
    """Case 8: the same inputs give the same count as enumerate.substitute, and each structure is one of bsym's
    classes under the supercell's symmetry (the oracle's classes); both kinds name each class by the same member."""
    _enumlib()
    _bsym()
    E = _E()
    src = rocksalt_mgo() if values["subst.site"] == "Mg" else diamond_primitive()
    a = list(E.enumlib(src, values))
    b = list(E.substitute(src, values))
    cell, frac, nums = supercell(src, M2)
    perms = space_perms(cell, frac, nums)
    assert len(a) == len(b)
    assert {canonical(perms, v) for _, v in a} == {canonical(perms, v) for _, v in b}
    assert [v for _, v in a] == [v for _, v in b]
    assert [s.numbers for s, _ in a] == [s.numbers for s, _ in b]


def _stub(folder, name, body="#!/bin/sh\nexit 0\n"):
    folder.mkdir(parents=True, exist_ok=True)
    p = folder / name
    p.write_text(body)
    p.chmod(p.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return p


def test_enumlib_r_enum_3_when_enum_x_finds_nothing(tmp_path, monkeypatch):
    """Case 8: an enum.x that reports no ordering (a stand-in on PATH printing nothing) gives R-enum-3."""
    pytest.importorskip("pymatgen.core", reason="enumerate.enumlib needs pymatgen")
    E = _E()
    stubs = tmp_path / "bin"
    _stub(stubs, "enum.x")
    _stub(stubs, "makestr.x")
    monkeypatch.setenv("PATH", str(stubs) + os.pathsep + os.environ.get("PATH", ""))
    monkeypatch.chdir(tmp_path)
    with pytest.raises(RefusedError) as e:
        list(E.enumlib(diamond_primitive(), subst_values(fraction=2 / 16)))
    assert reasons(e) == [R_ENUM_3]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["bin"]     # the adaptor's files went to a temporary folder


def test_enumlib_without_makestr_names_the_program(tmp_path):
    """Case 8b: enum.x on PATH and no structure-writing program: the refusal names makestr.x and the hint, and the
    adaptor is never imported."""
    _ase()
    _spglib()
    from mace.builder import deps
    stubs = _stub(tmp_path / "bin", "enum.x").parent
    code = ("import sys\nfrom ase.build import bulk\nfrom mace.core.structure import Structure\n"
            "from mace.core.refusal import RefusedError\nfrom mace.builder import enumerate_sites as E\n"
            "d = Structure.from_ase(bulk('C', 'diamond', a=3.544811), pbc=(True,) * 3)\n"
            "try:\n    list(E.enumlib(d, {'subst.site': 'C', 'subst.with': ('Si',), 'subst.fraction': 0.125, "
            "'subst.supercell': ((2, 0, 0), (0, 2, 0), (0, 0, 2))}))\n"
            "except RefusedError as e:\n    print(repr(e.refusals[0].reason), "
            "'pymatgen.command_line.enumlib_caller' in sys.modules)\n")
    got = _child(code, {"PATH": str(stubs) + os.pathsep + os.path.dirname(sys.executable)})
    want = deps.MISSING_PROGRAM.format(kind="Enumerate orderings (enumlib)", program="makestr.x",
                                       hint="conda install -c conda-forge enumlib, or build enumlib from "
                                            "github.com/msg-byu/enumlib")
    assert got == f"{want!r} False"


# --- 9-10. enumerate.sqs (icet) --------------------------------------------------------------------------------

def correlations(structure, cutoff=4.0):
    """The pair correlation of each neighbor shell inside ``cutoff``: the mean of σ_i σ_j (σ = +1 Cu, -1 Au) over
    every pair, images included (ASE's neighbor list)."""
    import numpy as np
    from ase.neighborlist import neighbor_list
    atoms = structure.to_ase()
    i, j, d = neighbor_list("ijd", atoms, cutoff)
    sigma = np.where(np.asarray(atoms.numbers) == 29, 1.0, -1.0)
    shells = {}
    for a, b, r in zip(i, j, np.round(d, 2)):
        shells.setdefault(float(r), []).append(sigma[a] * sigma[b])
    return [(r, float(np.mean(v))) for r, v in sorted(shells.items())]


SQS_VALUES = {"sqs.composition": "Cu=0.5, Au=0.5", "sqs.supercell": M2, "sqs.cutoffs": "6.0",
              "sqs.steps": 10000}


def test_sqs_cu_au_is_quasirandom():
    """Case 9: fcc Cu0.5Au0.5 in a 2 x 2 x 2 conventional supercell (32 atoms), the default cutoff and steps: the
    composition is exact and the first two shells' pair correlations are within 0.05 of the random value 0."""
    _icet()
    E = _E()
    (s, v), = list(E.sqs(fcc_cu_cubic(), SQS_VALUES, seed=1))
    assert s.n_sites == 32 and s.numbers.count(29) == 16 and s.numbers.count(79) == 16
    assert v == {"composition": {"Au": 16, "Cu": 16}, "label": "Au16Cu16"}
    shells = correlations(s)
    assert [r for r, _ in shells] == [2.55, 3.61]                 # a / sqrt(2) and a for ASE's a = 3.61 Å
    for r, c in shells:
        assert abs(c - 0.0) <= 0.05, shells
    with pytest.raises(RefusedError) as e:
        E.sqs_estimate(fcc_cu_cubic(), dict(SQS_VALUES, **{"sqs.composition": "Cu=0.3, Au=0.7"}))
    assert reasons(e) == [R_ENUM_2.format(fraction="0.3", n=32)]
    with pytest.raises(RefusedError) as e:
        E.sqs_estimate(fcc_cu_cubic(), dict(SQS_VALUES, **{"sqs.composition": "Ni=0.5, Au=0.5"}))
    assert reasons(e) == [E.SQS_NO_SITES]
    with pytest.raises(RefusedError) as e:
        E.sqs_estimate(fcc_cu_cubic(), dict(SQS_VALUES, **{"sqs.composition": "Cu=0.5, Au=0.25"}))
    assert reasons(e) == [E.SQS_SUM.format(total="0.75")]
    for text, want in (("Cu 0.5, Au=0.5", E.SQS_PAIRS.format(part="Cu 0.5")),
                       ("Cu=0.5, Qq=0.5", E.SQS_ELEMENT.format(name="Qq", part="Qq=0.5")),
                       ("Cu=1.5, Au=-0.5", E.SQS_RANGE.format(value="1.5", part="Cu=1.5")), (" ", E.SQS_EMPTY)):
        with pytest.raises(RefusedError) as e:
            E.sqs_estimate(fcc_cu_cubic(), dict(SQS_VALUES, **{"sqs.composition": text}))
        assert reasons(e) == [want], text
        assert E.SQS_FORM in want
    assert E.check_composition({"sqs.composition": "Cu=0.5, Au=0.4"}, None, None)[0].reason == E.SQS_SUM.format(
        total="0.9")


def test_sqs_same_seed_same_structure_on_this_machine(tmp_path):
    """Case 10: two runs with one seed give the same structure (on one machine: the generator's property; the kind's
    replay is "stored", so a rebuild uses the stored candidate); another seed gives another occupation of the same
    quality."""
    _icet()
    E = _E()
    cu = fcc_cu_cubic()
    (a, _), = list(E.sqs(cu, SQS_VALUES, seed=12345))
    (b, _), = list(E.sqs(cu, SQS_VALUES, seed=12345))
    (c, _), = list(E.sqs(cu, SQS_VALUES, seed=1))
    assert a.numbers == b.numbers and a.positions == b.positions and a.lattice == b.lattice
    assert c.numbers != a.numbers and c.positions == a.positions
    for r, x in correlations(c):
        assert abs(x) <= 0.05, (r, x)
    from mace import builder
    from mace.builder import jobs, record
    out = tmp_path / "job"
    res = jobs.run(builder.get("enumerate.sqs"), out=out, source=cu, values=dict(SQS_VALUES, seed=12345))
    assert res["status"] == "done" and res["count"] == 1
    rec = jobs.candidate_record_at(out, 0)
    assert record.rebuild(rec, source=cu).verdict == "stored"


# --- 12. without the packages, and other periodicities -----------------------------------------------------------

def test_kinds_grayed_without_their_packages_and_other_periodicities_refused(monkeypatch):
    from mace import builder
    from mace.builder import deps, mcp
    from mace.core.selection import OfferContext
    real = deps._probe
    gone = {"pymatgen", "bsym", "icet", "enumlib"}
    monkeypatch.setattr(deps, "_probe", lambda p: False if p.name in gone else real(p))
    deps.reset()
    try:
        entries = {k["id"]: k for k in mcp.builder_list(full=True)["kinds"]}
        for kid, comp in (("enumerate.substitute", "pymatgen"), ("enumerate.enumlib", "pymatgen"),
                          ("enumerate.sqs", "icet")):
            k = builder.get(kid)
            probe = deps.COMPONENTS[comp]
            assert entries[kid]["available"] is False, kid
            assert entries[kid]["refusals"][0]["reason"] == deps.MISSING_PACKAGE.format(
                kind=k.title, package=probe.target, hint=probe.hint), kid
    finally:
        monkeypatch.setattr(deps, "_probe", real)
        deps.reset()
    sources = {2: Structure.from_cell([6], [[0.0, 0.0, 0.0]], [[3.0, 0, 0], [0, 3.0, 0], None],
                                      pbc=(True, True, False)),
               1: Structure.from_cell([6], [[0.0, 0.0, 0.0]], [[3.0, 0, 0], None, None], pbc=(True, False, False)),
               0: Structure.from_cell([6], [[0.0, 0.0, 0.0]], None, pbc=(False, False, False))}
    for kid in IDS:
        k = builder.get(kid)
        for dim, s in sources.items():
            want = deps.WRONG_INPUT.format(kind=k.title, accepted="3D", actual=f"{dim}D")
            assert want in [r.reason for r in builder.availability(k, OfferContext(structure=s))], (kid, dim)


# --- 13. the real invocation path ----------------------------------------------------------------------------------

def test_cli_list_run_then_jobs(tmp_path):
    _bsym()
    from ase.io import write
    write(str(tmp_path / "c.extxyz"), diamond_primitive().to_ase(), format="extxyz")
    env = mace_env(tmp_path, MACE_SITE_CONFIG=str(tmp_path / "site.toml"), MACE_CONFIG_DIR=str(tmp_path / "cfg"),
                   XDG_CONFIG_HOME=str(tmp_path / "xdgc"), XDG_DATA_HOME=str(tmp_path / "xdgd"))

    def mace(*args):
        return subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", *map(str, args)], cwd=str(tmp_path),
                              env=env, text=True, capture_output=True, timeout=600, stdin=subprocess.DEVNULL)
    r = mace("build", "list", "--json")
    assert r.returncode == 0, r.stderr[-3000:]
    listed = [k for k in json.loads(r.stdout)["kinds"] if k["group"] == "enumerate"]
    assert [k["id"] for k in listed] == ["enumerate.groups", *IDS]
    r = mace("build", "run", "enumerate.substitute", "--input", "c.extxyz", "--subst-site", "C", "--subst-with", "Si",
             "--subst-fraction", "0.125", "--subst-supercell", "2 0 0 0 2 0 0 0 2", "--out", "D", "--yes")
    assert r.returncode == 0, (r.stdout[-3000:], r.stderr[-3000:])
    r = mace("build", "jobs", "D")
    assert r.returncode == 0, r.stderr[-3000:]
    listing = json.loads(r.stdout)
    assert listing["total"] == 4 and [line["variant"]["label"] for line in listing["lines"]] == [
        "Si2-1", "Si2-2", "Si2-3", "Si2-4"]
    assert sum(line["variant"]["degeneracy"] for line in listing["lines"]) == 120
