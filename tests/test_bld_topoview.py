"""The topology kinds (BUILDER §15.5, PB-S3): ``topology.identify`` (MACE's simplification named against RCSR, the
net for the overlay, the building units drawn by RDKit) and ``topology.crystalnets`` (CrystalNets.jl in the user's
own Julia, a separate process; here a fake ``julia`` on PATH, and the real one only where
``julia -e 'using CrystalNets'`` works).

Sources of the expected values (VERIFY_RULES V2):
- the ids, titles, components, keys, types, defaults, bounds and R-topo-1's text: BUILDER §15.5's tables and refusal
  list (``contracts/BUILDER.md:766-767``, ``:783-784``, ``:812``), copied here; the menu titles, orders 50/60 and
  ``panel="builder_topology"``: the PB-S3 brief §1.1 (B10, BK108, BK109);
- the net names are RCSR's own: sodalite (``examples/suite/1-porous/SOD``) is ``sod``, rock salt ``pcu``
  (``tests/test_analysis_structure_tools.py`` ``test_textbook_nets``, ``test_sodalite_net_and_point_symbol``),
  HKUST-1 ``tbo`` (``test_hkust1_is_tbo``) with its 32 3-c and 24 4-c vertices (56); the 8-atom conventional NaCl
  cell is 8 vertices in the atoms mode (one per atom: RCSR's ``pcu`` has one vertex in its primitive cubic cell,
  ``mace/analysis/rcsr.py`` built-in ``pcu``, and the conventional rock-salt cell holds 8 of them);
- HKUST-1's one organic building unit, BTC (benzene-1,3,5-tricarboxylate, C9H3O6), 32 per cell: the COD 4002052
  CIF's ``_chemical_formula_sum`` 'C18 H6 Cu3 O12' × ``_cell_formula_units_Z`` 16 = 48 Cu and 32 C9H3O6, read here;
  BTC is a trianion (three carboxylates), so its drawing is found at charge -3;
- NaCl at tolerance 1.0: no bond, so R-topo-1 (Na–Cl is 2.82 Å at a = 5.64 Å; the bond radii's sum times 1.0 is
  shorter, ``mace.gui.structures.bond_pairs``: ``d < tolerance × (R_i + R_j)``, the sum read here);
- CrystalNets.jl's call and printed forms: its documentation and source (CrystalNets 1.2.0, read 2026-11-16:
  ``docs/src/index.md`` "determine_topology(path)" printing ``dia``; ``src/types.jl``
  ``InterpenetratedTopologyResult`` printing "2 interpenetrated substructures:" and "⋅ Subnet 1 → ..."); its
  citation: the README's "SciPost Chemistry: doi: 10.21468/SciPostChem.1.2.005".
"""
import ast
import json
import os
import shutil
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from helpers import MACE_CLI, REPO_ROOT, mace_env

SOD_CIF = REPO_ROOT / "examples" / "suite" / "1-porous" / "SOD" / "structure" / "SOD.cif"
HKUST_CIF = REPO_ROOT / "tests" / "data" / "analysis" / "HKUST1_COD4002052.cif"
IDS = ("topology.identify", "topology.crystalnets")
R_TOPO_1 = "No net was found: the structure has no bonded periodic framework at tolerance {x}"
# BUILDER §15.5, copied (V2): id -> (title, menu title, order, components, fn)
DECLARED = {
    "topology.identify": ("Identify topology (RCSR)", "Identify Topology (RCSR)…", 50, ("rcsr",),
                          "mace.builder.topoview:identify"),
    "topology.crystalnets": ("Identify topology (CrystalNets.jl)", "Identify Topology (CrystalNets.jl)…", 60,
                             ("crystalnets",), "mace.builder.topoview:crystalnets"),
}
CN_DOI = "10.21468/SciPostChem.1.2.005"


def _kinds():
    from mace.builder.kinds import topology as kt
    return {k.id: k for k in kt.KINDS if k.id in IDS}


def _core(atoms):
    from mace.core.structure import Structure
    return Structure.from_cell([int(z) for z in atoms.numbers], atoms.positions.tolist(), atoms.cell[:].tolist(),
                               pbc=(True, True, True))


def _sod():
    ase_io = pytest.importorskip("ase.io")
    return _core(ase_io.read(str(SOD_CIF)))


def _nacl():
    build = pytest.importorskip("ase.build")
    return _core(build.bulk("NaCl", "rocksalt", a=5.64, cubic=True))


def _hkust():
    ase_io = pytest.importorskip("ase.io")
    return _core(ase_io.read(str(HKUST_CIF)))


def _molecular_crystal():
    build = pytest.importorskip("ase.build")
    m = build.molecule("CH4")
    m.set_cell([8.0, 8.0, 8.0])
    m.center()
    m.pbc = True
    return _core(m)


def _run(kind_id, source, values=None, ctx=None):
    from mace import builder
    from mace.builder.base import NOCTX
    return builder.run(builder.get(kind_id), source=source, values=values or {}, ctx=ctx or NOCTX)


def _refusal(exc_info):
    return exc_info.value.refusals[0].reason


def _needs_rdkit():
    pytest.importorskip("rdkit", reason="topology.identify declares RDKit (its building units' drawings)")


# --- (7) declarations, registry, imports ---------------------------------------------------------------------

def test_declarations_match_the_contract():
    from mace import builder
    kinds = _kinds()
    assert tuple(kinds) == IDS
    for kid, (title, menu, order, comps, fn) in DECLARED.items():
        k = kinds[kid]
        assert (k.title, k.components, k.fn) == (title, comps, fn)
        assert k.accepts == (3,) and k.produces == () and k.replay == "exact" and k.replay_tol is None
        assert k.pool is True and k.seeded is False and k.estimate is None and k.enumerates is False
        assert k.group == "frameworks" and k.panel == "builder_topology" and k.calling == "structure"
        p = k.placement
        assert (p.category, p.order, p.when, p.menu_title) == ("Build: Frameworks", order, "structure", menu)
        specs = {s.key: s for s in k.params}
        assert list(specs) == ["topology.mode", "topology.tolerance"]
        mode, tol = specs["topology.mode"], specs["topology.tolerance"]
        assert (mode.type, mode.default, tuple(mode.choices)) == ("choice", "auto", ("auto", "atoms", "sbu"))
        assert (tol.type, tol.default, tol.constraints.min, tol.constraints.max) == ("float", 1.15, 1.0, 1.5)
        assert [s.key for s in builder.default_registry().specs(k)] == list(specs)   # no seed, no cap
    assert CN_DOI in kinds["topology.crystalnets"].citations
    assert "10.1021/ar800124u" in kinds["topology.identify"].citations


def test_registry_lists_both_pool_kinds_with_their_panel_and_no_epinet_component():
    from mace import builder
    from mace.builder import licenses
    man = {k["id"]: k for k in builder.manifest()["kinds"]}
    for kid in IDS:
        e = man[kid]
        assert e["pool"] is True and e["panel"] == "builder_topology" and e["produces"] == []
        assert e["placement"]["category"] == "Build: Frameworks"
        assert e["license"]["verdict"] == "default"
        k = builder.get(kid)
        assert not any("epinet" in c for c in k.components)
        assert all(licenses.COMPONENTS[c].verdict != "opt-in" for c in k.components)
    # BK11: the declared panel's module exists
    assert (REPO_ROOT / "mace" / "gui" / "static" / "js" / "lazy" / "builder_topology.js").is_file()
    assert not [p for p in builder.default_registry().check_panels() if p.split(":")[0] in IDS]
    # the Frameworks submenu: PB-E1's kinds first (10/20/30), then these two
    orders = sorted((k["placement"]["order"], k["id"]) for k in man.values()
                    if (k["placement"] or {}).get("category") == "Build: Frameworks")
    ids = [i for _, i in orders]
    assert ids.index("topology.identify") > ids.index("framework.swap_slot")
    assert ids.index("topology.crystalnets") == ids.index("topology.identify") + 1


@pytest.mark.parametrize("module", ["mace.builder.kinds.topology", "mace.builder.topoview"])
def test_modules_import_alone_without_heavy_packages(module):
    code = f"import {module}, sys; print(' '.join(sorted(sys.modules)))"
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    r = subprocess.run([sys.executable, "-c", code], cwd=str(REPO_ROOT), env=env, capture_output=True, text=True,
                       timeout=120)
    assert r.returncode == 0, r.stderr[-2000:]
    loaded = set(r.stdout.split())
    heavy = {"ase", "spglib", "scipy", "rdkit", "mace.analysis", "mace.gui", "mace.builder.molecule"}
    if module.endswith("kinds.topology"):
        heavy.add("numpy")
    assert not loaded & heavy, sorted(loaded & heavy)


def test_topoview_is_an_area_module_and_has_no_broad_handler():
    tree = ast.parse((REPO_ROOT / "mace" / "builder" / "topoview.py").read_text(encoding="utf-8"))
    assert any(isinstance(n, ast.Assign) and any(getattr(t, "id", "") == "BUILDER_AREA" for t in n.targets)
               and getattr(n.value, "value", None) is True for n in tree.body)
    for n in ast.walk(tree):
        if isinstance(n, ast.ExceptHandler):
            assert n.type is not None and getattr(n.type, "id", "") not in ("Exception", "BaseException")


def test_refusal_constant_is_the_contracts():
    from mace.builder import topoview
    assert topoview.R_TOPO_1 == R_TOPO_1


# --- (1)-(4) topology.identify -------------------------------------------------------------------------------

@pytest.mark.parametrize("make,name,n", [(_sod, "sod", 12), (_nacl, "pcu", 8)])
def test_identify_names_the_net_and_the_overlay_has_its_vertices(make, name, n):
    _needs_rdkit()
    b = _run("topology.identify", make())
    r = b.report
    assert b.structure is None and r["summary"]["topologies"] == [name]
    assert [x["topology"] for x in r["nets"]] == [name] and r["vertices"] == n
    ov = r["overlay"]
    assert len(ov["frac"]) == n == len(ov["labels"]) and ov["edges"]
    assert all(0 <= u < n and 0 <= v < n and len(t) == 3 for u, v, t in ov["edges"])
    assert len(ov["cell"]) == 3 and all(len(row) == 3 for row in ov["cell"])
    assert r["citation"].endswith("doi:10.1021/ar800124u")
    assert {"topology", "matches", "vertex_classes", "td10"} <= set(r["nets"][0])
    assert b.summary.startswith(f"{name} (RCSR)")


def test_the_overlay_is_analyzes_net_unchanged():
    pytest.importorskip("ase")
    from mace.analysis import topology
    from mace.builder import topoview
    src = _sod()
    want = topology.analyze(topoview._to_analysis(src))
    got = topoview.identify(src, {})          # SOD has no organic unit: no RDKit call
    ov = got.report["overlay"]
    assert (ov["frac"], ov["edges"], ov["labels"]) == (want["net_frac"], want["net_edges"], want["net_labels"])
    assert ov["cell"] == [[float(x) for x in v] for v in src.lattice]
    # frac · cell is where the atoms are: each SOD vertex is a Si atom of the source (mod the cell)
    import numpy as np
    cell = np.array(ov["cell"])
    si = np.array([p for z, p in zip(src.numbers, src.positions) if z == 14]) @ np.linalg.inv(cell)
    for f in ov["frac"]:
        d = (si - np.array(f) + 0.5) % 1.0 - 0.5
        assert np.min(np.linalg.norm(d @ cell, axis=1)) < 1e-6


def test_a_molecular_crystal_has_no_net():
    from mace.core.refusal import RefusedError
    from mace.builder import topoview
    with pytest.raises(RefusedError) as e:
        topoview.identify(_molecular_crystal(), {})
    assert _refusal(e) == R_TOPO_1.format(x="1.15")
    assert e.value.refusals[0].axis == "topology.tolerance"


def test_mode_and_tolerance_pass_through():
    pytest.importorskip("ase")
    from mace.core.refusal import RefusedError
    from mace.builder import topoview
    h = _hkust()
    if _has_rdkit():                         # HKUST-1's building unit is drawn (RDKit)
        sbu = topoview.identify(h, {"topology.mode": "sbu"})
        assert sbu.report["summary"]["topologies"] == ["tbo"] and sbu.report["mode"] == "sbu"
        cls = {c["cn"]: c["count"] for c in sbu.report["nets"][0]["vertex_classes"]}
        assert cls == {3: 32, 4: 24} and sbu.report["vertices"] == 56
        atoms = topoview.identify(h, {"topology.mode": "atoms"})
        assert atoms.report["mode"] == "atoms" and atoms.report["vertices"] != 56
    # SOD has no metal, so no building unit and no vertex in the sbu mode
    with pytest.raises(RefusedError) as e:
        topoview.identify(_sod(), {"topology.mode": "sbu"})
    assert _refusal(e) == R_TOPO_1.format(x="1.15")
    nacl = _nacl()
    for tol in (1.15, 1.5):
        assert topoview.identify(nacl, {"topology.tolerance": tol}).report["summary"]["topologies"] == ["pcu"]
    with pytest.raises(RefusedError) as e:
        topoview.identify(nacl, {"topology.tolerance": 1.0})
    assert _refusal(e) == R_TOPO_1.format(x="1")
    # V2: the Na-Cl distance is longer than the bond radii's sum at 1.0, shorter at 1.15
    import numpy as np
    from mace.gui import structures
    rb = structures._bond_radii(np.array([11, 17]))
    assert float(rb[0] + rb[1]) < 2.82 < 1.15 * float(rb[0] + rb[1])


def _has_rdkit():
    import importlib.util
    try:
        return importlib.util.find_spec("rdkit") is not None
    except (ImportError, ValueError):
        return False


# --- (5) building units and their drawings ---------------------------------------------------------------------

def test_hkust1_has_one_unit_btc_drawn():
    pytest.importorskip("ase")
    from mace.builder import topoview
    u = topoview.units(_hkust())
    assert [(x["label"], x["count"], x["structure"].periodicity, x["structure"].n_sites) for x in u] == \
        [("C9H3O6", 32, 0, 18)]
    _needs_rdkit()
    b = _run("topology.identify", _hkust())
    assert b.report["summary"]["topologies"] == ["tbo"]
    (d,) = b.report["units"]
    assert (d["label"], d["count"], d["charge"]) == ("C9H3O6", 32, -3)
    assert d["svg"].lstrip().startswith("<?xml") and "<svg" in d["svg"]
    assert "1 building unit drawn" in b.summary


def test_sod_has_no_unit():
    pytest.importorskip("ase")
    from mace.builder import topoview
    assert topoview.units(_sod()) == []
    assert topoview.depictions([]) == []


def test_offered_without_rdkit():
    pytest.importorskip("ase")          # the identification reads ASE's radii, as the other runs of this file
    # RDKit hidden with a None entry in sys.modules (find_spec then reports it missing), so this case also runs
    # where RDKit is installed. RDKit only draws the building units (R456-D-3): without it the kind is offered and
    # runs, and its summary says the units are not drawn
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["PYTHONPATH"] = str(REPO_ROOT)
    code = """
import json, sys
sys.modules['rdkit'] = None
from mace import builder
from mace.builder import deps
from mace.core.refusal import RefusedError
k = builder.get('topology.identify')
e = {x['id']: x for x in builder.manifest()['kinds']}['topology.identify']
from mace.core.structure import Structure
s = Structure.from_cell([11, 17], [[0, 0, 0], [2.82, 0, 0]], [[5.64, 0, 0], [0, 5.64, 0], [0, 0, 5.64]],
                        pbc=(True, True, True))
try:
    builder.run(k, source=s, values={})
    ran = 'ran'
except RefusedError as exc:
    ran = exc.refusals[0].reason
print(json.dumps([e['available'], e['refusals'], ran]))
"""
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120, env=env,
                          cwd=str(REPO_ROOT))
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert json.loads(proc.stdout.strip().splitlines()[-1]) == [True, [], "ran"]


# --- (6) topology.crystalnets with a fake julia ------------------------------------------------------------------

DOC_ANSWER = "dia"                                              # docs/src/index.md, determine_topology(diamond)
DOC_INTERPENETRATED = "2 interpenetrated substructures:\n⋅ Subnet 1 → pcu\n⋅ Subnet 2 → srs"   # docs/src/index.md
MISSING = "ERROR: ArgumentError: Package CrystalNets not found in current path."


def _fake_julia(folder: Path, stdout: str = "", stderr: str = "", rc: int = 0, sleep: float = 0.0) -> Path:
    """A ``julia`` that records its arguments and the CIF it was given, prints ``stdout``/``stderr`` and exits."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "out.txt").write_text(stdout, encoding="utf-8")
    (folder / "err.txt").write_text(stderr, encoding="utf-8")
    script = folder / "julia"
    script.write_text(f"""#!/bin/sh
for a in "$@"; do printf '%s\\n' "$a"; done > "{folder}/argv.txt"
for a in "$@"; do last="$a"; done
cp "$last" "{folder}/seen.cif"
sleep {sleep}
cat "{folder}/out.txt"
cat "{folder}/err.txt" >&2
exit {rc}
""", encoding="utf-8")
    script.chmod(script.stat().st_mode | stat.S_IEXEC | stat.S_IXGRP | stat.S_IXOTH)
    return script


class _Ctx:
    canceled = False

    def __init__(self, work):
        self.work_dir = str(work)

    def progress(self, fraction, message="", force=False):
        pass

    def check(self):
        pass


@pytest.fixture
def fake_path(tmp_path, monkeypatch):
    from mace.builder import deps
    bin_dir = tmp_path / "bin"
    monkeypatch.setenv("PATH", str(bin_dir) + os.pathsep + "/usr/bin" + os.pathsep + "/bin")
    deps.reset()
    yield bin_dir
    deps.reset()


def _answer(text, version="1.2.0"):
    from mace.builder import topoview
    return f"CrystalNets {version}\n{topoview._MARK}\n{text}\n"


def test_crystalnets_reads_the_packages_answer_and_cites_it(tmp_path, fake_path):
    pytest.importorskip("ase")
    _fake_julia(fake_path, _answer(DOC_ANSWER))
    work = tmp_path / "work"
    work.mkdir()
    b = _run("topology.crystalnets", _sod(), ctx=_Ctx(work))
    r = b.report
    assert r["summary"]["topologies"] == ["dia"] and [n["topology"] for n in r["nets"]] == ["dia"]
    assert r["citation"].endswith("doi:" + CN_DOI) and r["crystalnets"]["version"] == "1.2.0"
    assert b.summary == "dia (CrystalNets.jl 1.2.0)"
    argv = (fake_path / "argv.txt").read_text(encoding="utf-8").splitlines()
    assert argv[0] == "--startup-file=no" and "-e" in argv
    program = argv[argv.index("-e") + 1]
    assert "determine_topology(ARGS[1]" in program and "toggle_export(false)" in program
    assert "StructureType.Guess" in program and "cutoff_coeff=0.75" in program
    cif = (fake_path / "seen.cif").read_text(encoding="utf-8")
    assert cif.count(" Si ") == 12 and cif.count(" O ") == 24 and "_cell_length_a" in cif
    assert Path(argv[-1]).parent.parent == work and not any(work.iterdir())     # its folder is gone


def test_crystalnets_mode_tolerance_and_interpenetration(tmp_path, fake_path):
    pytest.importorskip("ase")
    _fake_julia(fake_path, _answer(DOC_INTERPENETRATED))
    b = _run("topology.crystalnets", _sod(), {"topology.mode": "sbu", "topology.tolerance": 1.38},
             ctx=_Ctx(tmp_path))
    assert [n["topology"] for n in b.report["nets"]] == ["pcu", "srs"]
    assert b.report["summary"] == {"topologies": ["pcu", "srs"], "interpenetration": 2,
                                   "note": "2 interpenetrated substructures"}
    program = (fake_path / "argv.txt").read_text(encoding="utf-8").splitlines()
    program = program[program.index("-e") + 1]
    assert "StructureType.MOF" in program and "Clustering.SingleNodes" in program and "cutoff_coeff=0.9" in program


def test_crystalnets_parses_the_packages_other_forms():
    from mace.builder import topoview
    p = topoview.parse_crystalnets(_answer("EachVertex: sod, SOD"))
    assert p["nets"] == [{"topology": "sod", "names": ["sod", "SOD"], "text": "EachVertex: sod, SOD"}]
    p = topoview.parse_crystalnets(_answer("AllNodes,SingleNodes,Standard: pto | PE: sqc11259"))
    assert p["nets"][0]["topology"] == "pto"
    p = topoview.parse_crystalnets(_answer("UNKNOWN 2 1 2 -2 0 1 2 0 0 1 2 0 1 2 2 1 0"))
    assert p["nets"][0]["topology"] is None


def test_crystalnets_zero_dimensional_is_r_topo_1(tmp_path, fake_path):
    pytest.importorskip("ase")
    from mace.core.refusal import RefusedError
    _fake_julia(fake_path, _answer("0-dimensional"))
    with pytest.raises(RefusedError) as e:
        _run("topology.crystalnets", _sod(), ctx=_Ctx(tmp_path))
    assert _refusal(e) == R_TOPO_1.format(x="1.15")


def test_crystalnets_missing_package_is_the_component_sentence(tmp_path, fake_path):
    # julia that cannot load CrystalNets (R456-F-5): the component is missing, said in the dependency sentence, and
    # the kind is grayed from then on (deps.lost); any other failed run still names julia and its first error line
    pytest.importorskip("ase")
    from mace.core.refusal import RefusedError
    from mace.builder import deps
    _fake_julia(fake_path, "", MISSING + "\nStacktrace:\n [1] require\n", rc=1)
    with pytest.raises(RefusedError) as e:
        _run("topology.crystalnets", _sod(), ctx=_Ctx(tmp_path))
    assert _refusal(e) == ("Identify topology (CrystalNets.jl) needs the Julia package CrystalNets (install Julia "
                           "(conda install -c conda-forge julia, or julialang.org) and the CrystalNets.jl package)")
    assert deps.status("crystalnets")[0] is False


def test_crystalnets_without_julia_is_missing_program(tmp_path, monkeypatch):
    pytest.importorskip("ase")
    from mace.builder import deps
    from mace.core.refusal import RefusedError
    empty = tmp_path / "empty"
    empty.mkdir()
    monkeypatch.setenv("PATH", str(empty))
    deps.reset()
    try:
        want = deps.MISSING_PROGRAM.format(kind="Identify topology (CrystalNets.jl)", program="julia",
                                           hint=deps.COMPONENTS["crystalnets"].hint)
        from mace import builder
        k = builder.get("topology.crystalnets")
        assert [r.reason for r in builder.availability(k)] == [want]
        with pytest.raises(RefusedError) as e:
            _run("topology.crystalnets", _sod(), ctx=_Ctx(tmp_path))
        assert _refusal(e) == want
        from mace.builder import topoview
        with pytest.raises(RefusedError) as e:           # the function itself, before it writes anything
            topoview.crystalnets(_sod(), {}, ctx=_Ctx(tmp_path))
        assert _refusal(e) == want and sorted(p.name for p in tmp_path.iterdir()) == ["empty"]
    finally:
        deps.reset()


def test_crystalnets_timeout_names_its_variable(tmp_path, fake_path, monkeypatch):
    pytest.importorskip("ase")
    from mace.core.refusal import RefusedError
    _fake_julia(fake_path, _answer(DOC_ANSWER), sleep=3)
    monkeypatch.setenv("MACE_CRYSTALNETS_TIMEOUT", "1")
    with pytest.raises(RefusedError) as e:
        _run("topology.crystalnets", _sod(), ctx=_Ctx(tmp_path))
    assert _refusal(e) == ("CrystalNets.jl did not finish in 1 s; set MACE_CRYSTALNETS_TIMEOUT (seconds) to "
                           "wait longer")
    assert not any(p.name.startswith(".mace-crystalnets-") for p in tmp_path.iterdir())


def _live_crystalnets():
    exe = shutil.which("julia")
    if exe is None:
        return "no julia on PATH"
    try:
        r = subprocess.run([exe, "--startup-file=no", "-e", "using CrystalNets"], capture_output=True, text=True,
                           timeout=600, stdin=subprocess.DEVNULL)
    except subprocess.TimeoutExpired:
        return "julia -e 'using CrystalNets' did not finish in 600 s"
    return "" if r.returncode == 0 else "julia -e 'using CrystalNets' failed (the package is not installed)"


def test_live_crystalnets_names_sodalite(tmp_path):
    pytest.importorskip("ase")
    why = _live_crystalnets()
    if why:
        pytest.skip(why)
    from mace.builder import deps
    deps.reset()
    b = _run("topology.crystalnets", _sod(), ctx=_Ctx(tmp_path))
    assert b.report["summary"]["topologies"] == ["sod"] and b.report["nets"][0]["names"][:1] == ["sod"]
    assert not any(tmp_path.iterdir())


# --- routes: CLI (a subprocess through mace_cli) and the MCP tool -------------------------------------------------

def test_cli_build_run_prints_the_report(tmp_path):
    _needs_rdkit()
    pytest.importorskip("ase")
    r = subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", "build", "run", "topology.identify",
                        "--input", str(SOD_CIF), "--no-input"], cwd=str(tmp_path), env=mace_env(tmp_path),
                       capture_output=True, text=True, timeout=600, stdin=subprocess.DEVNULL)
    assert r.returncode == 0, r.stderr[-2000:]
    out = json.loads(r.stdout[r.stdout.index("{"):])
    assert out["report"]["summary"]["topologies"] == ["sod"] and out["record"]["tool"]
    assert len(out["report"]["overlay"]["frac"]) == 12


def test_mcp_tool_returns_the_report(tmp_path):
    _needs_rdkit()
    pytest.importorskip("ase")
    from mace.builder import mcp
    from mace.mcp_server.context import ServerConfig, ToolContext
    shutil.copy(SOD_CIF, tmp_path / "SOD.cif")
    ctx = ToolContext(ServerConfig(root=tmp_path))
    assert mcp.builder_describe(_kinds()["topology.identify"].id)["run_with"] == "builder_report"
    assert "builder_report" in {s.name for s in mcp.plugin_specs()}
    out = mcp._run_tool(ctx, "topology.identify", {"path": "SOD.cif", "topology_mode": "atoms"})
    assert out["report"]["summary"]["topologies"] == ["sod"] and out["report"]["mode"] == "atoms"
