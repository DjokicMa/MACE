"""The framework kinds (BUILDER §15.5, BK5, BK59, BK80, BK84): ``framework.build``, ``framework.enumerate`` and
``framework.swap_slot`` with PORMAKE in its own environment (``mace.builder.envs``, ``workers/pormake_worker.py``).

Part A runs on every interpreter without PORMAKE: the worker is a replaying script
(``tests/data/builder_frameworks/replay_worker.py``) that answers each request with the answer the real worker
gave when ``record_transcript.py`` recorded ``transcript.jsonl`` (its README names the date and versions). Part B
runs only where the PORMAKE environment is set up (``envs.ready("pormake")``; the skip says so).

Sources of the expected values (VERIFY_RULES V2):
- the kinds' ids, titles, components, keys, types, defaults and bounds, and the R-fw texts: BUILDER §15.5's tables
  and refusal list, copied here (never read from the module under test, which is compared with them);
- ``framework.rmsd_max`` 0.3 Å: PORMAKE 0.2.3's README, "In general, RMSD < 0.3 is good threshold for the MOF
  constructions" (its Locator has no threshold of its own); ``jobs.max_candidates`` 10,000: decision 47;
- the HKUST-1 blocks ``N409`` (the Cu paddle-wheel) and ``N10`` (the BTC core) on ``tbo``: PORMAKE's README
  example "Construction of HKUST-1"; ``E41``: its example "Inserting edge building block";
- HKUST-1's 624 atoms and space group 225 (Fm-3m): the COD 4002052 CIF's own lines (``_chemical_formula_sum``
  'C18 H6 Cu3 O12' x ``_cell_formula_units_Z`` 16, ``_symmetry_Int_Tables_number`` 225), read by this file;
- block atom counts: PORMAKE's own block files (the worker reads them; part B also reads the XYZ file itself);
- the BK59 equal-lines rule: two child processes with PYTHONHASHSEED 1 and 2 through the live ``jobs.run``;
- node coordination numbers and connection points in part A: the recorded ``topologies`` answer (PORMAKE's
  ``.cgd`` NODE lines and the ``X`` atoms of its block files, read by the worker at recording time).
"""
import ast
import inspect
import json
import os
import re
import shutil
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from helpers import MACE_CLI, REPO_ROOT, mace_env

DATA = REPO_ROOT / "tests" / "data" / "builder_frameworks"
TRANSCRIPT = DATA / "transcript.jsonl"
REPLAY = DATA / "replay_worker.py"
WORKER = REPO_ROOT / "mace" / "builder" / "workers" / "pormake_worker.py"
HKUST_CIF = REPO_ROOT / "tests" / "data" / "analysis" / "HKUST1_COD4002052.cif"
IDS = ("framework.build", "framework.enumerate", "framework.swap_slot")

# BUILDER §15.5, copied (V2): id -> (title, accepts, produces, enumerates)
DECLARED = {
    "framework.build": ("Framework from a topology", (), (3,), False),
    "framework.enumerate": ("Enumerate frameworks", (), (3,), True),
    "framework.swap_slot": ("Swap a node or linker", (3,), (3,), False),
}
# BUILDER §15.5's parameter table, copied: key -> (type, default, required)
PARAMS = {
    # framework.overlap 0.5 (F456-58, round 140 Q5 = a): R-frag-5's tolerance, fragments.OVERLAP_RULE (BUILDER §15.4)
    "framework.build": {"framework.topology": ("dynamic_choice", None, True), "framework.nodes": ("str", None, True),
                        "framework.edges": ("str", None, False), "framework.blocks": ("refs", None, False),
                        "framework.rmsd_max": ("float", 0.3, False), "framework.overlap": ("float", 0.5, False)},
    "framework.enumerate": {"framework.topologies": ("str", None, True), "framework.node_set": ("str", None, True),
                            "framework.edge_set": ("str", None, False), "framework.blocks": ("refs", None, False),
                            "framework.rmsd_max": ("float", 0.3, False), "framework.overlap": ("float", 0.5, False)},
    "framework.swap_slot": {"swap.slot": ("dynamic_choice", None, True), "swap.block": ("str", None, True),
                            "framework.blocks": ("refs", None, False), "framework.rmsd_max": ("float", 0.3, False),
                            "framework.overlap": ("float", 0.5, False)},
}
# BUILDER §15.5's refusals, copied
R_FW = {"R-fw-1": "Topology {t} has {n} node types; give {n} node blocks",
        "R-fw-2": "Block {b} has {c} connection points, but node type {i} of {t} needs {k}",
        "R-fw-3": "No block fits {t} within RMSD {r} Å",
        "R-fw-4": "This framework has no building-block record; build it with framework.build first",
        "R-fw-5": "{name} is not a PORMAKE block or a user block"}
# the Build menu's Title Case titles (BUILDER_UX_AUDIT §4.0 B10, as every other Builder submenu)
MENU = {"framework.build": "Framework from a Topology…", "framework.enumerate": "Enumerate Frameworks…",
        "framework.swap_slot": "Swap a Node or Linker…"}
HKUST = {"framework.topology": "tbo", "framework.nodes": "N10, N409"}
#: the recorded enumeration (record_transcript.py ENUM)
ENUM = {"framework.topologies": "pcu, cds",
        "framework.node_set": "N559, N628, N504, N533, N105, N106, N123, N5, N223, N4, N575, N448, N557, N3",
        "framework.edge_set": "E27, E44, E19, E38, none"}


def _transcript():
    lines = [json.loads(x) for x in TRANSCRIPT.read_text(encoding="utf-8").splitlines() if x.strip()]
    return lines


def _tables():
    for line in _transcript():
        if line.get("request", {}).get("op") == "topologies":
            return line["answer"]
    raise AssertionError("the transcript has no topologies answer")


def _cif_lines():
    text = HKUST_CIF.read_text(encoding="utf-8", errors="replace")
    sg = int(re.search(r"^_symmetry_Int_Tables_number\s+(\d+)", text, re.M).group(1))
    formula = re.search(r"^_chemical_formula_sum\s+'([^']+)'", text, re.M).group(1)
    z = int(re.search(r"^_cell_formula_units_Z\s+(\d+)", text, re.M).group(1))
    per_fu = sum(int(n or 1) for _, n in re.findall(r"([A-Z][a-z]?)(\d*)", formula))
    return sg, per_fu * z


def _make_env(root, packages=None, *, executable=True, tables=None):
    """A fake PORMAKE environment under ``root`` (= XDG_DATA_HOME): bin/python and pins.json."""
    from mace.builder import envs
    d = root / "mace-tool" / "builder" / "envs" / "pormake"
    (d / "bin").mkdir(parents=True)
    py = d / "bin" / "python"
    py.write_text("#!/bin/sh\nexit 1\n")
    if executable:
        py.chmod(py.stat().st_mode | stat.S_IXUSR)
    data = {"packages": list(envs.PORMAKE_PINS if packages is None else packages), "python": "3.12.16",
            "created_utc": "2026-11-14T00:00:00Z"}
    if tables is not None:
        data.update(pormake=tables["pormake"], topologies=tables["topologies"], nodes=tables["nodes"],
                    blocks=tables["blocks"])
    (d / "pins.json").write_text(json.dumps(data), encoding="utf-8")
    return d


@pytest.fixture
def no_env(tmp_path, monkeypatch):
    from mace.builder import deps
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdgd"))
    deps.reset()
    yield tmp_path / "xdgd"
    deps.reset()


@pytest.fixture
def replayed(tmp_path, monkeypatch):
    """A ready (fake) environment with the recorded tables, and the replaying worker."""
    from mace.builder import deps, frameworks
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdgd"))
    _make_env(tmp_path / "xdgd", tables=_tables())
    monkeypatch.setattr(frameworks, "WORKER_ARGV", [sys.executable, str(REPLAY), str(TRANSCRIPT)])
    deps.reset()
    yield tmp_path / "xdgd"
    deps.reset()


def _kinds():
    from mace.builder.kinds import frameworks as kf
    return {k.id: k for k in kf.KINDS}


# --- (A) 1: declarations, imports ----------------------------------------------------------------------

CITED = ("10.1021/acsami.1c02471", "10.1021/acs.cgd.7b00848", "10.1021/acs.jced.9b00835", "10.1021/ar800124u")


def test_declarations_match_the_contract():
    from mace import builder
    from mace.builder.kinds import frameworks as kf
    kinds = _kinds()
    assert tuple(kinds) == IDS
    assert kf.PORMAKE_TOL == 0.1 and kf.RMSD_MAX == 0.3
    from mace.builder import frameworks as fw
    assert fw.CITATIONS == CITED
    for kid, (title, accepts, produces, enumerates) in DECLARED.items():
        k = kinds[kid]
        assert (k.title, k.accepts, k.produces, k.enumerates) == (title, accepts, produces, enumerates)
        assert k.group == "frameworks" and k.components == ("pormake",) and k.pool is True
        assert k.replay == "tolerance" and k.replay_tol == kf.PORMAKE_TOL and k.seeded is False
        assert k.panel is None and k.gpu is False and k.calling == "structure"
        assert k.placement.category == "Build: Frameworks" and k.placement.menu_title == MENU[kid]
        assert k.placement.when == ("structure" if accepts else "always")
        assert k.fn == "mace.builder.frameworks:" + kid.split(".")[1]
        # the four sources every result names, in ATTRIBUTION_PAIRS' order (PORMAKE, ToBaCCo, CoRE MOF 2019, RCSR:
        # the license research's text B, round 120; each DOI's Crossref record)
        assert k.citations == CITED
        specs = {s.key: s for s in k.params}
        assert {key: (s.type, s.default, s.required) for key, s in specs.items()} == PARAMS[kid]
        r = specs["framework.rmsd_max"]
        assert (r.units, r.constraints.min, r.constraints.max) == ("Å", 0.01, 2.0)
        common = [s.key for s in builder.default_registry().specs(k)][len(k.params):]
        assert common == (["jobs.max_candidates"] if enumerates else [])
    assert kinds["framework.enumerate"].variant_fn == "mace.builder.frameworks:variant"
    assert kinds["framework.enumerate"].estimate == "mace.builder.frameworks:estimate"
    assert kinds["framework.build"].estimate is None and kinds["framework.swap_slot"].estimate is None
    assert kinds["framework.build"].params[0].choices_fn == "mace.builder.frameworks:topology_choices"
    assert kf.SETUP == {"pormake": "mace.builder.envs:setup_pormake"}
    assert builder.default_registry().setup_hooks()["pormake"] == "mace.builder.envs:setup_pormake"
    from mace.builder.base import COMMON_SPECS
    assert COMMON_SPECS["jobs.max_candidates"].default == 10000


def test_refusal_constants_are_the_contracts():
    from mace.builder import frameworks as fw
    assert (fw.R_FW_1, fw.R_FW_2, fw.R_FW_3, fw.R_FW_4, fw.R_FW_5) == tuple(R_FW.values())


def test_setup_hook_takes_the_hook_signature():
    from mace.builder import envs, resolve
    params = inspect.signature(resolve("mace.builder.envs:setup_pormake")).parameters
    assert {"yes", "accept_academic", "tty", "ask", "out"} <= set(params)
    assert all(params[n].kind is inspect.Parameter.KEYWORD_ONLY
               for n in ("yes", "accept_academic", "tty", "ask", "out"))
    spec = envs.ENVS["pormake"]
    assert (spec.name, spec.worker, spec.gpu) == ("pormake", "pormake_worker", False)
    assert spec.packages[0] == "pormake==0.2.3" and spec.python == ">=3.12"


@pytest.mark.parametrize("module", ["mace.builder.envs", "mace.builder.kinds.frameworks", "mace.builder.frameworks"])
def test_modules_import_alone_without_heavy_packages(module):
    code = f"import {module}, sys; print(' '.join(sorted(sys.modules)))"
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    r = subprocess.run([sys.executable, "-c", code], cwd=str(REPO_ROOT), env=env, capture_output=True, text=True,
                       timeout=120)
    assert r.returncode == 0, r.stderr[-2000:]
    loaded = set(r.stdout.split())
    heavy = {"numpy", "ase", "spglib", "scipy", "jax", "pormake", "pymatgen", "mace.preopt", "mace.gui"}
    assert not loaded & heavy, sorted(loaded & heavy)


def test_frameworks_is_an_area_module_and_envs_is_guarded():
    def area(path):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        return any(isinstance(n, ast.Assign) and any(getattr(t, "id", "") == "BUILDER_AREA" for t in n.targets)
                   and getattr(n.value, "value", None) is True for n in tree.body)
    assert area(REPO_ROOT / "mace" / "builder" / "frameworks.py")
    assert not area(REPO_ROOT / "mace" / "builder" / "envs.py")
    assert (REPO_ROOT / "mace" / "builder" / "workers" / "__init__.py").read_text() == ""


def test_worker_imports_only_the_standard_library_and_never_mace():
    tree = ast.parse(WORKER.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Import):
            assert all(a.name.split(".")[0] in sys.stdlib_module_names for a in node.names), ast.dump(node)
        elif isinstance(node, ast.ImportFrom):
            assert (node.module or "").split(".")[0] in sys.stdlib_module_names, ast.dump(node)
    names = [a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names]
    names += [n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)]
    assert not [n for n in names if n.split(".")[0] == "mace"]
    assert "pormake" in names                     # inside functions
    assert not re.search(r"open\([^)]*['\"][wax]", WORKER.read_text(encoding="utf-8"))   # it never writes a file


# --- (A) 2: without the environment ------------------------------------------------------------------------

def test_without_the_environment_the_kinds_are_grayed_with_missing_env(no_env):
    from mace import builder
    from mace.builder import deps, envs
    assert envs.ready("pormake") is False
    assert deps.status("pormake") == (False, deps.MISSING_ENV.format(kind="{kind}", tool="pormake"))
    man = {k["id"]: k for k in builder.manifest()["kinds"]}
    for kid in IDS:
        k = man[kid]
        assert not k["available"]
        assert k["refusals"][0]["reason"] == deps.MISSING_ENV.format(kind=k["title"], tool="pormake")
        assert k["setup"] == "pormake"


def test_mace_build_list_grays_the_three_kinds(tmp_path):
    from mace.builder import deps
    env = mace_env(tmp_path, XDG_DATA_HOME=str(tmp_path / "xdgd"), MACE_SITE_CONFIG=str(tmp_path / "site.toml"))
    r = subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", "build", "list", "--all"], cwd=str(tmp_path),
                       env=env, capture_output=True, text=True, timeout=600, stdin=subprocess.DEVNULL)
    assert r.returncode == 0, r.stderr[-2000:]
    assert "\nFrameworks\n" in r.stdout
    for kid, (title, *_rest) in DECLARED.items():
        reason = deps.MISSING_ENV.format(kind=title, tool="pormake")
        assert re.search(rf"^  {re.escape(kid)} +{re.escape(title)} - not available: {re.escape(reason)}$", r.stdout,
                         re.M), r.stdout
    r = subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", "build", "list"], cwd=str(tmp_path), env=env,
                       capture_output=True, text=True, timeout=600, stdin=subprocess.DEVNULL)
    assert r.returncode == 0 and "framework." not in r.stdout
    assert re.search(r"kinds? (?:are|is) not available here \(use --all\): .*\b\d+ (?:needs? )?a Builder setup\b",
                     r.stdout), r.stdout[-500:]


def test_setup_off_a_terminal_without_yes_installs_nothing(no_env):
    from mace.builder import envs
    lines = []
    rc = envs.setup_pormake(yes=False, accept_academic=False, tty=False, ask=None, out=lines.append)
    text = "".join(lines)
    assert rc == 2
    assert text.startswith(envs.ATTRIBUTION[0] + "\n")
    assert all(a in text for a in envs.ATTRIBUTION)
    assert not envs.env_dir("pormake").exists()


# --- (A) 3: ready ----------------------------------------------------------------------------------------

def test_ready_only_for_a_matching_pin_file(tmp_path, monkeypatch):
    from mace.builder import deps, envs
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "a"))
    d = _make_env(tmp_path / "a")
    assert envs.env_dir("pormake") == d and envs.python_of("pormake") == d / "bin" / "python"
    assert envs.ready("pormake") is True
    deps.reset()
    assert deps.status("pormake") == (True, "")
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "b"))
    _make_env(tmp_path / "b", packages=("pormake==0.2.2",) + envs.PORMAKE_PINS[1:])
    assert envs.ready("pormake") is False                              # a changed pin
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "c"))
    _make_env(tmp_path / "c", executable=False)
    assert envs.ready("pormake") is False                              # no interpreter to run
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "d"))
    (_make_env(tmp_path / "d") / "pins.json").write_text("not json")
    assert envs.ready("pormake") is False
    assert envs.ready("no-such-env") is False
    deps.reset()


# --- (A) 4: the worker client against the recorded transcript --------------------------------------------

def test_hkust1_through_the_registry(replayed):
    from mace import builder
    from mace.builder import frameworks as fw
    built = builder.run(builder.get("framework.build"), values=HKUST)
    s = built.structure
    sg, n = _cif_lines()
    assert s.n_sites == n and s.periodicity == 3
    rec = s.origin
    assert rec.topology == "tbo"
    assert rec.building_blocks == ("node:0=N10", "node:1=N409", "edge:0-1=none")
    assert rec.tool == "pormake " + _tables()["pormake"]
    prov = list(rec.provenance)
    for pair in fw.ATTRIBUTION_PAIRS:
        assert pair in prov
    assert [p[1] for p in prov if p[0] == "attribution"] == [p[1] for p in fw.ATTRIBUTION_PAIRS
                                                             if p[0] == "attribution"]
    assert any(k == "env" and v.startswith("pormake python ") for k, v in prov)
    assert built.summary.endswith(fw.SUMMARY)
    # the summary is said of every framework: PORMAKE and RCSR, no block source (README FIX-P3R §6.4)
    assert all(n in fw.SUMMARY for n in ("PORMAKE", "RCSR", "asserts no license"))
    assert not any(n in fw.SUMMARY for n in ("ToBaCCo", "CoRE MOF 2019"))
    assert [p[1].split(":")[0] for p in fw.ATTRIBUTION_PAIRS if p[0] == "attribution"] == [
        "Built with PORMAKE (MIT License). Cite", "PORMAKE's block library draws on ToBaCCo",
        "PORMAKE's block library also draws on CoRE MOF 2019", "Net topologies from RCSR"]
    params = rec.recipe_dict()["params"]
    assert params["framework.topology"] == "tbo" and params["framework.rmsd_max"] == 0.3


@pytest.mark.parametrize("code,values,fields", [
    ("R-fw-1", {"framework.topology": "tbo", "framework.nodes": "N10"}, dict(t="tbo", n=2)),
    ("R-fw-2", {"framework.topology": "tbo", "framework.nodes": "N409, N10"}, dict(b="N409", c=4, i=0, t="tbo", k=3)),
    ("R-fw-3", {"framework.topology": "pcu", "framework.nodes": "N198"}, dict(t="pcu", r="0.3")),
    ("R-fw-5", {"framework.topology": "tbo", "framework.nodes": "N10, N99999"}, dict(name="N99999")),
])
def test_worker_refusals_are_the_contract_texts(replayed, code, values, fields):
    from mace.builder import frameworks as fw
    from mace.core.refusal import RefusedError
    with pytest.raises(RefusedError) as exc:            # the kind function itself: the worker's answer
        fw.build(None, values)
    assert [r.reason for r in exc.value.refusals] == [R_FW[code].format(**fields)]


@pytest.mark.parametrize("code,values,fields", [
    ("R-fw-1", {"framework.topology": "tbo", "framework.nodes": "N10"}, dict(t="tbo", n=2)),
    ("R-fw-2", {"framework.topology": "tbo", "framework.nodes": "N409, N10"}, dict(b="N409", c=4, i=0, t="tbo", k=3)),
    ("R-fw-5", {"framework.topology": "tbo", "framework.nodes": "N10, N99999"}, dict(name="N99999")),
])
def test_the_form_checks_give_the_same_texts_before_a_worker_runs(replayed, code, values, fields):
    from mace import builder
    from mace.core.refusal import RefusedError
    with pytest.raises(RefusedError) as exc:
        builder.run(builder.get("framework.build"), values=values)
    assert R_FW[code].format(**fields) in [r.reason for r in exc.value.refusals]


def test_swap_slot_without_a_build_record_is_r_fw_4(replayed):
    from mace.builder import frameworks as fw
    from mace.core.refusal import RefusedError
    from mace.core.structure import Structure
    plain = Structure.from_cell([6], [[0.0, 0.0, 0.0]], [[3.0, 0, 0], [0, 3.0, 0], [0, 0, 3.0]], pbc=(True,) * 3)
    with pytest.raises(RefusedError) as exc:
        fw.swap_slot(plain, {"swap.slot": "node:0", "swap.block": "N19"})
    assert [r.reason for r in exc.value.refusals] == [R_FW["R-fw-4"]]


def test_swap_slot_inserts_the_edge_block(replayed):
    from mace import builder
    from mace.builder import envs
    hk = builder.run(builder.get("framework.build"), values=HKUST).structure
    swapped = builder.run(builder.get("framework.swap_slot"), source=hk,
                          values={"swap.slot": "edge:0-1", "swap.block": "E41"})
    rec = swapped.structure.origin
    assert rec.building_blocks == ("node:0=N10", "node:1=N409", "edge:0-1=E41")
    w = envs.start("pormake", [sys.executable, str(REPLAY), str(TRANSCRIPT)])
    with w:
        ans = w.request({"edges": ["none"], "nodes": ["N10", "N409"], "op": "swap", "rmsd_max": 0.3,
                         "topology": "tbo", "user": {}, "slot": "edge:0-1", "block": "E41"})
    slots, atoms = ans["slots"]["edge:0-1"], ans["block_atoms"]["E41"]
    assert swapped.structure.n_sites == hk.n_sites - 0 + len(slots) * atoms      # a bare edge has no atoms
    site = tuple(rec.site_block)                         # each atom's index into building_blocks
    assert len(site) == swapped.structure.n_sites and site.count(2) == len(slots) * atoms
    assert hk.origin.site_block == () and set(site) == {0, 1, 2}         # site_block: swap_slot only (§15.5)
    assert rec.modifications[-1].startswith("framework.swap_slot: edge:0-1 none -> E41; ")


def test_enumeration_order_is_topologies_nodes_edges_each_sorted():
    from mace.builder import frameworks as fw
    tables = {"nodes": {"pcu": [6], "cds": [4], "tbo": [3, 4]},
              "blocks": {"N5": 6, "N6": 6, "N4": 4, "N3": 4, "N10": 3, "N409": 4, "N19": 3, "E1": 2}}
    values = {"framework.topologies": "tbo, pcu, cds", "framework.node_set": "N6, N5, N4, N409, N3, N10, N19",
              "framework.edge_set": "none, E1"}
    got = list(fw.combinations(values, tables))
    want = [("cds", (n,), e) for n in ("N3", "N4", "N409") for e in ("E1", "none")]
    want += [("pcu", (n,), e) for n in ("N5", "N6") for e in ("E1", "none")]
    want += [("tbo", (a, b), e) for a in ("N10", "N19") for b in ("N3", "N4", "N409") for e in ("E1", "none")]
    assert got == want


def test_replayed_enumeration_yields_in_order_with_labels(replayed):
    from mace.builder import frameworks as fw
    combos = list(fw.combinations(ENUM))
    est = fw.estimate(None, ENUM)
    assert est.count == len(combos) and est.count_is_bound is True
    got = list(fw.enumerate(None, ENUM))
    assert 50 <= len(got) <= len(combos)
    keys = [(v["topology"], tuple(v["nodes"]), v["edges"][0]) for _, v in got]
    assert keys == [c for c in combos if c in set(keys)]                   # the contract's order, gaps = skips
    for s, v in got:
        assert s.periodicity == 3
        assert v["label"] == "-".join([v["topology"]] + v["nodes"] + [e for e in v["edges"] if e != "none"])


# --- (A) 5: jobs.run on the replayed worker -------------------------------------------------------------

_DRIVER = r'''
import json, sys
from mace.builder import frameworks, jobs, default_registry
frameworks.WORKER_ARGV = [sys.executable, sys.argv[2], sys.argv[3]]
values = json.loads(sys.argv[4])
reg = default_registry()
res = jobs.run(reg.get("framework.enumerate"), out=sys.argv[1], values=values, confirm_large=True)
print(json.dumps(res))
'''


def test_job_lines_equal_under_two_hash_seeds(replayed, tmp_path):
    pytest.importorskip("ase", reason="the job writes candidate CIFs with ase (BK36)")
    driver = tmp_path / "drive.py"
    driver.write_text(_DRIVER)
    values = dict(ENUM, **{"jobs.max_candidates": 50})
    lines = []
    for seed in ("1", "2"):
        out = tmp_path / f"job{seed}"
        env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
        env.update(PYTHONHASHSEED=seed, XDG_DATA_HOME=str(replayed), PYTHONPATH=str(REPO_ROOT))
        r = subprocess.run([sys.executable, str(driver), str(out), str(REPLAY), str(TRANSCRIPT), json.dumps(values)],
                           cwd=str(tmp_path), env=env, capture_output=True, text=True, timeout=900)
        assert r.returncode == 0, r.stderr[-3000:]
        res = json.loads(r.stdout.strip().splitlines()[-1])
        assert res["count"] == 50 and res["capped"] is True
        lines.append((out / "index.jsonl").read_text(encoding="utf-8").splitlines())
    assert len(lines[0]) == 50 and lines[0] == lines[1]


def test_job_estimate_cap_and_large_run(replayed, tmp_path, monkeypatch):
    pytest.importorskip("ase", reason="the job writes candidate CIFs with ase (BK36)")
    from mace import builder
    from mace.builder import frameworks as fw, jobs
    from mace.core.refusal import RefusedError
    kind = builder.get("framework.enumerate")
    n = len(list(fw.combinations(ENUM)))
    est = jobs.estimate(kind, None, ENUM, clock=iter(range(0, 10 ** 6, 1)).__next__)
    assert est.count == n and est.count_is_bound is True
    res = jobs.run(kind, out=tmp_path / "capped", values=dict(ENUM, **{"jobs.max_candidates": 5}))
    assert res["count"] == 5 and res["capped"] is True and res["reason"] == jobs.CAPPED.format(n=5)
    monkeypatch.setenv(jobs.LARGE_COUNT_ENV, "10")
    with pytest.raises(RefusedError) as exc:
        jobs.run(kind, out=tmp_path / "large", values=ENUM)
    assert exc.value.refusals[0].reason.startswith(jobs.LARGE_RUN.split("{")[0])
    assert not (tmp_path / "large" / "job.json").exists()
    res = jobs.run(kind, out=tmp_path / "large", values=ENUM, confirm_large=True)
    assert res["status"] == "done" and 50 <= res["count"] <= n
    one = jobs.listing(tmp_path / "large", limit=1)["lines"][0]
    rebuilt = fw.variant(None, ENUM, one["variant"])
    from mace.core.identity import structure_fingerprint
    assert structure_fingerprint(rebuilt) == one["fingerprint"]


# --- (B) live: the built environment ---------------------------------------------------------------------

def _live():
    from mace.builder import envs
    if not envs.ready("pormake"):
        pytest.skip("the PORMAKE environment is not set up here (mace build setup pormake; XDG_DATA_HOME="
                    f"{os.environ.get('XDG_DATA_HOME', '')!r})")
    from mace.builder import deps
    deps.reset()


def _spacegroup(s, symprec):
    spglib = pytest.importorskip("spglib")
    import numpy as np
    lattice = np.asarray(s.lattice, float)
    frac = np.asarray(s.positions, float) @ np.linalg.inv(lattice)
    ds = spglib.get_symmetry_dataset((lattice, frac, list(s.numbers)), symprec=symprec)
    return ds["number"] if isinstance(ds, dict) else ds.number


@pytest.fixture(scope="module")
def live_hkust(tmp_path_factory):
    _live()
    from mace import builder
    here = os.getcwd()
    cwd = tmp_path_factory.mktemp("cwd")
    os.chdir(cwd)
    try:
        built = builder.run(builder.get("framework.build"), values=HKUST)
    finally:
        os.chdir(here)
    assert list(cwd.iterdir()) == []                     # the worker writes no file (PORMAKE's runtime.log)
    return built


def test_live_hkust1_is_fm3m_with_624_atoms(live_hkust):
    from mace.builder import record
    s = live_hkust.structure
    sg, n = _cif_lines()
    assert s.n_sites == n
    assert sorted(set(s.numbers)) == [1, 6, 8, 29]
    # PORMAKE's scaled cell is a slightly sheared cube (its optimizer's result), so spglib finds Fm-3m only at a
    # loose tolerance; the lattice is cubic within 0.01 Å and 0.5 degrees
    import numpy as np
    a = np.asarray(s.lattice, float)
    lengths = np.linalg.norm(a, axis=1)
    assert lengths.max() - lengths.min() < 0.01
    cos = [abs(a[i] @ a[j]) / (lengths[i] * lengths[j]) for i, j in ((0, 1), (0, 2), (1, 2))]
    assert max(cos) < np.sin(np.radians(0.5))
    assert _spacegroup(s, 1.0) == sg
    rep = record.rebuild(s.origin, compare_with=s)
    assert rep.verdict in ("same", "within_tolerance"), rep.notes


def test_live_enumerate_counts_and_repeats(tmp_path):
    _live()
    pytest.importorskip("ase", reason="the job writes candidate CIFs with ase (BK36)")
    from mace import builder
    from mace.builder import jobs
    kind = builder.get("framework.enumerate")
    values = {"framework.topologies": "pcu, acs", "framework.node_set": "N628, N559"}
    est = jobs.estimate(kind, None, values)
    assert est.count == 4 and est.count_is_bound is True
    runs = []
    for name in ("one", "two"):
        res = jobs.run(kind, out=tmp_path / name, values=values)
        assert res["status"] == "done" and 1 <= res["count"] <= est.count
        runs.append((tmp_path / name / "index.jsonl").read_text(encoding="utf-8"))
    assert runs[0] == runs[1]


def test_live_swap_slot_inserts_e41(live_hkust):
    from mace import builder
    from mace.builder import envs
    hk = live_hkust.structure
    swapped = builder.run(builder.get("framework.swap_slot"), source=hk,
                          values={"swap.slot": "edge:0-1", "swap.block": "E41"})
    xyz = next(envs.env_dir("pormake").glob("lib/python3*/site-packages/pormake/database/bbs/E41.xyz"))
    lines = xyz.read_text().splitlines()
    atoms = sum(1 for line in lines[2:2 + int(lines[0].split()[0])] if line.split()[0] != "X")
    assert swapped.structure.origin.site_block.count(2) == swapped.structure.n_sites - hk.n_sites
    edges = len(swapped.info["slots"]["edge:0-1"])
    assert edges == 96                    # tbo: 96 edges in the conventional cell (PORMAKE's README, tbo.describe())
    assert swapped.structure.n_sites == hk.n_sites + edges * atoms


@pytest.mark.skipif(os.environ.get("MACE_BUILDER_SETUP_TEST") != "1",
                    reason="downloads about 1 GB: set MACE_BUILDER_SETUP_TEST=1 to run the PORMAKE setup end to end")
def test_live_setup_through_mace_cli(tmp_path):
    _live()
    import time
    data = tmp_path / "xdgd"
    env = mace_env(tmp_path, XDG_DATA_HOME=str(data), MACE_SITE_CONFIG=str(tmp_path / "site.toml"))
    t0 = time.monotonic()
    r = subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", "build", "setup", "pormake", "--yes"],
                       cwd=str(tmp_path), env=env, capture_output=True, text=True, timeout=3600,
                       stdin=subprocess.DEVNULL)
    seconds = time.monotonic() - t0
    try:
        assert r.returncode == 0, (r.stdout[-3000:], r.stderr[-3000:])
        from mace.builder import envs
        for line in envs.ATTRIBUTION:
            assert line in r.stdout
        assert re.search(r"^Done in \d+ s: [\d,]+ MB, [\d,]+ files in ", r.stdout, re.M)
        env_root = data / "mace-tool" / "builder" / "envs" / "pormake"
        pins = json.loads((env_root / "pins.json").read_text())
        assert pins["packages"] == list(envs.PORMAKE_PINS) and "tbo" in pins["topologies"]
        files = sum(len(f) for _, _, f in os.walk(env_root))
        print(f"setup: {seconds:.0f} s, {files} files")
        assert files < 50000
    finally:
        shutil.rmtree(data / "mace-tool" / "builder" / "envs" / "pormake", ignore_errors=True)


def test_enumerated_candidates_carry_the_attribution(replayed, tmp_path):
    pytest.importorskip("ase", reason="the job writes candidate CIFs with ase (BK36)")
    from mace import builder
    from mace.builder import frameworks as fw, jobs
    jobs.run(builder.get("framework.enumerate"), out=tmp_path / "job", values=dict(ENUM, **{"jobs.max_candidates": 2}))
    rec = jobs.candidate_record_at(tmp_path / "job", 1)
    prov = list(rec.provenance)
    for pair in fw.ATTRIBUTION_PAIRS:           # §15.5: every result cites PORMAKE, ToBaCCo, CoRE MOF 2019, RCSR
        assert pair in prov
    assert any(k == "env" and v.startswith("pormake python ") for k, v in prov)
    assert rec.tool == "pormake " + _tables()["pormake"]
    assert ("index", "1") in prov


def test_the_record_names_the_environments_pormake_version(replayed, no_env_dir):
    from mace import builder
    from mace.builder import record
    version = _tables()["pormake"]                          # the worker's importlib.metadata answer, recorded
    assert version == "0.2.3"
    assert record.component_version("pormake") == version
    built = builder.run(builder.get("framework.build"), values=HKUST)
    assert built.structure.origin.recipe_dict()["components"]["pormake"] == version
    no_env_dir()
    assert record.component_version("pormake") == "unknown"


@pytest.fixture
def no_env_dir(tmp_path, monkeypatch):
    def switch():
        monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "empty"))
    return switch
