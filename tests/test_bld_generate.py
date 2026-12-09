"""The generate kinds (BUILDER §15.6, BK5, BK59, BK73, BK84): ``generate.pyxtal``, ``generate.pyxtal_molecular``
(PyXtal in the process that runs the kind) and ``generate.mattergen`` (MatterGen in its own environment on the GPU,
``mace.builder.envs``, ``workers/mattergen_worker.py``).

Part A runs on every interpreter: the declarations, the form checks and the environment table need nothing; the
PyXtal cases need PyXtal (``pytest.importorskip``; RDKit too for the molecular kind); the MatterGen cases use a
replaying worker (``tests/data/builder_generate/replay_worker.py``) that answers each request with the answer the
real worker gave on a GPU when ``record_transcript.py`` recorded ``transcript.jsonl`` (its README names the date,
the device and the versions). Part B runs only with ``MACE_MATTERGEN_LIVE=1`` where the MatterGen environment is set
up (the skip says so).

Sources of the expected values (VERIFY_RULES V2):
- ids, titles, keys, types, defaults, bounds and the R-gen texts: BUILDER §15.6's tables and refusal list, copied
  here (never read from the module under test, which is compared with them);
- the group ranges 230 / 80 / 75 / 56: PyXtal 1.1.5's ``from_random`` docstring ("the group number (1-56, 1-75,
  1-80, 1-230)") and its ``Group(n, dim)``, which refuses the next number;
- space groups: spglib on the result (this file's call, symprec 0.01) against the requested group; compositions and
  molecule counts: counted here from the atomic numbers;
- MatterGen's structures: the recorded transcript (a real worker run on the GPU, README);
- the GPU device rule: ``mace.preopt.mlip_client.device_mapping``'s docstring ("3,5" and cuda:1 -> "5");
- the BK59 equal-lines rule: two child processes with PYTHONHASHSEED 1 and 2 through ``jobs.run``.
"""
import ast
import inspect
import json
import os
import re
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from helpers import MACE_CLI, REPO_ROOT, mace_env

DATA = REPO_ROOT / "tests" / "data" / "builder_generate"
TRANSCRIPT = DATA / "transcript.jsonl"
REPLAY = DATA / "replay_worker.py"
WORKER = REPO_ROOT / "mace" / "builder" / "workers" / "mattergen_worker.py"
IDS = ("generate.pyxtal", "generate.pyxtal_molecular", "generate.mattergen")

# BUILDER §15.6, copied (V2): id -> (title, produces, components, gpu, replay)
DECLARED = {
    "generate.pyxtal": ("Random symmetric crystals (PyXtal)", (3, 2, 1, 0), ("pyxtal", "pymatgen"), False,
                        "tolerance"),
    "generate.pyxtal_molecular": ("Random molecular crystals (PyXtal)", (3,), ("pyxtal", "pymatgen", "rdkit"), False,
                                  "tolerance"),
    "generate.mattergen": ("Generated crystals (MatterGen)", (3,), ("mattergen",), True, "stored"),
}
# BUILDER §15.6's parameter table, copied: key -> (type, default, required when shown)
PARAMS = {
    "generate.pyxtal": {"pyxtal.dim": ("choice", 3, False), "pyxtal.group": ("int", None, True),
                        "pyxtal.species": ("element_map", None, True), "pyxtal.volume_factor": ("float", 1.1, False),
                        "pyxtal.thickness": ("float", None, False), "pyxtal.count": ("int", 10, False),
                        # FIX-P456j (R456-D-5): F456-58's overlap limit, the frameworks' default (BUILDER §15.6's
                        # row in FIX-P456j's hand-off)
                        "pyxtal.overlap": ("float", 0.5, False)},
    "generate.pyxtal_molecular": {"molxtal.smiles": ("text", None, True), "molxtal.z": ("int", None, True),
                                  "molxtal.group": ("int", None, True), "molxtal.count": ("int", 10, False),
                                  "molxtal.overlap": ("float", 0.5, False)},
    # mattergen.elements: optional in the table, required here when shown (MatterGen's chemical-system model takes
    # a chemical system: its README conditions it on "'chemical_system': 'Li-O'"; the hand-off lists it)
    "generate.mattergen": {"mattergen.condition": ("choice", "none", False),
                           "mattergen.elements": ("elements", None, True),
                           "mattergen.guidance": ("float", 2.0, False), "mattergen.count": ("int", 10, False)},
}
R_GEN = {"R-gen-1": "PyXtal found no {dim}D structure in group {g} with these atoms after {n} attempts",
         "R-gen-2": "Group {g} does not exist in {dim}D",
         "R-gen-3": "MatterGen needs a GPU; this machine's GPU setting is none",
         "R-gen-4": "The MatterGen environment stopped: {last worker line}"}
# the Build menu's Title Case titles (BUILDER_UX_AUDIT §4.0 B10)
MENU = {"generate.pyxtal": "Random Symmetric Crystals (PyXtal)…",
        "generate.pyxtal_molecular": "Random Molecular Crystals (PyXtal)…",
        "generate.mattergen": "Generated Crystals (MatterGen)…"}
NACL = {"pyxtal.dim": 3, "pyxtal.group": 225, "pyxtal.species": {"Na": 4, "Cl": 4}, "pyxtal.count": 3}
#: the recorded MatterGen runs (record_transcript.py BASE and CHEM): values and seed
BASE = ({"mattergen.condition": "none", "mattergen.count": 4}, 7)
CHEM = ({"mattergen.condition": "chemical_system", "mattergen.elements": ("Li", "O"), "mattergen.guidance": 2.0,
         "mattergen.count": 2}, 3)


def _kinds():
    from mace.builder.kinds import generate as kg
    return {k.id: k for k in kg.KINDS}


def _spacegroup(s, symprec=0.01):
    spglib = pytest.importorskip("spglib")
    import numpy as np
    lattice = np.asarray(s.lattice, float)
    frac = np.asarray(s.positions, float) @ np.linalg.inv(lattice)
    ds = spglib.get_symmetry_dataset((lattice, frac, list(s.numbers)), symprec=symprec)
    return ds["number"] if isinstance(ds, dict) else ds.number


def _counts(s):
    out = {}
    for z in s.numbers:
        out[z] = out.get(z, 0) + 1
    return out


def _transcript():
    return [json.loads(x) for x in TRANSCRIPT.read_text(encoding="utf-8").splitlines() if x.strip()]


def _recorded(values_seed):
    """The structures the transcript answers for one recorded run (its generate requests, in order)."""
    from mace.builder import generate as g
    values, seed = values_seed
    seeds = g.candidate_seeds(seed)
    by_req = {json.dumps(x["request"], sort_keys=True): x["answer"] for x in _transcript() if "request" in x}
    n, out = int(values["mattergen.count"]), []
    while len(out) < n:
        cond = values["mattergen.condition"]
        req = {"op": "generate", "n": min(g.BATCH, n - len(out)), "condition": cond,
               "elements": sorted(values.get("mattergen.elements") or ()),
               "guidance": float(values.get("mattergen.guidance", 2.0)) if cond != "none" else 0.0,
               "seed": next(seeds), "device": "cuda:0"}
        out += by_req[json.dumps(req, sort_keys=True)]["structures"]
    return out


def _make_env(root, name="mattergen", packages=None, extra=None):
    """A fake environment under ``root`` (= XDG_DATA_HOME): bin/python and pins.json."""
    from mace.builder import envs
    d = root / "mace-tool" / "builder" / "envs" / name
    (d / "bin").mkdir(parents=True)
    py = d / "bin" / "python"
    py.write_text("#!/bin/sh\nexit 1\n")
    py.chmod(py.stat().st_mode | stat.S_IXUSR)
    data = {"packages": list(envs.ENVS[name].packages if packages is None else packages), "python": "3.12.2",
            "created_utc": "2026-11-16T00:00:00Z"}
    data.update(extra or {})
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
    """A ready (fake) MatterGen environment with the recorded pins, the replaying worker and GPU setting 0."""
    from mace.builder import deps, generate
    if not TRANSCRIPT.is_file():
        pytest.fail("tests/data/builder_generate/transcript.jsonl is missing (record_transcript.py makes it)")
    pins = next((x["answer"] for x in _transcript() if x.get("request", {}).get("op") == "describe"), {})
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdgd"))
    monkeypatch.setenv("MACE_GUI_GPU", "0")
    _make_env(tmp_path / "xdgd", extra={k: pins.get(k) for k in ("mattergen", "load_seconds", "seconds_per_batch",
                                                                      "sample")})
    monkeypatch.setattr(generate, "WORKER_ARGV", [sys.executable, str(REPLAY), str(TRANSCRIPT)])
    deps.reset()
    yield tmp_path / "xdgd"
    deps.reset()


# --- (A) 1: declarations, imports, the forms ------------------------------------------------------------

def test_declarations_match_the_contract():
    from mace import builder
    from mace.builder.kinds import generate as kg
    kinds = _kinds()
    assert tuple(kinds) == IDS
    assert kg.PYXTAL_TOL == 0.1
    for kid, (title, produces, components, gpu, replay) in DECLARED.items():
        k = kinds[kid]
        assert (k.title, k.produces, k.components, k.gpu, k.replay) == (title, produces, components, gpu, replay)
        assert k.group == "generate" and k.accepts == () and k.pool is True
        assert k.enumerates is True and k.seeded is True and k.panel is None and k.calling == "structure"
        assert k.replay_tol == (kg.PYXTAL_TOL if replay == "tolerance" else None)
        assert k.placement.category == "Build: Generate" and k.placement.when == "always"
        assert k.placement.menu_title == MENU[kid]
        assert k.placement.order == {"generate.pyxtal": 10, "generate.pyxtal_molecular": 20,
                                     "generate.mattergen": 30}[kid]
        assert k.fn == "mace.builder.generate:" + kid.split(".")[1]
        specs = {s.key: s for s in k.params}
        assert {key: (s.type, s.default, s.required) for key, s in specs.items()} == PARAMS[kid]
        common = [s.key for s in builder.default_registry().specs(k)][len(k.params):]
        assert common == ["seed", "jobs.max_candidates"]
    p = {s.key: s for s in kinds["generate.pyxtal"].params}
    assert p["pyxtal.dim"].choices == (3, 2, 1, 0)
    assert (p["pyxtal.volume_factor"].constraints.min, p["pyxtal.volume_factor"].constraints.max) == (0.5, 3.0)
    assert p["pyxtal.thickness"].units == "Å"
    m = {s.key: s for s in kinds["generate.mattergen"].params}
    assert m["mattergen.condition"].choices == ("none", "chemical_system")
    assert (m["mattergen.guidance"].constraints.min, m["mattergen.guidance"].constraints.max) == (0.0, 10.0)
    mol = {s.key: s for s in kinds["generate.pyxtal_molecular"].params}
    assert (mol["molxtal.group"].constraints.min, mol["molxtal.group"].constraints.max) == (1, 230)
    assert mol["molxtal.smiles"].constraints.syntax == "smiles"
    assert kinds["generate.mattergen"].variant_fn == "mace.builder.generate:variant"
    assert kinds["generate.pyxtal"].variant_fn is None and kinds["generate.pyxtal_molecular"].variant_fn is None
    assert kg.SETUP == {"mattergen": "mace.builder.envs:setup_mattergen"}
    assert builder.default_registry().setup_hooks()["mattergen"] == "mace.builder.envs:setup_mattergen"


def test_refusal_constants_are_the_contracts():
    from mace.builder import generate as g
    assert (g.R_GEN_1, g.R_GEN_2, g.R_GEN_3) == (R_GEN["R-gen-1"], R_GEN["R-gen-2"], R_GEN["R-gen-3"])
    assert g.R_GEN_4.replace("{line}", "{last worker line}") == R_GEN["R-gen-4"]
    assert dict(g.MAX_GROUP) == {3: 230, 2: 80, 1: 75, 0: 56}


def test_setup_hook_and_the_environment_row():
    from mace.builder import envs, resolve
    params = inspect.signature(resolve("mace.builder.envs:setup_mattergen")).parameters
    assert {"yes", "accept_academic", "tty", "ask", "out"} <= set(params)
    assert all(params[n].kind is inspect.Parameter.KEYWORD_ONLY
               for n in ("yes", "accept_academic", "tty", "ask", "out"))
    spec = envs.ENVS["mattergen"]
    assert (spec.name, spec.worker, spec.gpu, spec.python) == ("mattergen", "mattergen_worker", True, ">=3.10")
    assert spec.packages[0] == "mattergen==1.0.3" and spec.notice == envs.MATTERGEN_NOTICE
    assert spec.size[0] > 0 and spec.size[1] > 0
    assert envs.ENVS["pormake"].gpu is False


@pytest.mark.parametrize("module", ["mace.builder.envs", "mace.builder.kinds.generate", "mace.builder.generate"])
def test_modules_import_alone_without_heavy_packages(module):
    code = f"import {module}, sys; print(' '.join(sorted(sys.modules)))"
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    r = subprocess.run([sys.executable, "-c", code], cwd=str(REPO_ROOT), env=env, capture_output=True, text=True,
                       timeout=120)
    assert r.returncode == 0, r.stderr[-2000:]
    loaded = set(r.stdout.split())
    heavy = {"numpy", "ase", "spglib", "scipy", "pyxtal", "pymatgen", "rdkit", "torch", "mattergen", "pandas",
             "mace.preopt", "mace.gui"}
    assert not loaded & heavy, sorted(loaded & heavy)


def test_generate_is_an_area_module():
    tree = ast.parse((REPO_ROOT / "mace" / "builder" / "generate.py").read_text(encoding="utf-8"))
    assert any(isinstance(n, ast.Assign) and any(getattr(t, "id", "") == "BUILDER_AREA" for t in n.targets)
               and getattr(n.value, "value", None) is True for n in tree.body)


def test_worker_imports_only_the_standard_library_and_never_mace():
    from mace.builder import envs
    text = WORKER.read_text(encoding="utf-8")
    tree = ast.parse(text)
    for node in tree.body:
        if isinstance(node, ast.Import):
            assert all(a.name.split(".")[0] in sys.stdlib_module_names for a in node.names), ast.dump(node)
        elif isinstance(node, ast.ImportFrom):
            assert (node.module or "").split(".")[0] in sys.stdlib_module_names, ast.dump(node)
    names = [a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names]
    names += [n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)]
    assert not [n for n in names if n.split(".")[0] == "mace"]
    assert "torch" in names and "huggingface_hub" in names           # inside functions
    consts = {t.id: n.value for n in tree.body if isinstance(n, ast.Assign) for t in n.targets
              if isinstance(t, ast.Name)}
    assert ast.literal_eval(consts["REVISION"]) == envs.MATTERGEN_REVISION
    assert ast.literal_eval(consts["CHECKPOINTS"]) == envs.MATTERGEN_CHECKPOINTS
    # no token is ever sent: the implicit token is off and every download says token=False
    assert 'os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"' in text and "token=False" in text


def test_without_pyxtal_the_pyxtal_kinds_are_grayed(no_env, monkeypatch):
    import importlib.util
    from mace import builder
    from mace.builder import deps
    real = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *a: None if name == "pyxtal" else real(name, *a))
    deps.reset()
    man = {k["id"]: k for k in builder.manifest()["kinds"]}
    for kid in ("generate.pyxtal", "generate.pyxtal_molecular"):
        k = man[kid]
        assert not k["available"]
        assert k["refusals"][0]["reason"] == deps.MISSING_PACKAGE.format(kind=k["title"], package="pyxtal",
                                                                         hint="pip install pyxtal")


def test_without_the_environment_mattergen_is_grayed_with_missing_env(no_env):
    from mace import builder
    from mace.builder import deps, envs
    assert envs.ready("mattergen") is False
    k = {k["id"]: k for k in builder.manifest()["kinds"]}["generate.mattergen"]
    assert not k["available"] and k["setup"] == "mattergen"
    assert k["refusals"][0]["reason"] == deps.MISSING_ENV.format(kind=k["title"], tool="mattergen")
    assert "mace build setup mattergen" in k["refusals"][0]["reason"]


def test_mace_build_list_shows_the_generate_group(tmp_path):
    from mace.builder import deps
    env = mace_env(tmp_path, XDG_DATA_HOME=str(tmp_path / "xdgd"), MACE_SITE_CONFIG=str(tmp_path / "site.toml"))
    r = subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", "build", "list", "--all"], cwd=str(tmp_path),
                       env=env, capture_output=True, text=True, timeout=600, stdin=subprocess.DEVNULL)
    assert r.returncode == 0, r.stderr[-2000:]
    assert "\nGenerate\n" in r.stdout
    title = DECLARED["generate.mattergen"][0]
    reason = deps.MISSING_ENV.format(kind=title, tool="mattergen")
    assert re.search(rf"^  generate\.mattergen +{re.escape(title)} - not available: {re.escape(reason)}$", r.stdout,
                     re.M), r.stdout


def test_setup_off_a_terminal_without_yes_shows_the_notice_and_installs_nothing(no_env):
    from mace.builder import envs
    lines = []
    rc = envs.setup_mattergen(yes=False, accept_academic=False, tty=False, ask=None, out=lines.append)
    text = "".join(lines)
    assert rc == 2
    assert text.startswith(envs.MATTERGEN_NOTICE[0] + "\n")
    assert all(a in text for a in envs.MATTERGEN_NOTICE) and "MIT License" in text
    assert not envs.env_dir("mattergen").exists()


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


def _form(tmp_path, kind_id, values=None):
    from mace.gui import builder_routes
    return {x["key"]: x for x in builder_routes._form(_Handler(tmp_path), kind_id,
                                                      {"values": values or {}})["fields"]}


def test_optional_fields_say_what_happens_when_left_empty(tmp_path):
    """BUILDER_UX_AUDIT B8: an unset optional field reads ``Not set: <what happens>``, never a bare ``Not set``;
    the thickness row's text is PyXtal's own rule (``lattice.py``: "If set to None, a thickness is chosen
    automatically", from the cell volume)."""
    from mace.codes import labels
    assert labels.BUILDER_NOT_SET["pyxtal.thickness"] == "PyXtal chooses it from the cell volume"
    assert "mattergen.elements" not in labels.BUILDER_NOT_SET        # required when shown
    f = _form(tmp_path, "generate.pyxtal", {"pyxtal.dim": 2})
    assert f["pyxtal.thickness"]["default"]["line"] == "Not set: PyXtal chooses it from the cell volume"
    forms = [f, _form(tmp_path, "generate.pyxtal_molecular"),
             _form(tmp_path, "generate.mattergen", {"mattergen.condition": "chemical_system"})]
    for fields in forms:
        for key, x in fields.items():
            assert x["default"]["line"] != "Not set", key


def test_the_form_checks_refuse_a_group_outside_the_dimension(no_env):
    from mace import builder
    from mace.builder import generate as g, jobs
    from mace.core.refusal import RefusedError
    kind = builder.get("generate.pyxtal")
    for dim, grp in ((3, 231), (2, 81), (1, 76), (0, 57)):
        with pytest.raises(RefusedError) as exc:            # refused by the validation, before anything runs
            jobs.estimate(kind, None, {"pyxtal.dim": dim, "pyxtal.group": grp, "pyxtal.species": {"C": 4}})
        assert R_GEN["R-gen-2"].format(g=grp, dim=dim) in [r.reason for r in exc.value.refusals]
    for dim, grp in ((3, 230), (2, 80), (1, 75), (0, 56), (3, 1)):
        assert g.check_group({"pyxtal.dim": dim, "pyxtal.group": grp}, None, None) == []
    with pytest.raises(RefusedError) as exc:
        jobs.estimate(kind, None, {"pyxtal.group": 225, "pyxtal.species": {"Na": 2.5}})
    assert any("2.5" in r.reason for r in exc.value.refusals)
    with pytest.raises(RefusedError) as exc:
        jobs.estimate(kind, None, dict(NACL, **{"pyxtal.count": 20, "jobs.max_candidates": 10}))
    assert "pyxtal.count" in [r.axis for r in exc.value.refusals]     # beside "component" where PyXtal is missing


# --- (A) 2-3: PyXtal --------------------------------------------------------------------------------------

def _run(kid, values, seed=7):
    from mace.builder import generate as g
    return list(getattr(g, kid.split(".")[1])(None, values, seed=seed))


def test_pyxtal_3d_nacl_in_group_225():
    pytest.importorskip("pyxtal")
    got = _run("generate.pyxtal", NACL)
    assert len(got) == 3
    for i, (s, v) in enumerate(got, start=1):
        assert s.periodicity == 3 and _counts(s) == {11: 4, 17: 4}
        assert _spacegroup(s) == 225
        assert v == {"index": i, "label": f"NaCl-{i}", "dim": 3, "group": 225, "species": {"Cl": 4, "Na": 4}}


@pytest.mark.parametrize("dim,group,species,extra", [
    (2, 11, {"C": 4}, {"pyxtal.thickness": 5.0}),     # a layer group
    (1, 20, {"C": 4}, {}),                            # a rod group
    (0, 56, {"C": 12}, {}),                           # Ih, PyXtal's point group 56
])
def test_pyxtal_layers_rods_and_clusters(dim, group, species, extra):
    pytest.importorskip("pyxtal")
    values = dict({"pyxtal.dim": dim, "pyxtal.group": group, "pyxtal.species": species, "pyxtal.count": 1}, **extra)
    (s, v), = _run("generate.pyxtal", values)
    assert s.periodicity == dim and s.n_sites == sum(species.values())
    assert (v["dim"], v["group"]) == (dim, group)


def test_pyxtal_refuses_a_composition_no_wyckoff_set_fits():
    pytest.importorskip("pyxtal")
    from mace.builder import generate as g
    from mace.core.refusal import RefusedError
    # Fm-3m's smallest orbits have 4 sites, so 3 Na and 5 Cl have no Wyckoff placement
    with pytest.raises(RefusedError) as exc:
        _run("generate.pyxtal", dict(NACL, **{"pyxtal.species": {"Na": 3, "Cl": 5}}))
    assert exc.value.refusals[0].reason == R_GEN["R-gen-1"].format(dim=3, g=225, n=g.PYXTAL_ATTEMPTS)


def test_pyxtal_molecular_water_four_per_cell():
    pytest.importorskip("pyxtal")
    pytest.importorskip("rdkit")
    got = _run("generate.pyxtal_molecular", {"molxtal.smiles": "O", "molxtal.z": 4, "molxtal.group": 14,
                                             "molxtal.count": 2})
    assert len(got) == 2
    for s, v in got:
        assert s.periodicity == 3 and _counts(s) == {8: 4, 1: 8}          # 4 molecules: 4 O, 8 H
        assert _spacegroup(s) == 14
        assert (v["group"], v["z"], v["smiles"]) == (14, 4, "O") and v["label"].startswith("H2O-")


_DRIVER = r'''
import json, sys
from mace.builder import jobs, default_registry
values = json.loads(sys.argv[3])
res = jobs.run(default_registry().get(sys.argv[2]), out=sys.argv[1], values=values, confirm_large=True)
print(json.dumps(res))
'''


def test_pyxtal_job_lines_equal_under_two_hash_seeds_and_candidate_rebuilds(tmp_path):
    pytest.importorskip("pyxtal")
    from mace.builder import jobs, record
    driver = tmp_path / "drive.py"
    driver.write_text(_DRIVER)
    values = dict(NACL, seed=11)
    lines = []
    for hs in ("1", "2"):
        out = tmp_path / f"job{hs}"
        env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
        env.update(PYTHONHASHSEED=hs, PYTHONPATH=str(REPO_ROOT), XDG_DATA_HOME=str(tmp_path / "xdgd"))
        r = subprocess.run([sys.executable, str(driver), str(out), "generate.pyxtal", json.dumps(values)],
                           cwd=str(tmp_path), env=env, capture_output=True, text=True, timeout=900)
        assert r.returncode == 0, r.stderr[-3000:]
        assert json.loads(r.stdout.strip().splitlines()[-1])["count"] == 3
        lines.append((out / "index.jsonl").read_text(encoding="utf-8").splitlines())
    assert len(lines[0]) == 3 and lines[0] == lines[1]
    rep = record.rebuild(jobs.candidate_record_at(tmp_path / "job1", 0))
    assert rep.verdict in ("same", "within_tolerance"), rep


# --- (A) 4: MatterGen on the recorded transcript ------------------------------------------------------------

def test_mattergen_job_writes_the_recorded_structures(replayed, tmp_path):
    pytest.importorskip("ase", reason="the job writes candidate files with ase (BK36)")
    from mace import builder
    from mace.builder import jobs
    values, seed = BASE
    res = jobs.run(builder.get("generate.mattergen"), out=tmp_path / "job", values=dict(values, seed=seed))
    assert res["status"] == "done" and res["count"] == 4
    want = _recorded(BASE)
    lines = jobs.listing(tmp_path / "job", limit=10)["lines"]
    assert [ln["n_atoms"] for ln in lines] == [len(s["numbers"]) for s in want]
    for i, ln in enumerate(lines, start=1):
        assert ln["periodicity"] == 3
        assert ln["variant"]["index"] == i and ln["variant"]["condition"] == "none"
        assert ln["variant"]["structure"]["numbers"] == want[i - 1]["numbers"]
        assert ln["variant"]["label"] == f"{ln['formula']}-{i}"
    job = json.loads((tmp_path / "job" / "job.json").read_text(encoding="utf-8"))
    prov = dict(map(tuple, job["record"]["provenance"]))
    assert prov["gpu_device"] == "cuda:0"
    assert job["record"]["tool"].startswith("mattergen 1.0.3")
    assert "doi:10.1038/s41586-025-08628-5" in prov["attribution"]


def test_mattergen_chemical_system_run_keeps_to_its_elements(replayed):
    pytest.importorskip("ase", reason="a candidate's label names its formula (mace.gui.structures, ase)")
    got = list(__import__("mace.builder.generate", fromlist=["x"]).mattergen(None, CHEM[0], seed=CHEM[1]))
    assert len(got) == 2
    for s, v in got:
        assert set(s.numbers) <= {3, 8} and v["condition"] == "chemical_system=Li-O"


def test_mattergen_candidate_record_carries_its_stored_artifact(replayed, tmp_path):
    pytest.importorskip("ase", reason="the job writes candidate files with ase (BK36)")
    from mace import builder
    from mace.builder import jobs
    values, seed = BASE
    jobs.run(builder.get("generate.mattergen"), out=tmp_path / "job", values=dict(values, seed=seed))
    line = jobs.listing(tmp_path / "job", limit=1)["lines"][0]
    prov = dict(jobs.candidate_record_at(tmp_path / "job", 0).provenance)
    assert prov.get("stored_artifact") == line["sha256"]
    # the stored file itself checks out against it; a changed file reads different (BUILDER §4.3)
    from mace.builder import record
    stored = tmp_path / "job" / line["file"]
    assert record.rebuild(jobs.candidate_record_at(tmp_path / "job", 0), compare_with=stored).verdict == "stored"
    other = tmp_path / "other.cif"
    other.write_bytes(stored.read_bytes() + b"\n")
    assert record.rebuild(jobs.candidate_record_at(tmp_path / "job", 0), compare_with=other).verdict == "different"


def test_mattergen_candidate_rebuild_answers_stored_without_running_again(replayed, tmp_path, monkeypatch):
    pytest.importorskip("ase", reason="the job writes candidate files with ase (BK36)")
    from mace import builder
    from mace.builder import generate, jobs, record
    from mace.core.identity import structure_fingerprint
    values, seed = BASE
    jobs.run(builder.get("generate.mattergen"), out=tmp_path / "job", values=dict(values, seed=seed))
    marker = tmp_path / "started"
    monkeypatch.setattr(generate, "WORKER_ARGV", [sys.executable, str(REPLAY), str(TRANSCRIPT), "--started",
                                                  str(marker)])
    line = jobs.listing(tmp_path / "job", limit=1)["lines"][0]
    rep = record.rebuild(jobs.candidate_record_at(tmp_path / "job", 0))
    assert rep.verdict == "stored" and "not reproducible, stored artifact used" in rep.notes
    assert structure_fingerprint(rep.structure) == line["fingerprint"]           # the stored structure itself
    assert not marker.exists()                                                     # no GPU run for a rebuild


def test_gpu_setting_none_refuses_before_any_worker_starts(replayed, tmp_path, monkeypatch):
    from mace import builder
    from mace.builder import generate, jobs
    from mace.core.refusal import RefusedError
    marker = tmp_path / "started"
    monkeypatch.setattr(generate, "WORKER_ARGV", [sys.executable, str(REPLAY), str(TRANSCRIPT), "--started",
                                                  str(marker)])
    monkeypatch.setenv("MACE_GUI_GPU", "none")
    with pytest.raises(RefusedError) as exc:
        jobs.run(builder.get("generate.mattergen"), out=tmp_path / "job", values=dict(BASE[0], seed=BASE[1]))
    assert exc.value.refusals[0].reason == R_GEN["R-gen-3"]
    assert not marker.exists() and not (tmp_path / "job" / "job.json").exists()


def test_a_worker_that_dies_mid_job_is_r_gen_4_with_its_last_line(replayed, tmp_path, monkeypatch):
    from mace.builder import generate
    from mace.core.refusal import RefusedError
    sys.path.insert(0, str(DATA))
    try:
        import replay_worker
    finally:
        sys.path.remove(str(DATA))
    monkeypatch.setattr(generate, "WORKER_ARGV", [sys.executable, str(REPLAY), str(TRANSCRIPT), "--die-after", "0"])
    with pytest.raises(RefusedError) as exc:
        list(generate.mattergen(None, BASE[0], seed=BASE[1]))
    assert exc.value.refusals[0].reason == R_GEN["R-gen-4"].replace("{last worker line}", replay_worker.DIED)


@pytest.fixture
def late_stderr(monkeypatch):
    """The Worker's stderr reader hands its lines over only after Worker._why() has run, or after 1 s at most: on
    a busy machine the stdout reader can see the worker's end before the stderr reader has its last line, and the
    refusal said "exit code 1" in place of that line (seen with 4 pinned cores under load)."""
    import collections
    import threading
    from mace.builder import envs
    why_ran = threading.Event()
    pump, why = envs.Worker._pump, envs.Worker._why

    def late_pump(stream, put):
        if isinstance(getattr(put, "__self__", None), collections.deque):    # the stderr reader
            inner = put

            def put(line):
                if line is not None:
                    why_ran.wait(1.0)
                inner(line)
        pump(stream, put)

    def late_why(self):
        try:
            return why(self)
        finally:
            why_ran.set()
    monkeypatch.setattr(envs.Worker, "_pump", staticmethod(late_pump))
    monkeypatch.setattr(envs.Worker, "_why", late_why)


def test_r_gen_4_keeps_the_last_line_when_the_stderr_reader_is_late(replayed, late_stderr, monkeypatch):
    from mace.builder import generate
    from mace.core.refusal import RefusedError
    sys.path.insert(0, str(DATA))
    try:
        import replay_worker
    finally:
        sys.path.remove(str(DATA))
    monkeypatch.setattr(generate, "WORKER_ARGV", [sys.executable, str(REPLAY), str(TRANSCRIPT), "--die-after", "0"])
    with pytest.raises(RefusedError) as exc:
        list(generate.mattergen(None, BASE[0], seed=BASE[1]))
    assert exc.value.refusals[0].reason == R_GEN["R-gen-4"].replace("{last worker line}", replay_worker.DIED)


_GONE = ("import json, sys; print(json.dumps({'op': 'hello'}), flush=True); "
         "print('the last line of a worker that is gone', file=sys.stderr, flush=True); sys.exit(3)")


def test_a_request_to_a_worker_that_is_gone_carries_its_last_line(late_stderr):
    from mace.builder import envs
    w = envs.Worker([sys.executable, "-c", _GONE], name="mattergen")
    try:
        w._proc.wait(timeout=60)                    # gone before the request: writing to it breaks the pipe
        with pytest.raises(envs.WorkerError) as exc:
            w.request({"op": "describe"})
    finally:
        try:
            w._proc.stdin.close()
        except OSError:
            pass
    assert str(exc.value) == envs.WORKER_FAILED.format(name="mattergen", why="the last line of a worker that is gone")


def test_mattergen_estimate_is_exact_and_never_starts_the_worker(replayed, tmp_path, monkeypatch):
    from mace import builder
    from mace.builder import generate, jobs
    marker = tmp_path / "started"
    monkeypatch.setattr(generate, "WORKER_ARGV", [sys.executable, str(REPLAY), str(TRANSCRIPT), "--started",
                                                  str(marker)])
    est = jobs.estimate(builder.get("generate.mattergen"), None, {"mattergen.count": 40})
    assert est.count == 40 and est.count_is_bound is False
    pins = json.loads((replayed / "mace-tool" / "builder" / "envs" / "mattergen" / "pins.json").read_text())
    # one model load and three batches of at most 16 (generate.BATCH), spread over the 40 structures
    assert est.seconds == pytest.approx((pins["load_seconds"] + 3 * pins["seconds_per_batch"]) / 40)
    assert est.bytes_per_candidate > 0
    assert not marker.exists()


# --- (A) 5: the GPU child environment ---------------------------------------------------------------------

@pytest.mark.parametrize("inherited,setting,visible", [("3,5", "1", "5"), ("3,5", "0", "3"), (None, "0", "0"),
                                                       (None, "1", "1"), (None, "none", "")])
def test_the_gpu_environment_maps_the_setting_onto_the_inherited_list(monkeypatch, inherited, setting, visible):
    from mace.builder import envs
    if inherited is None:
        monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    else:
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", inherited)
    monkeypatch.setenv("MACE_GUI_GPU", setting)
    env = envs._child_env((), gpu=True)
    assert env["CUDA_VISIBLE_DEVICES"] == visible
    assert not {"JAX_PLATFORMS", "JAX_ENABLE_X64", "XLA_FLAGS"} & set(env)
    assert not [k for k in env if k.startswith("MACE_")]


def test_the_pormake_environment_is_unchanged(monkeypatch):
    """The CPU branch is the base's, line for line: the same ``child_env`` call and the library folders."""
    from mace.builder import envs
    from mace.preopt import detect, proc
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3,5")
    monkeypatch.setenv("MACE_GUI_GPU", "1")
    want = detect.with_library_dirs(
        proc.child_env(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1",
                       JAX_PLATFORMS="cpu", JAX_ENABLE_X64="0", XLA_FLAGS="--xla_cpu_multi_thread_eigen=false",
                       PYTHONUNBUFFERED="1"), ["/opt/lib"])
    assert envs._child_env(["/opt/lib"]) == want
    assert envs._child_env(["/opt/lib"])["CUDA_VISIBLE_DEVICES"] == "3,5"


_ECHO = "import json, os; print(json.dumps({'op': 'hello', 'cuda': os.environ.get('CUDA_VISIBLE_DEVICES')}))"


def test_start_gives_the_mattergen_worker_only_the_configured_gpu(monkeypatch):
    from mace.builder import envs
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3,5")
    monkeypatch.setenv("MACE_GUI_GPU", "1")
    with envs.start("mattergen", [sys.executable, "-c", _ECHO]) as w:
        assert w.hello["cuda"] == "5"
    with envs.start("pormake", [sys.executable, "-c", _ECHO]) as w:
        assert w.hello["cuda"] == "3,5"
    monkeypatch.setenv("MACE_GUI_GPU", "2")                     # the job sees two GPUs: index 2 is refused
    with pytest.raises(envs.WorkerError):
        envs.start("mattergen", [sys.executable, "-c", _ECHO])


# --- (B) live: the built environment on a GPU (MACE_MATTERGEN_LIVE=1) ----------------------------------------

def test_live_mattergen_run_through_mace_cli(tmp_path):
    from mace.builder import deps, envs
    if os.environ.get("MACE_MATTERGEN_LIVE") != "1":
        pytest.skip("the live MatterGen run is opt-in: MACE_MATTERGEN_LIVE=1 on a machine with an idle GPU")
    if not envs.ready("mattergen"):
        pytest.skip("the MatterGen environment is not set up here (mace build setup mattergen; XDG_DATA_HOME="
                    f"{os.environ.get('XDG_DATA_HOME', '')!r})")
    deps.reset()
    dev = deps.gpu_device()
    assert dev != "none", "MACE_MATTERGEN_LIVE=1 needs a GPU setting"
    env = mace_env(tmp_path, XDG_DATA_HOME=os.environ["XDG_DATA_HOME"], MACE_GUI_GPU=dev)
    out = tmp_path / "job"
    r = subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", "build", "run", "generate.mattergen",
                        "--out", str(out), "--mattergen-count", "4", "--seed", "7"], cwd=str(tmp_path), env=env,
                       capture_output=True, text=True, timeout=1800, stdin=subprocess.DEVNULL)
    assert r.returncode == 0, (r.stdout[-2000:], r.stderr[-3000:])
    from mace.builder import jobs
    lines = jobs.listing(out, limit=10)["lines"]
    assert len(lines) == 4 and all(ln["periodicity"] == 3 for ln in lines)
    job = json.loads((out / "job.json").read_text(encoding="utf-8"))
    assert dict(map(tuple, job["record"]["provenance"]))["gpu_device"] == f"cuda:{dev}"
