"""What removes a Builder kind's refusal, and how ``mace build list`` says it.

- Every refusal in the manifest carries its route (``deps.how``): a pip install into the Python that runs MACE (one
  command for all of a kind's missing packages; conda-forge's builds first in a conda environment; the user folder,
  or no command, where this Python's own folder cannot be written), a program, Julia, a Builder setup, the dated
  acknowledgment or the user's own key. The GUI, ``mace build list`` and MCP ``builder_list`` read it there.
- ``mace build list --all`` prints every refusal of a kind, not the first only; the line under ``mace build list``
  counts the kinds it does not list by what each needs (its hardest route).
- A reason names a Python package by its pip name (biopython, not its import name Bio); the enumlib and Julia hints
  name conda-forge's builds first and keep the source route.
- ``POST builder/setup/<tool>`` asked for its plan answers with what the setup would install, its size and files,
  where, and the GPU, before anything is created; nothing is created by that answer.

The CLI cases run ``mace_cli`` as a subprocess with HOME and the XDG folders in ``tmp_path``.
"""
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from helpers import MACE_CLI, mace_env
from mace.builder import deps
from mace.core.refusal import Refusal

FOOTER = re.compile(r"^(\d+) kinds? (?:are|is) not available here \(use --all\): (.+)$", re.M)
WORDS = {"a Python package": "pip", "a program": "program", "a Builder setup": "setup",
         "a key or an acknowledgment": "key"}


def _mace(tmp_path, *args, **extra):
    env = mace_env(tmp_path, USER="tester", XDG_DATA_HOME=str(tmp_path / "data"), **extra)
    env.pop("MP_API_KEY", None)
    return subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", "build", *args], cwd=str(tmp_path), env=env,
                          stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=600)


def _need(refusal):
    """The class ``mace build list`` counts a refusal under, from its category and its component's probe alone."""
    if refusal["category"] == "license":
        return "key"
    probe = deps.COMPONENTS[refusal["value"]]
    if probe.kind == "python" or (probe.kind == "program" and probe.dist):
        return "pip"
    return "program" if probe.kind in ("program", "julia") else "setup"


def test_list_all_prints_every_refusal_of_a_kind(tmp_path):
    r = _mace(tmp_path, "list", "--json")
    assert r.returncode == 0, r.stderr
    man = json.loads(r.stdout)
    every = {line.split()[0]: line for line in _mace(tmp_path, "list", "--all").stdout.splitlines()
             if line.startswith("  ")}
    several = [k for k in man["kinds"] if len(k["refusals"]) > 1]
    if not several:
        pytest.skip("no kind has two refusals in this Python")
    for k in several:
        line = every[k["id"]]
        assert line.endswith(" - not available: " + "; ".join(x["reason"] for x in k["refusals"])), line
    repair = next((k for k in man["kinds"] if k["id"] == "bio.repair"), None)
    if repair is not None and {x["value"] for x in repair["refusals"]} == {"pdbfixer", "openmm"}:
        assert "pdbfixer" in every["bio.repair"] and "openmm" in every["bio.repair"]


def test_the_count_line_names_what_the_hidden_kinds_need(tmp_path):
    man = json.loads(_mace(tmp_path, "list", "--json").stdout)
    hidden = [k for k in man["kinds"] if not k["available"]]
    text = _mace(tmp_path, "list").stdout
    if not hidden:
        assert "not available here" not in text
        return
    m = FOOTER.search(text)
    assert m, text[-600:]
    assert int(m.group(1)) == len(hidden)
    got = {}
    for part in m.group(2).split(", "):
        n, _, rest = part.partition(" ")
        rest = re.sub(r"^needs? ", "", rest)
        got[WORDS[rest]] = int(n)
    rank = {"pip": 0, "program": 1, "setup": 2, "key": 3}
    want = {}
    for k in hidden:
        top = max((_need(x) for x in k["refusals"]), key=rank.get)
        want[top] = want.get(top, 0) + 1
    assert got == want, (got, want)
    assert sum(got.values()) == len(hidden)


def test_a_reason_names_the_pip_package():
    reason = deps._missing(deps.COMPONENTS["biopython"])
    assert "biopython" in reason and "package Bio " not in reason, reason


def test_the_enumlib_and_julia_hints_name_conda_forge_first():
    from mace.builder import enumerate_sites
    enum = deps.COMPONENTS["enumlib"].hint
    assert enum.startswith("conda install -c conda-forge enumlib") and "github.com/msg-byu/enumlib" in enum, enum
    assert enumerate_sites._HINT == enum
    julia = deps.COMPONENTS["crystalnets"].hint
    assert "conda install -c conda-forge julia" in julia and "CrystalNets.jl" in julia, julia


@pytest.fixture
def missing(monkeypatch, tmp_path):
    """pdbfixer, openmm, pormake, epinet and packmol missing whatever this Python has; no key, no acknowledgment."""
    gone = {"pdbfixer", "openmm", "pormake", "epinet", "packmol"}
    real = deps._probe
    monkeypatch.setattr(deps, "_probe", lambda p: False if p.name in gone else real(p))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.delenv("MP_API_KEY", raising=False)
    deps.reset()
    yield
    deps.reset()


def test_every_refusal_in_the_manifest_carries_its_route(missing):
    import mace.builder as B
    kinds = {k["id"]: k for k in B.manifest()["kinds"]}
    for k in kinds.values():
        for x in k["refusals"]:
            assert x["how"]["route"] in deps.ROUTE_RANK, (k["id"], x)
    repair = [x["how"] for x in kinds["bio.repair"]["refusals"]]
    assert [h["route"] for h in repair] == ["pip", "pip"]
    assert repair[0]["command"] == repair[1]["command"]
    if repair[0]["command"]:                # one command for both, into the Python that runs MACE
        assert sys.executable in repair[0]["command"] or "conda install" in repair[0]["command"]
        for name in ("pdbfixer", "openmm"):
            assert name in repair[0]["command"], repair
        assert "computer that runs MACE" in repair[0]["where"] or "user folder" in repair[0]["where"]
    else:                                   # neither this Python's folder nor a user folder can be written
        assert repair[0]["where"] == deps.WHERE_NONE, repair
    build = kinds["framework.build"]["refusals"][0]["how"]
    assert build == {"route": "setup", "command": "mace build setup pormake", "where": "", "tool": "pormake",
                     "link": ""}
    key = kinds["fetch.mp"]["refusals"][0]["how"]
    assert key["route"] == "key" and "MP_API_KEY" in key["where"] and "start mace gui again" in key["where"]
    epi = {(h["route"], h["tool"]) for h in (x["how"] for x in kinds["topology.epinet"]["refusals"])}
    assert epi == {("acknowledge", "epinet"), ("setup", "epinet")}
    box = next(x["how"] for x in kinds["pack.box"]["refusals"] if x["value"] == "packmol")
    assert box["route"] == "pip"
    assert ("packmol" in box["command"] and "The packmol program lands in" in box["where"]) or box["where"] == deps.WHERE_NONE


def _refusals(*names):
    return [Refusal(f"x needs {n}", axis="component", value=n, category="build") for n in names]


def test_a_conda_environment_gets_conda_forge_first(monkeypatch, tmp_path):
    prefix = tmp_path / "env"
    (prefix / "conda-meta").mkdir(parents=True)
    (prefix / "lib").mkdir()
    monkeypatch.setattr(deps.sys, "prefix", str(prefix))
    monkeypatch.setattr(deps.sysconfig, "get_paths", lambda *a, **k: {"purelib": str(prefix / "lib")})
    h = deps.how(_refusals("pdbfixer", "openmm", "pymatgen"))
    lines = h[0]["command"].splitlines()
    assert lines[0] == f"conda install -p {deps._quoted(str(prefix))} -c conda-forge pdbfixer openmm", lines
    assert lines[1].endswith("-m pip install pymatgen") and len(lines) == 2, lines
    assert "conda environment" in h[0]["where"]


def test_a_python_whose_folder_cannot_be_written(monkeypatch, tmp_path):
    ro = tmp_path / "ro"
    ro.mkdir()
    monkeypatch.setattr(deps.sysconfig, "get_paths", lambda *a, **k: {"purelib": str(ro)})
    real = os.access
    monkeypatch.setattr(deps.os, "access", lambda p, m: False if str(p) == str(ro) else real(p, m))
    monkeypatch.setattr(deps.site, "ENABLE_USER_SITE", True)
    h = deps.how(_refusals("pymatgen"))[0]
    assert h["command"].endswith("-m pip install --user pymatgen") and h["where"] == deps.WHERE_USER, h
    monkeypatch.setattr(deps.site, "ENABLE_USER_SITE", False)
    h = deps.how(_refusals("pymatgen"))[0]
    assert h["command"] == "" and h["where"] == deps.WHERE_NONE, h


class _Handler:
    """The two answers ``builder_routes._setup`` gives before any task: the JSON and its status."""
    state = None

    def _json(self, obj, status=200):
        return status, obj

    def _error(self, status, text):
        return status, {"error": text}


@pytest.mark.parametrize("tool,parts", [("pormake", ("1,100 MB", "32,000 files", "MIT")),
                                        ("mattergen", ("7,400 MB", "70,000 files", "GPU"))])
def test_a_setup_shows_its_plan_before_anything_runs(tmp_path, monkeypatch, tool, parts):
    from mace.builder import envs
    from mace.gui import builder_routes
    from mace.preopt import mlip_install
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    monkeypatch.setattr(mlip_install, "free_bytes", lambda d: 10 ** 13)
    status, body = builder_routes._setup(_Handler(), tool, {})
    assert status == 409 and "plan" not in body and body["license"]["component"] == tool
    status, body = builder_routes._setup(_Handler(), tool, {"plan": True})
    assert status == 409, body
    plan = "\n".join(body["plan"])
    found = mlip_install.find_python(None, envs.ENVS[tool].min_python)
    if "error" in found:                     # no Python new enough here: the plan says so and stops there
        assert found["error"] in plan, plan
        parts = parts[2:]
    else:
        assert str(envs.env_dir(tool)) in plan
    for part in parts:
        assert part in plan, (part, plan)
    assert "--yes" not in plan
    assert not envs.env_dir(tool).exists() and not (tmp_path / "data" / "mace-tool" / "builder").exists()
