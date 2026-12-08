"""Every command a Needs Setup row offers to copy is a runnable line for the environment in force.

``deps.how`` gives each refusal its route and its command; the GUI's Needs Setup dialog shows a non-empty command in a
Copy field. Each line of every such command splits with ``shlex.split``, names its program (``pip`` as ``<python> -m pip``,
``conda``, ``mamba``, ``julia`` or ``mace``) and offers no alternatives in words ("…, or …"). A program or a Julia package with no single line
in this environment gives no command: its row says so in words and links the upstream page instead.

The environments are set by the module's own checks (a writable conda environment, ``julia`` on the PATH, Windows),
replaced here one at a time; nothing is installed or run.
"""
import os
import shlex

import pytest

from mace.builder import deps
from mace.core.refusal import Refusal

EXES = {"pip", "conda", "mamba", "julia", "mace"}
ROUTED = ("pip", "program", "julia", "setup", "acknowledge")


def _runnable(line):
    tok = shlex.split(line)
    head = os.path.basename(tok[0])
    if "or" in tok or any(x.endswith(",") for x in tok):            # alternatives in words are not one command line
        return False
    return head in EXES or (head.startswith("python") and tok[1:3] == ["-m", "pip"])


def _all_refusals():
    out = []
    for name, p in deps.COMPONENTS.items():
        if p.kind in ("python", "program", "julia", "env", "asset"):
            out.append(Refusal(f"Kind needs {name}", axis="component", value=name, category="build"))
    return out


ENVS = [pytest.param(conda, julia, win, id=f"{'conda' if conda else 'no-conda'}-{'julia' if julia else 'no-julia'}"
                                           f"{'-windows' if win else ''}")
        for conda in (True, False) for julia in (True, False) for win in (False, True)]


@pytest.mark.parametrize("conda,julia,win", ENVS)
def test_every_copy_field_is_a_runnable_line(monkeypatch, conda, julia, win):
    monkeypatch.setattr(deps, "_conda_env", lambda: conda, raising=False)
    monkeypatch.setattr(deps, "_windows", lambda: win, raising=False)
    which = deps.shutil.which
    monkeypatch.setattr(deps.shutil, "which", lambda n, *a, **k: ("/usr/bin/julia" if julia else None) if n == "julia" else which(n, *a, **k))
    refs = _all_refusals()
    got = deps.how(refs)
    assert len(got) == len(refs)
    seen = set()
    for r, h in zip(refs, got):
        if h["route"] not in ROUTED:
            continue
        seen.add(h["route"])
        if h["command"]:
            for line in h["command"].splitlines():
                assert _runnable(line), (r.value, line)
        else:
            # no single line here: the row says so and links the upstream page
            assert h["route"] in ("pip", "program", "julia"), (r.value, h)
            assert h["where"], (r.value, h)
            if h["route"] in ("program", "julia"):
                assert h["where"].startswith("No single command installs ") and h["link"].startswith("https://"), (r.value, h)
    assert {"pip", "program", "julia", "setup"} <= seen


def test_the_conda_line_comes_where_conda_forge_builds_it(monkeypatch):
    monkeypatch.setattr(deps, "_conda_env", lambda: True, raising=False)
    monkeypatch.setattr(deps, "_windows", lambda: False, raising=False)
    monkeypatch.setattr(deps.shutil, "which", lambda n, *a, **k: None)
    refs = [Refusal("x", axis="component", value=v, category="build") for v in ("enumlib", "crystalnets", "3dna")]
    enum, cn, dna = deps.how(refs)
    assert shlex.split(enum["command"])[:2] == ["conda", "install"] and enum["command"].endswith("-c conda-forge enumlib")
    assert [shlex.split(x)[0] for x in cn["command"].splitlines()] == ["conda", "julia"], cn
    assert shlex.split(cn["command"].splitlines()[1]) == ["julia", "-e", 'using Pkg; Pkg.add("CrystalNets")']
    assert dna["command"] == "" and dna["link"] == "https://github.com/x3dna-dssr/x3dna-v2.4", dna


def test_without_conda_enumlib_has_steps_and_its_page(monkeypatch):
    monkeypatch.setattr(deps, "_conda_env", lambda: False, raising=False)
    monkeypatch.setattr(deps, "_windows", lambda: False, raising=False)
    (enum,) = deps.how([Refusal("x", axis="component", value="enumlib", category="build")])
    assert enum["command"] == "" and enum["link"] == "https://github.com/msg-byu/enumlib", enum
    assert "enum.x" in enum["where"] and "PATH" in enum["where"], enum
