"""FIX2-P456c row 2, F2-PBS-SPEC (Marcus, round 209 item 8, option 1: "PBS: a workflow that asks to exclude nodes or
set a node constraint is refused when its spec is read, with a message naming the setting").

At the base a spec step's ``resources.exclude`` or ``resources.constraint`` was copied into the plan on a PBS site
(``spec._set_resources``) and refused only when the step's job script was rendered (``pbs.py`` ``_refusal``), after
the workflow had started. Now the spec is refused when it is read, on every route that reads one: ``mace workflow
--spec`` (check and ``--write-plan``; the GUI's Workflow builder runs these two as subprocesses) and the GUI's Open
Workflow Spec (``workflow_actions.open_spec``, ``spec.load_spec``). MCP has no plan tool. The words are one text,
``mace.submission.scheduler.pbs.spec_refusal``. The same spec on SLURM is unchanged.

The PBS site is ``[scheduler] backend = "pbs"`` in an isolated site file (``tests/test_scheduler_pbs._env``); the
SLURM site is the fake SLURM of ``tests/fake_slurm.py``. The deck is the golden's OPT deck (``tests/data``-free).
"""
import json

import pytest

import test_scheduler_pbs as P
from test_array_default_path_golden import OPT_D12

from mace.submission import site

PBS_SITE = '[scheduler]\nbackend = "pbs"\n'
VALUES = {"exclude": "n001,n002", "constraint": "intel18"}


@pytest.fixture(autouse=True)
def _fresh():
    site._MEMO.clear()
    site._SLURM_MEMO.clear()
    yield
    site._MEMO.clear()
    site._SLURM_MEMO.clear()


def _spec(root, key, step="SP_2"):
    root.mkdir(parents=True, exist_ok=True)
    (root / "m_opt.d12").write_text(OPT_D12)
    (root / "spec.json").write_text(json.dumps({
        "version": 1, "inputs": {"type": "d12", "files": ["m_opt.d12"]}, "template": "opt_sp",
        "steps": {step: {"resources": {key: VALUES[key], "ntasks": 8}}}}))
    return root / "spec.json"


def _refusal(step, key):
    from mace.submission.scheduler import pbs
    return pbs.spec_refusal(step, key)


@pytest.mark.parametrize("write", [False, True])
@pytest.mark.parametrize("key", ["exclude", "constraint"])
def test_a_pbs_site_refuses_the_spec_when_it_is_read(tmp_path, key, write):
    env = P._env(tmp_path, site_text=PBS_SITE)
    root = tmp_path / "wf"
    _spec(root, key)
    argv = ["workflow", "--spec", "spec.json", "--json"] + (["--write-plan"] if write else [])
    r = P._mace(root, env, *argv)
    assert r.returncode == 2, r.stdout[-3000:] + r.stderr[-3000:]
    err = json.loads(r.stdout)["error"]
    assert f"steps.SP_2.resources.{key}" in err and "has no PBS form" in err, err
    assert err == _refusal("SP_2", key)
    assert not (root / "workflow_configs").exists() and not (root / "workflow_scripts").exists()


@pytest.mark.parametrize("key", ["exclude", "constraint"])
def test_the_first_step_is_named_too(tmp_path, key):
    env = P._env(tmp_path, site_text=PBS_SITE)
    root = tmp_path / "wf"
    _spec(root, key, step="OPT_1")
    r = P._mace(root, env, "workflow", "--spec", "spec.json")
    assert r.returncode == 2, r.stdout[-3000:] + r.stderr[-3000:]
    assert _refusal("OPT_1", key) in r.stdout + r.stderr


@pytest.mark.parametrize("key", ["exclude", "constraint"])
def test_the_gui_opens_no_such_spec_on_pbs(tmp_path, monkeypatch, key):
    """The GUI's Open Workflow Spec reads the file as the CLI does (``spec.load_spec``): unavailable, with the
    CLI's words."""
    from mace.gui import workflow_actions
    env = P._env(tmp_path, site_text=PBS_SITE)
    for k in [k for k in list(__import__("os").environ) if k.startswith(("MACE_SITE", "MACE_SLURM_", "SLURM_"))]:
        monkeypatch.delenv(k)
    for k in ("PATH", "HOME", "XDG_CONFIG_HOME", "XDG_CACHE_HOME", "MACE_SITE_CONFIG", "MACE_SITE_GROUP_CONFIG",
              "MACE_SLURM_CONF_PATHS", "USER"):
        monkeypatch.setenv(k, env[k])
    root = tmp_path / "wf"
    path = _spec(root, key)
    got = workflow_actions.open_spec(root, path)
    assert got == {"available": False, "reason": _refusal("SP_2", key)}, got


@pytest.mark.parametrize("key", ["exclude", "constraint"])
def test_the_same_spec_on_slurm_writes_its_plan(tmp_path, key):
    """The guard: on SLURM the spec is read and its plan written as before, the value in the step's template."""
    from fake_slurm import FakeSlurm
    fake = FakeSlurm(tmp_path / "fs")
    env = P._env(tmp_path, fake)
    root = tmp_path / "wf"
    _spec(root, key)
    chk = P._mace(root, env, "workflow", "--spec", "spec.json", "--json")
    assert chk.returncode == 0, chk.stdout[-3000:] + chk.stderr[-3000:]
    w = P._mace(root, env, "workflow", "--spec", "spec.json", "--write-plan", "--json")
    assert w.returncode == 0, w.stdout[-3000:] + w.stderr[-3000:]
    text = (root / "workflow_scripts" / "submitcrystal23_sp_2.sh").read_text()
    want = {"exclude": "#SBATCH --exclude=n001,n002", "constraint": "#SBATCH --constraint=intel18"}[key]
    assert want in text, text
