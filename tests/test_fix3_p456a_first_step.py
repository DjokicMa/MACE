"""FIX3-P456a, row F-PXH-1: a workflow step's ``resources`` reach the job script of another code's first step.

A first step in another code (a CIF start whose first step is LAMMPS MD) is submitted by
``mace workflow --execute`` with the step's ``resources`` as mace submit's job size and placement (the node
exclusion, the walltime, the tasks: spec.py's "another code's step gets its resources as mace submit's job size
and placement", F456-164), as the callback's submission of a later step already does; the job's environment
still names the workflow (MACE_WORKFLOW_ID) and its row still carries the workflow's keys. Without
``resources`` the script is the one the code's defaults give (only the size, walltime and exclusion lines differ
between the two).

Through ``mace_cli`` with the logging fake SLURM (tests/fake_slurm.py) first on PATH.
"""
import json
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from conftest import REPO_ROOT
from fake_slurm import FakeSlurm
from helpers import MACE_CLI

CIF = REPO_ROOT / "examples" / "suite" / "2-dense-3d" / "diamond" / "OPT" / "diamond_opt.cif"
MD_RES = {"exclude": "node-[001-002]", "walltime": "2:00:00", "ntasks": 6}


def _env(tmp, fake):
    env = dict(fake.env, HOME=str(tmp / "home"), MACE_SITE_CONFIG="none", MACE_FOLDER_SETTINGS="none",
               USER="tester", XDG_CONFIG_HOME=str(tmp / "xdg"), XDG_CACHE_HOME=str(tmp / "cache"),
               XDG_DATA_HOME=str(tmp / "data"))
    for k in list(env):
        if k.startswith("MACE_SLURM_") or k in ("PYTHONPATH", "MACE_HOME", "MACE_DEV_FAKE_CODES"):
            env.pop(k)
    (tmp / "home").mkdir(parents=True, exist_ok=True)
    return env


def _mace(cwd, env, *args):
    p = subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", *args], cwd=str(cwd), env=env,
                       stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=900)
    return p


def _json(p):
    return json.loads(p.stdout[p.stdout.index("{"):])


def _folder(tmp, label, spec):
    d = tmp / label
    (d / "in").mkdir(parents=True)
    shutil.copyfile(CIF, d / "in" / CIF.name)
    (d / "spec.json").write_text(json.dumps(spec))
    fake = FakeSlurm(d / "fs", {"record_env": True})
    return d, fake, _env(d, fake)


def _cif_spec(sequence, steps):
    return {"version": 2, "inputs": {"type": "cif", "files": ["in/diamond_opt.cif"]}, "sequence": sequence,
            "steps": steps}


def _plan(d, env, spec_name="spec.json"):
    p = _mace(d, env, "workflow", "--spec", spec_name, "--write-plan", "--json")
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    doc = _json(p)
    return Path(doc["plan_file"]), doc["workflow_id"]


def _check(d, env, spec_name="spec.json"):
    p = _mace(d, env, "workflow", "--spec", spec_name, "--json")
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    return _json(p)["steps"]


def _execute(d, env, plan_file):
    p = _mace(d, env, "workflow", "--execute", str(plan_file))
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    return p


def _sbatch_lines(text):
    return [l for l in text.splitlines() if l.startswith("#SBATCH")]


# --- 1. F-PXH-1: another code's first step --------------------------------------------------------------------------

def _md_first_step(tmp, label, resources):
    pytest.importorskip("ase", reason="mace workflow reads the CIF with ASE (mace convert --code lammps)")
    md = {"code": "lammps", **({"resources": resources} if resources else {})}
    d, fake, env = _folder(tmp, label, _cif_spec(["MD", "SP"], {"MD_1": md,
                                                                "SP_2": {"code": "qe",
                                                                         "handoff": {"md_supercell": "use"}}}))
    plan_file, wid = _plan(d, env)
    _execute(d, env, plan_file)
    (call,) = fake.calls("sbatch")
    return d, wid, call


def test_a_first_step_in_another_code_gets_its_resources(tmp_path):
    d, wid, call = _md_first_step(tmp_path, "res", MD_RES)
    lines = _sbatch_lines(call["script_text"])
    # the spec's exclusion, walltime and tasks, as the callback's submission of a later step writes them
    assert "#SBATCH --exclude=node-[001-002]" in lines, lines
    assert "#SBATCH -t 2:00:00" in lines, lines
    assert "#SBATCH --ntasks=6" in lines, lines
    # still a job of the workflow: its environment names it, its row carries the workflow's keys
    assert call["full_env"].get("MACE_WORKFLOW_ID") == wid
    db = d / f".mace_context_{wid}" / "materials.db"
    with sqlite3.connect(db) as conn:
        (settings,) = conn.execute("SELECT settings_json FROM calculations WHERE calc_type = 'MD'").fetchone()
    s = json.loads(settings)
    assert (s["workflow_id"], s["workflow_step"], s["workflow_calc_type"], s["step_number"]) == (wid, 1, "MD", 1)


def test_without_resources_only_the_size_walltime_and_exclusion_lines_differ(tmp_path):
    def lines(d, wid, call):
        text = call["script_text"].replace(str(d), "DIR").replace(wid, "WID").replace(wid[len("workflow_"):], "WID")
        return text.splitlines()
    a, b = lines(*_md_first_step(tmp_path, "res", MD_RES)), lines(*_md_first_step(tmp_path, "plain", None))
    assert not [l for l in b if "--exclude=" in l]
    assert "#SBATCH -t 2:00:00" not in b and "#SBATCH --ntasks=6" not in b
    sized = ("#SBATCH -t ", "#SBATCH --ntasks=", "#SBATCH --exclude=", "# MACE-generated; cksum")
    assert [l for l in a if not l.startswith(sized)] == [l for l in b if not l.startswith(sized)]
