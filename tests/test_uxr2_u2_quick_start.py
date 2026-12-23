"""`mace workflow --quick-start` (the help's own example, a relative --cif-dir) converts and submits, a plan whose
CIFs are bare names (a spec or the GUI builder wrote it) still finds them, and a listed CIF that is not there is
one sentence naming it. Real `mace_cli` subprocesses, tests/fake_slurm.py on PATH."""
import importlib.util
import json
import re
import shutil
from pathlib import Path

import pytest

from conftest import REPO_ROOT
from test_workflow_spec_cli_e2e import _setup
from array_helpers import execute_plan
from test_array_default_path_golden import _mace

CIFS = REPO_ROOT / "examples" / "gui" / "structures"
# the quick start converts the CIFs with ASE
pytestmark = pytest.mark.skipif(importlib.util.find_spec("ase") is None, reason="the CIF conversion needs ase")


def _folder(root, names=("diamond.cif", "Si.cif")):
    (root / "cifs").mkdir(parents=True)
    for n in names:
        shutil.copy(CIFS / n, root / "cifs" / n)


def _plan(root):
    """The plan file the quick start wrote (the executor writes its own copies beside it)."""
    (plan,) = [p for p in (root / "workflow_configs").glob("workflow_plan_*.json")
               if re.fullmatch(r"workflow_plan_\d{8}_\d{6}(_[0-9a-f]{4})?\.json", p.name)]
    return plan


def test_quick_start_with_a_relative_cif_folder_submits(tmp_path):
    out, deck, fake, env, root = _setup(tmp_path)
    _folder(root)
    r = _mace(root, env, "workflow", "--quick-start", "--cif-dir", "./cifs", "--workflow", "basic_opt")
    assert r.returncode == 0 and "Traceback" not in r.stderr, r.stdout[-3000:] + r.stderr[-3000:]
    assert "cifs/cifs" not in r.stdout + r.stderr
    assert len(fake.calls("sbatch")) == 2


def test_a_plan_with_bare_names_still_copies_and_a_missing_one_is_said(tmp_path):
    out, deck, fake, env, root = _setup(tmp_path)
    _folder(root)
    r = _mace(root, env, "workflow", "--quick-start", "--cif-dir", "./cifs", "--workflow", "basic_opt")
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    plan = json.loads(_plan(root).read_text())
    for name, picked in (("subset", ["Si.cif"]), ("missing", ["Si.cif", "gone.cif"])):
        again = tmp_path / name
        again.mkdir()
        p = dict(plan, input_directory=str(root / "cifs"), input_files={"cif": picked, "d12": []})
        (again / "plan.json").write_text(json.dumps(p))
        n0 = len(fake.calls("sbatch"))
        r = execute_plan(again, env, "plan.json")
        if name == "subset":
            assert r.returncode == 0 and "Traceback" not in r.stderr, r.stdout[-3000:] + r.stderr[-3000:]
            assert len(fake.calls("sbatch")) - n0 == 1
        else:
            assert r.returncode == 1 and "Traceback" not in r.stderr, r.stdout[-3000:] + r.stderr[-3000:]
            assert f"mace workflow: gone.cif is not in {root / 'cifs'} (the plan lists it)" in r.stderr, r.stderr
            assert len(fake.calls("sbatch")) == n0


def test_quick_start_prints_the_plan_the_jobs_and_how_to_follow_them(tmp_path):
    """About 60 lines buried the two that matter; now the plan file, one line per submitted job and the command
    that follows the workflow. A notice ("MACE...": the account, the queue budget) is still printed."""
    out, deck, fake, env, root = _setup(tmp_path)
    _folder(root)
    r = _mace(root, env, "workflow", "--quick-start", "--cif-dir", "./cifs", "--workflow", "basic_opt")
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    plan = _plan(root)
    wid = "workflow_" + plan.stem[len("workflow_plan_"):]
    lines = [line for line in r.stdout.splitlines() if not line.startswith("MACE")]
    jobs = sorted(c["script"] for c in fake.calls("sbatch"))
    assert len(jobs) == 2
    assert lines[0] == f"Workflow plan: workflow_configs/{plan.name}", r.stdout
    assert sorted(lines[1:3]) == ["Submitted Si: job 5000", "Submitted diamond: job 5001"] or \
        sorted(lines[1:3]) == ["Submitted Si: job 5001", "Submitted diamond: job 5000"], r.stdout
    assert lines[3:] == [f"Follow it: mace workflow --status {wid}"], r.stdout
