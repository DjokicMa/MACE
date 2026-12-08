"""The planner writes no plan after a refused piped answer (Marcus, round 259).

Before: `mace workflow --interactive` with piped answers asked a refused answer again ("Unknown calculation
type"), took the next line and wrote its plan with exit status 0. Now, as in mace convert, opt2d12 and opt2d3, the
refused answer is kept and before the planner's first file it prints one line per refused answer and stops with
exit status 2. Enter for a default is not a refusal; at a terminal nothing changes.
"""
import os
import shutil
import subprocess
import sys

from helpers import REPO_ROOT

CIF = REPO_ROOT / "tests" / "data" / "1_dia_opt_BULK_OPTGEOM_symm.cif"


def _env():
    env = {k: v for k, v in os.environ.items() if k not in ("COLORTERM", "TERM", "NO_COLOR", "MACE_HOME", "PYTHONPATH")}
    env.update(MACE_NO_BANNER="1", MACE_FOLDER_SETTINGS="none")
    return env


def _plan(tmp_path, answers):
    shutil.copy(CIF, tmp_path / CIF.name)
    r = subprocess.run([sys.executable, str(REPO_ROOT / "mace_cli"), "workflow", "--interactive"], cwd=tmp_path,
                       input="\n".join(answers) + "\n", capture_output=True, text=True, timeout=300, env=_env())
    plans = sorted(p.name for p in tmp_path.rglob("workflow_plan*.json"))
    return r, r.stdout + r.stderr, plans


# input type, folder, template 9 (custom), OPT, then done; Enter for the rest
VALID = ["", "", "9", "OPT", "done"] + [""] * 60


def test_a_plan_with_every_answer_taken_is_written(tmp_path):
    r, log, plans = _plan(tmp_path, VALID)
    assert r.returncode == 0, log[-3000:]
    assert plans, log[-3000:]
    assert "was refused" not in log


def test_a_refused_answer_writes_no_plan_and_ends_with_2(tmp_path):
    r, log, plans = _plan(tmp_path, ["", "", "9", "OPT", "XX"] + VALID[4:])
    assert r.returncode == 2, log[-3000:]
    assert plans == [], log[-3000:]
    assert "Traceback" not in log
    assert 'mace workflow: answer 5 "XX" was refused at "Next calculation (or \'done\'):"' in r.stderr, r.stderr
    assert ("mace workflow: 1 piped answer was refused, so the answers after it are out of step with the "
            "questions") in r.stderr, r.stderr
