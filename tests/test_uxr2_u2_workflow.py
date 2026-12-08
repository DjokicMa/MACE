"""`mace workflow`: --cancel answered no under a terminal, the completion step's line for a next step it submits at
the end of the step, and --status reading the queue fresh. Real `mace_cli` subprocesses and the real job callback,
tests/fake_slurm.py on PATH."""
import json
import re
import shlex
import shutil
import subprocess
import sys

import pytest

from array_helpers import rows
from test_workflow_spec_cli_e2e import _complete, _json, _ok, _setup
from test_array_default_path_golden import MACE_CLI, _mace

# the exit status of answering no (S-20b; 1 in 1.1.6: S20-TABLE row 23)
DECLINED_STATUS = 0


def _launched(tmp_path, template="opt_sp"):
    out, deck, fake, env, root = _setup(tmp_path)
    (root / "spec.json").write_text(json.dumps({"version": 1, "inputs": {"type": "d12", "files": [deck.name]},
                                                "template": template}))
    w = _json(_ok(_mace(root, env, "workflow", "--spec", "spec.json", "--write-plan", "--json")))
    _ok(_mace(root, env, "submit", "--progress-plan", w["plan_file"], deck.name))
    return out, fake, env, root, w["workflow_id"], root / f".mace_context_{w['workflow_id']}" / "materials.db"


def test_cancel_answered_no(tmp_path):
    if shutil.which("script") is None:
        pytest.skip("no script(1) for a terminal")
    out, fake, env, root, wid, db = _launched(tmp_path)
    cmd = "stty cols 80 rows 40; %s %s --no-banner workflow --cancel %s" % (
        shlex.quote(sys.executable), shlex.quote(str(MACE_CLI)), wid)
    r = subprocess.run(["script", "-q", "-e", "-c", cmd, "/dev/null"], cwd=str(root), env=dict(env, TERM="dumb"),
                       input="n\n", capture_output=True, text=True, timeout=600)
    text = r.stdout.replace("\r\n", "\n")
    assert "Cancel the workflow? [y/N] n\n" in text and "[y/N]:" not in text, text
    assert "Nothing changed." in text, text
    assert r.returncode == DECLINED_STATUS, (r.returncode, text)
    assert not fake.calls("scancel")


def test_a_next_step_submitted_at_the_end_of_the_step_says_so(tmp_path):
    """Inside a completion step every submission waits for the step's end (the queue drain): nothing is full."""
    out, fake, env, root, wid, db = _launched(tmp_path)
    opt, p = _complete(root, env, fake, db, "OPT", out)
    assert "Queued: submitted at the end of this step" in p.stdout, p.stdout[-4000:]
    assert "queue budget full" not in p.stdout, p.stdout[-4000:]
    (sp,) = [r for r in rows(db).values() if r["calc_type"] == "SP"]
    assert sp["slurm_job_id"], sp


def test_status_reads_the_queue_fresh(tmp_path):
    out, fake, env, root, wid, db = _launched(tmp_path)
    first = _ok(_mace(root, env, "workflow", "--status", wid)).stdout
    assert re.search(r"^\s+1_dia\s+queued\s", first, re.M), first
    (job,) = [r["id"] for r in fake.records()]
    fake.set_record(job, state="RUNNING")
    second = _ok(_mace(root, env, "workflow", "--status", wid)).stdout
    assert re.search(r"^\s+1_dia\s+running\s", second, re.M), second
