"""U-294 (round 267): the completion step of a job sent without tracking leaves no materials.db.

``mace submit`` writes the job script; its completion section then runs as the job runs it at its end (the job's
folder as ``DIR``, its id as ``SLURM_JOB_ID``, ``MACE_HOME`` this tree, the script's own exports), with the real
queue manager on the fake SLURM.

An untracked job's step leaves no database, says in one line what it did, and keeps everything else it did before:
the queue lock, the local queue's start mark, the queue read, the queue drain (another workflow's held job is
released), the job-is-ending mark and the forgotten CRYSTAL module of a missing binary. A folder that already holds a
database is not touched by it. A tracked job's step, an older tracked script without the database line and a
workflow job's step print and record what they did before this change (their lines and rows are pinned).
"""
import hashlib
import json
import os
import re
import sqlite3
import subprocess
import sys

from conftest import REPO_ROOT
from queue_budget_helpers import OPT_D12, _mace, held_rows, make_db, make_held, register, rows, setup

UNTRACKED = "  This job was submitted without tracking: nothing was recorded and no follow-up jobs were submitted."
MARK = "# First check if MACE_HOME is set"


def _submit(tmp_path, fake, env, work, track=None):
    work.mkdir(parents=True, exist_ok=True)
    (work / "MgO_opt.d12").write_text(OPT_D12)
    flags = {True: ["--track"], False: ["--no-track"]}.get(track, [])    # None: a plain mace submit (it records)
    p = _mace(tmp_path, env, "submit", "MgO_opt.d12", *flags, cwd=work)
    assert p.returncode == 0 and len(fake.records()) == 1, p.stdout + p.stderr
    return fake.records()[0]["id"]


def _step(tmp_path, env, work, job, exports=True, **extra):
    """The job script's completion section, run as the job runs it at its end."""
    script = (work / "MgO_opt.sh").read_text()
    run_env = dict(env, MACE_HOME=str(REPO_ROOT), PYTHONPATH=str(REPO_ROOT), DIR=str(work), JOB="MgO_opt",
                   SLURM_JOB_ID=job, SLURM_SUBMIT_DIR=str(work))
    if exports:
        run_env.update(re.findall(r'^export (MACE_DB_PATH|MACE_WORKFLOW_ID|MACE_CONTEXT_DIR)="([^"]*)"',
                                  script, re.M))
    run_env.update(extra)
    r = subprocess.run(["bash", "-c", script[script.index(MARK):]], cwd=str(work), env=run_env,
                       stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=600)
    out = r.stdout + r.stderr
    assert r.returncode == 0 and "Traceback" not in out, out
    return out


def _lines(out, tmp_path):
    out = out.replace(str(tmp_path), "<tmp>").replace(str(REPO_ROOT), "<repo>")
    out = re.sub(r"\d{4}-\d\d-\d\d \d\d:\d\d:\d\d", "<time>", out)
    out = re.sub(r"MgO_OPT_\d{8}_\d+", "<calc>", out)
    # without ASE (CI's install) the database module also prints "Warning: ASE not available. ..." on stderr: a
    # line about the environment, not about the step
    return [line for line in out.splitlines() if line.strip() and not line.startswith("Warning: ASE not available")]


def _table(db):
    with sqlite3.connect(str(db)) as conn:
        calcs = conn.execute("SELECT calc_id, material_id, calc_type, status, slurm_job_id FROM calculations "
                             "ORDER BY calc_id").fetchall()
        mats = conn.execute("SELECT material_id, formula FROM materials ORDER BY material_id").fetchall()
    return [[re.sub(r"_\d{8}_\d+$", "", r[0])] + list(r[1:]) for r in calcs], [list(r) for r in mats]


def _snapshot(folder):
    out = {}
    for dp, dn, fn in os.walk(folder):
        for n in fn:
            p = os.path.join(dp, n)
            with open(p, "rb") as fh:
                out[os.path.relpath(p, folder)] = (hashlib.sha256(fh.read()).hexdigest(), os.stat(p).st_mtime_ns)
    return out


def test_an_untracked_jobs_step_leaves_no_database_and_keeps_its_other_work(tmp_path):
    fake, env = setup(tmp_path)
    other = make_db(tmp_path / "other" / "materials.db")          # another workflow's held job
    make_held(other, tmp_path / "other", "H0")
    register(env, other)
    work = tmp_path / "work"
    job = _submit(tmp_path, fake, env, work, track=False)
    assert not (work / "materials.db").exists()
    (work / "MgO_opt.out").write_text("dummy\n")
    ledger = (tmp_path / "queue_state" / "ledger.json").read_text()
    before = len(fake.calls())
    own = tmp_path / "own_completion"
    out = _step(tmp_path, env, work, job, MACE_LOCAL_QUEUE_OWN_COMPLETION=str(own))
    calls = [c["argv"] for c in fake.calls()[before:]]
    # gone: the database, and the lines about recording into it
    assert not (work / "materials.db").exists(), out
    assert "status recorded" not in out and "Database Stats" not in out, out
    assert "Error recovery enabled" not in out, out
    # what it did, in one line
    assert out.count(UNTRACKED) == 1, out
    # kept: the script's line, the step's frame, the queue lock, the local queue's start mark
    assert "Found queue manager at:" in out, out
    assert "=== Queue Manager Callback (completion)" in out and "=== Callback Complete ===" in out, out
    assert "Queue locking enabled - lock directory:" in out and (work / ".queue_locks" / "queue_state.lock").is_file()
    assert own.is_file()
    # kept: the queue read and the budget's snapshot, as before
    assert ["squeue", "-u", "tester", "-o", "%i,%T,%S"] in calls, calls
    assert ["squeue", "-a", "-u", "tester", "-h", "-r", "-o", "%i|%T|%j"] in calls, calls
    # kept: the queue drain (the other workflow's held job is submitted) and the job-is-ending mark
    assert not held_rows(other), out
    assert ["sbatch", "H0.sh"] in calls or any(c[0] == "sbatch" and c[-1] == "H0.sh" for c in calls), calls
    assert (tmp_path / "queue_state" / "ledger.json").read_text() != ledger


def test_an_untracked_step_still_forgets_a_missing_crystal_module(tmp_path):
    from fake_modules import FIXTURE_A, FakeModules
    from fake_slurm import FakeSlurm
    from test_site_callback import MANAGER
    from test_site_callback import _env as site_env
    fm = FakeModules(tmp_path / "fm", FIXTURE_A)
    fake = FakeSlurm(tmp_path / "fs")
    login = site_env(tmp_path, fm, fake)
    code = "from mace.submission import site; print(site.crystal_module().module)"
    r = subprocess.run([sys.executable, "-c", code], env=login, capture_output=True, text=True, timeout=120)
    assert r.stdout.strip() == "CRYSTAL/23-intel-2023b"
    cache = tmp_path / "cache" / "mace" / "modules.json"
    d = tmp_path / "job"
    d.mkdir()
    (d / "m.out").write_text("bash: /x/bin/Pcrystal: No such file or directory\n")
    job = site_env(tmp_path, fm, fake, SLURM_JOB_ID="7", JOB="m", DIR=str(d), SLURM_SUBMIT_DIR=str(d),
                   LOADEDMODULES="CRYSTAL/23-intel-2023b")
    # the job script's line for a job no database records: no --db-path
    p = subprocess.run([sys.executable, str(MANAGER), "--max-jobs", "950", "--reserve", "50", "--max-submit", "10",
                        "--callback-mode", "completion", "--max-recovery-attempts", "3"],
                       cwd=str(d), env=job, capture_output=True, text=True, timeout=300)
    assert p.returncode == 0, p.stdout + p.stderr
    assert "23-intel-2023b" not in cache.read_text()
    assert not (d / "materials.db").exists(), p.stdout


def test_a_folder_that_holds_a_database_is_not_touched(tmp_path):
    fake, env = setup(tmp_path)
    work = tmp_path / "work"
    job = _submit(tmp_path, fake, env, work, track=False)
    db = make_db(work / "materials.db")
    # a tracked job of the folder that has left the queue: a sweep of this database would judge it
    make_held(db, work, "Other", status="running", job_id="4999")
    (work / "MgO_opt.out").write_text("dummy\n")
    before = _snapshot(work)
    out = _step(tmp_path, env, work, job)
    after = _snapshot(work)
    assert {k: v for k, v in after.items() if not k.startswith(".queue_locks")} == before, out
    assert "Database Stats" not in out and out.count(UNTRACKED) == 1, out


# --- a tracked job and a workflow job: as before this change (lines and rows pinned from the base's run) ---
FRAME = ["Found queue manager at: <repo>/mace/queue/manager.py"]
TRACKED_STEP = [
    "Error recovery enabled with max 3 attempts per job",
    "Loaded legacy status from <tmp>/work/crystal_job_status.json",
    "Queue locking enabled - lock directory: <tmp>/work/.queue_locks",
    "=== Queue Manager Callback (completion) - <time> ===",
    "Handling failed calculation: <calc> (SLURM state: NOT_IN_QUEUE)",
    "\u26a0\ufe0f  Error type 'unknown_error' is not recoverable for <calc>",
    "\u274c Error recovery failed or not applicable for <calc>",
    "  Manual submission (no workflow plan) - status recorded, no follow-up jobs submitted.",
    "MACE keeps at most 900 of your jobs queued (your SLURM limit could not be read; set [queue] limit or budget in "
    "site.toml).",
    "Database Stats: 1 materials, 1 calculations",
    "=== Callback Complete ===",
]
TRACKED_ROWS = ([["MgO_OPT", "MgO", "OPT", "failed", "5000"]], [["MgO", "C"]])
WORKFLOW_LINES = FRAME + [
    "  workflow root <tmp>/proj (its workflow ID)",
    "Error recovery enabled with max 3 attempts per job",
    "Queue locking enabled - lock directory: "
    "<tmp>/proj/workflow_outputs/workflow_20261128_000000/step_001_OPT/MgO/.queue_locks",
    "=== Queue Manager Callback (completion) - <time> ===",
    "  Scanning for completed calculations...",
    "  Scanning entire workflow directory: <tmp>/proj/workflow_outputs/workflow_20261128_000000",
    "  Triggering workflow progression...",
    "  No new workflow steps needed at this time",
    "MACE keeps at most 900 of your jobs queued (your SLURM limit could not be read; set [queue] limit or budget in "
    "site.toml).",
    "Database Stats: 0 materials, 0 calculations",
    "=== Callback Complete ===",
]


def _dump(name, value):
    if os.environ.get("R267_DUMP"):
        print(f"{name} = {json.dumps(value, indent=1)}")


def test_a_tracked_jobs_step_is_as_before(tmp_path):
    fake, env = setup(tmp_path)
    work = tmp_path / "work"
    job = _submit(tmp_path, fake, env, work, track=True)
    assert "export MACE_DB_PATH=" in (work / "MgO_opt.sh").read_text()
    (work / "MgO_opt.out").write_text("dummy\n")
    lines = _lines(_step(tmp_path, env, work, job), tmp_path)
    _dump("TRACKED", lines)
    assert lines == FRAME + ["Using the database this job was recorded in: <tmp>/work/materials.db"] + TRACKED_STEP
    assert _table(work / "materials.db") == TRACKED_ROWS


def test_an_older_tracked_script_without_the_database_line_is_as_before(tmp_path):
    """A tracked in-place job whose script does not export MACE_DB_PATH (an older script, or one edited by hand):
    its step finds its row in the folder's database."""
    fake, env = setup(tmp_path)
    work = tmp_path / "work"
    job = _submit(tmp_path, fake, env, work, track=True)
    (work / "MgO_opt.out").write_text("dummy\n")
    lines = _lines(_step(tmp_path, env, work, job, exports=False), tmp_path)
    _dump("OLD_SCRIPT", lines)
    assert lines == FRAME + TRACKED_STEP
    assert _table(work / "materials.db") == TRACKED_ROWS


def test_a_workflow_jobs_step_is_as_before(tmp_path):
    fake, env = setup(tmp_path)
    wid = "workflow_20261128_000000"
    (tmp_path / "proj" / "workflow_configs").mkdir(parents=True)
    work = tmp_path / "proj" / "workflow_outputs" / wid / "step_001_OPT" / "MgO"
    job = _submit(tmp_path, fake, env, work)
    (work / "MgO_opt.out").write_text("dummy\n")
    lines = _lines(_step(tmp_path, env, work, job, MACE_WORKFLOW_ID=wid), tmp_path)
    _dump("WORKFLOW", lines)
    assert lines == WORKFLOW_LINES
    assert (work / "materials.db").is_file() and _table(work / "materials.db") == ([], [])
