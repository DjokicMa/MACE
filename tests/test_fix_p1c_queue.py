"""MACE's local queue and every scheduler backend (1.1.7 review fixes): cancel never signals a stranger and a
dead job never holds the queue; ``mace status``, ``mace workflow --status`` and ``mace workflow --cancel`` work
through the site's backend; each job runs with its own submitter's environment and the core limit in force;
``[scheduler.none] keep_days``; the queue, scheduler and site texts name the backend in use; a QE row with no
accounting record is classified from its output.

Every child opts in to the local queue as ``tests/test_scheduler_local.py`` does (its ``_env``: a queue folder in
``tmp_path``, the workstation host name ``ws1.example.org``, ``MACE_SLURM_CONF_PATHS`` naming a missing file, an
isolated site file, no scheduler tool on PATH) or puts the fake SLURM of ``tests/fake_slurm.py`` first on PATH;
no runner or job outlives its test (``queues``), and a stranger process is stopped by its exact pid.

V2 sources: ``/proc/<pid>/stat`` field 22 is the process start time (proc(5)); the sweep's words "ended while no
runner watched it (exit code unknown)" (``scheduler/local.py``'s runner, at the base ``50ac057f4``); the SLURM
texts of the base (``job_array.py:944``, ``gui/static/js/docs/jobs.js:127``, ``:140``, ``workflow/commands.py``'s
"scancel:" summary); prelude.sh's CALLBACK line; ``tests/data/qe/F03_diamond_pbe_scf/F03_diamond_pbe_scf.pwo``
(344 lines, "JOB DONE." at line 339); core counts by hand arithmetic in comments.
"""
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import time
import types
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from fake_slurm import FakeSlurm
from test_scheduler_local import (GRAPHENE, SUITE_DIAMOND, _cores, _deck_dir, _env, _idle, _jobs, _local, _mace,
                                  _none, _queue, _rows, _sched, _script, _stub, _system_bin, _wait,  # noqa: F401
                                  queues)  # noqa: F401  (_system_bin and queues are fixtures)

STALE = "ended while no runner watched it (exit code unknown)"      # the runner's sweep note at the base


def _queue_file(env):
    return Path(env["MACE_LOCAL_QUEUE_DIR"]) / "queue.json"


def _write_queue(env, jobs, next_id=None):
    """A queue file as a runner that stopped (a reboot, a killed runner) left it: no runner, these entries."""
    d = Path(env["MACE_LOCAL_QUEUE_DIR"])
    d.mkdir(parents=True, exist_ok=True)
    nid = next_id or 1 + max([int(str(e["id"]).split("_")[0]) for e in jobs] or [0])
    _queue_file(env).write_text(json.dumps({"version": 1, "next_id": nid, "runner": None, "jobs": jobs}))


def _entry(jid, state, cwd, **kw):
    e = {"id": str(jid), "name": f"job{jid}", "script": str(Path(cwd) / f"job{jid}.sh"), "cwd": str(cwd),
         "cores_asked": 1, "cores": 1 if state == "RUNNING" else None, "state": state, "reason": "",
         "submitted": datetime.now().isoformat(timespec="milliseconds"), "started": None, "ended": None,
         "rc": None, "pid": None, "array_job": "", "array_task": "", "throttle": None,
         "out": str(Path(cwd) / f"job{jid}-{jid}.o"), "err": "", "note": "", "host": "ws1.example.org"}
    if state == "RUNNING":
        e["started"] = datetime.now().isoformat(timespec="milliseconds")
    e.update(kw)
    return e


@pytest.fixture
def stranger():
    """An unrelated process (not a process-group leader, not a job): stopped by its exact pid at the end."""
    procs = []

    def start():
        p = subprocess.Popen(["sleep", "60"], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                             stderr=subprocess.DEVNULL)
        procs.append(p)
        return p
    yield start
    for p in procs:
        if p.poll() is None:
            p.terminate()
        p.wait(timeout=30)


def _proc_start(pid):
    """/proc/<pid>/stat field 22, the start time (proc(5)); None where /proc has none."""
    try:
        return Path(f"/proc/{int(pid)}/stat").read_text().rsplit(")", 1)[1].split()[19]
    except (OSError, IndexError):
        return None


# ------------------------------------------------------------------ 1. cancel and the dead-job sweep (F1-52)
def test_cancel_never_signals_a_process_that_is_not_the_job(tmp_path, queues, stranger):
    env = _env(tmp_path)
    queues(env["MACE_LOCAL_QUEUE_DIR"])
    w = tmp_path / "w"
    w.mkdir()
    for start in (None, "1"):                 # an entry written without a start time, and one whose pid was reused
        other = stranger()
        assert other.pid != os.getpgid(other.pid)            # not a group leader: killpg on its pid fails
        _write_queue(env, [_entry(1, "RUNNING", w, pid=other.pid, **({"pid_start": start} if start else {}))])
        rc, out, err = _local().cancel(["1"], env)
        time.sleep(0.5)
        # the base (REV-P1-B M2's probe): "Canceled 1" and the stranger died with SIGTERM (returncode -15)
        assert other.poll() is None, (start, other.returncode)
        assert (rc, out, err) == (0, "Canceled 1\n", "")
        e = _jobs(env)["1"]
        assert e["state"] == "CANCELLED" and e["ended"]


def test_a_job_that_execs_another_program_is_still_canceled(tmp_path, queues):
    env = _env(tmp_path)
    queues(env["MACE_LOCAL_QUEUE_DIR"])
    w = tmp_path / "w"
    w.mkdir()
    _script(w / "ex.sh", "exec sleep 60")
    jid = _none().submit(["sbatch", "ex.sh"], str(w), env=env).job_id
    q = _wait(env, lambda q: any(e["id"] == jid and e["state"] == "RUNNING" and e.get("pid") for e in q["jobs"]), 30)
    e = next(x for x in q["jobs"] if x["id"] == jid)
    pid = int(e["pid"])
    # the start time recorded at launch is the process's own (it keeps it through exec)
    want = _proc_start(pid)
    if want is not None:
        assert str(e.get("pid_start")) == want, e
    _wait(env, lambda q: "sleep" in Path(f"/proc/{pid}/cmdline").read_bytes().decode(errors="replace")
          if Path(f"/proc/{pid}").exists() else True, 15, "the exec")
    assert _local().cancel([jid], env)[0] == 0
    q = _idle(env, 40)
    assert _jobs(env)[jid]["state"] == "CANCELLED"
    assert not Path(f"/proc/{pid}").exists() or "Z" in Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1][:3]


def test_a_pending_job_canceled_before_it_starts_leaves_no_environment_file(tmp_path, queues):
    env = _env(tmp_path)
    queues(env["MACE_LOCAL_QUEUE_DIR"])
    w = tmp_path / "w"
    w.mkdir()
    _script(w / "held.sh", "echo never")
    jid = _none().submit(["sbatch", "--hold", "held.sh"], str(w), env=env).job_id
    f = Path(env["MACE_LOCAL_QUEUE_DIR"]) / "run" / f"{jid}.env"
    assert f.is_file() and (f.stat().st_mode & 0o777) == 0o600
    assert json.loads(f.read_text())["HOME"] == env["HOME"]
    _local().cancel([jid], env)
    assert not f.exists()
    assert _jobs(env)[jid]["state"] == "CANCELLED"


def test_a_dead_running_entry_no_longer_holds_the_queue(tmp_path, queues, stranger):
    """A RUNNING entry left by a runner that stopped, whose pid now names another process: listed as FAILED with
    the sweep's words, never signaled, and the next job starts (base: it stayed RUNNING and held the 1 core)."""
    env = _env(tmp_path, site_text="[scheduler.none]\ncores = 1\n")
    queues(env["MACE_LOCAL_QUEUE_DIR"])
    w = tmp_path / "w"
    w.mkdir()
    other = stranger()
    _write_queue(env, [_entry(1, "RUNNING", w, pid=other.pid, pid_start="1")])
    rows = _local().list_rows(env)
    assert [(r["id"], r["state"], r["reason"]) for r in rows] == [("1", "FAILED", STALE)]
    assert _local().state("1", env) == "FAILED"
    p = subprocess.run([sys.executable, str(Path(_local().__file__)), "state", "1"], env=env, cwd=str(w),
                       capture_output=True, text=True, timeout=60)
    assert p.stdout == "FAILED\n", p.stdout + p.stderr
    _script(w / "next.sh", "echo next")
    jid = _none().submit(["sbatch", "next.sh"], str(w), env=env).job_id
    q = _wait(env, lambda q: any(e["id"] == jid and e["state"] == "COMPLETED" for e in q["jobs"]), 30,
              "the job queued behind the dead entry")
    old = next(e for e in q["jobs"] if e["id"] == "1")
    assert old["state"] == "FAILED" and STALE in old["note"]
    assert other.poll() is None
    _idle(env)


# ------------------------------------------------------------------ 2. status through the backend (F1-53)
def _running_job(env, w, name="long"):
    _script(w / f"{name}.sh", "trap 'exit 143' TERM\nsleep 60 & wait")
    jid = _none().submit(["sbatch", f"{name}.sh"], str(w), env=env).job_id
    _wait(env, lambda q: any(e["id"] == jid and e["state"] == "RUNNING" for e in q["jobs"]), 30)
    return jid


def _tracked_row(db, job_id, status="submitted", work_dir=None):
    from mace.database.materials import MaterialDatabase
    m = MaterialDatabase(str(db))
    cid = m.create_calculation("mat1", "SP", input_file=str(Path(work_dir or db.parent) / "mat1_sp.d12"),
                               work_dir=str(work_dir or db.parent))
    m.update_calculation_status(cid, status, slurm_job_id=str(job_id))
    return cid


def _status_line(text, job_id):
    for line in text.splitlines():
        parts = line.split()
        if len(parts) >= 4 and parts[2] == str(job_id) and parts[1] == "SP":
            return parts[3]
    return None


def test_mace_status_lists_a_local_job_from_the_queue(tmp_path, queues):
    env = _env(tmp_path)
    queues(env["MACE_LOCAL_QUEUE_DIR"])
    w = tmp_path / "w"
    w.mkdir()
    jid = _running_job(env, w)
    _tracked_row(w / "materials.db", jid)
    p = _mace(env, "status", cwd=w)
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    # base: "SUBMITTED" (the database's word: the queue was read only where sinfo or squeue is on PATH)
    assert _status_line(p.stdout, jid) == "RUNNING", p.stdout[-3000:]
    _local().cancel([jid], env)
    _idle(env)


def test_mace_status_under_slurm_reads_squeue_as_before(tmp_path):
    fake = FakeSlurm(tmp_path / "fs")
    env = _env(tmp_path, front=(fake.bindir,))
    env.update({k: fake.env[k] for k in ("FAKE_SLURM_STATE", "FAKE_SLURM_LOG", "FAKE_SLURM_HOOK_LOG")})
    w = tmp_path / "w"
    w.mkdir()
    fake.add_record(id="7600", name="mat1_sp", state="RUNNING", user="tester", workdir=str(w))
    _tracked_row(w / "materials.db", "7600")
    p = _mace(env, "status", cwd=w)
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    assert _status_line(p.stdout, "7600") == "RUNNING", p.stdout[-3000:]
    assert [c["argv"][:2] for c in fake.calls("squeue")][:1] == [["squeue", "-h"]]
    assert not (tmp_path / "q").exists()                 # auto took SLURM: the local queue was never made


def _sleeping_workflow(tmp_path, tag):
    """A one-material OPT -> SP plan whose OPT job runs (a stand-in mpirun that waits) until canceled."""
    t = tmp_path / tag
    t.mkdir()
    stubs = t / "stubs"
    _stub(stubs, "mpirun", "trap 'exit 143' TERM\nsleep 60 & wait")
    env = _env(t, site_text="[scheduler.none]\ncores = 1\n", front=(stubs,))
    env.update(EBROOTCRYSTAL=str(t / "cry"))
    (t / "in").mkdir()
    (t / "in" / "diamond_opt.d12").write_bytes((SUITE_DIAMOND / "OPT" / "diamond_opt.d12").read_bytes())
    (t / "spec.json").write_text(json.dumps({"version": 1, "inputs": {"type": "d12", "files": ["in/diamond_opt.d12"]},
                                             "template": "opt_sp"}))
    r1 = _mace(env, "workflow", "--spec", "spec.json", "--write-plan", "--json", cwd=t)
    assert r1.returncode == 0, r1.stdout[-2000:] + r1.stderr[-2000:]
    doc = json.loads(r1.stdout)
    r2 = _mace(env, *[str(a) for a in doc["launch"][1:]], cwd=t, stdin="y\n" * 20)
    assert r2.returncode == 0, r2.stdout[-3000:] + r2.stderr[-3000:]
    q = _wait(env, lambda q: any(e["state"] == "RUNNING" for e in q["jobs"]), 60, "the OPT job")
    jid = next(e["id"] for e in q["jobs"] if e["state"] == "RUNNING")
    return t, env, doc["workflow_id"], jid


def _control_state(folder, wid):
    from mace.workflow import control
    return control.state_of(control.read_control(folder, wid))


def test_workflow_status_and_cancel_under_the_local_queue(tmp_path, queues):
    t, env, wid, jid = _sleeping_workflow(tmp_path, "wf")
    queues(env["MACE_LOCAL_QUEUE_DIR"])
    t = t / "in"                                          # a d12 spec's plan is written beside its decks
    st = _mace(env, "workflow", "--status", wid, "--json", cwd=t)
    assert st.returncode == 0, st.stdout[-3000:] + st.stderr[-3000:]
    nodes = [n for m in json.loads(st.stdout)["materials"] for n in m["nodes"] if n.get("job_id") == jid]
    # base: squeue_state None and the database's word (the queue was not read without sinfo or squeue)
    assert nodes and nodes[0]["squeue_state"] == "RUNNING" and nodes[0]["state"] == "running", st.stdout[-3000:]
    c = _mace(env, "workflow", "--cancel", wid, "--yes", "--json", cwd=t)
    # base (REV-P1-B O1's probe): FileNotFoundError for scancel after the workflow was marked canceled
    assert c.returncode == 0, c.stdout[-3000:] + c.stderr[-3000:]
    r = json.loads(c.stdout)
    assert r["ok"] is True and r["state"] == "canceled" and r["canceled"] == [jid] and r["refused"] == [], r
    assert _control_state(t, wid) == "canceled"
    _idle(env, 40)
    assert _jobs(env)[jid]["state"] == "CANCELLED"
    text = _mace(env, "workflow", "--status", wid, cwd=t).stdout
    assert "scancel" not in text and "squeue" not in text


def test_workflow_cancel_refuses_before_any_change_when_the_backend_cannot_cancel(tmp_path):
    """SLURM's listing tools are here, its scancel is not: refused before the control file changes (base: the
    workflow was marked canceled, then FileNotFoundError, so its jobs kept running)."""
    fake = FakeSlurm(tmp_path / "fs")
    part = tmp_path / "partial"
    part.mkdir()
    for tool in ("sbatch", "squeue", "scontrol", "sacct", "sinfo"):
        os.symlink(fake.bindir / tool, part / tool)
    env = _env(tmp_path, front=(part,))
    env.update({k: fake.env[k] for k in ("FAKE_SLURM_STATE", "FAKE_SLURM_LOG", "FAKE_SLURM_HOOK_LOG")})
    t = tmp_path / "wf"
    (t / "in").mkdir(parents=True)
    (t / "in" / "diamond_opt.d12").write_bytes((SUITE_DIAMOND / "OPT" / "diamond_opt.d12").read_bytes())
    (t / "spec.json").write_text(json.dumps({"version": 1, "inputs": {"type": "d12", "files": ["in/diamond_opt.d12"]},
                                             "template": "opt_sp"}))
    r1 = _mace(env, "workflow", "--spec", "spec.json", "--write-plan", "--json", cwd=t)
    assert r1.returncode == 0, r1.stdout[-2000:] + r1.stderr[-2000:]
    doc = json.loads(r1.stdout)
    r2 = _mace(env, *[str(a) for a in doc["launch"][1:]], cwd=t, stdin="y\n" * 20)
    assert r2.returncode == 0, r2.stdout[-3000:] + r2.stderr[-3000:]
    wid = doc["workflow_id"]
    t = t / "in"                                          # a d12 spec's plan is written beside its decks
    jobs = [r["id"] for r in fake.records()]
    assert jobs, fake.load()
    for j in jobs:
        fake.set_record(j, state="RUNNING", user="tester")
    before = _control_state(t, wid)
    c = _mace(env, "workflow", "--cancel", wid, "--yes", "--json", cwd=t)
    r = json.loads(c.stdout)
    assert c.returncode != 0 and r["ok"] is False and r["canceled"] == [], c.stdout + c.stderr
    assert "SLURM's scancel not found on PATH" in r["error"] and r["state"] == before, r
    assert _control_state(t, wid) == before
    assert "Traceback" not in c.stderr


# ------------------------------------------------------------------ 4. each job's own environment, the limit now
def test_each_job_runs_with_its_own_submitters_environment(tmp_path, queues):
    env = _env(tmp_path, site_text="[scheduler.none]\ncores = 1\n")
    queues(env["MACE_LOCAL_QUEUE_DIR"])
    w = tmp_path / "w"
    w.mkdir()
    _script(w / "first.sh", 'echo "probe=${MACE_PROBE_VALUE:-unset}"\nsleep 2')
    _script(w / "second.sh", 'echo "probe=${MACE_PROBE_VALUE:-unset}"\necho "home=${MACE_HOME:-unset}"')
    a = _none().submit(["sbatch", "first.sh"], str(w), env=env).job_id
    b = _none().submit(["sbatch", "second.sh"], str(w), env=dict(env, MACE_PROBE_VALUE="second")).job_id
    q = _idle(env, 60)
    by = {e["id"]: e for e in q["jobs"]}
    # base: the second job ran with the first submitter's environment (the runner's): probe=unset
    assert Path(by[a]["out"]).read_text().splitlines()[0] == "probe=unset"
    second = Path(by[b]["out"]).read_text().splitlines()
    assert second[0] == "probe=second"
    # its own environment still runs this install's MACE (the runner's pin), whatever the submitter's shell had
    from mace.utils.install_home import INSTALL_ROOT
    assert "MACE_HOME" not in env and second[1] == f"home={INSTALL_ROOT}"
    assert not list((Path(env["MACE_LOCAL_QUEUE_DIR"]) / "run").glob("*.env"))     # removed as each job ended


def test_a_changed_core_limit_applies_while_the_runner_lives(tmp_path, queues):
    if _cores() < 3:
        pytest.skip("needs 3 cores: a limit of 2 is min(2, cores - 1)")
    env = _env(tmp_path, site_text="[scheduler.none]\ncores = 1\n")
    queues(env["MACE_LOCAL_QUEUE_DIR"])
    w = tmp_path / "w"
    w.mkdir()
    _script(w / "a.sh", "sleep 4")
    _script(w / "b.sh", "sleep 1")
    a = _none().submit(["sbatch", "a.sh"], str(w), env=env).job_id
    _wait(env, lambda q: any(e["id"] == a and e["state"] == "RUNNING" for e in q["jobs"]), 30)
    s = _mace(env, "site", "set", "scheduler.none.cores", "2", cwd=w)
    assert s.returncode == 0, s.stdout + s.stderr
    b = _none().submit(["sbatch", "b.sh"], str(w), env=env).job_id
    q = _idle(env, 60)
    by = {e["id"]: e for e in q["jobs"]}
    # with the new limit 2 the second job starts while the first runs (base: limit 1 read once, so b waited)
    assert datetime.fromisoformat(by[b]["started"]) < datetime.fromisoformat(by[a]["ended"]), by


# ------------------------------------------------------------------ 5. the submit line, keep_days, mace site
def test_the_submit_line_names_the_local_queue_and_its_limit(tmp_path, queues):
    env = _env(tmp_path, site_text="[scheduler.none]\ncores = 1\n")
    queues(env["MACE_LOCAL_QUEUE_DIR"])
    d = _deck_dir(tmp_path, "w")
    p = _mace(env, "submit", GRAPHENE.name, cwd=d)
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    lines = p.stdout.splitlines()
    i = lines.index("  ✓ Submitted successfully (job 1)")
    asked = int(_jobs(env)["1"]["cores_asked"])      # the script's #SBATCH --ntasks x --cpus-per-task
    want = "  Queued on this machine (MACE's local queue, at most 1 core at once)"
    if asked > 1:
        want += f"; it asked for {asked} cores and runs on 1"
    assert lines[i + 1] == want, lines[i:i + 3]
    _idle(env)


def test_the_submit_line_under_slurm_is_the_bases(tmp_path):
    fake = FakeSlurm(tmp_path / "fs")
    env = _env(tmp_path, front=(fake.bindir,))
    env.update({k: fake.env[k] for k in ("FAKE_SLURM_STATE", "FAKE_SLURM_LOG", "FAKE_SLURM_HOOK_LOG")})
    p = _mace(env, "submit", GRAPHENE.name, cwd=_deck_dir(tmp_path, "w"))
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    assert "  ✓ Submitted successfully (job 5000)" in p.stdout.splitlines()       # fake_slurm next_id 5000
    assert "Queued on this machine" not in p.stdout


def test_keep_days_sets_how_long_finished_entries_stay(tmp_path, queues):
    env = _env(tmp_path, site_text="[scheduler.none]\nkeep_days = 2\n")
    queues(env["MACE_LOCAL_QUEUE_DIR"])
    w = tmp_path / "w"
    w.mkdir()
    old = (datetime.now() - timedelta(days=3)).isoformat()
    _write_queue(env, [_entry(901, "COMPLETED", w, ended=old), _entry(902, "COMPLETED", w,
                                                                    ended=(datetime.now() - timedelta(days=1)).isoformat())])
    _script(w / "quick.sh", "echo ok")
    _none().submit(["sbatch", "--hold", "quick.sh"], str(w), env=env)
    ids = set(_jobs(env))
    # 3 days > keep_days 2: pruned (base: the unknown key was ignored and the 7-day rule kept it); 1 day kept
    assert "901" not in ids and "902" in ids
    from mace.submission import site
    s = site.load(env)
    assert s.scheduler_none_keep_days == 2 and not [w_ for w_ in s.warnings if "keep_days" in w_]
    for bad in ("0", "-1", '"week"', "true"):
        (tmp_path / "site.toml").write_text(f"[scheduler.none]\nkeep_days = {bad}\n")
        with pytest.raises(site.SiteConfigError, match=r"\[scheduler.none\] keep_days"):
            site.load(env)
    (tmp_path / "site.toml").write_text("")
    r = _mace(env, "site", "set", "scheduler.none.keep_days", "3", cwd=w)
    assert r.returncode == 0, r.stdout + r.stderr
    assert site.load(env).scheduler_none_keep_days == 3
    assert "keep_days" in site.INIT_TEXT


def test_mace_site_lists_every_settings_table(tmp_path):
    from mace.submission import site
    env = _env(tmp_path, site_text='[scheduler]\nbackend = "none"\n[scheduler.none]\ncores = 1\n')
    j = _mace(env, "site", "--json", cwd=tmp_path)
    assert j.returncode == 0, j.stdout[-2000:] + j.stderr[-2000:]
    d = json.loads(j.stdout)
    tables = {t["table"]: {k["key"]: k for k in t["keys"]} for t in d["tables"]}
    # every KNOWN section, in its order, then the codes' own, and the [scheduler.none] sub-table (no key listed by
    # name in the code)
    assert [t["table"] for t in d["tables"] if "." not in t["table"]] == list(site.KNOWN) + [
        s for s in site.code_site_tables() if s not in site.KNOWN]
    assert "scheduler.none" in tables
    assert set(tables["scheduler"]) == set(site.KNOWN["scheduler"]) - {"none"}
    assert tables["scheduler"]["backend"]["value"] == "none" and tables["scheduler"]["backend"]["source"] == "site.toml"
    assert tables["scheduler.none"]["cores"]["value"] == 1 and tables["scheduler.none"]["keep_days"]["set"] is False
    t = _mace(env, "site", cwd=tmp_path)
    assert t.returncode == 0, t.stdout[-2000:] + t.stderr[-2000:]
    lines = t.stdout.splitlines()

    def entry(name):
        """A table's lines: its heading line and the continuation lines under its text column."""
        i = next(n for n, l in enumerate(lines) if l.strip().startswith(f"[{name}]"))
        col = lines[i].index("]", lines[i].index("[")) + 1
        col += len(lines[i][col:]) - len(lines[i][col:].lstrip())
        out = [lines[i]]
        for l in lines[i + 1:]:
            if not l.startswith(" " * col) or not l.strip():
                break
            out.append(l)
        return "\n".join(out)
    assert 'backend = "none"' in entry("scheduler"), t.stdout[-3000:]
    none = entry("scheduler.none")
    assert "cores = 1" in none and "built-in: keep_days" in none, t.stdout[-3000:]
    assert max(len(l) for l in t.stdout[t.stdout.index("Settings by table"):].splitlines()[1:] if "site.toml" not in l) <= 84
    # only the tables a settings file sets a key in, then the line that names the file with every key
    start = next(n for n, l in enumerate(lines) if l.startswith("  Settings by table"))
    end = lines.index("    mace site --init writes a file with every key.", start)
    shown = [l.split()[0] for l in lines[start + 1:end] if l.startswith("    [")]
    assert shown == ["[scheduler]", "[scheduler.none]"], lines[start:end + 1]


# ------------------------------------------------------------------ 6. the texts name the backend's own command
class _Group:
    def __init__(self):
        self.ntasks = 1


def _prepared(tmp_path):
    from mace.submission import job_array
    p = types.SimpleNamespace(array_job_id="7", tag="t", array_dir=tmp_path, members=[types.SimpleNamespace(job="a")],
                              group=_Group())
    p.task_id = lambda i: f"7_{i}"
    return job_array, [p]


def test_array_summary_names_the_backends_command(tmp_path, monkeypatch):
    job_array, prepared = _prepared(tmp_path)
    monkeypatch.setattr(job_array, "describe_request", lambda g: "1 core")
    for name, want in (("slurm", "  Cancel one task with scancel <array>_<task>; scancel <array> cancels every task."),
                       ("none", "  Cancel one task (<array>_<task>) or every task (<array>) in the GUI's Jobs panel; "
                                "mace status lists them.")):
        monkeypatch.setattr(job_array, "_backend", lambda name=name: (_sched().get(name), None))
        said = []
        job_array.summarize(prepared, [], None, say=said.append)
        assert said[-1] == want, said        # slurm: the base's line (job_array.py:944) byte for byte


def test_held_array_hints_never_print_the_queues_internal_command(tmp_path, monkeypatch, capsys):
    from mace.submission import job_array
    for k, v in _env(tmp_path).items():
        monkeypatch.setenv(k, v)
    removed = job_array._abort_held_other(["99"], _none())
    out = capsys.readouterr().out
    assert removed == []
    assert "local.py" not in out and sys.executable not in out, out
    assert out == ("  Could not confirm that job array 99 is still held; it was left as it is. Check it with mace "
                   "status or the GUI's Jobs panel (canceling 99 there removes all of it)\n")


def test_jobs_view_names_the_backends_commands(tmp_path, monkeypatch):
    from mace.gui import childenv, jobs
    root = tmp_path / "root"
    root.mkdir()
    env = _env(tmp_path)
    for k in list(os.environ):
        if k.startswith("SLURM_"):
            monkeypatch.delenv(k, raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setattr(childenv, "LOGIN_ENV", None, raising=False)
    v = jobs.queue_budget_view(root, [], "folder")
    # the local queue: no command to show (its argv is internal) and no SLURM submit budget
    assert v["backend"] == "none" and v["commands"] == {"cancel": None, "release": None} and v["budget"] is None, v
    fake = FakeSlurm(tmp_path / "fs")
    monkeypatch.setenv("PATH", os.pathsep.join([str(fake.bindir), env["PATH"]]))
    for k in ("FAKE_SLURM_STATE", "FAKE_SLURM_LOG", "FAKE_SLURM_HOOK_LOG"):
        monkeypatch.setenv(k, fake.env[k])
    v = jobs.queue_budget_view(root, [], "folder")
    assert v["backend"] == "slurm" and v["commands"] == {"cancel": "scancel", "release": "scontrol release"}, v
    assert v["budget"] is not None
    src = (Path(jobs.__file__).parent / "static" / "js" / "docs" / "jobs.js").read_text()
    assert "This runs: scancel" not in src and "This runs: scontrol release" not in src


# ------------------------------------------------------------------ 7. a QE row with no accounting record (F1-61)
@pytest.mark.parametrize("state", ["", None])
def test_a_qe_row_without_an_accounting_record_is_classified_from_its_output(tmp_path, state):
    from test_queue_callback_codes import F03, fresh, row_of, submitted_qe, manager
    work, inp, db, calc_id = submitted_qe(tmp_path)
    m = manager(db, work)
    m.db.update_calculation_status(calc_id, "running")
    half = F03.read_text().splitlines(keepends=True)[:172]          # the first half: no "JOB DONE." (line 339)
    out = fresh(work / "job.pwo", text="".join(half))
    assert "JOB DONE" not in out.read_text()
    m.check_completed_or_failed_job(m.db.get_calculation(calc_id), slurm_state=state)
    row = row_of(db, calc_id)
    # base (VERIFY-FABLE-CODE-2 §2's probe): "no verdict from job.pwo yet; left as it is" -> running
    assert row["status"] == "failed" and row["error_message"], row


# ------------------------------------------------------------------ 8. each job's own scheduler
def _slurm_workflow(tmp_path, tag):
    """An OPT -> SP plan launched under the fake SLURM: its OPT job is a SLURM record the fake lists RUNNING."""
    t = tmp_path / tag
    fake = FakeSlurm(t / "fs")
    env = _env(t, front=(fake.bindir,))
    env.update({k: fake.env[k] for k in ("FAKE_SLURM_STATE", "FAKE_SLURM_LOG", "FAKE_SLURM_HOOK_LOG")})
    (t / "in").mkdir(parents=True)
    (t / "in" / "diamond_opt.d12").write_bytes((SUITE_DIAMOND / "OPT" / "diamond_opt.d12").read_bytes())
    (t / "spec.json").write_text(json.dumps({"version": 1, "inputs": {"type": "d12", "files": ["in/diamond_opt.d12"]},
                                             "template": "opt_sp"}))
    r1 = _mace(env, "workflow", "--spec", "spec.json", "--write-plan", "--json", cwd=t)
    assert r1.returncode == 0, r1.stdout[-2000:] + r1.stderr[-2000:]
    doc = json.loads(r1.stdout)
    r2 = _mace(env, *[str(a) for a in doc["launch"][1:]], cwd=t, stdin="y\n" * 20)
    assert r2.returncode == 0, r2.stdout[-3000:] + r2.stderr[-3000:]
    for r in fake.records():
        fake.set_record(r["id"], state="RUNNING", user="tester")
    return t, env, fake, doc["workflow_id"], [r["id"] for r in fake.records()]


def test_a_slurm_workflow_canceled_where_the_local_queue_is_in_use_is_refused(tmp_path, queues):
    """Its jobs were submitted to SLURM; on a machine where auto now takes the local queue (no SLURM tools), the
    local queue's record holds none of them, so they are SLURM's and SLURM cannot be asked: refused before anything
    changes (base: read as "not in queue" and the workflow marked canceled, its SLURM jobs left running)."""
    t, env, fake, wid, ids = _slurm_workflow(tmp_path, "wf")
    assert ids
    here = _env(t)                                            # the same folders, no SLURM tool: auto takes none
    queues(here["MACE_LOCAL_QUEUE_DIR"])
    before = _control_state(t / "in", wid)
    c = _mace(here, "workflow", "--cancel", wid, "--yes", "--json", cwd=t / "in")
    r = json.loads(c.stdout)
    assert c.returncode != 0 and r["ok"] is False and r["canceled"] == [], c.stdout + c.stderr
    assert "SLURM" in r["error"] and sorted(r["unverified"]) == sorted(ids) and r["state"] == before, r
    assert _control_state(t / "in", wid) == before
    assert fake.calls("scancel") == []
    # where SLURM can be asked again, the same command cancels them through SLURM
    ok = json.loads(_mace(env, "workflow", "--cancel", wid, "--yes", "--json", cwd=t / "in").stdout)
    assert ok["state"] == "canceled" and sorted(ok["canceled"]) == sorted(ids), ok


def test_a_local_queue_job_is_canceled_where_slurm_is_in_use(tmp_path, queues):
    """The reverse: a job the local queue holds (its record: that id, in that job's folder) is canceled through the
    local queue when auto now takes SLURM (base: SLURM does not list it, so it was "not in queue" and kept running)."""
    t, env, wid, jid = _sleeping_workflow(tmp_path, "wf")
    queues(env["MACE_LOCAL_QUEUE_DIR"])
    fake = FakeSlurm(t / "fs")
    slurm = dict(env, PATH=os.pathsep.join([str(fake.bindir), env["PATH"]]),
                 **{k: fake.env[k] for k in ("FAKE_SLURM_STATE", "FAKE_SLURM_LOG", "FAKE_SLURM_HOOK_LOG")})
    c = _mace(slurm, "workflow", "--cancel", wid, "--yes", "--json", cwd=t / "in")
    r = json.loads(c.stdout)
    assert c.returncode == 0 and r["canceled"] == [jid] and r["not_in_queue"] == [], c.stdout + c.stderr
    _idle(env, 40)
    assert _jobs(env)[jid]["state"] == "CANCELLED"
    assert fake.calls("scancel") == []


def test_the_closing_submit_line_names_the_command_that_lists_the_queue(tmp_path, queues):
    env = _env(tmp_path, site_text="[scheduler.none]\ncores = 1\n")
    queues(env["MACE_LOCAL_QUEUE_DIR"])
    p = _mace(env, "submit", GRAPHENE.name, cwd=_deck_dir(tmp_path, "w"))
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    # base: "Use 'mace monitor' ...", which reads squeue only; mace status lists the local queue
    assert "Submission complete. Use 'mace status' to track job status." in p.stdout.splitlines(), p.stdout[-2000:]
    assert "mace monitor" not in p.stdout
    _idle(env)


def test_the_submit_help_names_the_scheduler_in_use(tmp_path):
    # the base's two lines (mace_cli's submit help); under SLURM they stay byte for byte
    base = ("With --array, each task is shown as <array id>_<task> (e.g. 12345678_7):\n"
            "scancel 12345678_7 cancels that task, scancel 12345678 cancels every task.\n")
    fake = FakeSlurm(tmp_path / "fs")
    (tmp_path / "s").mkdir()
    on_slurm = _env(tmp_path / "s", front=(fake.bindir,))
    assert base in _mace(on_slurm, "submit", "--help", cwd=tmp_path).stdout
    (tmp_path / "n").mkdir()
    text = _mace(_env(tmp_path / "n"), "submit", "--help", cwd=tmp_path).stdout
    assert base not in text and "scancel" not in text, text[-2000:]
    assert "GUI's Jobs panel" in text


def test_the_array_refusal_names_the_scheduler_in_use(tmp_path, monkeypatch):
    from mace.database.materials import MaterialDatabase
    from mace.queue import slurm_ids
    db = MaterialDatabase(str(tmp_path / "materials.db"))
    cid = db.create_calculation("m", "SP")
    db.update_calculation_status(cid, "submitted", slurm_job_id="7_0")
    for k, v in _env(tmp_path).items():
        monkeypatch.setenv(k, v)
    # the local queue in use: no SLURM command named (base: "scancel 7 would cancel every task")
    assert slurm_ids.scancel_refusal("7", db=db) == ("7 is the id of job array 7 (task 7_0 is recorded): canceling 7 "
                                                     "would cancel every task; cancel 7_0 instead")
    fake = FakeSlurm(tmp_path / "fs")
    monkeypatch.setenv("PATH", os.pathsep.join([str(fake.bindir), os.environ["PATH"]]))
    assert slurm_ids.scancel_refusal("7", db=db) == ("7 is the id of job array 7 (task 7_0 is recorded): scancel 7 "
                                                     "would cancel every task; cancel 7_0 instead")   # the base's words


# ------------------------------------------------------------------ 9. review fixes (REV-FIX-P1-BC)
def _queue_edit(env, edit):
    qf = _queue_file(env)
    q = json.loads(qf.read_text())
    edit(q)
    qf.write_text(json.dumps(q))


def _stop_exactly(pid, group=False):
    """A test's own runner or job, stopped by its exact pid (a reboot's effect)."""
    import signal
    if not pid:
        return
    try:
        (os.killpg if group else os.kill)(int(pid), signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass


def test_a_local_job_pruned_after_keep_days_still_resolves_to_the_local_queue(tmp_path, queues):
    """Major 1: a local job left by a reboot, its entry pruned after keep_days: the queue keeps a compact record (id,
    folder), so the cancel reads it as the local queue's ended job (not in queue) and cancels the workflow (at
    d28926b44: refused for ever as "submitted to SLURM")."""
    t, env, wid, jid = _sleeping_workflow(tmp_path, "wf")
    queues(env["MACE_LOCAL_QUEUE_DIR"])
    q = _queue(env)
    e = next(x for x in q["jobs"] if x["id"] == jid)
    _stop_exactly((q.get("runner") or {}).get("pid"))
    _stop_exactly(e["pid"], group=True)                 # the job's own process group (start_new_session)
    old = (datetime.now() - timedelta(days=30)).isoformat()

    def ended(q):
        q["runner"] = None
        for x in q["jobs"]:
            if x["id"] == jid:
                x.update(state="FAILED", ended=old)
    _queue_edit(env, ended)
    w = tmp_path / "other"
    w.mkdir()
    _script(w / "held.sh", "echo never")
    _none().submit(["sbatch", "--hold", "held.sh"], str(w), env=env)     # its submit prunes the 30-day-old entry
    assert jid not in _jobs(env) and _queue(env)["pruned"][jid] == e["cwd"]
    c = _mace(env, "workflow", "--cancel", wid, "--yes", "--json", cwd=t / "in")
    r = json.loads(c.stdout)
    assert c.returncode == 0 and r["state"] == "canceled" and r["not_in_queue"] == [jid], c.stdout + c.stderr
    assert _control_state(t / "in", wid) == "canceled"


def test_an_id_the_local_queue_holds_in_another_folder_is_never_canceled_for_a_slurm_job(tmp_path, queues, stranger):
    """Major 2: the workflow's job 5000 is SLURM's; the local queue holds a live 5000 in another folder (a stranger
    process). The folder decides, not the id alone: the stranger lives, the entry stays RUNNING, and the SLURM job
    (SLURM cannot be asked here) is refused before anything changes (at d28926b44: "canceled: [5000]", the stranger
    killed by SIGTERM, the SLURM job left running)."""
    t, env, fake, wid, ids = _slurm_workflow(tmp_path, "wf")
    here = _env(t)
    queues(here["MACE_LOCAL_QUEUE_DIR"])
    other = stranger()
    u = t / "unrelated"
    u.mkdir()
    _write_queue(here, [_entry(ids[0], "RUNNING", u, pid=other.pid, pid_start=_proc_start(other.pid))])
    before = _control_state(t / "in", wid)
    c = _mace(here, "workflow", "--cancel", wid, "--yes", "--json", cwd=t / "in")
    r = json.loads(c.stdout)
    assert c.returncode != 0 and r["canceled"] == [] and _control_state(t / "in", wid) == before, c.stdout + c.stderr
    assert "MACE's local queue holds no record of" in r["error"] and "taken as SLURM's" in r["error"], r["error"]
    time.sleep(0.5)
    assert other.poll() is None and _jobs(here)[ids[0]]["state"] == "RUNNING"


def test_an_id_both_schedulers_hold_for_the_same_folder_is_refused_before_anything_changes(tmp_path, queues,
                                                                                         stranger):
    """Major 2, the ambiguous case: SLURM lists 5000 in the job's folder and the local queue holds a live 5000 in the
    same folder: refused before the control write, naming both; nothing is signaled."""
    t, env, fake, wid, ids = _slurm_workflow(tmp_path, "wf")
    queues(env["MACE_LOCAL_QUEUE_DIR"])
    row_dir = next(r["workdir"] for r in fake.records() if r["id"] == ids[0])
    other = stranger()
    _write_queue(env, [_entry(ids[0], "RUNNING", row_dir, pid=other.pid, pid_start=_proc_start(other.pid))])
    before = _control_state(t / "in", wid)
    c = _mace(env, "workflow", "--cancel", wid, "--yes", "--json", cwd=t / "in")
    r = json.loads(c.stdout)
    assert c.returncode != 0 and r["canceled"] == [] and _control_state(t / "in", wid) == before, c.stdout + c.stderr
    assert f"job {ids[0]} is listed by SLURM and by MACE's local queue" in r["error"], r["error"]
    assert fake.calls("scancel") == [] and other.poll() is None


@pytest.mark.skipif(_proc_start(1) is None, reason="needs /proc/1/stat (the start time of pid 1)")
def test_a_pid_now_owned_by_another_user_is_not_this_job_or_runner(tmp_path, queues):
    """Major 3 (F1-52): pid 1 exists for every user (kill(1, 0) is refused for another user's process), but its start
    time is not the recorded one, so a RUNNING entry on it reads FAILED and a runner record on it no longer stops a
    new runner (at d28926b44: PermissionError returned True before the start-time check)."""
    env = _env(tmp_path, site_text="[scheduler.none]\ncores = 1\n")
    queues(env["MACE_LOCAL_QUEUE_DIR"])
    w = tmp_path / "w"
    w.mkdir()
    wrong = str(int(_proc_start(1)) + 1)
    assert _local()._alive(1, "", wrong) is False
    _write_queue(env, [_entry(1, "RUNNING", w, pid=1, pid_start=wrong)])
    _queue_edit(env, lambda q: q.update(runner={"pid": 1, "host": "ws1.example.org", "pid_start": wrong}))
    try:
        assert [(r["id"], r["state"]) for r in _local().list_rows(env)] == [("1", "FAILED")]
        _script(w / "next.sh", "echo next")
        jid = _none().submit(["sbatch", "next.sh"], str(w), env=env).job_id
        _wait(env, lambda q: any(e["id"] == jid and e["state"] == "COMPLETED" for e in q["jobs"]), 30,
              "a job behind a stale runner record")
        _idle(env)
    finally:
        # pid 1 is not this test's process: the teardown (which stops what a queue still names) never sees it
        def forget(q):
            for x in q["jobs"]:
                if x.get("pid") == 1:
                    x["pid"] = None
            if (q.get("runner") or {}).get("pid") == 1:
                q["runner"] = None
        _queue_edit(env, forget)


def test_jobs_another_scheduler_cannot_answer_for_after_the_write_are_reported(tmp_path, monkeypatch, capsys):
    """Minor 4: the second listing (after the control write) leaves a SLURM job unasked: it is refused with a text and
    rc 1, never a silent "not in queue"."""
    from mace.workflow import commands
    t, env, fake, wid, ids = _slurm_workflow(tmp_path, "wf")
    clean = {"database": None, "confirmed": [], "unconfirmed": [], "squeue": True}
    # cmd_cancel lists three times: the confirmation list, the check before the write, the cancel after it
    answers = [dict(clean), dict(clean),
               {"database": None, "confirmed": [], "unconfirmed": [ids[0]], "squeue": True,
                "unasked": {"ids": [ids[0]], "queue": "SLURM", "why": "squeue failed"}}]
    monkeypatch.setattr(commands, "workflow_jobs", lambda folder, w, squeue=None: answers.pop(0))
    capsys.readouterr()
    rc = commands.cmd_cancel(t / "in", wid, True, True)
    r = json.loads(capsys.readouterr().out)
    assert rc == 1 and r["refused"] == [{"job_id": ids[0], "reason": "SLURM could not be asked about it (squeue "
                                                                     "failed): not canceled"}], r
    assert r["not_in_queue"] == []


def test_mace_site_json_lists_the_codes_own_tables(tmp_path):
    """Minor 5: --json's tables include each registered code's own ([qe], [lammps], [resources.<code>], [modules] qe)."""
    from mace.submission import site
    env = _env(tmp_path, site_text='[qe]\npools = 2\n')
    d = json.loads(_mace(env, "site", "--json", cwd=tmp_path).stdout)
    tables = {t["table"]: {k["key"]: k for k in t["keys"]} for t in d["tables"]}
    for section, keys in site.code_site_tables().items():
        if section == "resources":
            assert all(f"resources.{c}" in tables for c in keys), sorted(tables)
        else:
            assert set(keys) <= set(tables[section]), (section, sorted(tables.get(section, {})))
    assert tables["qe"]["pools"]["value"] == 2 and tables["qe"]["pools"]["set"] is True


def test_the_other_scheduler_is_the_sites_not_slurm_by_name(monkeypatch):
    """Minor 6: under the local queue, a job with no local record belongs to the first other registered backend that
    can act here (SLURM, else e.g. PBS), not to SLURM by name."""
    from mace.submission import scheduler
    from mace.submission.scheduler.base import Scheduler
    from mace.workflow import commands

    class Other(Scheduler):
        name, label, directive = "otherq", "OtherQ", "#OQ"

        def available(self, env=None):
            return True, ""
    monkeypatch.setattr(scheduler, "_REGISTRY", dict(scheduler._REGISTRY))
    scheduler.register(Other())
    slurm_here = scheduler.get("slurm").available()[0]
    be, why = commands._non_local_backend()
    assert (be.name, why) == ("slurm" if slurm_here else "otherq", None)
    del scheduler._REGISTRY["otherq"]
    be, why = commands._non_local_backend()
    assert be.name == "slurm" and (why is None) == slurm_here


def test_the_other_scheduler_is_pbs_where_pbs_acts(tmp_path, monkeypatch):
    """Minor 6 with P5-F's PBS: where PBS's tools act and no other scheduler's do, a job the local queue holds no
    record of is PBS's: ``_non_local_backend`` gives the pbs backend, and its own-jobs list (the one ``_resolve``
    reads) names the job. The fake PBS of ``tests/fake_pbs.py`` holds one running job, 950, of this user."""
    from fake_pbs import FakePbs
    from mace.workflow import commands
    fake = FakePbs(tmp_path / "fp")
    fake.set_job(950, Job_Name="a", Job_Owner="tester@h", job_state="R")
    for k in ("PATH", "FAKE_PBS_STATE", "FAKE_PBS_LOG"):
        monkeypatch.setenv(k, fake.env[k])
    monkeypatch.setenv("USER", "tester")
    be, why = commands._non_local_backend()
    assert (be.name, why) == ("pbs", None)
    listing, err = commands._listing(be)
    assert err is None and "950" in listing, (err, listing)


def test_the_workflow_cancel_confirm_says_this_job_for_one():
    """Nit 12, in U-056's words: "Its 1 queued or running job is" for one job, "Its N queued and running jobs are" for
    more (was "these job")."""
    src = (Path(__file__).resolve().parents[1] / "mace" / "gui" / "static" / "js" / "docs" / "workflow.js").read_text()
    assert ('n === 1 ? "Its 1 queued or running job is" : `Its ${n} queued and running jobs are`' in src
            and '`these ${n === 1 ? "job"' not in src)


def test_a_local_job_is_canceled_when_squeue_fails(tmp_path, queues):
    """Nit 13: under SLURM a failed squeue no longer refuses before the local queue's own jobs are looked up: the
    workflow's local job is canceled through the local queue."""
    t, env, wid, jid = _sleeping_workflow(tmp_path, "wf")
    queues(env["MACE_LOCAL_QUEUE_DIR"])
    fake = FakeSlurm(t / "fs")
    fake.update(fail={"squeue": "slurm_load_jobs error: Socket timed out"})
    slurm = dict(env, PATH=os.pathsep.join([str(fake.bindir), env["PATH"]]),
                 **{k: fake.env[k] for k in ("FAKE_SLURM_STATE", "FAKE_SLURM_LOG", "FAKE_SLURM_HOOK_LOG")})
    c = _mace(slurm, "workflow", "--cancel", wid, "--yes", "--json", cwd=t / "in")
    r = json.loads(c.stdout)
    assert c.returncode == 0 and r["canceled"] == [jid], c.stdout + c.stderr
    _idle(env, 40)
    assert _jobs(env)[jid]["state"] == "CANCELLED"
