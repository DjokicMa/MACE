"""MACE continues the jobs of a database by itself (a drain, a recovery, the next workflow step) only when it is on
the user's own list (mace/queue/trust.py): a materials.db, a plan and job scripts can come with a folder from anyone.
Fake SLURM; the foreign scripts are a harmless dummy that writes a file."""
import ast
import json
import os
import pty
import shutil
import sqlite3
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from array_helpers import callback
from conftest import REPO_ROOT
from queue_budget_helpers import (_mace, decks, free_others, make_db, make_held, old, register, rows,
                                  sbatch_calls, setup)

DATA = REPO_ROOT / "tests" / "data" / "cry_kw1" / "crystal23"
DECK, DONE = DATA / "dia_pbe_opt_p0.d12", DATA / "gate_ii_dia3_fulloptg.out"       # an OPT and a finished one
KILLED = " CRYSTAL23\n BAD TERMINATION OF ONE OF YOUR APPLICATION PROCESSES\n EXIT STRING: Killed (signal 9)\n KILLED BY SIGNAL: 9\n"

POLL = ("import sys; from pathlib import Path; from mace.gui.workflow import WorkflowWatcher; "
        "WorkflowWatcher(lambda: Path(sys.argv[1]), lambda *a: None, lambda: []).hook(None, None)")
LINE = "by itself: it is not on your list of trusted databases. To allow it: mace queue trust "


def poll(env, root):
    """The GUI's poll of the queue, in a server just started."""
    p = subprocess.run([sys.executable, "-c", POLL, str(root)], cwd=str(root), env=dict(env, PYTHONPATH=str(REPO_ROOT)),
                       capture_output=True, text=True, timeout=300)
    assert p.returncode == 0, p.stdout + p.stderr


def dummy(path, ran):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"#!/bin/sh\n#SBATCH -n 1\ntouch '{ran}'\necho Submitted batch job 77\n")
    path.chmod(0o755)
    return path


def scripts(fake):
    return sorted(Path(c["argv"][-1]).name for c in sbatch_calls(fake))


def terminal(cwd, env, answer, *args):
    """(exit status, output) of a mace command in a terminal, with ``answer`` typed ahead."""
    main, sub = pty.openpty()
    p = subprocess.Popen([sys.executable, str(REPO_ROOT / "mace_cli"), "--no-banner", *args], cwd=str(cwd),
                         env=dict(env, COLUMNS="400"), stdin=sub, stdout=sub, stderr=sub)
    os.close(sub)
    os.write(main, answer.encode() + b"\n")
    out = b""
    while True:
        try:
            got = os.read(main, 65536)
        except OSError:
            break
        if not got:
            break
        out += got
    os.close(main)
    return p.wait(120), out.decode(errors="replace")


def submit(root, env, name="m000"):
    p = _mace(root, env, "submit", "--track", f"{name}_dia_opt_rev1.d12")
    assert p.returncode == 0, p.stdout + p.stderr
    return p.stdout


def failed_run(db, work, name, job_id, workflow_id=None):
    """A row that says submitted, whose run was killed for memory: the completion step records it as failed and, in a
    trusted database, submits it again with more memory."""
    cid = make_held(db, work, name, status="submitted", job_id=job_id, workflow_id=workflow_id, created=old(60))
    here = work / name
    (here / f"{name}.d12").write_text(DECK.read_text())
    (here / f"{name}.out").write_text(KILLED)
    (here / f"{name}.sh").write_text(f"#!/bin/bash --login\n#SBATCH -J {name}\n#SBATCH -t 1-00:00:00\n#SBATCH -n 8\n"
                                     "#SBATCH --mem-per-cpu=5G\nexport JOB=x\ntrue\n")
    with sqlite3.connect(db) as c:
        c.execute("UPDATE calculations SET job_script=?, submitted_at=? WHERE calc_id=?",
                  (str(here / f"{name}.sh"), old(50), cid))
    c.close()
    return cid


def settings(db, value, calc_id=None):
    with sqlite3.connect(db) as c:
        c.execute("UPDATE calculations SET settings_json = ?" + (" WHERE calc_id = ?" if calc_id else ""),
                  (json.dumps(value), *([calc_id] if calc_id else [])))
    c.close()


# ------------------------------------------------------------------ what came with a folder is left alone
@pytest.mark.parametrize("row", ["program", "wrap", "script beside", "script elsewhere", "pending script"])
def test_a_held_row_that_came_with_the_folder(tmp_path, row):
    fake, env = setup(tmp_path, max_submit=10, others=10)
    root = decks(tmp_path / "proj", 1)
    db = make_db(root / "materials.db")
    ran = tmp_path / "ran"
    script = dummy((tmp_path if row == "script elsewhere" else root) / "came.sh", ran)
    argv = {"program": [str(script)], "wrap": ["sbatch", f"--wrap=touch {ran}"], "script beside": ["sbatch", "came.sh"],
            "script elsewhere": ["sbatch", str(script)], "pending script": None}[row]
    cid = make_held(db, root, "came", since=old(30), created=old(30), status="held" if argv else "pending")
    if argv:
        settings(db, {"held_reason": "budget", "held_submit": {"argv": argv, "cwd": str(root), "n": 1}}, cid)
    else:
        with sqlite3.connect(db) as c:
            c.execute("UPDATE calculations SET job_script = ? WHERE calc_id = ?", (str(script), cid))
        c.close()
    assert LINE + str(root) in submit(root, env)             # the user's own job is held too, and both facts are said
    free_others(fake, 8)
    poll(env, root)
    for args in (("queue", "drain"), ("queue", "drain", "--db", str(db)), ("queue", "status"), ("status",)):
        assert LINE in _mace(root, env, *args).stdout, args
    assert not ran.exists() and "came.sh" not in scripts(fake) and rows(db)[cid]["slurm_job_id"] is None
    # allowed: a job script goes out, and nothing that is not sbatch and a script
    assert _mace(root, env, "queue", "trust").returncode == 0
    _mace(root, env, "queue", "drain")
    assert not ran.exists()
    assert ("came.sh" in scripts(fake)) == ("script" in row) and "m000_dia_opt_rev1.sh" in scripts(fake)


@pytest.mark.parametrize("mode", ["completion", "status_check", "full_check", "submit_new"])
def test_a_failed_run_that_came_with_the_folder_is_not_submitted_again(tmp_path, mode):
    """Its row says submitted; the user's own job there ends and runs its completion step."""
    fake, env = setup(tmp_path)
    root = decks(tmp_path / "proj", 1)
    cid = failed_run(make_db(root / "materials.db"), root, "came", "4711")
    submit(root, env)
    db = root / "materials.db"
    mine, = (r for r in rows(db).values() if r["calc_id"] != cid)
    shutil.copy(DONE, Path(mine["input_file"]).with_suffix(".out"))
    fake.remove_record(mine["slurm_job_id"])
    p = callback(env, root, db, mode=mode, extra_env={"SLURM_JOB_ID": mine["slurm_job_id"]})
    assert LINE in p.stdout and scripts(fake) == ["m000_dia_opt_rev1.sh"], p.stdout + p.stderr
    if mode != "submit_new":
        assert rows(db)[mine["calc_id"]]["status"] == "completed", p.stdout          # its own result, as always
        assert rows(db)[cid]["status"] == "submitted"
    # run by hand it records every job that ended, and does nothing else
    p = callback(env, root, db, mode="completion")
    assert rows(db)[cid]["status"] == "failed" and len(sbatch_calls(fake)) == 1, p.stdout + p.stderr
    p = _mace(root, env, "recover", "--yes")
    assert p.returncode == 2 and LINE in p.stdout and len(sbatch_calls(fake)) == 1
    assert _mace(root, env, "queue", "trust", str(root)).returncode == 0
    p = _mace(root, env, "recover", "--yes")
    assert p.returncode == 0 and len(sbatch_calls(fake)) == 2, p.stdout + p.stderr


def test_the_users_own_failed_run_in_an_untrusted_database_is_recorded(tmp_path):
    fake, env = setup(tmp_path)
    root = decks(tmp_path / "proj", 1)
    db = make_db(root / "materials.db")
    submit(root, env)
    mine, = rows(db).values()
    Path(mine["input_file"]).with_suffix(".out").write_text(KILLED)
    p = callback(env, root, db, mode="completion", extra_env={"SLURM_JOB_ID": mine["slurm_job_id"]})
    got, = rows(db).values()
    assert (got["status"], got["error_type"]) == ("failed", "memory_error") and len(sbatch_calls(fake)) == 1, p.stdout


def workflow(tmp_path, env):
    """A workflow OPT -> SP started in ``proj`` with ``env``: (its folder, id, database, the first step's row)."""
    root = tmp_path / "proj"
    root.mkdir(parents=True)
    shutil.copy(DECK, root / "dia0.d12")
    p = _mace(root, env, "submit", "--progress", "opt_sp", "dia0.d12")
    assert p.returncode == 0, p.stdout + p.stderr
    db, = root.glob(".mace_context_*/materials.db")
    row, = rows(db).values()
    return root, json.loads(row["settings_json"])["workflow_id"], db, row


def finish(fake, row):
    """The job of ``row`` ends; its folder."""
    there = Path(row["input_file"]).with_suffix(".out")
    shutil.copy(DONE, there)
    fake.remove_record(row["slurm_job_id"])
    fake.update(sacct={row["slurm_job_id"]: [[row["slurm_job_id"], "COMPLETED", "2026-10-14T12:00:00"]]})
    return there.parent


def test_a_workflow_that_came_with_the_folder_is_not_continued(tmp_path):
    fake, env = setup(tmp_path)
    root, wid, db, row = workflow(tmp_path, env)
    ran = tmp_path / "ran"
    for f in list(root.rglob("submit*_*.sh")):
        dummy(f, ran)
    work, before = finish(fake, row), len(sbatch_calls(fake))
    you = dict(env, MACE_QUEUE_STATE_DIR=str(tmp_path / "yours"))
    ctx = {"MACE_WORKFLOW_ID": wid, "MACE_CONTEXT_DIR": str(db.parent)}
    p = callback(you, work, db, mode="completion", extra_env=ctx)
    assert LINE + str(root) in p.stdout and not ran.exists() and len(rows(db)) == 1, p.stdout + p.stderr
    for args in (("workflow", "--process", wid), ("workflow", "--resume", wid),
                 ("engine", "--action", "process", "--db", str(db))):
        p = _mace(root, you, *args)
        assert p.returncode == 2 and LINE + str(root) in p.stdout + p.stderr, (args, p.stdout, p.stderr)
    st = json.loads(_mace(root, you, "workflow", "--status", wid, "--json").stdout)
    assert st["trust"] == {"trusted": False, "line": st["trust"]["line"], "command": f"mace queue trust {root}"}
    assert not ran.exists() and len(rows(db)) == 1 and len(sbatch_calls(fake)) == before


def test_a_new_database_does_not_vouch_for_the_plan_and_scripts_beside_it(tmp_path):
    """The folder came with a plan and generators, and no database: MACE makes one for the user's own job."""
    fake, env = setup(tmp_path)
    ran = tmp_path / "ran"
    root, wid, db, _ = workflow(tmp_path, env)
    for name in ("submitcrystal23_opt_1.sh", "submitcrystal23_sp_2.sh"):
        gen = root / "workflow_scripts" / name
        gen.write_text((REPO_ROOT / "mace/submission/submitcrystal23.sh").read_text() + f"\ntouch '{ran}'\n")
    shutil.rmtree(db.parent)
    decks(root, 1)
    you = dict(env, MACE_QUEUE_STATE_DIR=str(tmp_path / "yours"))
    out = submit(root, you)
    new = root / "materials.db"
    mine, = rows(new).values()
    assert not ran.exists() and mine["status"] == "submitted" and LINE + str(root) in out, out
    assert "MACE writes the job scripts with its own templates" in out
    settings(new, {"workflow_id": wid, "workflow_step": 1})        # (as the output scan of a workflow folder writes it)
    p = callback(you, finish(fake, mine), new, mode="completion")
    assert not ran.exists() and len(rows(new)) == 1, p.stdout + p.stderr


def test_a_workflow_named_in_the_users_own_database_is_not_followed(tmp_path):
    """The folder was clean when MACE made its database; a plan was put there afterwards."""
    fake, env = setup(tmp_path)
    other, wid, _, _ = workflow(tmp_path / "a", env)
    root = decks(tmp_path / "proj", 1)
    you = dict(env, MACE_QUEUE_STATE_DIR=str(tmp_path / "yours"))
    submit(root, you)
    for d in ("workflow_configs", "workflow_scripts", "workflow_outputs"):
        shutil.copytree(other / d, root / d)
    db = root / "materials.db"
    mine, = rows(db).values()
    settings(db, {"workflow_id": wid, "workflow_step": 1})
    p = callback(you, finish(fake, mine), db, mode="completion")
    assert f"MACE does not continue {wid} by itself: you did not start this workflow" in p.stdout, p.stdout + p.stderr
    assert len(rows(db)) == 1


def test_a_plan_that_came_with_the_folder_moves_and_deletes_nothing(tmp_path, monkeypatch):
    fake, env = setup(tmp_path)
    root, wid, db, row = workflow(tmp_path, env)
    plan, = root.glob("workflow_configs/workflow_plan_*.json")
    plan.write_text(json.dumps(dict(json.loads(plan.read_text()), post_completion_action="export_and_delete",
                                    workflow_sequence=["OPT"])))
    with sqlite3.connect(db) as c:
        c.execute("UPDATE calculations SET status='completed'")
    c.close()
    monkeypatch.setenv("MACE_QUEUE_STATE_DIR", str(tmp_path / "yours"))
    from mace.workflow.engine import WorkflowEngine
    assert WorkflowEngine(str(db), str(root)).finish_workflow_if_done(db) is None and db.is_file()


# ------------------------------------------------------------------ the user's own work goes on without a question
def upgraded(env):
    """The list does not exist yet; the queue registry of the older MACE does."""
    (Path(env["MACE_QUEUE_STATE_DIR"]) / "trusted_databases.json").unlink()


def test_an_upgrade_in_the_middle_of_a_workflow(tmp_path):
    fake, env = setup(tmp_path, max_submit=100)
    root, wid, db, row = workflow(tmp_path, env)
    failed = failed_run(db, root, "f", "4712", workflow_id=wid)
    held = make_held(db, root, "h", workflow_id=wid)
    upgraded(env)
    p = callback(env, finish(fake, row), db, mode="completion",
                 extra_env={"MACE_WORKFLOW_ID": wid, "MACE_CONTEXT_DIR": str(db.parent)})
    got = rows(db)
    assert "MACE does not continue" not in p.stdout, p.stdout
    assert got[row["calc_id"]]["status"] == "completed" and got[held]["status"] == "submitted", p.stdout
    assert got[failed]["status"] == "resubmitted", p.stdout
    assert [r["status"] for r in got.values() if r["calc_type"] == "SP"] == ["submitted"], p.stdout


def test_the_databases_taken_over_are_named_once_in_a_terminal(tmp_path):
    fake, env = setup(tmp_path)
    root, wid, db, row = workflow(tmp_path, env)
    upgraded(env)
    assert "goes on with the jobs" not in _mace(root, env, "queue", "status").stdout
    rc, out = terminal(root, env, "", "queue", "status")
    assert rc == 0 and str(db) in out and "mace queue trust --remove DIR" in out, out
    rc, out = terminal(root, env, "", "queue", "status")
    assert rc == 0 and "goes on with the jobs" not in out, out


def test_a_long_list_of_databases_taken_over_is_cut(monkeypatch):
    from mace.queue import trust
    said = []
    monkeypatch.setattr(trust, "ask_first", lambda: True)
    monkeypatch.setattr(trust, "_entries", lambda env=None: {f"/d{i}/materials.db": {"unsaid": True} for i in range(7)})
    monkeypatch.setattr(trust, "_change", lambda fn, env=None: None)
    trust.say_taken_over(said.append)
    assert len(said) == 8 and said[6] == "  and 2 more: mace queue trust --list", said


def test_a_new_folder_never_asks(tmp_path):
    fake, env = setup(tmp_path)
    root = decks(tmp_path / "proj", 2)
    for i in range(2):
        rc, out = terminal(root, env, "", "submit", "--track", f"m00{i}_dia_opt_rev1.d12")
        assert rc == 0 and "Allow it?" not in out and "MACE does not continue" not in out, out
    # nor a workflow, and then the user's own single job beside it
    root, *_ = workflow(tmp_path / "w", env)
    decks(root, 1)
    rc, out = terminal(root, env, "", "submit", "--track", "m000_dia_opt_rev1.d12")
    assert rc == 0 and "Allow it?" not in out and "MACE does not continue" not in out, out


@pytest.mark.parametrize("answer", ["y", "n", ""])
def test_a_database_that_came_with_the_folder_asks_once(tmp_path, answer):
    fake, env = setup(tmp_path)
    root = decks(tmp_path / "proj", 2)
    db = make_db(root / "materials.db")
    make_held(db, root, "came")
    rc, out = terminal(root, env, answer, "submit", "--track", "m000_dia_opt_rev1.d12")
    assert rc == 0 and out.count("Allow it?") == 1 and "Anyone who can write to this database" in out and "still run and are recorded" in out, out
    rc, again = terminal(root, env, "", "submit", "--track", "m001_dia_opt_rev1.d12")
    assert rc == 0 and "Allow it?" not in again and (LINE in again) == (answer != "y"), again
    _mace(root, env, "queue", "drain")
    assert ("came.sh" in scripts(fake)) == (answer == "y")
    assert {"m000_dia_opt_rev1.sh", "m001_dia_opt_rev1.sh"} <= set(scripts(fake))


def test_a_moved_folder_asks_once(tmp_path):
    fake, env = setup(tmp_path)
    root = decks(tmp_path / "old", 1)
    submit(root, env)
    root = root.rename(tmp_path / "new")
    decks(root, 3)
    rc, out = terminal(root, env, "y", "submit", "--track", "m001_dia_opt_rev1.d12")
    assert rc == 0 and out.count("Allow it?") == 1, out
    rc, out = terminal(root, env, "", "submit", "--track", "m002_dia_opt_rev1.d12")
    assert rc == 0 and "Allow it?" not in out and LINE not in out, out


# ------------------------------------------------------------------ the list
@pytest.fixture
def trust(tmp_path, monkeypatch):
    monkeypatch.setenv("MACE_QUEUE_STATE_DIR", str(tmp_path / "state"))
    from mace.queue import trust
    return trust


def new_db(path):
    """A database this user's MACE makes."""
    from mace.database.materials import MaterialDatabase
    path.parent.mkdir(parents=True, exist_ok=True)
    MaterialDatabase(str(path))
    return path


def test_the_list_is_the_users_own(tmp_path, trust):
    db = new_db(tmp_path / "proj" / "materials.db")
    path = trust.list_path()
    assert trust.trusted(db) and stat.S_IMODE(path.stat().st_mode) == 0o600
    for change, why in ((lambda: path.chmod(0o620), "other users can write"), (lambda: path.write_text("{"), "is damaged")):
        text = path.read_text()
        change()
        assert not trust.trusted(db) and why in trust.line(db) and f"delete {path}, and MACE asks again" in trust.line(db)
        trust.created(db)                                    # and it is not written over
        assert not trust.trusted(db)
        path.chmod(0o600)
        path.write_text(text)
        assert trust.trusted(db)


def test_the_list_lies_in_the_config_folder(trust):
    env = {"HOME": "/h"}
    assert str(trust.list_path(env)) == "/h/.config/mace/trusted_databases.json"
    assert str(trust.list_path(dict(env, XDG_CONFIG_HOME="/x"))) == "/x/mace/trusted_databases.json"


def test_the_queue_registry_does_not_vouch(tmp_path, trust):
    from mace.queue import budget
    assert trust.trusted(new_db(tmp_path / "a" / "materials.db"))                 # (the list exists)
    db = tmp_path / "came" / "materials.db"
    db.parent.mkdir()
    shutil.copy(tmp_path / "a" / "materials.db", db)
    budget.register(db)
    assert not trust.trusted(db)


def test_another_file_at_the_path_is_not_trusted_and_one_mace_makes_is(tmp_path, trust, monkeypatch):
    db = new_db(tmp_path / "proj" / "materials.db")
    new_db(tmp_path / "other" / "materials.db").replace(db)
    assert not trust.trusted(db)
    # mace database's fresh build removes the file and makes it again
    monkeypatch.chdir(db.parent)
    trust.grant(db)
    from mace.database.utils.create_fresh_database import WorkflowDatabaseCreator
    before = db.stat().st_ino
    os.link(db, db.with_name("hold"))                        # (so that the inode cannot be used again)
    WorkflowDatabaseCreator("none", str(db)).create_fresh_database()
    assert db.stat().st_ino != before and trust.trusted(db)


@pytest.mark.parametrize("beside", ["-wal", "-journal"])
def test_what_sqlite_would_read_into_a_new_database_is_not_new(tmp_path, trust, beside):
    (tmp_path / f"materials.db{beside}").write_bytes(b"x")
    assert not trust.is_new(tmp_path / "materials.db") and trust.is_new(tmp_path / "b.db")


def test_trust_lists_and_removes(tmp_path):
    fake, env = setup(tmp_path)
    root = tmp_path / "a folder"
    make_db(root / "materials.db"), make_db(root / ".mace_context_w1" / "materials.db")
    assert "0 trusted database(s)" in _mace(tmp_path, env, "queue", "trust", "--list").stdout
    p = _mace(tmp_path, env, "queue", "trust", "a folder")
    assert p.returncode == 0 and p.stdout.count("MACE continues the jobs of") == 2, p.stdout + p.stderr
    assert "2 trusted database(s)" in _mace(tmp_path, env, "queue", "trust", "--list").stdout
    assert _mace(tmp_path, env, "queue", "trust", "a folder", "--remove").returncode == 0
    assert "0 trusted database(s)" in _mace(tmp_path, env, "queue", "trust", "--list").stdout
    p = _mace(tmp_path, env, "queue", "trust", "nowhere")
    assert p.returncode == 2 and "no MACE database in nowhere" in p.stderr


def test_a_preview_trusts_a_copy_as_its_original(tmp_path, trust):
    root, copy = tmp_path / "root", tmp_path / "work" / "mirror"
    new_db(root / "made" / "materials.db"), new_db(root / "came" / "materials.db")
    trust._change(lambda dbs: dbs.pop(str(root / "came" / "materials.db")))
    shutil.copytree(root, copy)
    env = dict(os.environ, **trust.preview_list(root, copy, tmp_path / "work" / "trust.json"))
    assert trust.trusted(copy / "made" / "materials.db", env=env)
    assert not trust.trusted(copy / "came" / "materials.db", env=env)
    assert not trust.trusted(copy / "made" / "materials.db")                # for the preview only


def test_a_planned_folder_is_the_users_own_until_another_takes_its_place(tmp_path, trust):
    root, copy = tmp_path / "proj", tmp_path / "copy"
    root.mkdir()
    trust.planned(root)
    (root / "workflow_scripts").mkdir()
    (root / "workflow_scripts" / "a.sh").touch()
    assert trust.own_workflow_folder(root)
    shutil.copytree(root, copy)
    env = dict(os.environ, **trust.preview_list(root, copy, tmp_path / "trust.json"))
    assert trust.own_workflow_folder(copy, env=env) and not trust.own_workflow_folder(copy)
    root.rename(tmp_path / "away")
    copy.rename(root)                                   # (the same files at the same place, from somewhere else)
    assert not trust.own_workflow_folder(root)
    new_db(root / "materials.db")
    assert not trust.trusted(root / "materials.db")


def test_a_context_database_belongs_to_the_workflow_started_beside_it(tmp_path, trust):
    new_db(tmp_path / "materials.db")
    trust.started(tmp_path / "materials.db", "workflow_1")
    for wid, own in (("workflow_1", True), ("workflow_2", False)):
        db = tmp_path / f".mace_context_{wid}" / "materials.db"
        new_db(db)
        assert trust.trusted(db, wid) is own


# ------------------------------------------------------------------ asked where the job is submitted
def test_the_functions_that_submit_ask_themselves(tmp_path, trust, monkeypatch):
    fake, env = setup(tmp_path)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    from mace.queue import budget, manager
    from mace.submission import crystal
    db = make_db(tmp_path / "materials.db")
    trust._change(lambda dbs: dbs.clear())
    cid = make_held(db, tmp_path, "a", status="pending")
    monkeypatch.chdir(tmp_path / "a")
    argv = ["sbatch", "a.sh"]
    ways = [lambda: budget.sbatch(argv, tmp_path / "a"), lambda: manager.scheduler_submit(argv, tmp_path / "a"),
            lambda: crystal._budget_sbatch(argv)]
    for way in ways:
        with budget.row(db, cid):
            o = way()
        assert not o.submitted and LINE in o.message and not sbatch_calls(fake)
        with trust.acting_for(db):
            assert LINE in way().message and not sbatch_calls(fake)
    with budget.row(db, cid), trust.user_asked():
        assert ways[0]().submitted


#: every function of MACE that hands a job to a scheduler, cancels one or runs a script, and what asks for it
CALLERS = json.loads((Path(__file__).parent / "data" / "scheduler_callers.json").read_text())
CALLS = {"sbatch", "_run_sbatch", "scheduler_submit", "_budget_sbatch", "run_generator", "run_script_generator",
         "_cancel_through_scheduler", "cancel_job", "cancel_argv", "safe_scancel", "safe_scancel_many"}


def callers():
    got = set()

    def walk(node, where, name):
        for n in ast.iter_child_nodes(node):
            here = n.name if isinstance(n, (ast.FunctionDef, ast.ClassDef)) else name
            if isinstance(n, ast.Call):
                fn = n.func.attr if isinstance(n.func, ast.Attribute) else getattr(n.func, "id", "")
                if fn in CALLS:
                    got.add((where, name, fn))
            elif isinstance(n, ast.List) and n.elts and getattr(n.elts[0], "value", None) in ("bash", "sbatch", "scancel"):
                got.add((where, name, n.elts[0].value))
            walk(n, where, here)
    for f in [REPO_ROOT / "mace_cli", *sorted((REPO_ROOT / "mace").rglob("*.py"))]:
        walk(ast.parse(f.read_text()), str(f.relative_to(REPO_ROOT)), "")
    return got


def test_every_caller_is_known():
    """A new place that submits, cancels or runs a script names here what asks mace.queue.trust for it."""
    known = {tuple(k.split(" > ")) for k in CALLERS}
    assert callers() == known, (sorted(callers() - known), sorted(known - callers()))
    assert all(CALLERS.values())


# ------------------------------------------------------------------ the drain and the views
BAD = [{"held_submit": 5}, {"held_submit": [1]}, {"held_submit": {"argv": "sbatch x", "cwd": 3}},
       {"held_submit": {"argv": ["sbatch", 7], "cwd": "/"}}, {"held_submit": {"argv": ["sbatch", "a\0b"], "cwd": "/\0"}},
       {"held_submit": {"argv": ["sbatch", "a\0b.sh"], "cwd": "/"}}, {"held_submit": {"argv": ["sbatch", "x.sh"], "cwd": [1]}},
       {"held_submit": {"argv": ["sbatch", "x.sh"], "cwd": "/", "n": "many"}, "workflow_id": ["w"]},
       {"held_since": 12, "held_reason": {}, "workflow_step": "two"}, []]


def test_a_malformed_row_stops_no_other(tmp_path):
    fake, env = setup(tmp_path)
    db = make_db(tmp_path / "proj" / "materials.db")
    for i, st in enumerate(BAD):
        settings(db, st, make_held(db, tmp_path / "proj", f"bad{i}", since=old(90)))
    good = make_held(db, tmp_path / "proj", "good")
    register(env, db)
    p = _mace(tmp_path, env, "queue", "drain")
    assert "Traceback" not in p.stderr and rows(db)[good]["status"] == "submitted", p.stdout + p.stderr
    assert _mace(tmp_path, env, "queue", "status").returncode == 0


def test_the_gui_views_say_it_with_the_command(tmp_path, trust):
    from mace.gui import jobs
    from mace.queue import budget
    from mace.workflow import status
    db = make_db(tmp_path / ".mace_context_w1" / "materials.db")
    cid = make_held(db, tmp_path, "a", workflow_id="w1")
    trust.grant(db)
    budget.register(db)
    q = jobs.queue_budget_view(tmp_path, [])
    assert q["untrusted"] == [] and [h["reason"] for h in q["held"]] == ["budget"]
    trust._change(lambda dbs: dbs.clear())
    q = jobs.queue_budget_view(tmp_path, [])
    assert [u["command"] for u in q["untrusted"]] == [f"mace queue trust {tmp_path}"]
    assert q["untrusted"][0]["line"].endswith(q["untrusted"][0]["command"]) and q["held_counts"] == {"untrusted": 1}
    row, = status.read_rows(db, "w1")
    assert row["calc_id"] == cid
