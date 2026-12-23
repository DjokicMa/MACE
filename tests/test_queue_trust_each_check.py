"""Each check of mace/queue/trust.py on its own: with that one check taken out, a test here fails, although another check
may stand behind it."""
import json
import os
import shutil
import sqlite3
from types import SimpleNamespace

import pytest

from array_helpers import callback
from conftest import REPO_ROOT
from queue_budget_helpers import _mace, decks, make_db, make_held, register, rows, sbatch_calls, setup
from test_queue_trust import LINE, dummy, finish, scripts, trust, workflow  # noqa: F401  (trust: a fixture)

GENERATOR = (REPO_ROOT / "mace" / "submission" / "submitcrystal23.sh").read_text()


@pytest.mark.parametrize("own", [True, False])
@pytest.mark.parametrize("action", ["archive", "export_and_delete"])
def test_the_end_of_a_workflow_moves_or_deletes_only_the_users_own(tmp_path, monkeypatch, action, own):
    fake, env = setup(tmp_path)
    root, wid, db, row = workflow(tmp_path, env)
    plan, = root.glob("workflow_configs/workflow_plan_*.json")
    plan.write_text(json.dumps(dict(json.loads(plan.read_text()), post_completion_action=action, workflow_sequence=["OPT"])))
    with sqlite3.connect(db) as c:
        c.execute("UPDATE calculations SET status='completed', settings_json=?",
                  (json.dumps({"workflow_id": wid, "workflow_processed": True}),))
    c.close()
    monkeypatch.setenv("MACE_QUEUE_STATE_DIR", env["MACE_QUEUE_STATE_DIR"] if own else str(tmp_path / "yours"))
    from mace.workflow.engine import WorkflowEngine
    went = WorkflowEngine(str(db), str(root)).finish_workflow_if_done(db)
    assert (went is not None, db.is_file()) == (own, not own)


@pytest.mark.parametrize("why", ["another folder's job", "not on the list"])
def test_a_looping_run_is_canceled_only_when_it_is_the_users_own(tmp_path, why):
    import test_finalrun_loop_while_running as loop
    work, calc_id, env, log = loop._box(tmp_path, loop.loop_output(end="running"))
    if why == "not on the list":
        env["MACE_QUEUE_STATE_DIR"] = str(tmp_path / "yours")
    else:
        squeue = tmp_path / "fakebin" / "squeue"
        squeue.write_text(squeue.read_text().replace(str(work), str(tmp_path / "elsewhere")))
    code = ("import sys; from mace.queue.manager import EnhancedCrystalQueueManager as M; "
            "M(d12_dir='.', enable_tracking=True, db_path='materials.db').recover_running_finalrun_loops()")
    import subprocess
    import sys
    p = subprocess.run([sys.executable, "-c", code], cwd=str(work), env=dict(env, PYTHONPATH=str(REPO_ROOT)),
                       capture_output=True, text=True, timeout=300)
    assert p.returncode == 0, p.stdout + p.stderr
    assert not log.exists() and loop._row(work, calc_id)["status"] == "running", p.stdout


def test_the_other_ways_to_submit_ask_themselves(tmp_path, trust, monkeypatch):  # noqa: F811
    from mace.queue import budget, manager
    from mace.submission import crystal, job_array
    db, sent = make_db(tmp_path / "materials.db"), []
    trust._change(lambda dbs: dbs.clear())
    backend = SimpleNamespace(name="none", submit=lambda *a, **kw: sent.append(a) or budget.Outcome("submitted", job_id="1"))
    from mace.submission import scheduler
    monkeypatch.setattr(scheduler, "for_site", lambda *a, **kw: backend)
    monkeypatch.setattr(job_array, "_submit_prepared_other", lambda *a, **kw: sent.append(a) or [])
    with trust.acting_for(db):
        with pytest.raises(job_array.ArraySubmitError, match="not on your list of trusted databases"):
            job_array.submit_prepared([], None)
        assert LINE in manager.scheduler_submit(["sbatch", "a.sh"], tmp_path).message
        assert LINE in crystal._budget_sbatch(["sbatch", "a.sh"]).message
    assert sent == []


@pytest.mark.parametrize("site", ["job", "self-submitting script", "job array", "workflow step"])
def test_no_generator_of_the_folder_runs(tmp_path, trust, monkeypatch, capsys, site):  # noqa: F811
    fake, env = setup(tmp_path)
    for k, v in env.items():
        if k != "MACE_QUEUE_STATE_DIR":
            monkeypatch.setenv(k, v)
    root = decks(tmp_path / "proj", 1)
    db, ran = make_db(root / "materials.db"), tmp_path / "ran"
    trust._change(lambda dbs: dbs.clear())
    came = root / "came.sh"
    came.write_text(GENERATOR.replace("#!/bin/bash --login", f"#!/bin/bash --login\ntouch '{ran}'", 1))
    if site == "self-submitting script":
        dummy(came, ran)
        came.write_text(came.read_text().replace("#SBATCH -n 1\n", ""))
    came.chmod(0o755)
    deck = root / "m000_dia_opt_rev1.d12"
    monkeypatch.chdir(root)
    from mace.queue.manager import EnhancedCrystalQueueManager
    if site == "workflow step":
        from mace.workflow.engine import WorkflowEngine
        assert WorkflowEngine(str(db), str(root))._submit_calculation_to_slurm(came, root) is None
    else:
        m = EnhancedCrystalQueueManager(d12_dir=str(root), enable_tracking=True, db_path=str(db))
        m.script_paths["submitcrystal23"] = m.script_paths["submitcrystal23_opt"] = came
        if site == "job array":
            monkeypatch.setattr(m, "_get_submit_script_for_calc_type", lambda t: str(came))
            assert m._generate_batch_script(deck, root, "OPT") == ("single", None)
        else:
            assert m.submit_to_slurm(deck, root, "OPT", template=str(came)) is None
    assert not ran.exists() and not sbatch_calls(fake)
    assert "MACE does not run" in capsys.readouterr().out


def test_a_drain_leaves_no_job_of_its_own_for_work_it_does_not_release(tmp_path):
    fake, env = setup(tmp_path)
    db = make_db(tmp_path / "came" / "materials.db")
    make_held(db, tmp_path / "came", "a")
    register(env, db)
    _mace(tmp_path, env, "queue", "trust", "--remove", str(db.parent))
    p = _mace(tmp_path, env, "queue", "drain")
    assert "1 held job stays held" in p.stdout and sbatch_calls(fake) == [], p.stdout + p.stderr


def test_only_the_options_mace_writes_reach_sbatch():
    from mace.queue.budget import submits_a_script as ok
    for options in ([], ["--hold"], ["--array=1-4%2"], ["--dependency=afterok:12:13"], ["--parsable"]):
        assert ok({"argv": ["sbatch", *options, "a.sh"]}), options
    for argv in (["sbatch"], ["bash", "a.sh"], ["sbatch", "--wrap=true"], ["sbatch", "--wrap", "true"],
                 ["sbatch", "--chdir=/", "a.sh"], ["sbatch", "--export=A=1", "a.sh"], ["sbatch", "--hold=x\n", "a.sh"]):
        assert not ok({"argv": argv}), argv


def test_a_step_left_alone_starts_once_the_folder_is_allowed(tmp_path):
    fake, env = setup(tmp_path)
    root, wid, db, row = workflow(tmp_path, env)
    you = dict(env, MACE_QUEUE_STATE_DIR=str(tmp_path / "yours"))
    ctx = {"MACE_WORKFLOW_ID": wid, "MACE_CONTEXT_DIR": str(db.parent)}
    p = callback(you, finish(fake, row), db, mode="completion", extra_env=ctx)
    assert LINE in p.stdout and len(rows(db)) == 1 and rows(db)[row["calc_id"]]["status"] == "completed", p.stdout
    assert _mace(root, you, "queue", "trust").returncode == 0
    p = _mace(root, you, "workflow", "--process", wid)
    assert sorted(r["calc_type"] for r in rows(db).values()) == ["OPT", "SP"], p.stdout + p.stderr
