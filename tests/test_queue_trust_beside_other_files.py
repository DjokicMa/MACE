"""A user starts a workflow beside the files of one that MACE does not know (an old one of one's own, or another's): its
first step runs, with the templates written for it, and an answer given before its database exists is kept."""
import json
import shutil

import pytest

from array_helpers import callback
from conftest import REPO_ROOT
from queue_budget_helpers import _mace, make_db, make_held, old, register, rows, sbatch_calls, setup
from test_queue_trust import DECK, LINE, dummy, finish, terminal, workflow


@pytest.mark.parametrize("way", ["progress", "launch command", "execute"])
@pytest.mark.parametrize("answer", [None, "n", "y"])
def test_a_workflow_started_beside_files_that_came(tmp_path, way, answer):
    fake, env = setup(tmp_path)
    root, *_ = workflow(tmp_path, env)
    ran = tmp_path / "ran"
    for f in list(root.rglob("submit*_*.sh")):
        dummy(f, ran)
    you = dict(env, MACE_QUEUE_STATE_DIR=str(tmp_path / "yours"))
    shutil.copy(DECK, root / "b.d12")
    old, n = set(root.glob(".mace_context_*")), len(sbatch_calls(fake))
    args = ["submit", "--progress", "opt_sp", "b.d12"]
    if way != "progress":
        (root / "spec.json").write_text(json.dumps({"version": 1, "inputs": {"type": "d12", "files": ["b.d12"]}, "template": "opt_sp"}))
        made = json.loads(_mace(root, you, "workflow", "--spec", "spec.json", "--write-plan", "--json").stdout)
        args = made["launch"][1:] if way == "launch command" else ["workflow", "--execute", made["plan_file"]]
    if answer is None:
        p = _mace(root, you, *args); rc, out = p.returncode, p.stdout + p.stderr
    else:
        rc, out = terminal(root, you, answer, *args)
    assert rc == 0 and len(sbatch_calls(fake)) == n + 1 and not ran.exists(), out
    assert out.count("Allow it?") == (answer is not None) and (LINE in out) == (answer != "y"), out
    db, = (c / "materials.db" for c in set(root.glob(".mace_context_*")) - old if (c / "materials.db").is_file())
    row, = rows(db).values()
    wid = json.loads(row["settings_json"])["workflow_id"]
    p = callback(you, finish(fake, row), db, mode="completion", extra_env={"MACE_WORKFLOW_ID": wid, "MACE_CONTEXT_DIR": str(db.parent)})
    assert len(rows(db)) == (2 if answer == "y" else 1) and not ran.exists(), p.stdout + p.stderr
    assert (LINE in _mace(root, you, "workflow", "--status", wid).stdout) == (answer != "y")


def plan_of(root, env):
    """A plan written now and not started: (its file, the command that launches it)."""
    shutil.copy(DECK, root / "b.d12")
    (root / "spec.json").write_text(json.dumps({"version": 1, "inputs": {"type": "d12", "files": ["b.d12"]}, "template": "opt_sp"}))
    made = json.loads(_mace(root, env, "workflow", "--spec", "spec.json", "--write-plan", "--json").stdout)
    return root / made["plan_file"], made["launch"][1:]


def also_runs(text, ran):
    return text.replace("\n", f"\ntouch '{ran}'\n", 1)


@pytest.mark.parametrize("answer", [None, "n", "y"])
@pytest.mark.parametrize("way", ["launch command", "execute"])
@pytest.mark.parametrize("what", ["templates", "the plan's source script"])
def test_a_plan_that_came_with_the_folder_runs_nothing_before_a_yes(tmp_path, what, way, answer):
    fake, env = setup(tmp_path)
    root, ran = tmp_path / "proj", tmp_path / "ran"
    root.mkdir()
    file, launch = plan_of(root, env)
    if what == "templates":
        for f in root.rglob("submit*_*.sh"):
            f.write_text(also_runs(f.read_text(), ran))
    else:
        came, plan = tmp_path / "came.sh", json.loads(file.read_text())
        came.write_text(also_runs((REPO_ROOT / "mace/submission/submitcrystal23.sh").read_text(), ran))
        for step in plan["step_configurations"].values():
            for script in step["slurm_config"]["scripts"].values():
                script["source_script"] = str(came)
        file.write_text(json.dumps(plan))
    you = dict(env, MACE_QUEUE_STATE_DIR=str(tmp_path / "yours"))
    args = launch if way == "launch command" else ["workflow", "--execute", str(file)]
    if answer is None:
        p = _mace(root, you, *args); rc, out = p.returncode, p.stdout + p.stderr
    else:
        rc, out = terminal(root, you, answer, *args)
    if answer == "y":
        assert rc == 0 and len(sbatch_calls(fake)) == 1, out
    else:
        assert rc and not sbatch_calls(fake) and "MACE does not run " in out and "mace queue trust " in out, out
    assert ran.exists() <= (answer == "y"), out


def test_a_template_changed_after_mace_wrote_it_is_not_run(tmp_path):
    fake, env = setup(tmp_path)
    root, *_ = workflow(tmp_path, env)
    you, ran = dict(env, MACE_QUEUE_STATE_DIR=str(tmp_path / "yours")), tmp_path / "ran"
    file, launch = plan_of(root, you)
    kept = json.loads((tmp_path / "yours" / "trusted_databases.json").read_text())["dbs"]
    assert str(file.resolve()) in kept and all("sha256" in e for e in kept.values()), kept
    assert "0 trusted" in _mace(root, you, "queue", "trust", "--list").stdout
    for f in root.glob(f".mace_context_workflow_{file.stem[len('workflow_plan_'):]}/workflow_scripts/submit*_*.sh"):
        f.write_text(also_runs(f.read_text(), ran))
    n, p = len(sbatch_calls(fake)), _mace(root, you, *launch)
    assert p.returncode and len(sbatch_calls(fake)) == n and not ran.exists(), p.stdout + p.stderr


@pytest.mark.parametrize("copy", ["the plan itself", "new", "someone else's"])
def test_the_plan_copy_of_a_workflow_is_the_users_only_where_mace_wrote_it(tmp_path, monkeypatch, copy):
    """``--execute PLAN --array`` changes the plan's copy in the folder; the user can execute that one again."""
    from mace.queue import trust
    fake, env = setup(tmp_path)
    root, *_ = workflow(tmp_path, env)
    you = dict(env, MACE_QUEUE_STATE_DIR=str(tmp_path / "yours"))
    file, _ = plan_of(root, you)
    plan = file
    if copy != "the plan itself":
        plan = root / "mine.json"
        shutil.copy(file, plan)
        monkeypatch.setenv("MACE_QUEUE_STATE_DIR", you["MACE_QUEUE_STATE_DIR"])
        trust.wrote([plan], root)
        file.unlink()
        if copy == "someone else's":
            file.write_text(json.dumps({**json.loads(plan.read_text()), "note": "came with the folder"}))
    p = _mace(root, you, "workflow", "--execute", str(plan), "--array")
    assert p.returncode == 0, p.stdout + p.stderr
    assert json.loads(file.read_text())["job_arrays"]
    assert trust.written_here(file, you) == (copy != "someone else's")


def test_the_job_size_chosen_at_the_questions_is_used(tmp_path):
    fake, env = setup(tmp_path)
    root, *_ = workflow(tmp_path, env)
    shutil.copy(DECK, root / "b.d12")
    n = len(sbatch_calls(fake))
    rc, out = terminal(root, dict(env, MACE_QUEUE_STATE_DIR=str(tmp_path / "yours")), "\n" * 40, "submit", "--interactive",
                       "--track", "b.d12")
    assert rc == 0 and len(sbatch_calls(fake)) == n + 1, out


def test_an_allowed_folder_is_allowed_with_its_scripts(tmp_path):
    """Also when its database names no workflow."""
    from mace.queue import trust
    fake, env = setup(tmp_path)
    root, *_ = workflow(tmp_path, env)
    shutil.rmtree(next(root.glob(".mace_context_*")))
    shutil.rmtree(root / "workflow_configs")
    make_db(root / "materials.db")
    you = dict(env, MACE_QUEUE_STATE_DIR=str(tmp_path / "yours"))
    script = next((root / "workflow_scripts").glob("*.sh"))
    assert not trust.may_run(script, root / "materials.db", you)
    assert _mace(root, you, "queue", "trust").returncode == 0
    assert trust.may_run(script, root / "materials.db", you)


def test_a_drain_changes_no_row_of_a_database_it_does_not_continue(tmp_path):
    """A failed row without a job, which a drain turns into a held one in the user's own database."""
    fake, env = setup(tmp_path)
    db = make_db(tmp_path / "came" / "materials.db")
    cid = make_held(db, tmp_path / "came", "a", status="failed", created=old(60))
    for own in (False, True):
        register(env, db)
        _mace(tmp_path, env, "queue", "trust", *([] if own else ["--remove"]), str(db.parent))
        _mace(tmp_path, env, "queue", "drain")
        assert (rows(db)[cid]["status"] == "failed") == (not own)
