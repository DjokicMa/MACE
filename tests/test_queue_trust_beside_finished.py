"""An older workflow of the folder had finished when MACE was updated, so it is not on the list: what a user starts there
afterwards, by mace submit --track, MCP or the GUI's workflow builder, still runs."""
import shutil
import sqlite3

import pytest

from array_helpers import job_submit
from conftest import REPO_ROOT
from queue_budget_helpers import rows, sbatch_calls
from test_queue_trust import LINE
from test_queue_trust_start_routes import DECK, KILLED, Account


def older(user, root):
    """A finished workflow of the release: its files, no list, and nothing in the registry."""
    user.mace(root, "submit", "--progress", "opt_sp", "dia.d12")
    db, = root.glob(".mace_context_*/materials.db")
    with sqlite3.connect(db) as c:
        c.execute("UPDATE calculations SET status='completed'")
    c.close()
    for r in user.fake.records():
        user.fake.remove_record(r["id"])
    for p in user.home.rglob("trusted_databases.json"):
        p.unlink()
    for p in user.home.rglob("active_workflows.json"):
        p.write_text('{"dbs": {}}')
    user.said = ""
    return db


def end(user, output=None):
    """The job ends in a database that is not on the list: recorded, and nothing follows; once allowed, the next does."""
    n = len(sbatch_calls(user.fake))
    log = user.job(output)
    assert len(sbatch_calls(user.fake)) == n and LINE in log, log


@pytest.mark.parametrize("allowed", [False, True])
def test_submit_track(tmp_path, allowed):
    user = Account(tmp_path)
    root = user.folder()
    older(user, root)
    shutil.copy(DECK, root / "b.d12")
    if allowed:
        user.mace(root, "queue", "trust")
    n = len(sbatch_calls(user.fake))
    p = user.mace(root, "submit", "--track", "b.d12")
    assert len(sbatch_calls(user.fake)) == n + 1 and (LINE in p.stdout) == (not allowed), p.stdout + p.stderr
    if not allowed:
        end(user, KILLED)
        assert [r["status"] for r in rows(root / "materials.db").values()] == ["failed"]


@pytest.mark.parametrize("allowed", [False, True])
@pytest.mark.parametrize("args", [{"progress": "opt_sp"}, {"track": True}, {}])
def test_mcps_submit(tmp_path, args, allowed):
    user = Account(tmp_path)
    root = user.folder()
    older(user, root)
    shutil.copy(DECK, root / "b.d12")
    if allowed:
        user.mace(root, "queue", "trust")
    n = len(sbatch_calls(user.fake))
    said = job_submit(root, user.env, paths=[str(root / "b.d12")], confirm=True, **args)
    assert len(sbatch_calls(user.fake)) == n + 1, said
    if args.get("progress"):
        assert ("does not continue" in said) == (not allowed), said
        db = max(root.glob(".mace_context_*/materials.db"), key=lambda d: d.stat().st_ctime)
        if allowed:
            user.goes_on(db, jobs=n + 2)
        else:
            end(user)


@pytest.mark.parametrize("allowed", [False, True])
def test_the_guis_workflow_builder(tmp_path, monkeypatch, allowed):
    monkeypatch.syspath_prepend(str(REPO_ROOT / "tests" / "gui"))
    import submit_util as SU
    import test_workflow_builder_api as builder
    s = SU.Served(tmp_path, MACE_SITE_CONFIG="none")
    try:
        user = Account(tmp_path, s.fake, s.env)
        user.env.update(XDG_CONFIG_HOME=str(tmp_path / "xdg"))
        root = s.root / "p"
        root.mkdir()
        shutil.copy(DECK, root / "dia.d12")
        older(user, root)
        for p in tmp_path.rglob("trusted_databases.json"):
            p.unlink()
        for p in tmp_path.rglob("active_workflows.json"):
            p.write_text('{"dbs": {}}')
        shutil.copytree(REPO_ROOT / "tests" / "data" / "existing_calcs", root, ignore=shutil.ignore_patterns("*.out"), dirs_exist_ok=True)
        if allowed:
            user.mace(root, "queue", "trust")
        draft = {"inputs": {"type": "d12", "files": ["p/fresh_opt.d12"]}, "label": "x", "template": "opt_sp",
                 "sequence": ["OPT", "SP"], "steps": {}, "execution": {}}
        n = len(sbatch_calls(s.fake))
        st, prev = builder._preview(s, draft)
        assert [x["step"] for x in prev["projected"]] == (["SP_2"] if allowed else []), prev
        said = [w for w in prev["warnings"] if w.startswith("The later steps are not previewed") and "mace queue trust " in w]
        assert len(said) == (not allowed), prev["warnings"]
        st, res = builder._run(s, prev["preview_id"])
        assert st == 200 and res["code"] == 0 and len(sbatch_calls(s.fake)) == n + 1, res
        assert ("does not continue" in res["log"]) == (not allowed), res["log"]
        db = root / f".mace_context_{res['workflow_id']}" / "materials.db"
        if allowed:
            user.said += res["log"]
            user.goes_on(db, jobs=n + 2)
        else:
            end(user)
    finally:
        s.stop()


def test_a_folder_with_a_plan_and_no_database_can_be_allowed(tmp_path):
    user = Account(tmp_path)
    root = user.folder()
    shutil.rmtree(older(user, root).parent)
    shutil.copy(DECK, root / "b.d12")
    user.mace(root, "queue", "trust")
    user.mace(root, "submit", "--progress", "opt_sp", "b.d12")
    db, = root.glob(".mace_context_*/materials.db")
    user.goes_on(db, jobs=3)
    assert user.mace(tmp_path, "queue", "trust", str(tmp_path / "home"), ok=False).returncode == 2
