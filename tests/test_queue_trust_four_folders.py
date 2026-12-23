"""Every route that runs, submits or starts something, in the four kinds of folder: only inputs and scripts that came;
the user's own; someone else's, with a database and workflow files; the user's own database with foreign files put beside
it later. What came never runs on this machine and is submitted only where the user's list allows it. Fake SLURM; the
scripts are harmless dummies that write a file, in their first line."""
import contextlib
import json
import shutil
import sqlite3
from pathlib import Path

import pytest

from array_helpers import callback, job_submit
from conftest import REPO_ROOT
from queue_budget_helpers import _mace, make_db, make_held, rows, sbatch_calls, setup
from test_queue_trust import DECK, KILLED, finish
from test_queue_trust_beside_other_files import also_runs, plan_of

FOLDERS = ["only inputs and scripts", "own", "foreign", "own database, foreign files"]
GENERATOR = (REPO_ROOT / "mace/submission/submitcrystal23.sh").read_text()


def fill(tmp, kind, env, fake, root=None):
    """(the folder, its plan's file): ``dia.sh``, a plan and, where the kind has them, templates and a database."""
    root, ran = root or tmp / "proj", tmp / "ran"
    plan = root / "plan.json"
    root.mkdir()
    shutil.copy(DECK, root / "dia.d12")
    if kind == "own":
        shutil.copy(DECK, root / "first.d12")
        assert _mace(root, env, "submit", "--progress", "opt_sp", "first.d12").returncode == 0
        return root, plan_of(root, env)[0]
    if kind == "own database, foreign files":
        shutil.copy(DECK, root / "first.d12")
        assert _mace(root, env, "submit", "--track", "first.d12").returncode == 0
    (root / "dia.sh").write_text(also_runs(GENERATOR, ran))
    theirs = tmp / "theirs"
    theirs.mkdir()
    file, _ = plan_of(theirs, dict(env, MACE_QUEUE_STATE_DIR=str(tmp / "their_state")))
    came = json.loads(file.read_text().replace(str(theirs), str(root)))
    shutil.copy(DECK, root / "b.d12")
    for step in came["step_configurations"].values():
        for script in step.get("slurm_config", {}).get("scripts", {}).values():
            script["source_script"] = str(root / "dia.sh")
    if kind != FOLDERS[0]:
        shutil.copytree(theirs / "workflow_scripts", root / "workflow_scripts")
        for script in (root / "workflow_scripts").iterdir():
            script.write_text(also_runs(script.read_text(), ran))
        plan = root / "workflow_configs" / file.name
        plan.parent.mkdir()
    plan.write_text(json.dumps(came))
    if kind == "foreign":
        make_held(make_db(root / "materials.db"), root, "held", workflow_id="w1")
        (root / "held" / "held.sh").write_text((root / "dia.sh").read_text())
    return root, plan


def foreign_jobs(fake, ran):
    """The submitted scripts that came with the folder."""
    return [c["argv"][-1] for c in sbatch_calls(fake) if str(ran) in (Path(c["cwd"]) / c["argv"][-1]).read_text()]


ROUTES = {"submit": ["submit", "dia.d12"], "submit folder": ["submit", "."], "track": ["submit", "--track", "dia.d12"],
          "array": ["submit", "--array", "."], "progress": ["submit", "--progress", "opt_sp", "dia.d12"],
          "execute": ["workflow", "--execute"], "drain": ["queue", "drain"], "recover": ["recover", "--action", "recover"],
          "quick start": ["workflow", "--quick-start", "--d12-dir", ".", "--workflow", "opt_sp"], "run": ["run", "dia.d12"],
          "MCP": {}, "MCP progress": {"progress": "opt_sp"}}


@pytest.mark.parametrize("kind", FOLDERS)
@pytest.mark.parametrize("route", ROUTES)
def test_what_came_does_not_run_here(tmp_path, route, kind):
    fake, env = setup(tmp_path)
    root, plan = fill(tmp_path, kind, env, fake)
    ran, n = tmp_path / "ran", len(sbatch_calls(fake))
    if route.startswith("MCP"):
        out = job_submit(root, env, paths=[str(root / "dia.d12")], confirm=True, **ROUTES[route])
    else:
        p = _mace(root, env, *ROUTES[route], *([str(plan)] if route == "execute" else []))
        out = p.stdout + p.stderr
        if route != "run":              # (no CRYSTAL here)
            refused = route == "execute" and kind != "own" or \
                kind == "foreign" and route in ("submit", "submit folder", "track", "array", "recover")
            assert (p.returncode != 0) == refused, out
    assert not ran.exists(), out
    # the job script beside the input goes to the scheduler, but not from a folder that is someone else's
    beside = route in ("submit", "submit folder", "track", "array", "MCP") and kind in (FOLDERS[0], FOLDERS[3])
    assert bool(foreign_jobs(fake, ran)) == beside, out
    if route in ("drain", "recover", "run", "execute") and kind != "own" or kind == "foreign" and route == "MCP":
        assert len(sbatch_calls(fake)) == n, out


@pytest.mark.parametrize("ends", ["well", "killed"])
@pytest.mark.parametrize("kind", FOLDERS)
@pytest.mark.parametrize("route", ["track", "progress"])
def test_nor_when_a_job_of_the_users_ends(tmp_path, route, kind, ends):
    """The next step and the recovery look at the same files again."""
    fake, env = setup(tmp_path)
    root, _ = fill(tmp_path, kind, env, fake)
    ran = tmp_path / "ran"
    p = _mace(root, env, *ROUTES[route], *(["--overwrite-sh"] if kind == "foreign" and route == "track" else []))
    assert p.returncode == 0, p.stdout + p.stderr
    stops = route == "progress" and kind in FOLDERS[2:]     # beside workflow files of someone else: said at once
    assert ("mace queue trust" in p.stdout + p.stderr) == (stops or kind == "foreign"), p.stdout + p.stderr
    db = max([root / "materials.db", *root.glob(".mace_context_*/materials.db")],
             key=lambda d: d.stat().st_mtime if d.exists() else 0) if route == "progress" else root / "materials.db"
    row = [r for r in rows(db).values() if r["slurm_job_id"]][-1]
    there = finish(fake, row)
    if ends == "killed":
        Path(row["input_file"]).with_suffix(".out").write_text(KILLED)
    before = len(foreign_jobs(fake, ran))
    q = callback(env, there, db)
    assert not ran.exists(), q.stdout
    # (a job script that the user submitted is submitted again with more memory)
    assert len(foreign_jobs(fake, ran)) == before or (ends == "killed" and before), q.stdout
    if route == "progress" and ends == "well":          # the second and last step: the end of the workflow
        row = [r for r in rows(db).values() if r["slurm_job_id"]][-1]
        assert row["calc_type"] == ("OPT" if stops else "SP"), q.stdout
        if stops:
            assert "mace queue trust" in q.stdout, q.stdout
            return
        q = callback(env, finish(fake, row), db)
        assert not ran.exists() and not foreign_jobs(fake, ran), q.stdout


@pytest.mark.parametrize("mode", ["submit_new", "full_check", "early_failure"])
@pytest.mark.parametrize("kind", FOLDERS)
def test_nor_in_a_cycle_of_the_queue_manager(tmp_path, mode, kind):
    fake, env = setup(tmp_path)
    root, _ = fill(tmp_path, kind, env, fake)
    ran = tmp_path / "ran"
    p = callback(env, root, root / "materials.db", mode)
    assert not ran.exists() and "Traceback" not in p.stdout, p.stdout
    assert not foreign_jobs(fake, ran) or kind != "foreign", p.stdout


@pytest.mark.parametrize("kind", FOLDERS)
def test_nor_in_the_gui(tmp_path, monkeypatch, kind):
    monkeypatch.syspath_prepend(str(REPO_ROOT / "tests" / "gui"))
    import submit_util as SU
    s = SU.Served(tmp_path / "gui")
    try:
        env = dict(s.env, XDG_CONFIG_HOME=str(tmp_path / "gui" / "xdg"))
        fill(tmp_path, kind, env, s.fake, s.root / "p")
        n, ran = len(s.calls("sbatch")), tmp_path / "ran"
        for options in ({}, {"managed": True}, {"progress": "opt_sp"}):
            st, prev = s.preview(["p/dia.d12"], options=options)
            assert st == 200 and not ran.exists() and len(s.calls("sbatch")) == n, prev
            if not options.get("progress"):
                # (known limit: nothing is said of a file put into the user's own folder later)
                assert (prev["scripts_came"], prev["scripts_refused"]) == {
                    FOLDERS[0]: (1, 0), "foreign": (0, 1)}.get(kind, (0, 0)), prev
        st, answer = s.run(s.preview(["p/dia.d12"], options={"managed": True})[1]["preview_id"])
        assert (st == 409) == (kind == "foreign") and not ran.exists(), answer
        assert len(s.calls("sbatch")) == n + (kind != "foreign"), answer
    finally:
        s.stop()


# ------------------------------------------------------------------ the database itself
def held(tmp_path, env):
    root = tmp_path / "proj"
    root.mkdir()
    shutil.copy(DECK, root / "dia.d12")
    assert _mace(root, env, "submit", "--track", "dia.d12").returncode == 0
    return root, root / "materials.db"


def number(db):
    with contextlib.closing(sqlite3.connect(db)) as conn:
        return conn.execute("PRAGMA application_id").fetchone()[0]


def entries(env):
    return json.loads((Path(env["MACE_QUEUE_STATE_DIR"]) / "trusted_databases.json").read_text())["dbs"]


@pytest.mark.parametrize("marked", [True, False])
def test_a_database_copied_over_ones_own_is_another_one(tmp_path, marked):
    """``cp`` keeps the file and its inode; its held job is not submitted before a yes."""
    fake, env = setup(tmp_path)
    root, db = held(tmp_path, env)
    came = make_db(tmp_path / "came" / "materials.db")
    make_held(came, tmp_path / "came", "h")
    with sqlite3.connect(came) as conn:
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")     # (all of it in the one file that is copied)
    conn.close()
    if marked:                              # by its own user's MACE
        assert _mace(came.parent, dict(env, MACE_QUEUE_STATE_DIR=str(tmp_path / "theirs")), "queue", "trust").returncode == 0
        assert number(came) not in (0, number(db))
    inode = db.stat().st_ino
    for f in root.glob("materials.db-*"):
        f.unlink()
    shutil.copyfile(came, db)
    n = len(sbatch_calls(fake))
    p = _mace(root, env, "queue", "drain")
    assert db.stat().st_ino == inode and len(sbatch_calls(fake)) == n, p.stdout
    p = _mace(root, env, "submit", "--track", "--overwrite-sh", "dia.d12")
    assert f"mace queue trust {root}" in p.stdout + p.stderr, p.stdout + p.stderr
    assert _mace(root, env, "queue", "trust").returncode == 0
    n = len(sbatch_calls(fake))
    assert _mace(root, env, "queue", "drain").returncode == 0 and len(sbatch_calls(fake)) == n + 1


@pytest.mark.parametrize("readonly", [False, True])
def test_a_trusted_database_of_before_gets_its_number_quietly(tmp_path, readonly):
    fake, env = setup(tmp_path)
    root, db = held(tmp_path, env)
    assert entries(env)[str(db)]["id"] == number(db) != 0
    with sqlite3.connect(db) as conn:       # as the version before left both
        conn.execute("PRAGMA application_id = 0")
        schema = list(conn.execute("SELECT * FROM sqlite_master"))
    conn.close()
    file = Path(env["MACE_QUEUE_STATE_DIR"]) / "trusted_databases.json"
    file.write_text(json.dumps({"dbs": {k: {a: b for a, b in e.items() if a != "id"} for k, e in entries(env).items()}}))
    if readonly:
        db.chmod(0o444)
    p = _mace(root, env, "database", "--action", "stats")
    q = _mace(root, env, "queue", "trust", "--list")
    assert p.returncode == 0 and str(db) in q.stdout and "Traceback" not in p.stderr, p.stdout + p.stderr
    if readonly:
        assert number(db) == 0 and "id" not in entries(env)[str(db)]
        return
    shutil.copy(DECK, root / "b.d12")
    p = _mace(root, env, "submit", "--track", "b.d12")
    assert p.returncode == 0 and "queue trust" not in p.stdout + p.stderr, p.stdout + p.stderr
    assert entries(env)[str(db)]["id"] == number(db) != 0
    with sqlite3.connect(db) as conn:       # nothing of the schema changed: an older MACE reads it as before
        assert list(conn.execute("SELECT * FROM sqlite_master")) == schema
    conn.close()


def test_the_number_where_nothing_can_be_written_or_locked(tmp_path, monkeypatch):
    fake, env = setup(tmp_path)
    root, db = held(tmp_path, dict(env, MACE_DB_LOCKING="degraded"))
    assert entries(env)[str(db)]["id"] == number(db) != 0 and not list(root.glob("*.mace-writer.lock"))
    from mace.queue import trust
    state = {"MACE_QUEUE_STATE_DIR": env["MACE_QUEUE_STATE_DIR"]}
    other = make_db(tmp_path / "came" / "materials.db")
    for p in (db, other):
        with contextlib.closing(sqlite3.connect(p)) as conn:
            conn.execute("PRAGMA journal_mode = WAL")
    root.chmod(0o555)                       # SQLite opens no WAL database here
    try:
        assert trust.trusted(db, env=state)
        db.write_bytes(other.read_bytes())
        assert not trust.trusted(db, env=state)
    finally:
        root.chmod(0o755)


@pytest.mark.parametrize("how", ["renamed", "copied"])
def test_an_own_folder_moved_is_asked_about_once(tmp_path, how):
    fake, env = setup(tmp_path)
    root, db = held(tmp_path, env)
    new = tmp_path / "elsewhere"
    root.rename(new) if how == "renamed" else shutil.copytree(root, new)
    assert _mace(new, env, "queue", "trust").returncode == 0
    assert entries(env)[str(new / "materials.db")]["id"] == number(new / "materials.db") != 0
    shutil.copy(DECK, new / "b.d12")
    p = _mace(new, env, "submit", "--track", "b.d12")
    assert p.returncode == 0 and "queue trust" not in p.stdout + p.stderr, p.stdout + p.stderr
