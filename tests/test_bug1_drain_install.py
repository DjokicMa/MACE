"""The queue drain's install scope (mace/queue/budget.py): one registry per user is shared by every
MACE install of that user (one home folder on a cluster), and a drain releases held work only in the
databases its own install registered, in the databases named to it, and in an entry an earlier MACE
registered (no install recorded) whose held job scripts record this install as MACE_SUBMIT_HOME.

Two installs are two copies of the working tree's ``mace/`` and ``mace_cli`` under ``tmp_path``, run as
subprocesses (``python <copy>/mace_cli``), with one shared MACE_QUEUE_STATE_DIR and the logging fake
SLURM first on PATH."""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from conftest import REPO_ROOT
from queue_budget_helpers import held_rows, make_db, make_held, old, sbatch_calls, setup

IGNORE = shutil.ignore_patterns("__pycache__", "*.pyc")


@pytest.fixture(scope="module")
def installs(tmp_path_factory):
    """Two MACE installs: copies of this tree's mace/ and mace_cli (the files a drain runs)."""
    base = tmp_path_factory.mktemp("installs")
    out = {}
    for name in ("a", "b"):
        root = base / name
        shutil.copytree(REPO_ROOT / "mace", root / "mace", ignore=IGNORE)
        shutil.copy2(REPO_ROOT / "mace_cli", root / "mace_cli")
        out[name] = root.resolve()
    return out


def run(install, env, *args, cwd):
    return subprocess.run([sys.executable, str(install / "mace_cli"), "--no-banner", *args], cwd=str(cwd),
                          env=env, capture_output=True, text=True, timeout=600)


def py(install, env, code, cwd):
    """``code`` in a Python that imports the install's own mace (-I: no PYTHONPATH, no user site)."""
    p = subprocess.run([sys.executable, "-I", "-c", f"import sys; sys.path.insert(0, {str(install)!r}); " + code],
                       cwd=str(cwd), env=env, capture_output=True, text=True, timeout=600)
    assert p.returncode == 0, p.stdout + p.stderr
    return p.stdout


def register_from(install, env, db, cwd):
    py(install, env, f"from mace.queue import budget; budget.register({str(db)!r})", cwd)


def registry(env):
    return json.loads((Path(env["MACE_QUEUE_STATE_DIR"]) / "active_workflows.json").read_text())["dbs"]


def write_old_entry(env, db):
    """An entry as MACE 1.1.6 wrote it: no install."""
    path = Path(env["MACE_QUEUE_STATE_DIR"]) / "active_workflows.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.loads(path.read_text()) if path.is_file() else {}
    data.setdefault("dbs", {})[str(Path(db).resolve())] = {"registered": "2026-11-01T00:00:00",
                                                          "seen": "2026-11-01T00:00:00"}
    path.write_text(json.dumps(data))


def pin_scripts(db, home):
    """The held rows' job scripts record ``home`` as their install (the line INSTALL PIN writes)."""
    for r in held_rows(db):
        sub = json.loads(r["settings_json"])["held_submit"]
        script = Path(sub["cwd"]) / sub["argv"][-1]
        text = script.read_text().split("\n")
        if home is not None:
            text.insert(1, f"MACE_SUBMIT_HOME='{home}'")
        script.write_text("\n".join(text))


def held_db(tmp_path, name, n=2, home=None):
    db = make_db(tmp_path / name / "materials.db")
    for i in range(n):
        make_held(db, tmp_path / name, f"{name}{i}", since=old(30 - i))
    pin_scripts(db, home)
    return db


def dry(install, env, tmp_path, *extra):
    p = run(install, env, "queue", "drain", "--dry-run", "--json", *extra, cwd=tmp_path)
    assert p.returncode == 0, p.stdout + p.stderr
    return sorted({Path(r["db"]).parent.name for r in json.loads(p.stdout)["released"]})


# (1) two installs, one registry: each drains its own databases; a named database is always drained
def test_each_install_drains_only_its_own_databases(tmp_path, installs):
    fake, env = setup(tmp_path, site_text="[queue]\nbudget = 50\n")
    a_db, b_db = held_db(tmp_path, "adb"), held_db(tmp_path, "bdb")
    register_from(installs["a"], env, a_db, tmp_path)
    register_from(installs["b"], env, b_db, tmp_path)
    reg = registry(env)
    assert reg[str(a_db.resolve())]["install"] == str(installs["a"])
    assert reg[str(b_db.resolve())]["install"] == str(installs["b"])
    assert dry(installs["a"], env, tmp_path) == ["adb"]
    assert dry(installs["b"], env, tmp_path) == ["bdb"]
    assert dry(installs["b"], env, tmp_path, "--db", str(a_db)) == ["adb", "bdb"]      # named: explicit


# (2) old entries (no install): stamped from their held scripts, or when named
def test_old_entries_go_to_the_install_their_held_scripts_name(tmp_path, installs):
    fake, env = setup(tmp_path, site_text="[queue]\nbudget = 50\n")
    a, b = installs["a"], installs["b"]
    pinned = held_db(tmp_path, "pinned", home=a)            # held scripts written by install a
    unpinned = held_db(tmp_path, "unpinned")               # scripts that record no install
    mixed = held_db(tmp_path, "mixed", home=a)
    sub = json.loads(held_rows(mixed)[0]["settings_json"])["held_submit"]
    script = Path(sub["cwd"]) / sub["argv"][-1]
    script.write_text(script.read_text().replace(f"MACE_SUBMIT_HOME='{a}'", f"MACE_SUBMIT_HOME='{b}'"))
    for db in (pinned, unpinned, mixed):
        write_old_entry(env, db)
    # b never takes pinned (its scripts name a), unpinned (none) or mixed (they disagree)
    p = run(b, env, "queue", "drain", cwd=tmp_path)
    assert p.returncode == 0, p.stdout + p.stderr
    assert len(held_rows(pinned)) == 2 and len(held_rows(unpinned)) == 2 and len(held_rows(mixed)) == 2
    assert all("install" not in e for e in registry(env).values())
    # a's drain with no database named (the sentinel's call form) releases pinned and stamps it
    p = run(a, env, "queue", "drain", cwd=tmp_path)
    assert p.returncode == 0, p.stdout + p.stderr
    assert not held_rows(pinned)
    assert len(held_rows(unpinned)) == 2 and len(held_rows(mixed)) == 2
    reg = registry(env)
    assert reg[str(pinned.resolve())]["install"] == str(a)
    assert "install" not in reg[str(unpinned.resolve())] and "install" not in reg[str(mixed.resolve())]
    # unpinned is drained once its own path is named (the completion callback's call form), which stamps it
    p = run(b, env, "queue", "drain", "--db", str(unpinned), cwd=tmp_path)
    assert p.returncode == 0, p.stdout + p.stderr
    assert not held_rows(unpinned)
    assert registry(env)[str(unpinned.resolve())]["install"] == str(b)
    # after the stamp: drained by b only
    make_held(unpinned, tmp_path / "unpinned", "later", since=old(1))
    assert dry(a, env, tmp_path) == []
    assert dry(b, env, tmp_path) == ["unpinned"]


# (3) mace queue status names what it leaves to other installs
def test_status_counts_other_installs_entries(tmp_path, installs):
    fake, env = setup(tmp_path, site_text="[queue]\nbudget = 50\n")
    a, b = installs["a"], installs["b"]
    own = held_db(tmp_path, "own")
    other = held_db(tmp_path, "other")
    older = held_db(tmp_path, "older")
    claimable = held_db(tmp_path, "claimable", home=a)
    register_from(a, env, own, tmp_path)
    register_from(b, env, other, tmp_path)
    write_old_entry(env, older)
    write_old_entry(env, claimable)
    p = run(a, env, "queue", "status", "--json", cwd=tmp_path)
    assert p.returncode == 0, p.stdout + p.stderr
    st = json.loads(p.stdout)
    assert st["other_installs"] == 2
    assert sorted(Path(d).parent.name for d in st["databases"]) == ["claimable", "own"]
    assert st["held"] == {"budget": 4}
    p = run(a, env, "queue", "status", cwd=tmp_path)
    assert p.returncode == 0, p.stdout + p.stderr
    assert ("Held: 4 here (4 queue budget full); 4 in 2 databases of another MACE install (not drained from "
            "here):") in p.stdout.splitlines(), p.stdout
    assert "install" not in registry(env)[str(claimable.resolve())]          # status writes nothing
    p = run(b, env, "queue", "status", "--json", cwd=tmp_path)
    assert json.loads(p.stdout)["other_installs"] == 3
    # one install only: no line
    (tmp_path / "solo").mkdir()
    fake2, env2 = setup(tmp_path / "solo", site_text="[queue]\nbudget = 50\n")
    register_from(a, env2, held_db(tmp_path / "solo", "x"), tmp_path)
    p = run(a, env2, "queue", "status", cwd=tmp_path)
    assert p.returncode == 0 and "another MACE install" not in p.stdout, p.stdout + p.stderr


# (4b) another install's queued job does not stop this install's sentinel: that job's end drains only its own
# install's databases, so this install's held work needs its own sentinel
def test_another_installs_queued_job_leaves_the_sentinel_to_this_install(tmp_path, installs):
    fake, env = setup(tmp_path, site_text="[queue]\nbudget = 1\nlimit = 10\n")
    a, b = installs["a"], installs["b"]
    b_db, a_db = held_db(tmp_path, "bdb", n=1), held_db(tmp_path, "adb", n=2)
    register_from(b, env, b_db, tmp_path)
    register_from(a, env, a_db, tmp_path)
    p = run(b, env, "queue", "drain", "--json", cwd=tmp_path)          # b's job is queued: the budget is full
    assert p.returncode == 0 and len(json.loads(p.stdout)["released"]) == 1, p.stdout + p.stderr
    p = run(a, env, "queue", "drain", "--json", cwd=tmp_path)
    rep = json.loads(p.stdout)
    assert rep["released"] == [] and rep["held"] == {"budget": 2}, p.stdout
    # b's job ends with a drain of b's databases only: nothing but a's own sentinel releases a's work
    assert (rep["sentinel"] or {}).get("state") in ("submitted", "queued"), rep["sentinel"]


# (4c) each install keeps its own sentinel marker (REV-P2-A nit 24): b's sentinel does not replace the marker of
# the one a submitted, so with the queue unreadable a's drain still knows its own sentinel and submits no second one
def test_each_install_keeps_its_own_sentinel_marker(tmp_path, installs):
    fake, env = setup(tmp_path, others=1, site_text="[queue]\nbudget = 1\nlimit = 10\n")
    a, b = installs["a"], installs["b"]
    a_db, b_db = held_db(tmp_path, "adb", n=1), held_db(tmp_path, "bdb", n=1)
    register_from(a, env, a_db, tmp_path)
    register_from(b, env, b_db, tmp_path)
    sentinels = {}
    for name, install in (("a", a), ("b", b)):
        p = run(install, env, "queue", "drain", "--json", cwd=tmp_path)
        rep = json.loads(p.stdout)
        assert rep["released"] == [] and (rep["sentinel"] or {}).get("state") == "submitted", p.stdout + p.stderr
        sentinels[name] = rep["sentinel"]["job_id"]
    assert sentinels["a"] != sentinels["b"]
    fake.update(fail={"squeue": "slurm_load_jobs error: Socket timed out",
                      "scontrol": "slurm_load_assoc_mgr error: Socket timed out"})
    p = run(a, env, "queue", "drain", "--json", cwd=tmp_path)
    rep = json.loads(p.stdout)
    assert rep["sentinel"] == {"state": "queued", "job_id": sentinels["a"], "note": "the queue could not be read"}, \
        p.stdout + p.stderr


# (2b) a database named with --db whose held job scripts record another install: drained once (released into this
# install's free slots, as --db says), never stamped; that install's own drain still takes it
def test_a_named_database_of_another_install_is_drained_and_keeps_no_install(tmp_path, installs):
    fake, env = setup(tmp_path, site_text="[queue]\nbudget = 50\n")
    a, b = installs["a"], installs["b"]
    theirs = held_db(tmp_path, "theirs", home=a)             # held job scripts written by install a
    write_old_entry(env, theirs)
    p = run(b, env, "queue", "drain", "--db", str(theirs), cwd=tmp_path)
    assert p.returncode == 0, p.stdout + p.stderr
    assert not held_rows(theirs)
    assert len(sbatch_calls(fake)) == 2
    assert "install" not in registry(env)[str(theirs.resolve())]
    make_held(theirs, tmp_path / "theirs", "later", since=old(1))
    pin_scripts(theirs, a)
    assert dry(b, env, tmp_path) == []
    assert dry(a, env, tmp_path) == ["theirs"]


# ------------------------------------------------------------------ listed-change pin adapter
def listed_drain_scope(text):
    """BUG-1-drain-own-install: the databases a drain of this install releases from, of a registry that
    holds one entry of this install, one of another install and two an earlier MACE wrote (no install):
    one whose held job script records this install, one whose script records none. ``text`` names the
    case. Returns {"drained": [folder names], "left_to_others": n}."""
    import os
    import tempfile
    sys.path.insert(0, str(REPO_ROOT))
    from mace.queue import budget
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        env = dict(os.environ, MACE_QUEUE_STATE_DIR=str(d / "state"))
        reg = {}
        for name, owner, home in (("own", budget.install_id(), None), ("other", "/another/mace", None),
                                  ("old_pinned", None, budget.install_id()), ("old_unpinned", None, None)):
            db = held_db(d, name, n=1, home=home)
            reg[str(db.resolve())] = {"registered": "2026-11-01T00:00:00", **({"install": owner} if owner else {})}
        (d / "state").mkdir()
        (d / "state" / "active_workflows.json").write_text(json.dumps({"dbs": reg}))
        paths, others = budget.drain_paths((), env)
        return {"drained": sorted(Path(p).parent.name for p in paths), "left_to_others": others}
