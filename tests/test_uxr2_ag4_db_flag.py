"""`--db PATH` and `--db-path PATH` on every command that reads a database (U-248).

Both spellings read the same materials.db on each of the eleven commands, and each command's help prints `--db`
only. Real CLI subprocesses through mace_cli (the queue manager through manager.py, as its job scripts start it);
a startup hook of the child process records the SQLite files it opens, so "reads the database" is what the process
did, not what a parser holds."""
import os
import re
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from helpers import MACE_CLI, REPO_ROOT, mace_env

MANAGER = REPO_ROOT / "mace" / "queue" / "manager.py"
DECK = "diamond\nCRYSTAL\n0 0 0\n227\n3.56\n1\n6 0 0 0\nEND\n"
HOOK = ("import os, sys\n"
        "def _opened(event, args):\n"
        "    if event == 'sqlite3.connect' and os.environ.get('SQLITE_OPEN_LOG'):\n"
        "        name = str(args[0])\n"
        "        if name.startswith('file:'):\n"
        "            name = name[5:].split('?')[0]\n"
        "        with open(os.environ['SQLITE_OPEN_LOG'], 'a') as f:\n"
        "            f.write(os.path.realpath(name) + '\\n')\n"
        "sys.addaudithook(_opened)\n")


def _thermo_run(cwd):
    from test_codes_lammps_read import assemble
    return assemble("h5-EC-md", cwd / "run")


# command, its words before the database flag, what the folder needs, a line the output holds with the database
COMMANDS = [
    ("database", ["database", "--action", "stats"], None, "Total Materials: 1"),
    ("monitor", ["monitor", "--action", "stats"], None, "Materials: 1"),
    ("workflow", ["workflow", "--execute", "plan.json"], lambda c: (c / "plan.json").write_text("{}"), None),
    ("analyze", ["analyze", "--extract-properties", "outs"], lambda c: (c / "outs").mkdir(), "Files processed: 0"),
    ("engine", ["engine", "--action", "status"], None, "mat_x:"),
    ("recover", ["recover", "--action", "stats"], None, None),
    ("queue drain", ["queue", "drain", "--dry-run"], None, "Would submit 0 held job(s)"),
    ("build", ["build", "show", "mat_x"], None, "the material mat_x has no build record"),
    ("plotting", ["plotting", "--thermo", "run/job.log", "--format", "json"], _thermo_run, "is not in a materials.db"),
    ("cluster estimate", ["cluster", "estimate", "deck.d12"], lambda c: (c / "deck.d12").write_text(DECK), None),
    ("manager", None, None, None),
]


@pytest.fixture
def one_row(tmp_path):
    """A materials.db with one material, away from the folder the commands run in."""
    from mace.database.materials import MaterialDatabase
    db = tmp_path / "data" / "mine.db"
    db.parent.mkdir()
    MaterialDatabase(str(db))
    c = sqlite3.connect(str(db))
    c.execute("INSERT INTO materials (material_id, formula, created_at, updated_at) "
              "VALUES ('mat_x', 'C2', '2026-01-01', '2026-01-01')")
    c.commit()
    c.close()
    hook = tmp_path / "hook"
    hook.mkdir()
    (hook / "sitecustomize.py").write_text(HOOK)
    return db


def _run(tmp_path, cwd, argv, log):
    env = mace_env(tmp_path, PYTHONPATH=str(tmp_path / "hook"), SQLITE_OPEN_LOG=str(log), OMP_NUM_THREADS="1",
                   MACE_SITE_CONFIG=str(tmp_path / "site.toml"))
    for k in ("COLORTERM", "TERM", "NO_COLOR", "MACE_HOME"):
        env.pop(k, None)
    if argv[0] == MANAGER:                      # the job script's line: the install pinned
        env.update(PYTHONPATH=os.pathsep.join([env["PYTHONPATH"], str(REPO_ROOT)]), MACE_HOME=str(REPO_ROOT))
    p = subprocess.run([sys.executable, *map(str, argv)], cwd=str(cwd), env=env, stdin=subprocess.DEVNULL,
                       capture_output=True, text=True, timeout=600)
    opened = set(log.read_text().split()) if log.exists() else set()
    return p, opened


def _argv(words, flag, db):
    if words is None:                           # the queue manager, as a job script starts it
        return [MANAGER, "--status", flag, db]
    return [MACE_CLI, "--no-banner", *words, flag, db]


@pytest.mark.parametrize("name,words,setup,line", COMMANDS, ids=[c[0] for c in COMMANDS])
def test_both_spellings_read_the_same_database(tmp_path, one_row, name, words, setup, line):
    seen = {}
    for flag in ("--db", "--db-path"):
        cwd = tmp_path / f"run{flag}"
        cwd.mkdir()
        if setup is not None:
            setup(cwd)
        if name == "workflow":              # a plan that MACE did not write: the user allows it
            trust = [MACE_CLI, "--no-banner", "queue", "trust", "plan.json"]
            assert _run(tmp_path, cwd, trust, tmp_path / "trust.txt")[0].returncode == 0
        p, opened = _run(tmp_path, cwd, _argv(words, flag, one_row), tmp_path / f"opened{flag}.txt")
        out = p.stdout + p.stderr
        assert "unrecognized arguments" not in out and "unknown option" not in out, (flag, out[-2000:])
        assert str(one_row.resolve()) in opened, (flag, sorted(opened), out[-2000:])
        if line is not None:
            assert line in out, (flag, out[-2000:])
        seen[flag] = p.returncode
    assert seen["--db"] == seen["--db-path"], seen


def test_analyze_in_a_workflow_folder_reads_the_database_given_with_db(tmp_path, one_row):
    """A folder with one workflow: `mace analyze --extract-properties` stores into the workflow's database unless a
    database is given; `--db` gives one as `--db-path` does."""
    from mace.workflow.context import WorkflowContext
    cwd = tmp_path / "wf"
    cwd.mkdir()
    (cwd / "outs").mkdir()
    ctx = WorkflowContext("wf_1", base_dir=cwd)
    ctx.initialize()
    for flag in ("--db", "--db-path"):
        p, opened = _run(tmp_path, cwd, [MACE_CLI, "--no-banner", "analyze", "--extract-properties", "outs", flag,
                                         one_row], tmp_path / f"wf{flag}.txt")
        assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-2000:]
        assert str(one_row.resolve()) in opened, (flag, sorted(opened))
        assert str(Path(ctx.db_path).resolve()) not in opened, (flag, sorted(opened))
        assert "Using workflow context database" not in p.stdout, p.stdout[-2000:]


HELP = [
    ("database", ["database"]), ("monitor", ["monitor"]), ("monitor dashboard", ["monitor", "--action", "dashboard"]),
    ("monitor report", ["monitor", "--action", "report"]), ("workflow", ["workflow"]), ("analyze", ["analyze"]),
    ("engine", ["engine"]), ("recover", ["recover"]), ("queue drain", ["queue", "drain"]),
    ("build run", ["build", "run"]),
    ("build save", ["build", "save"]), ("build show", ["build", "show"]), ("build rebuild", ["build", "rebuild"]),
    ("build class list", ["build", "class", "list"]), ("plotting", ["plotting"]),
    ("cluster estimate", ["cluster", "estimate"]),
]
DB = re.compile(r"(?<![\w-])--db(?![\w-])")


@pytest.mark.parametrize("name,words", HELP, ids=[h[0] for h in HELP])
def test_help_prints_db(tmp_path, name, words):
    env = mace_env(tmp_path, COLUMNS="100")
    for k in ("COLORTERM", "TERM", "NO_COLOR", "MACE_HOME", "PYTHONPATH"):
        env.pop(k, None)
    p = subprocess.run([sys.executable, str(MACE_CLI), *words, "--help"], cwd=str(tmp_path), env=env,
                       stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=120)
    assert p.returncode == 0, p.stderr[-2000:]
    assert DB.search(p.stdout), p.stdout
    assert "--db-path" not in p.stdout, p.stdout


def test_the_queue_manager_help_prints_db_and_mace_manager_names_no_database_flag(tmp_path):
    """The queue manager's own page (its job scripts' entry) prints `--db`; `mace manager --help` names no database
    flag, as before (the manager reads materials.db here)."""
    env = mace_env(tmp_path, COLUMNS="100")
    for k in ("COLORTERM", "TERM", "NO_COLOR", "MACE_HOME", "PYTHONPATH"):
        env.pop(k, None)
    own = subprocess.run([sys.executable, str(MANAGER), "--help"], cwd=str(tmp_path),
                         env=dict(env, PYTHONPATH=str(REPO_ROOT), MACE_HOME=str(REPO_ROOT)),
                         stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=120)
    assert own.returncode == 0, own.stderr[-2000:]
    assert DB.search(own.stdout) and "--db-path" not in own.stdout, own.stdout
    page = subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", "manager", "--help"], cwd=str(tmp_path),
                          env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=120)
    assert page.returncode == 0 and "--db-path" not in page.stdout, page.stdout


def test_drain_takes_each_spelling_more_than_once(tmp_path):
    """`mace queue drain --db` stays repeatable, and the two spellings add to one list."""
    from mace.database.materials import MaterialDatabase
    dbs = []
    for n in ("a", "b"):
        d = tmp_path / n / "materials.db"
        d.parent.mkdir()
        MaterialDatabase(str(d))
        dbs.append(d)
    (tmp_path / "hook").mkdir()
    (tmp_path / "hook" / "sitecustomize.py").write_text(HOOK)
    cwd = tmp_path / "here"
    cwd.mkdir()
    p, opened = _run(tmp_path, cwd, [MACE_CLI, "--no-banner", "queue", "drain", "--dry-run", "--db", dbs[0],
                                     "--db-path", dbs[1]], tmp_path / "drain.txt")
    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-2000:]
    assert {str(d.resolve()) for d in dbs} <= opened, sorted(opened)
