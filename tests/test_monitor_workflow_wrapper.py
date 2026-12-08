"""mace/workflow/monitor_workflow.py: the 1.1.6 script kept as a thin wrapper of the mace commands.

Each --action runs one `mace` command (through mace_cli, as a user would) and prints that command's
stdout unchanged, with one line on stderr naming it. The script is standard-library only. The pin is
tests/data/listed_changes/monitor-workflow.json.
"""
import ast
import subprocess
import sys

import pytest

from helpers import MACE_CLI, REPO_ROOT, mace_env

SCRIPT = REPO_ROOT / "mace" / "workflow" / "monitor_workflow.py"
TIMEOUT = 120  # a dashboard refresh loop fails the test instead of hanging it

TABLE = [
    ([], ["monitor", "--status"]),
    (["--action", "status"], ["monitor", "--status"]),
    (["--action", "calculations"], ["monitor", "--status", "--detailed"]),
    (["--action", "stats"], ["monitor", "--action", "stats"]),
    (["--action", "materials"], ["database", "--action", "query"]),
]


def _run(args, cwd, env):
    return subprocess.run([sys.executable] + [str(a) for a in args], cwd=str(cwd), env=env, text=True,
                          capture_output=True, timeout=TIMEOUT, stdin=subprocess.DEVNULL)


def _wrapper(cwd, env, *args):
    return _run([SCRIPT, *args], cwd, env)


def _mace(cwd, env, *args):
    return _run([MACE_CLI, *args], cwd, env)


@pytest.mark.parametrize("argv,expect", TABLE)
def test_command_table(argv, expect):
    from mace.workflow.monitor_workflow import command_for
    assert command_for(argv) == expect


def test_extra_arguments_pass_through_in_order():
    from mace.workflow.monitor_workflow import command_for
    assert command_for(["--workflow-id", "w1", "--action", "calculations", "--material-id", "m"]) == \
        ["monitor", "--status", "--detailed", "--workflow-id", "w1", "--material-id", "m"]


def test_unknown_action_is_an_argparse_error(tmp_path):
    from mace.workflow.monitor_workflow import command_for
    with pytest.raises(SystemExit) as exc:
        command_for(["--action", "dashboard"])
    assert exc.value.code == 2
    run = _wrapper(tmp_path, mace_env(tmp_path), "--action", "bogus")
    assert run.returncode == 2 and "invalid choice" in run.stderr and run.stdout == ""


def test_old_functions_call_main(monkeypatch):
    import mace.workflow.monitor_workflow as mw
    calls = []
    monkeypatch.setattr(mw, "main", lambda argv=None: calls.append(argv) or 0)
    assert mw.quick_status() == 0 and mw.database_query() == 0 and mw.database_query("stats") == 0
    assert calls == [["--action", "status"], ["--action", "materials"], ["--action", "stats"]]


def test_no_mace_found_exits_1(monkeypatch, capsys):
    import mace.workflow.monitor_workflow as mw
    monkeypatch.setattr(mw, "_mace", lambda: None)
    assert mw.main([]) == 1
    assert "mace was not found" in capsys.readouterr().err


def test_status_in_an_empty_folder_matches_mace(tmp_path):
    work = tmp_path / "work"
    work.mkdir()
    env = mace_env(tmp_path)
    got = _wrapper(work, env)
    want = _mace(work, env, "monitor", "--status")
    assert got.returncode == want.returncode == 0, got.stderr
    assert "No MACE database in" in want.stdout
    assert got.stdout == want.stdout
    assert got.stderr.splitlines()[0] == "monitor_workflow.py runs: mace monitor --status"
    assert not (work / "materials.db").exists()


@pytest.fixture
def one_material_db(tmp_path):
    from mace.database.materials import MaterialDatabase
    work = tmp_path / "work"
    work.mkdir()
    db = MaterialDatabase(str(work / "materials.db"), ase_db_path=str(tmp_path / "structures.db"))
    db.create_calculation(db.create_material("1_dia", "C2", 227), "OPT")
    return work


@pytest.mark.parametrize("action,command,shown", [
    ("calculations", ["monitor", "--status", "--detailed"], "(1_dia): pending"),
    ("stats", ["monitor", "--action", "stats"], "Materials: 1"),
    ("materials", ["database", "--action", "query"], "1_dia"),
])
def test_action_matches_mace_with_a_database(tmp_path, one_material_db, action, command, shown):
    env = mace_env(tmp_path)
    want = _mace(one_material_db, env, *command)
    got = _wrapper(one_material_db, env, "--action", action)
    assert got.returncode == want.returncode == 0, got.stderr
    assert shown in want.stdout
    assert got.stdout == want.stdout
    assert got.stderr.splitlines()[0] == "monitor_workflow.py runs: mace " + " ".join(command)


def test_stats_opens_the_database_as_1_1_6_did(tmp_path):
    # 1.1.6's stats used MaterialDatabase(), which creates materials.db; `mace monitor --action stats`
    # opens it the same way, so the folder gains one (status never does: see above)
    work = tmp_path / "work"
    work.mkdir()
    run = _wrapper(work, mace_env(tmp_path), "--action", "stats")
    assert run.returncode == 0, run.stderr
    assert "Quick Statistics:" in run.stdout
    assert (work / "materials.db").exists()


def test_script_imports_only_the_standard_library():
    tree = ast.parse(SCRIPT.read_text(encoding="utf-8"))
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, "a relative import"
            names.add(node.module.split(".")[0])
    assert names <= set(sys.stdlib_module_names), sorted(names - set(sys.stdlib_module_names))
    assert "mace" not in names
