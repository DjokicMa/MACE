"""A database named on the command line is the one a command reads, also in a folder whose one workflow has a
database of its own: ``mace monitor`` (its actions and ``--status``, which ``mace status`` runs) read the named one in
every spelling of the option, as ``mace analyze --extract-properties`` writes it, and say so where they name a
database ("Using PATH (this folder's workflow database is ...: leave out --db to use it)"). Every command that takes
the option, in that folder, opens the database it was given and not the workflow's. Without the option the
workflow's database is read, as before.

1.1.6 read the workflow's database in ``mace monitor --db-path PATH`` and ignored the option in ``mace monitor
--status``. Real CLI subprocesses through mace_cli, the child's SQLite opens recorded by a startup hook
(``tests/test_uxr2_ag4_db_flag.py``'s commands and hook)."""
from pathlib import Path

import pytest

from test_database_flag_any_spelling import SPELLINGS, _workflow
from test_uxr2_ag4_db_flag import COMMANDS, MANAGER, MACE_CLI, _run, one_row  # noqa: F401

NOTE = "(this folder's workflow database is .mace_context_wf_1/materials.db: leave out --db to use it)"


def _argv(words, extra):
    return [MANAGER, "--status", *extra] if words is None else [MACE_CLI, "--no-banner", *words, *extra]


@pytest.mark.parametrize("name,words,setup,line", COMMANDS, ids=[c[0] for c in COMMANDS])
def test_every_command_reads_the_named_database_in_a_workflow_folder(tmp_path, one_row, name, words, setup, line):
    cwd = tmp_path / "wf"
    cwd.mkdir()
    if setup is not None:
        setup(cwd)
    wf = _workflow(cwd)
    if name == "workflow":          # a plan the test wrote itself: allowed first, as its user does
        trust = [MACE_CLI, "--no-banner", "queue", "trust", "plan.json"]
        assert _run(tmp_path, cwd, trust, tmp_path / "trust.txt")[0].returncode == 0
    p, opened = _run(tmp_path, cwd, _argv(words, ["--db", one_row]), tmp_path / "opened.txt")
    assert str(one_row.resolve()) in opened and str(wf) not in opened, (sorted(opened), (p.stdout + p.stderr)[-2000:])


@pytest.mark.parametrize("spelling", list(SPELLINGS))
@pytest.mark.parametrize("words", [["monitor", "--action", "stats"], ["monitor", "--status"], ["status"]],
                         ids=["monitor stats", "monitor --status", "status"])
def test_monitor_reads_and_names_the_database_given(tmp_path, one_row, words, spelling):
    cwd = tmp_path / "wf"
    cwd.mkdir()
    wf = _workflow(cwd)
    p, opened = _run(tmp_path, cwd, [MACE_CLI, "--no-banner", *words, *SPELLINGS[spelling](one_row)],
                     tmp_path / "opened.txt")
    out = p.stdout + p.stderr
    assert p.returncode == 0, out[-2000:]
    assert str(one_row.resolve()) in opened and str(wf) not in opened, sorted(opened)
    assert "Materials: 1" in out, out[-2000:]
    assert f"Using {one_row} {NOTE}" in " ".join(out.split()), out[-2000:]


@pytest.mark.parametrize("words", [["monitor", "--action", "stats"], ["monitor", "--status"]])
def test_without_the_option_the_workflow_s_database_is_read(tmp_path, words):
    from test_uxr2_ag4_db_flag import HOOK
    (tmp_path / "hook").mkdir()
    (tmp_path / "hook" / "sitecustomize.py").write_text(HOOK)
    cwd = tmp_path / "wf"
    cwd.mkdir()
    wf = _workflow(cwd)
    p, opened = _run(tmp_path, cwd, [MACE_CLI, "--no-banner", *words], tmp_path / "opened.txt")
    assert p.returncode == 0 and str(wf) in opened, (sorted(opened), (p.stdout + p.stderr)[-2000:])
    assert "leave out --db" not in p.stdout + p.stderr


def test_status_with_a_missing_database_says_so_and_makes_none(tmp_path):
    cwd = tmp_path / "wf"
    cwd.mkdir()
    _workflow(cwd)
    gone = cwd / "none.db"
    p, _opened = _run(tmp_path, cwd, [MACE_CLI, "--no-banner", "monitor", "--status", "--db", gone],
                      tmp_path / "opened.txt")
    assert p.returncode == 2 and f"mace monitor: no database at {gone}" in p.stdout + p.stderr, p.stdout + p.stderr
    assert not Path(gone).exists()
