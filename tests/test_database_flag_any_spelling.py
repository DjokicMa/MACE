"""The database a command reads is the one its parser read, in every spelling argparse takes for the option: ``--db
PATH``, ``--db=PATH``, ``--db-path PATH``, ``--db-path=PATH`` and an abbreviation (``--db-p PATH``, ``--db-p=PATH``).
In a folder with one workflow, ``mace analyze --extract-properties`` stores into the database given in each of them
(not the workflow's) and says which it uses; ``mace database`` reads it.

Real CLI subprocesses through mace_cli (the queue manager through manager.py, as its job scripts start it), with the
child's SQLite opens recorded by a startup hook (``tests/test_uxr2_ag4_db_flag.py``'s commands and hook)."""
from pathlib import Path

import pytest

from test_uxr2_ag4_db_flag import COMMANDS, MANAGER, MACE_CLI, _run, one_row  # noqa: F401

SPELLINGS = {"--db PATH": lambda x: ["--db", x], "--db=PATH": lambda x: [f"--db={x}"],
             "--db-path PATH": lambda x: ["--db-path", x], "--db-path=PATH": lambda x: [f"--db-path={x}"],
             "--db-p PATH": lambda x: ["--db-p", x], "--db-p=PATH": lambda x: [f"--db-p={x}"]}


def _workflow(cwd):
    from mace.workflow.context import WorkflowContext
    ctx = WorkflowContext("wf_1", base_dir=cwd)
    ctx.initialize()
    return Path(ctx.db_path).resolve()


def _argv(words, extra):
    return [MANAGER, "--status", *extra] if words is None else [MACE_CLI, "--no-banner", *words, *extra]


@pytest.mark.parametrize("spelling", list(SPELLINGS)[1:])
@pytest.mark.parametrize("name,words,setup,line", COMMANDS, ids=[c[0] for c in COMMANDS])
def test_every_spelling_reads_what_db_reads(tmp_path, one_row, name, words, setup, line, spelling):
    seen = {}
    for form in ("--db PATH", spelling):
        cwd = tmp_path / ("a" if form == "--db PATH" else "b")
        cwd.mkdir()
        if setup is not None:
            setup(cwd)
        wf = _workflow(cwd)
        p, opened = _run(tmp_path, cwd, _argv(words, SPELLINGS[form](one_row)), tmp_path / f"{cwd.name}.txt")
        out = p.stdout + p.stderr
        assert "unrecognized arguments" not in out and "unknown option" not in out, (form, out[-2000:])
        seen[form] = (p.returncode, str(one_row.resolve()) in opened, str(wf) in opened)
    assert seen[spelling] == seen["--db PATH"], seen


@pytest.mark.parametrize("spelling", list(SPELLINGS))
def test_analyze_in_a_workflow_folder_stores_into_the_database_given(tmp_path, one_row, spelling):
    cwd = tmp_path / "wf"
    cwd.mkdir()
    (cwd / "outs").mkdir()
    wf = _workflow(cwd)
    p, opened = _run(tmp_path, cwd, [MACE_CLI, "--no-banner", "analyze", "--extract-properties", "outs",
                                     *SPELLINGS[spelling](one_row)], tmp_path / "opened.txt")
    assert p.returncode == 0, (p.stdout + p.stderr)[-2000:]
    assert str(one_row.resolve()) in opened and str(wf) not in opened, sorted(opened)
    assert "Using workflow context database" not in p.stdout
    assert (f"Using {one_row} (this folder's workflow database is .mace_context_wf_1/materials.db: leave out --db "
            "to use it)") in " ".join(p.stdout.split()), p.stdout[-2000:]


@pytest.mark.parametrize("spelling", list(SPELLINGS))
def test_database_reads_the_database_given(tmp_path, one_row, spelling):
    cwd = tmp_path / "here"
    cwd.mkdir()
    p, opened = _run(tmp_path, cwd, [MACE_CLI, "--no-banner", "database", "--action", "stats",
                                     *SPELLINGS[spelling](one_row)], tmp_path / "opened.txt")
    assert p.returncode == 0 and "Total Materials: 1" in p.stdout, (p.stdout + p.stderr)[-2000:]
    assert str(one_row.resolve()) in opened, sorted(opened)
