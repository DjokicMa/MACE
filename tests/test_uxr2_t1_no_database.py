"""U-302 (S-21; UXR2-t1 row 8): `mace database` with no --db-path and no database to read says so, ends with
exit status 2 and creates nothing (no materials.db, no structures.db), where 1.1.6 and the tip created an empty
materials.db and printed zero counts. Inside a workflow folder the workflow's own database is read as before.
mace_cli as a subprocess; the stored rows are read back by sqlite."""
import os
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
CLI = REPO_ROOT / "mace_cli"
NO_DB = "mace database: no materials.db here (give --db-path)"


def cli(root, *args):
    e = {k: v for k, v in os.environ.items()
         if k not in ("COLORTERM", "TERM", "NO_COLOR", "MACE_HOME", "PYTHONPATH", "MACE_WORKFLOW_ID",
                      "MACE_CONTEXT_DIR", "MACE_ISOLATION_MODE")}
    home = Path(root).parent / (Path(root).name + "_home")
    home.mkdir(exist_ok=True)
    e.update(MACE_SITE_CONFIG="none", MACE_FOLDER_SETTINGS="none", HOME=str(home), OMP_NUM_THREADS="1")
    return subprocess.run([sys.executable, str(CLI), "--no-banner", "database", *map(str, args)], cwd=str(root),
                          env=e, capture_output=True, text=True, timeout=300, stdin=subprocess.DEVNULL)


@pytest.mark.parametrize("argv", [(), ("--action", "stats"), ("--action", "query"), ("--action", "interactive"),
                                  ("--action", "calculations", "--status", "failed")])
def test_no_database_here_is_said_and_nothing_is_created(tmp_path, argv):
    work = tmp_path / "work"
    work.mkdir()
    p = cli(work, *argv)
    assert p.returncode == 2, (argv, p.returncode, p.stdout[-1500:], p.stderr[-1500:])
    assert p.stderr.strip().splitlines()[-1] == NO_DB, p.stderr     # the last line: no ASE prints a warning first
    assert "Total Materials" not in p.stdout, p.stdout
    assert sorted(x.name for x in work.iterdir()) == [], sorted(x.name for x in work.iterdir())


def test_a_workflow_folder_reads_the_workflows_own_database(tmp_path):
    from mace.database.materials import MaterialDatabase
    work = tmp_path / "wf"
    ctx = work / ".mace_context_wf_20261128"
    ctx.mkdir(parents=True)
    MaterialDatabase(str(ctx / "materials.db"), str(ctx / "structures.db"))          # the schema
    with sqlite3.connect(str(ctx / "materials.db")) as conn:
        conn.execute("INSERT INTO materials (material_id, formula, created_at, updated_at) "
                     "VALUES ('mat_in_workflow', 'C2', '2026-11-28', '2026-11-28')")
    stored = [r[0] for r in sqlite3.connect(str(ctx / "materials.db")).execute("SELECT material_id FROM materials")]
    assert stored == ["mat_in_workflow"]
    p = cli(work, "--action", "query")
    assert p.returncode == 0, p.stdout[-1500:] + p.stderr[-1500:]
    assert "mat_in_workflow" in p.stdout and "Materials (1)" in p.stdout, p.stdout
    assert NO_DB not in p.stderr
    assert not (work / "materials.db").exists() and not (work / "structures.db").exists()


def test_an_explicit_path_is_read_and_a_missing_one_is_said(tmp_path):
    from mace.database.materials import MaterialDatabase
    work = tmp_path / "work"
    work.mkdir()
    other = tmp_path / "elsewhere" / "mine.db"
    other.parent.mkdir()
    MaterialDatabase(str(other), str(other.parent / "structures.db"))
    p = cli(work, "--action", "stats", "--db-path", str(other))
    assert p.returncode == 0 and "Total Materials: 0" in p.stdout, p.stdout + p.stderr
    p = cli(work, "--action", "stats", "--db-path", "nope.db")
    assert p.returncode == 2 and p.stderr.strip().splitlines()[-1] == "mace database: no database at nope.db", p.stderr
    assert sorted(x.name for x in work.iterdir()) == []
