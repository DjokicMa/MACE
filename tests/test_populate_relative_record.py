"""A finished output recorded relative to the database's folder is not registered a second time.

examples/gui/materials.db records its runs relative to its own folder ("outputs/Si_sp.out"). Registering
the same output again (`mace analyze --register`, which scans with absolute paths) compared the two spellings
as strings, missed the record and added a second calculation for the same run. Run through mace_cli as a
subprocess, as the GUI's Extract button runs it.
"""
import os
import shutil
import sqlite3
import subprocess
import sys

from conftest import REPO_ROOT

EXAMPLES = REPO_ROOT / "examples" / "gui"


def _env():
    e = {k: v for k, v in os.environ.items() if k not in ("COLORTERM", "TERM", "NO_COLOR", "MACE_HOME", "PYTHONPATH")}
    e["OMP_NUM_THREADS"] = "1"
    return e


def _rows(db, like):
    with sqlite3.connect(db) as con:
        return con.execute("SELECT calc_id, status, output_file FROM calculations WHERE calc_id LIKE ?",
                           (like,)).fetchall()


def test_a_finished_output_recorded_relative_to_the_database_is_registered_once(tmp_path):
    root = tmp_path / "served"
    shutil.copytree(EXAMPLES, root / "gui", ignore=shutil.ignore_patterns("*.py", "README.md"))
    db = root / "gui" / "materials.db"
    before = _rows(db, "Si_SP_%")
    # the one record of the run, relative to the database's folder
    assert [(r[1], r[2]) for r in before] == [("completed", "outputs/Si_sp.out")]
    # a finished SP prints this line ("    TOTAL CPU TIME =", the completion check's end marker)
    with open(root / "gui" / "outputs" / "Si_sp.out", "a") as fh:
        fh.write("\n    TOTAL CPU TIME =        1.000\n")
    p = subprocess.run([sys.executable, str(REPO_ROOT / "mace_cli"), "--no-banner", "analyze",
                        "--extract-properties", "--output-file", "gui/outputs/Si_sp.out", "--db-path",
                        "gui/materials.db", "--register", "--register-output-only"],
                       capture_output=True, text=True, env=_env(), cwd=str(root), timeout=900)
    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-2000:]
    assert "Registered 0 new calculation(s)" in p.stdout, p.stdout[-2000:]
    assert _rows(db, "Si_SP_%") == before


def test_recorded_and_scanned_paths_compare_in_one_form(tmp_path):
    from mace.database import populate_completed_jobs as P

    class Db:
        db_path = str(tmp_path / "proj" / "materials.db")

    (tmp_path / "proj" / "runs").mkdir(parents=True)
    out = tmp_path / "proj" / "runs" / "a.out"
    out.write_text("x")
    db = Db()
    assert P._same_path(db, "runs/a.out", str(out))                  # relative to the database's folder
    assert P._same_path(db, str(out), str(out))
    assert P._same_path(db, "runs", str(out.parent) + "/")            # a folder, trailing slash
    assert not P._same_path(db, "runs/b.out", str(out))
    assert not P._same_path(db, None, str(out)) and not P._same_path(db, "runs/a.out", None)
    assert "runs/a.out" in P._recorded_forms(db, out)
