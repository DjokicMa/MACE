"""One line for a schema change on open (U-303).

Opening a database whose schema MACE updates says so in one line on stderr, once per open and only for a file
that existed: "<file>: updated to the current schema", ending "; a copy as it was is <backup>" when the update
made a copy (the 1.1.6 properties migration). The five "Adding ... column ..." lines are gone; the 1.1.6
migration keeps its own two messages, without a mark. A second open, and an open that creates the file, print
nothing."""
import sqlite3
import subprocess
import sys

from test_db_migration_117 import _child_env, fixture_copy

OPEN = ("import sys\n"
        "from mace.database.materials import MaterialDatabase\n"
        "for s in (sys.stdout, sys.stderr):\n"
        "    s.write('@OPEN@\\n'); s.flush()\n"
        "MaterialDatabase(sys.argv[1], sys.argv[2])\n")


def _open(db, cwd):
    r = subprocess.run([sys.executable, "-c", OPEN, str(db), str(db.with_name("structures.db"))], cwd=str(cwd),
                       env=_child_env(), capture_output=True, text=True, timeout=120, stdin=subprocess.DEVNULL)
    assert r.returncode == 0, r.stderr
    return tuple(s.split("@OPEN@\n", 1)[1] for s in (r.stdout, r.stderr))


def test_a_116_database_says_one_line_once(tmp_path):
    db = fixture_copy(tmp_path / "old")
    out, err = _open(db, tmp_path)
    assert out == ""
    assert err.splitlines() == [f"{db}: updated to the current schema"]
    assert _open(db, tmp_path) == ("", "")


def test_the_column_steps_are_one_line(tmp_path):
    db = fixture_copy(tmp_path / "older")
    with sqlite3.connect(str(db)) as conn:           # without the columns the five column steps add
        for table, column in (("calculations", "recovery_attempts"), ("calculations", "completion_type"),
                              ("calculations", "input_settings_json"),
                              ("workflow_instances", "workflow_config_json"),
                              ("workflow_instances", "workflow_scripts_json")):
            conn.execute(f"ALTER TABLE {table} DROP COLUMN {column}")
    out, err = _open(db, db.parent)
    assert "Adding" not in out + err
    assert out == ""
    assert err.splitlines() == [f"{db}: updated to the current schema"]
    with sqlite3.connect(str(db)) as conn:
        cols = {r[1] for r in conn.execute("PRAGMA table_info(calculations)")}
    assert {"recovery_attempts", "completion_type", "input_settings_json", "code"} <= cols


def test_a_copy_made_is_named(tmp_path):
    db = fixture_copy(tmp_path / "pre116")
    with sqlite3.connect(str(db)) as conn:           # a database an earlier MACE built (before the 1.1.6 schema)
        conn.execute("DROP INDEX IF EXISTS idx_properties_key")
        conn.execute("PRAGMA user_version = 0")
    out, err = _open(db, tmp_path)
    assert out == ""
    lines = err.splitlines()
    assert lines[0].startswith("materials.db: updating to the MACE 1.1.6 schema; a copy of it as it was is "), err
    backup = lines[0].rsplit(" is ", 1)[1]
    assert "_pre116_backup" in backup
    assert lines[-1] == f"{db}: updated to the current schema; a copy as it was is {backup}"
    assert len([ln for ln in lines if "current schema" in ln]) == 1
    assert not any(ch in err for ch in ("⚠", "\U0001f4be"))


def test_a_new_file_says_nothing(tmp_path):
    db = tmp_path / "new" / "materials.db"
    db.parent.mkdir()
    assert _open(db, db.parent) == ("", "")
    assert _open(db, db.parent) == ("", "")
