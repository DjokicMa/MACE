"""`MaterialDatabase.open_existing(path, ase_db_path=None)`: the open that creates no database (U-302).

A command that only reads a database (`mace database`, `mace manager --status`, `mace recover --action stats`,
`mace engine`) opens it with `open_existing`: where no `materials.db` exists it raises `FileNotFoundError` and
leaves the folder as it was (no `materials.db`, no `structures.db`); the structure store is the `structures.db`
beside the database, never one in the working folder; an existing database of an older schema is opened and
updated as on every open. A creating open of a new file prints nothing about columns."""
import os
import sqlite3
import subprocess
import sys

import pytest

from test_db_migration_117 import NEW_NAMES, _child_env, columns, fixture_copy

from mace.database.materials import HAS_ASE, MaterialDatabase


def _child(code, cwd):
    return subprocess.run([sys.executable, "-c", code], cwd=str(cwd), env=_child_env(), capture_output=True,
                          text=True, timeout=120, stdin=subprocess.DEVNULL)


def test_a_missing_database_raises_and_creates_nothing(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(FileNotFoundError):
        MaterialDatabase.open_existing("materials.db")
    with pytest.raises(FileNotFoundError):
        MaterialDatabase.open_existing(str(tmp_path / "sub" / "materials.db"))
    assert sorted(os.listdir(tmp_path)) == []


def test_a_folder_is_not_a_database(tmp_path, monkeypatch):
    (tmp_path / "materials.db").mkdir()
    monkeypatch.chdir(tmp_path)
    with pytest.raises(FileNotFoundError):
        MaterialDatabase.open_existing("materials.db")
    assert sorted(os.listdir(tmp_path)) == ["materials.db"]


def test_the_structure_store_is_beside_the_database(tmp_path, monkeypatch):
    where = tmp_path / "data"
    where.mkdir()
    MaterialDatabase(str(where / "materials.db"), str(where / "structures.db")).create_material("m1", "C")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    db = MaterialDatabase.open_existing(str(where / "materials.db"))
    assert db.ase_db_path == (where / "structures.db").resolve()
    assert db.get_material("m1")["formula"] == "C"
    if HAS_ASE:
        assert db.ase_db is not None
        db.ase_db.count()
    assert sorted(os.listdir(elsewhere)) == []
    own = MaterialDatabase.open_existing(str(where / "materials.db"), str(tmp_path / "own.db"))
    assert own.ase_db_path == (tmp_path / "own.db").resolve()


def test_a_116_database_is_opened_and_updated(tmp_path):
    old = fixture_copy(tmp_path / "old")
    assert not set(NEW_NAMES) & set(columns(old, "calculations"))
    db = MaterialDatabase.open_existing(str(old))
    assert set(NEW_NAMES) <= set(columns(old, "calculations"))
    with sqlite3.connect(str(old)) as conn:
        assert conn.execute("SELECT count(*) FROM materials").fetchone()[0] > 0
    assert db.get_all_materials()


def test_a_creating_open_says_nothing_about_columns(tmp_path):
    r = _child("from mace.database.materials import MaterialDatabase\n"
               "MaterialDatabase('materials.db').create_material('m1', 'C')\n", tmp_path)
    assert r.returncode == 0, r.stderr
    assert "column" not in r.stdout + r.stderr, r.stdout + r.stderr
    assert r.stdout == ""
    assert (tmp_path / "materials.db").is_file()
