"""F456-167: a move or Move to Trash across filesystems copies a folder that holds an open
``materials.db`` (WAL mode) whole: its rows, the ones still in the write-ahead log too, and no error
when the log goes while the folder is copied (the last connection closing checkpoints and removes
``-wal`` and ``-shm``: the copy race of F456-111, i1's reproduction ``repro111/repro.py``).

The route is the server's own (``file_routes.handle``, as tests/test_gui_file_ops.py calls it); the
other filesystem is an EXDEV from ``os.rename`` (as that file's cross-filesystem case). Numbers: the
row counts are the test's own inserts."""
import errno
import os
import sqlite3
from pathlib import Path

import pytest

ROWS_CHECKPOINTED, ROWS_IN_WAL = 3, 5


@pytest.fixture
def st(tmp_path, monkeypatch):
    for k in ("SCRATCH", "WORK", "PSCRATCH", "XDG_DATA_HOME", "MACE_GUI_HISTORY_DIR"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "xdg" / "state"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    site = tmp_path / "site.toml"
    site.write_text(f'[gui]\ntrash_dir = "{tmp_path / "trash"}"\n')
    monkeypatch.setenv("MACE_SITE_CONFIG", str(site))
    from mace.gui import server
    root = tmp_path / "root"
    (root / "runs" / "db").mkdir(parents=True)
    (root / "runs" / "db" / "MgO_opt.out").write_text("OUTPUT\n")
    (root / "runs" / "dest").mkdir()
    s = server.GuiState(root, "t")
    try:
        yield s
    finally:
        s.close()


class Handler:
    def __init__(self, st):
        self.state, self.headers = st, {}

    def _json(self, obj, status=200):
        return status, obj

    def _error(self, status, msg):
        return status, {"error": msg}


def call(st, route, body):
    from mace.gui import file_routes
    return file_routes.handle(Handler(st), "POST", route, {**body, "root_gen": st.root_gen})


def open_wal_db(path: Path) -> sqlite3.Connection:
    """A materials.db in WAL mode, left open with rows only in its -wal (as a GUI build or a test's
    connection that the GC has not closed yet)."""
    c = sqlite3.connect(str(path))
    c.execute("PRAGMA journal_mode=WAL")
    c.execute("CREATE TABLE materials(id INTEGER PRIMARY KEY, formula TEXT)")
    c.executemany("INSERT INTO materials(formula) VALUES (?)", [("MgO",)] * ROWS_CHECKPOINTED)
    c.commit()
    c.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    c.execute("PRAGMA wal_autocheckpoint=0")
    c.executemany("INSERT INTO materials(formula) VALUES (?)", [("Si",)] * ROWS_IN_WAL)
    c.commit()
    assert (path.parent / (path.name + "-wal")).stat().st_size > 0
    return c


def rows(path: Path):
    c = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        return c.execute("SELECT formula, COUNT(*) FROM materials GROUP BY formula ORDER BY formula").fetchall()
    finally:
        c.close()


def cross_filesystem(monkeypatch, st, closes=None):
    """os.rename of the db folder fails with EXDEV; the copy closes the open connection as it starts
    (the GC moment of the race: the log is listed, then gone)."""
    from mace.gui import trash
    real_rename, real_copy2 = os.rename, trash.shutil.copy2

    def exdev(a, b, *k, **kw):
        if str(a).endswith(os.path.join("runs", "db")):
            raise OSError(errno.EXDEV, "Invalid cross-device link")
        return real_rename(a, b, *k, **kw)

    def copy2(a, b, *k, **kw):
        if closes is not None and closes:
            closes.pop().close()
        return real_copy2(a, b, *k, **kw)
    monkeypatch.setattr(trash.os, "rename", exdev)
    monkeypatch.setattr(trash.shutil, "copy2", copy2)
    return trash


@pytest.mark.parametrize("route", ["files/move", "files/trash"])
def test_a_folder_with_an_open_wal_database_crosses_filesystems_whole(st, monkeypatch, route):
    src = st.root / "runs" / "db"
    conn = open_wal_db(src / "materials.db")
    trash = cross_filesystem(monkeypatch, st, closes=[conn])
    body = {"paths": ["runs/db"], "to": "runs/dest"} if route == "files/move" else {"paths": ["runs/db"]}
    s, r = call(st, route, body)
    assert s == 200 and not r.get("failed"), r
    if route == "files/move":
        moved = st.root / "runs" / "dest" / "db"
    else:
        (tid,) = r["ids"]
        moved = next(p for p in (trash.config().dir / tid).iterdir() if p.is_dir())
    assert not src.exists()
    assert rows(moved / "materials.db") == [("MgO", ROWS_CHECKPOINTED), ("Si", ROWS_IN_WAL)]
    assert (moved / "MgO_opt.out").read_text() == "OUTPUT\n"


def test_a_database_left_open_through_the_copy_keeps_its_logged_rows(st, monkeypatch):
    """Guard (the copy finds the log in place): every row arrives, the log's included."""
    src = st.root / "runs" / "db"
    conn = open_wal_db(src / "materials.db")
    cross_filesystem(monkeypatch, st)
    try:
        s, r = call(st, "files/move", {"paths": ["runs/db"], "to": "runs/dest"})
    finally:
        conn.close()
    assert s == 200 and r["moved"] == {"runs/db": "runs/dest/db"}, r
    assert rows(st.root / "runs" / "dest" / "db" / "materials.db") == [("MgO", ROWS_CHECKPOINTED), ("Si", ROWS_IN_WAL)]


def test_a_rename_on_one_filesystem_is_unchanged(st):
    """Guard: no EXDEV, so os.rename moves the folder as it is (the -wal and -shm with it)."""
    src = st.root / "runs" / "db"
    conn = open_wal_db(src / "materials.db")
    ino = os.stat(src / "materials.db").st_ino
    try:
        s, r = call(st, "files/move", {"paths": ["runs/db"], "to": "runs/dest"})
    finally:
        conn.close()
    assert s == 200 and r["moved"] == {"runs/db": "runs/dest/db"}, r
    assert os.stat(st.root / "runs" / "dest" / "db" / "materials.db").st_ino == ino
