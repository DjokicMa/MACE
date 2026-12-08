"""The Explorer's file operations and the Trash (mace/gui/file_routes.py, mace/gui/trash.py), in process:
the route handlers on a served folder in tmp_path, no browser.

Numbers: the 7 days, 100 MB and five-line limits are the trash design's constants (no independent
source; the 2026-11-06 design of how the trash empties); every size and file count below is os.stat's
of the files the test writes; every path is the test's own. The trash always lives in tmp_path (never
the real $SCRATCH or ~/.local/share).
"""
import errno
import json
import os
import re
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

import pytest

from conftest import REPO_ROOT

CIF = "data_x\n_cell_length_a 4.2\n_cell_length_b 4.2\n_cell_length_c 4.2\n"


@pytest.fixture
def env(tmp_path, monkeypatch):
    """XDG folders, the site file and the trash in tmp_path; no $SCRATCH."""
    for k in ("SCRATCH", "WORK", "PSCRATCH", "XDG_DATA_HOME", "MACE_GUI_HISTORY_DIR"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "xdg" / "state"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    site = tmp_path / "site.toml"
    site.write_text(f'[gui]\ntrash_dir = "{tmp_path / "trash"}"\n')
    monkeypatch.setenv("MACE_SITE_CONFIG", str(site))
    return tmp_path


def _tree(root: Path) -> Path:
    (root / "structures").mkdir(parents=True)
    (root / "structures" / "MgO.cif").write_text(CIF)
    (root / "structures" / "Si.cif").write_text(CIF + "# Si\n")
    (root / "runs" / "a").mkdir(parents=True)
    (root / "runs" / "a" / "MgO_opt.d12").write_text("MgO\nCRYSTAL\nEND\n")
    (root / "runs" / "a" / "MgO_opt.out").write_text("OUTPUT\n")
    (root / "runs" / "b").mkdir()
    (root / ".hidden").mkdir()
    return root


@pytest.fixture
def st(env):
    from mace.gui import server
    root = _tree(env / "root")
    s = server.GuiState(root, "t")
    try:
        yield s
    finally:
        s.close()


class Handler:
    """What file_routes.handle needs of the server's request handler."""

    def __init__(self, st, headers=None):
        self.state, self.headers = st, dict(headers or {})

    def _json(self, obj, status=200):
        return status, obj

    def _error(self, status, msg):
        return status, {"error": msg}


def call(st, route, body=None, method="POST", gen=True):
    """A route as the server answers it: the dispatcher maps PermissionError to 403, FileNotFoundError to
    404 and ValueError to 400 (server.py's POST handler)."""
    from mace.gui import file_routes
    data = dict(body or {})
    if gen and method == "POST":
        data.setdefault("root_gen", st.root_gen)
    try:
        return file_routes.handle(Handler(st), method, route, data)
    except PermissionError as exc:
        return 403, {"error": str(exc)}
    except FileNotFoundError as exc:
        return 404, {"error": f"not found: {exc}"}
    except ValueError as exc:
        return 400, {"error": str(exc)}


# ------------------------------------------------------------------ 1. mkdir, rename, move
def test_mkdir_rename_and_move(st):
    root = st.root
    s, r = call(st, "files/mkdir", {"dir": "runs", "name": "c"})
    assert s == 200 and r["created"] == "runs/c" and (root / "runs" / "c").is_dir()
    s, r = call(st, "files/mkdir", {"dir": "", "name": "top"})
    assert s == 200 and r["created"] == "top"
    s, r = call(st, "files/mkdir", {"dir": "runs", "name": "c"})
    assert s == 400 and r["error"] == "c already exists in runs"
    s, r = call(st, "files/rename", {"path": "structures/Si.cif", "name": "Si_conv.cif"})
    assert s == 200 and r["moved"] == {"structures/Si.cif": "structures/Si_conv.cif"}
    assert (root / "structures" / "Si_conv.cif").is_file() and not (root / "structures" / "Si.cif").exists()
    s, r = call(st, "files/rename", {"path": "structures/Si_conv.cif", "name": "MgO.cif"})
    assert s == 400 and r["error"] == "MgO.cif already exists in structures"
    s, r = call(st, "files/move", {"paths": ["structures/MgO.cif", "runs/a"], "to": "runs/b"})
    assert s == 200 and r["moved"] == {"structures/MgO.cif": "runs/b/MgO.cif", "runs/a": "runs/b/a"} and not r["failed"]
    assert (root / "runs" / "b" / "a" / "MgO_opt.out").read_text() == "OUTPUT\n"
    s, r = call(st, "files/move", {"paths": ["runs/b/MgO.cif"], "to": ""})
    assert s == 200 and r["moved"] == {"runs/b/MgO.cif": "MgO.cif"}
    (root / "runs" / "b" / "MgO.cif").write_text(CIF)
    s, r = call(st, "files/move", {"paths": ["MgO.cif"], "to": "runs/b"})
    assert s == 400 and r["error"] == "MgO.cif already exists in runs/b"
    # dropped on its own folder: nothing to do
    s, r = call(st, "files/move", {"paths": ["runs/b/MgO.cif"], "to": "runs/b"})
    assert s == 200 and r["moved"] == {}


def _deck_with_record(root: Path) -> Path:
    """runs/a/MgO_sp.d12 written from runs/a/MgO_opt.out, with its parent record runs/a/MgO_sp.handoff/."""
    from mace.codes import parent_run
    deck = root / "runs" / "a" / "MgO_sp.d12"
    deck.write_text("MgO\nCRYSTAL\nEND\n")
    parent_run.write_record(deck, root / "runs" / "a" / "MgO_opt.out", calc_id="c1")
    return deck


def _parent_of(deck: Path) -> Path:
    from mace.codes import parent_run
    rec = parent_run.load_record(deck)
    return deck.parent / rec["parent"]["path"]


def test_a_decks_parent_record_goes_with_it(st):
    """Rename and Move carry ``<stem>.handoff/`` with a CRYSTAL deck under its new stem, its parent's path named from
    the new folder; a record already at the new place refuses the rename or move, and nothing moves."""
    root = st.root
    deck = _deck_with_record(root)
    out = root / "runs" / "a" / "MgO_opt.out"
    s, r = call(st, "files/rename", {"path": "runs/a/MgO_sp.d12", "name": "MgO_sp2.d12"})
    assert s == 200 and r["moved"] == {"runs/a/MgO_sp.d12": "runs/a/MgO_sp2.d12",
                                       "runs/a/MgO_sp.handoff": "runs/a/MgO_sp2.handoff"}
    assert not (root / "runs" / "a" / "MgO_sp.handoff").exists()
    assert _parent_of(root / "runs" / "a" / "MgO_sp2.d12").resolve() == out.resolve()
    s, r = call(st, "files/move", {"paths": ["runs/a/MgO_sp2.d12"], "to": "runs/b"})
    assert s == 200 and r["moved"] == {"runs/a/MgO_sp2.d12": "runs/b/MgO_sp2.d12",
                                       "runs/a/MgO_sp2.handoff": "runs/b/MgO_sp2.handoff"} and not r["failed"]
    assert sorted(x.name for x in (root / "runs" / "a").iterdir()) == ["MgO_opt.d12", "MgO_opt.out"]
    assert _parent_of(root / "runs" / "b" / "MgO_sp2.d12").resolve() == out.resolve()
    # the deck picked with its record folder: both move as they are
    s, r = call(st, "files/move", {"paths": ["runs/b/MgO_sp2.d12", "runs/b/MgO_sp2.handoff"], "to": "runs"})
    assert s == 200 and r["moved"] == {"runs/b/MgO_sp2.d12": "runs/MgO_sp2.d12",
                                       "runs/b/MgO_sp2.handoff": "runs/MgO_sp2.handoff"} and not r["failed"]
    assert (root / "runs" / "MgO_sp2.handoff" / "handoff.json").is_file()
    # a record already there refuses
    (root / "runs" / "X.handoff").mkdir()
    s, r = call(st, "files/rename", {"path": "runs/MgO_sp2.d12", "name": "X.d12"})
    assert s == 400 and r["error"] == "X.handoff already exists in runs: it would hold the parent record of X.d12"
    (root / "runs" / "b" / "MgO_sp2.handoff").mkdir()
    s, r = call(st, "files/move", {"paths": ["runs/MgO_sp2.d12"], "to": "runs/b"})
    assert s == 400 and r["error"] == ("MgO_sp2.handoff already exists in runs/b: it would hold the parent record of "
                                       "MgO_sp2.d12")
    assert (root / "runs" / "MgO_sp2.d12").is_file() and (root / "runs" / "MgO_sp2.handoff" / "handoff.json").is_file()
    # a file that is not a deck, or a deck without a record, moves alone as before
    s, r = call(st, "files/rename", {"path": "runs/a/MgO_opt.d12", "name": "MgO_opt2.d12"})
    assert s == 200 and r["moved"] == {"runs/a/MgO_opt.d12": "runs/a/MgO_opt2.d12"}


@pytest.mark.parametrize("name", ["a/b", "a\\b", ".dot", "", "  ", " x", "x ", "id_rsa"])
def test_bad_names_are_refused(st, name):
    for route, body in (("files/mkdir", {"dir": "", "name": name}),
                        ("files/rename", {"path": "structures/MgO.cif", "name": name})):
        s, r = call(st, route, body)
        assert s in (400, 403), (route, name, s, r)
    assert (st.root / "structures" / "MgO.cif").is_file()
    s, r = call(st, "files/rename", {"path": "structures/MgO.cif", "name": "a/b"})
    assert r["error"] == "a/b: a name cannot contain / or \\ or start with a dot"


def test_targets_outside_the_folder_are_refused(st, env):
    root = st.root
    outside = env / "outside"
    outside.mkdir()
    (outside / "secret.cif").write_text(CIF)
    os.symlink(outside, root / "linkdir")
    os.symlink(outside / "secret.cif", root / "structures" / "link.cif")
    bad = [
        ("files/mkdir", {"dir": "../outside", "name": "x"}),
        ("files/mkdir", {"dir": "linkdir", "name": "x"}),
        ("files/mkdir", {"dir": str(outside), "name": "x"}),
        ("files/mkdir", {"dir": ".hidden", "name": "x"}),
        ("files/rename", {"path": "linkdir/secret.cif", "name": "x.cif"}),
        ("files/rename", {"path": "structures/link.cif", "name": "x.cif"}),
        ("files/rename", {"path": "../outside/secret.cif", "name": "x.cif"}),
        ("files/move", {"paths": ["structures/MgO.cif"], "to": "linkdir"}),
        ("files/move", {"paths": ["structures/MgO.cif"], "to": ".hidden"}),
        ("files/move", {"paths": ["structures/MgO.cif"], "to": "../outside"}),
        ("files/move", {"paths": ["linkdir/secret.cif"], "to": "runs"}),
        ("files/move", {"paths": [str(outside / "secret.cif")], "to": "runs"}),
        ("files/trash", {"paths": ["structures/link.cif"]}),
        ("files/trash", {"paths": ["linkdir"]}),
        ("files/trash", {"paths": [".hidden"]}),
        ("files/trash", {"paths": ["."]}),
    ]
    for route, body in bad:
        s, r = call(st, route, body)
        assert s in (400, 403, 404), (route, body, s, r)
    from mace.gui import file_routes
    with pytest.raises(PermissionError):
        file_routes.mkdir(st, "linkdir", "x")
    with pytest.raises(PermissionError):
        file_routes.mkdir(st, ".hidden", "x")
    with pytest.raises(PermissionError):
        file_routes.source(st, "linkdir/secret.cif")
    assert sorted(p.name for p in outside.iterdir()) == ["secret.cif"]
    assert (root / "structures" / "MgO.cif").is_file()


def test_writes_need_the_folder_the_page_shows(st):
    s, r = call(st, "files/mkdir", {"dir": "", "name": "x"}, gen=False)
    assert s == 400 and "root_gen" in r["error"]
    s, r = call(st, "files/mkdir", {"dir": "", "name": "x", "root_gen": st.root_gen + 1})
    assert s == 409 and r["error"] == "The folder changed; reload"
    assert not (st.root / "x").exists()


# ------------------------------------------------------------------ 2. into itself, links
def test_a_folder_never_moves_into_itself_and_a_link_moves_as_a_link(st):
    root = st.root
    s, r = call(st, "files/move", {"paths": ["runs"], "to": "runs/a"})
    assert s == 400 and r["error"] == "runs cannot be moved into itself"
    s, r = call(st, "files/move", {"paths": ["runs/a"], "to": "runs/a"})
    assert s == 400 and r["error"] == "a cannot be moved into itself"
    os.symlink("../structures/MgO.cif", root / "runs" / "mgo_link.cif")
    s, r = call(st, "files/move", {"paths": ["runs/mgo_link.cif"], "to": "runs/b"})
    assert s == 200, r
    moved = root / "runs" / "b" / "mgo_link.cif"
    assert os.path.islink(moved) and os.readlink(moved) == "../structures/MgO.cif"
    assert (root / "structures" / "MgO.cif").read_text() == CIF
    s, r = call(st, "files/trash", {"paths": ["runs/b/mgo_link.cif"]})
    assert s == 200 and len(r["ids"]) == 1
    from mace.gui import trash
    item = trash.config().dir / r["ids"][0] / "item"
    assert os.path.islink(item) and (root / "structures" / "MgO.cif").read_text() == CIF


def test_a_move_across_filesystems_copies_whole_before_removing(st, monkeypatch):
    """A rename that crosses filesystems (EXDEV) becomes copy, rename of the whole copy, then removal; a copy
    cut short leaves the source untouched and no partial file behind."""
    from mace.gui import trash
    root = st.root
    real_rename = os.rename

    def exdev(a, b, *k, **kw):
        if str(a).endswith(("runs/a", "MgO.cif")):
            raise OSError(errno.EXDEV, "Invalid cross-device link")
        return real_rename(a, b, *k, **kw)
    monkeypatch.setattr(trash.os, "rename", exdev)
    size = os.stat(root / "runs" / "a" / "MgO_opt.d12").st_size
    s, r = call(st, "files/move", {"paths": ["runs/a"], "to": "runs/b"})
    assert s == 200 and r["moved"] == {"runs/a": "runs/b/a"}, r
    assert not (root / "runs" / "a").exists()
    assert os.stat(root / "runs" / "b" / "a" / "MgO_opt.d12").st_size == size
    assert not [p for p in (root / "runs" / "b").iterdir() if p.name.startswith(".")]

    def broken(a, b, *k, **kw):
        raise OSError(errno.ENOSPC, "No space left on device")
    monkeypatch.setattr(trash.shutil, "copy2", broken)
    s, r = call(st, "files/trash", {"paths": ["structures/MgO.cif"]})
    assert s == 200 and r["ids"] == [] and r["failed"][0]["path"] == "structures/MgO.cif", r
    assert (root / "structures" / "MgO.cif").read_text() == CIF
    assert trash.items(trash.config()) == []


# ------------------------------------------------------------------ 3. trash and restore
def test_trash_and_restore_round_trip(st, env):
    from mace.gui import trash
    root = st.root
    size = os.stat(root / "structures" / "MgO.cif").st_size
    s, r = call(st, "files/trash", {"paths": ["structures/MgO.cif", "runs/a"]})
    assert s == 200 and len(r["ids"]) == 2 and r["trashed"] == ["structures/MgO.cif", "runs/a"], r
    assert not (root / "structures" / "MgO.cif").exists() and not (root / "runs" / "a").exists()
    cfg = trash.config()
    assert cfg.dir == env / "trash" and cfg.dir_source == "site.toml"
    assert all(re.fullmatch(r"[0-9]{8}T[0-9]{6}Z-[0-9a-f]{6}", i) for i in r["ids"])
    meta = json.loads((cfg.dir / r["ids"][0] / "meta.json").read_text())
    assert meta["original"] == str(root / "structures" / "MgO.cif") and meta["root"] == str(root)
    assert meta["rel"] == "structures/MgO.cif" and meta["name"] == "MgO.cif" and meta["kind"] == "file"
    assert meta["bytes"] == size and meta["files"] == 1 and meta["host"]
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", meta["trashed_utc"])
    folder = json.loads((cfg.dir / r["ids"][1] / "meta.json").read_text())
    assert folder["kind"] == "folder" and folder["files"] == 2
    assert stat_mode(cfg.dir) == 0o700 and stat_mode(cfg.dir / r["ids"][0]) == 0o700
    s, view = call(st, "files/trash", method="GET")
    assert s == 200 and view["count"] == 2 and all(x["here"] and x["complete"] for x in view["items"])
    assert view["dir"] == str(cfg.dir) and view["retention"] == "days:7" and view["retention_source"] == "MACE"
    s, back = call(st, "files/restore", {"ids": r["ids"]})
    assert s == 200 and [x["path"] for x in back["restored"]] == ["structures/MgO.cif", "runs/a"], back
    assert (root / "structures" / "MgO.cif").read_text() == CIF
    assert (root / "runs" / "a" / "MgO_opt.out").read_text() == "OUTPUT\n"
    assert trash.items(cfg) == []


def stat_mode(p):
    return os.stat(p).st_mode & 0o777


def test_restore_never_replaces_and_takes_a_new_name(st):
    from mace.gui import trash
    root = st.root
    s, r = call(st, "files/trash", {"paths": ["structures/MgO.cif"]})
    iid = r["ids"][0]
    (root / "structures" / "MgO.cif").write_text("NEW\n")
    s, back = call(st, "files/restore", {"ids": [iid]})
    assert s == 400 and back["error"] == "MgO.cif already exists in structures"
    assert (root / "structures" / "MgO.cif").read_text() == "NEW\n"
    s, back = call(st, "files/restore", {"ids": [iid], "as": "MgO_old.cif"})
    assert s == 200 and back["restored"] == [{"id": iid, "path": "structures/MgO_old.cif"}]
    assert (root / "structures" / "MgO_old.cif").read_text() == CIF
    s, back = call(st, "files/restore", {"ids": [iid]})
    assert s == 404
    # a folder that is gone is made again; a request names items by id only
    s, r = call(st, "files/trash", {"paths": ["structures/Si.cif"]})
    s, _ = call(st, "files/trash", {"paths": ["structures"]})
    s, back = call(st, "files/restore", {"ids": r["ids"]})
    assert s == 200 and (root / "structures" / "Si.cif").is_file()
    for bad in ("../x", "x/../../y", str(trash.config().dir), "20261112T000000Z-zzzzzz"):
        s, out = call(st, "files/restore", {"ids": [bad]})
        assert s in (400, 404), (bad, s, out)
        s, out = call(st, "files/trash/empty", {"ids": [bad]})
        assert s in (400, 404), (bad, s, out)


def test_empty_trash(st):
    from mace.gui import trash
    s, a = call(st, "files/trash", {"paths": ["structures/MgO.cif"]})
    s, b = call(st, "files/trash", {"paths": ["structures/Si.cif"]})
    s, r = call(st, "files/trash/empty", {"ids": a["ids"]})
    assert s == 200 and r["deleted"] == 1
    assert [m["id"] for m in trash.items(trash.config())] == b["ids"]
    s, r = call(st, "files/trash/empty", {})
    assert s == 200 and r["deleted"] == 1 and trash.items(trash.config()) == []


# ------------------------------------------------------------------ 4. in use
def _jobs(st, monkeypatch, rows, available=True):
    own = st.jobs.own
    monkeypatch.setattr(own, "available", lambda: available)
    monkeypatch.setattr(own, "get", lambda max_age=0, fresh=False: (rows, time.time()))
    monkeypatch.setattr(own, "ok", available, raising=False)


def _row(jid, name, state, workdir):
    return {"id": jid, "name": name, "state": state, "workdir": str(workdir), "reason": "", "elapsed": "1:00",
            "limit": "1:00:00", "nodes": "1", "cpus": "4"}


def test_files_a_running_job_uses_are_refused(st, monkeypatch):
    root = st.root
    _jobs(st, monkeypatch, [_row("4242", "MgO_opt", "RUNNING", root / "runs" / "a")])
    want = "MgO_opt.d12 is used by job 4242 (running); wait until it ends or cancel it"
    for route, body in (("files/rename", {"path": "runs/a/MgO_opt.d12", "name": "x.d12"}),
                        ("files/move", {"paths": ["runs/a/MgO_opt.d12"], "to": "runs/b"}),
                        ("files/trash", {"paths": ["runs/a/MgO_opt.d12"]})):
        s, r = call(st, route, body)
        assert s == 409 and r["error"] == want and r["in_use"] == [want], (route, s, r)
    s, r = call(st, "files/trash", {"paths": ["runs"]})
    assert s == 409 and r["error"] == "runs is used by job 4242 (running); wait until it ends or cancel it"
    s, r = call(st, "files/move", {"paths": ["runs/a"], "to": "runs/b"})
    assert s == 409 and r["error"].startswith("a is used by job 4242")
    assert (root / "runs" / "a" / "MgO_opt.d12").is_file()
    # another job name in that folder, and other files: free
    s, r = call(st, "files/rename", {"path": "structures/MgO.cif", "name": "MgO2.cif"})
    assert s == 200 and r["note"] is None
    # a job whose folder holds no file of its name is not a MACE job there
    _jobs(st, monkeypatch, [_row("7", "other", "PENDING", root / "runs" / "b")])
    s, r = call(st, "files/trash", {"paths": ["runs/b"]})
    assert s == 200 and len(r["ids"]) == 1


def test_at_most_five_paths_are_named(st, monkeypatch):
    root = st.root
    for k in range(7):
        (root / "runs" / "a" / f"MgO_opt.f{k}").write_text("x")
    _jobs(st, monkeypatch, [_row("9", "MgO_opt", "PENDING", root / "runs" / "a")])
    paths = [f"runs/a/MgO_opt.f{k}" for k in range(7)]
    s, r = call(st, "files/trash", {"paths": paths})
    assert s == 409 and len(r["in_use"]) == 7
    lines = r["error"].split("\n")
    assert len(lines) == 6 and lines[-1] == "… and 2 more"
    assert lines[0] == "MgO_opt.f0 is used by job 9 (pending); wait until it ends or cancel it"


def _db(path: Path, rows):
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE calculations (calc_id TEXT, input_file TEXT, status TEXT, slurm_job_id TEXT)")
    con.executemany("INSERT INTO calculations VALUES (?, ?, ?, ?)", rows)
    con.commit()
    con.close()


def test_a_queued_database_row_is_checked_without_scheduler_tools(st, monkeypatch):
    from mace.gui import file_routes
    root = st.root
    _jobs(st, monkeypatch, [], available=False)
    deck = root / "runs" / "a" / "MgO_opt.d12"
    _db(root / "materials.db", [("calc-1", str(deck), "submitted", "5151"), ("calc-2", str(root / "x.d12"), "completed", "1")])
    s, r = call(st, "files/trash", {"paths": ["runs/a/MgO_opt.d12"]})
    assert s == 409 and r["error"] == "MgO_opt.d12 is used by job 5151 (submitted); wait until it ends or cancel it"
    s, r = call(st, "files/move", {"paths": ["runs"], "to": "structures"})
    assert s == 409 and r["error"].startswith("runs is used by job 5151")
    # without scheduler tools the database rows are all that is checked, and the answer says so for an item that holds
    # a job's input, script or record; a plain structure file holds none, so its answer has no note
    s, r = call(st, "files/rename", {"path": "structures/MgO.cif", "name": "MgO2.cif"})
    assert s == 200 and r["note"] is None
    (root / "structures" / "MgO2.d12").write_text("x\n")
    s, r = call(st, "files/rename", {"path": "structures/MgO2.d12", "name": "MgO3.d12"})
    assert s == 200 and r["note"] == file_routes.NO_JOBS_NOTE == "Running jobs could not be checked here"
    s, view = call(st, "files/trash", method="GET")
    assert view["jobs_checked"] is False


# ------------------------------------------------------------------ 5. where the trash is, when it empties
def test_where_the_trash_is(tmp_path):
    from mace.gui import trash
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    site = tmp_path / "none.toml"
    base = {"MACE_SITE_CONFIG": str(site), "XDG_CONFIG_HOME": str(tmp_path / "c"), "HOME": str(tmp_path / "home")}
    cfg = trash.config({**base, "XDG_DATA_HOME": str(tmp_path / "d")}, {})
    assert cfg.dir == tmp_path / "d" / "mace-tool" / "trash" and cfg.dir_source == "MACE" and not cfg.in_scratch
    cfg = trash.config({**base, "SCRATCH": str(scratch), "XDG_DATA_HOME": str(tmp_path / "d")}, {})
    assert cfg.dir == scratch / ".mace-trash" and cfg.dir_source == "MACE" and cfg.in_scratch
    # $SCRATCH that is not a folder: the user data folder
    cfg = trash.config({**base, "SCRATCH": str(tmp_path / "nope"), "XDG_DATA_HOME": str(tmp_path / "d")}, {})
    assert cfg.dir == tmp_path / "d" / "mace-tool" / "trash"
    site.write_text(f'[gui]\ntrash_dir = "{tmp_path / "site-trash"}"\ntrash_retention = "days:30"\n')
    cfg = trash.config({**base, "SCRATCH": str(scratch)}, {})
    assert (cfg.dir, cfg.dir_source, cfg.kind, cfg.days, cfg.retention_source) == \
        (tmp_path / "site-trash", "site.toml", "days", 30, "site.toml")
    assert cfg.fallback_dir == tmp_path / "site-trash" and cfg.fallback_dir_source == "site.toml"
    gui = {"files.trashDir": str(tmp_path / "mine"), "files.trashRetention": "manual"}
    cfg = trash.config({**base, "SCRATCH": str(scratch)}, gui)
    assert (cfg.dir, cfg.dir_source, cfg.kind, cfg.retention_source) == (tmp_path / "mine", "settings", "manual", "settings")
    assert (cfg.fallback_dir_source, cfg.fallback_kind, cfg.fallback_days) == ("site.toml", "days", 30)
    cfg = trash.config({**base}, {"files.trashRetention": "days", "files.trashDays": 3})
    assert (cfg.kind, cfg.days, cfg.retention) == ("days", 3, "days:3")
    site.write_text('[gui]\ntrash_retention = "sometimes"\ntrash_dir = "relative/path"\n')
    cfg = trash.config({**base, "XDG_DATA_HOME": str(tmp_path / "d")}, {})
    assert (cfg.kind, cfg.days, cfg.retention_source) == ("days", 7, "MACE") and len(cfg.warnings) == 2
    assert cfg.view()["retention_text"] == "After 7 days, at start"
    for text, want in (("days:7", ("days", 7)), ("on-stop", ("on-stop", 0)), ("manual", ("manual", 0)),
                       ("days:0", None), ("days:366", None), ("weekly", None)):
        assert trash.parse_retention(text) == want, text


def _item(cfg, root, name, age_days):
    from mace.gui import trash
    f = root / name
    f.write_text("x\n")
    iid = trash.put(cfg, f, root, name)
    meta_p = cfg.dir / iid / "meta.json"
    meta = json.loads(meta_p.read_text())
    meta["trashed_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() - age_days * 86400))
    meta_p.write_text(json.dumps(meta))
    return iid


def test_purge_keeps_the_days_and_the_choices(tmp_path):
    from mace.gui import trash
    root = tmp_path / "root"
    root.mkdir()
    env = {"MACE_SITE_CONFIG": str(tmp_path / "none.toml"), "HOME": str(tmp_path / "home")}
    gui = {"files.trashDir": str(tmp_path / "trash")}
    cfg = trash.config(env, gui)
    old, new = _item(cfg, root, "old.cif", 8), _item(cfg, root, "new.cif", 6)
    # a copy cut short long ago (its original was never removed): listed as not complete, and purged whatever
    # the retention (Only by hand keeps whole items only)
    cut = cfg.dir / "20200101T000000Z-abcdef"
    cut.mkdir()
    (cut / "meta.json").write_text(json.dumps({"name": "big", "rel": "big", "root": str(root),
                                               "trashed_utc": "2020-01-01T00:00:00Z"}))
    (cut / "item.partial").write_text("half")
    assert [m["complete"] for m in trash.items(cfg) if m["id"] == cut.name] == [False]
    ids = lambda: [m["id"] for m in trash.items(cfg)]
    trash.purge_expired(env=env, gui={**gui, "files.trashRetention": "manual"}, wait=True)
    assert sorted(ids()) == sorted([old, new])
    trash.purge_expired(env=env, gui=gui, wait=True)
    assert ids() == [new]
    # a fake clock two days on: the 6-day item is 8 days old now
    trash.purge_expired(now=time.time() + 2 * 86400, env=env, gui=gui, wait=True)
    assert ids() == []
    a = _item(cfg, root, "a.cif", 0)
    assert trash.empty_on_stop(env, gui) == 0 and ids() == [a]
    assert trash.empty_on_stop(env, {**gui, "files.trashRetention": "on-stop"}) == 1 and ids() == []
    # a purge never makes the trash folder
    gone = {"files.trashDir": str(tmp_path / "never")}
    trash.purge_expired(env=env, gui=gone, wait=True)
    trash.empty_on_stop(env, {**gone, "files.trashRetention": "on-stop"})
    assert not (tmp_path / "never").exists()


def _gui_server(root, env):
    """`mace gui` as a user starts it (the real entry point): (process, url)."""
    p = subprocess.Popen([sys.executable, str(REPO_ROOT / "mace_cli"), "--no-banner", "gui", "--dir", str(root),
                          "--port", "0", "--token", "file-ops-token-0001"], cwd=str(root), env=env,
                         stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                         start_new_session=True)
    lines = []
    for _ in range(60):
        line = p.stdout.readline()
        if not line:
            break
        lines.append(line)
        if re.search(r"http://127\.0\.0\.1:\d+/", line):
            return p, line
    p.kill()
    raise AssertionError("mace gui printed no URL:\n" + "".join(lines))


def test_mace_gui_purges_at_start_and_empties_at_stop(tmp_path):
    """The start hook purges expired items; the stop hook empties the trash for "on-stop" only."""
    from mace.gui import trash
    root = tmp_path / "root"
    root.mkdir()
    xdg = tmp_path / "xdg"
    (xdg / "mace").mkdir(parents=True)
    site = tmp_path / "site.toml"
    site.write_text(f'[gui]\ntrash_dir = "{tmp_path / "trash"}"\n')
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "SCRATCH", "COLORTERM", "TERM")}
    env.update(XDG_CONFIG_HOME=str(xdg), XDG_STATE_HOME=str(xdg / "state"), XDG_CACHE_HOME=str(xdg / "cache"),
               XDG_DATA_HOME=str(tmp_path / "data"), MACE_SITE_CONFIG=str(site), MACE_GUI_PRINT_TOKEN="1",
               MACE_GUI_NO_WARMUP="1", PYTHONDONTWRITEBYTECODE="1")
    cfg = trash.config(env, {})
    old, new = _item(cfg, tmp_path, "old.cif", 8), _item(cfg, tmp_path, "new.cif", 1)
    p, _ = _gui_server(root, env)
    try:
        end = time.time() + 30
        while time.time() < end and old in [m["id"] for m in trash.items(cfg)]:
            time.sleep(0.2)
    finally:
        p.terminate()
        p.wait(timeout=30)
    assert [m["id"] for m in trash.items(cfg)] == [new]
    (xdg / "mace" / "gui.json").write_text(json.dumps({"version": 2, "settings": {"files.trashRetention": "on-stop"}}))
    p, _ = _gui_server(root, env)
    p.terminate()
    p.wait(timeout=30)
    assert trash.items(cfg) == []


# ------------------------------------------------------------------ 6. a folder switch
def test_items_of_another_folder_are_listed_and_restored_only_there(st, env):
    root_a = st.root
    s, r = call(st, "files/trash", {"paths": ["structures/MgO.cif"]})
    iid = r["ids"][0]
    root_b = env / "other"
    root_b.mkdir()
    (root_b / "x.cif").write_text(CIF)
    st.set_root(root_b)
    s, view = call(st, "files/trash", method="GET")
    row = next(x for x in view["items"] if x["id"] == iid)
    assert row["here"] is False and row["root"] == str(root_a) and row["rel"] == "structures/MgO.cif"
    s, back = call(st, "files/restore", {"ids": [iid]})
    assert s == 400 and back["error"] == (f"MgO.cif was trashed from {root_a}; open that folder "
                                         "(File › Open Folder…) to restore it")
    assert not (root_b / "structures").exists()
    st.set_root(root_a)
    s, back = call(st, "files/restore", {"ids": [iid]})
    assert s == 200 and (root_a / "structures" / "MgO.cif").read_text() == CIF


def test_the_dirs_listing(st):
    os.symlink(st.root / "runs", st.root / "runs_link")
    s, r = call(st, "files/dirs", method="GET")
    assert s == 200 and r["dirs"] == ["runs", "runs/a", "runs/b", "structures"] and r["truncated"] is False
