"""A managed server's linger record follows File > Open Folder: after the switch its state file names the folder it
serves (``root``) and the one it started in (``start_root``); a reconnect by either folder finds it, and a server
that serves the folder now wins over one that only started there. Through ``mace_cli gui --managed`` subprocesses
(the CLI's own wiring of the record), each lingering for a running task after its connection closes."""
import json

import guiharness as H
from test_cli_hints import Managed, _env, api


def _linger(tmp_path, root, env, to=None):
    m = Managed(root, env)
    ready = m.tagged("MACE_GUI_READY")
    if to is not None:
        st, body = api(ready, "open-folder", {"path": str(to)})
        assert st == 200, body
    st, body = api(ready, "test/task", {"seconds": 40, "job": "sleep", "wait": 0})
    assert st == 202, body
    m.close_stdin()
    H._poll(lambda: any("connection lost" in e for e in list(m.err)), 20)
    return m, ready


def _state(tmp_path, port):
    (f,) = [p for p in (tmp_path / "cache").rglob("managed-*.json") if json.loads(p.read_text())["port"] == port]
    return json.loads(f.read_text())


def test_the_record_names_the_served_folder_and_the_start_folder(tmp_path, monkeypatch):
    a, b = tmp_path / "A", tmp_path / "B"
    a.mkdir()
    b.mkdir()
    env = _env(tmp_path, MACE_GUI_TEST_HOOKS="1", MACE_GUI_ROOTS=str(tmp_path))
    monkeypatch.setenv("XDG_CACHE_HOME", env["XDG_CACHE_HOME"])
    from mace.gui import managed
    m, ready = _linger(tmp_path, a, env, to=b)
    try:
        info = _state(tmp_path, ready["port"])
        assert info["root"] == str(b.resolve()) and info["start_root"] == str(a.resolve()), info
        for folder in (a, b):
            found = managed.find_lingering(folder)
            assert found and found["port"] == ready["port"], (folder, found)
    finally:
        m.kill()


def test_a_server_that_serves_the_folder_wins_over_one_that_started_there(tmp_path, monkeypatch):
    a, b, c = tmp_path / "A", tmp_path / "B", tmp_path / "C"
    for d in (a, b, c):
        d.mkdir()
    env = _env(tmp_path, MACE_GUI_TEST_HOOKS="1", MACE_GUI_ROOTS=str(tmp_path))
    monkeypatch.setenv("XDG_CACHE_HOME", env["XDG_CACHE_HOME"])
    from mace.gui import managed
    # started at B, serves C; first, because a server started at B once another serves B would attach to that one
    m2, r2 = _linger(tmp_path, b, env, to=c)
    m1, r1 = None, None
    try:
        m1, r1 = _linger(tmp_path, a, env, to=b)      # started at A, serves B
        assert managed.find_lingering(b)["port"] == r1["port"]
        assert managed.find_lingering(c)["port"] == r2["port"]
        assert managed.find_lingering(a)["port"] == r1["port"]
    finally:
        m2.kill()
        if m1 is not None:
            m1.kill()
