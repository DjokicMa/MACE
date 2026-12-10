"""File > Open Folder cancels the file-details reading of the folder it leaves (a folder of more than 200 detail
files reads them as tasks) instead of refusing until it ends; any other running task still blocks the open. Through
the real ``mace_cli gui`` subprocess and HTTP."""
import shutil
import threading
import time

from test_open_folder_api import Srv, home  # noqa: F401  (the fake home fixture)

import guiharness as H


def _details(s):
    return [t for t in s.req("api/tasks")[1]["tasks"] if t["kind"] == "details"]


def test_open_folder_cancels_the_details_tasks_of_the_folder_it_leaves(tmp_path, home):
    big = home / "projA" / "many"
    big.mkdir()
    cif = H.EXAMPLES / "structures" / "MgO.cif"
    for i in range(1200):
        shutil.copyfile(cif, big / f"m{i:04d}.cif")
    s = Srv(tmp_path, home / "projA")
    try:
        got = {}
        th = threading.Thread(target=lambda: got.update(r=s.req("api/files?details=1")), daemon=True)
        th.start()
        H._poll(lambda: any(t["state"] == "running" for t in _details(s)), 60)
        assert any(t["state"] == "running" for t in _details(s)), _details(s)
        t0 = time.monotonic()
        st, body = s.req("api/open-folder", {"path": str(home / "projB")})
        assert st == 200, body
        assert time.monotonic() - t0 < 5, time.monotonic() - t0
        assert s.req("api/info")[1]["root"] == str((home / "projB").resolve())
        th.join(120)
        assert not th.is_alive() and "r" in got                       # the old page's request answered
        H._poll(lambda: not any(t["state"] in ("queued", "running") for t in _details(s)), 60)
        states = {t["state"] for t in _details(s)}
        assert "canceled" in states and not states & {"queued", "running"}, states
    finally:
        s.stop()


def _held_reading(tmp_path, home, n_files, hold):
    """A served folder of ``n_files`` CIFs whose details reading the test hook holds before its chunk ``hold`` (until
    Open Folder), the old page's request running in a thread; returned once the hold started: (server, answer, thread)."""
    big = home / "projA" / "many"
    big.mkdir()
    cif = H.EXAMPLES / "structures" / "MgO.cif"
    for i in range(n_files):
        shutil.copyfile(cif, big / f"m{i:04d}.cif")
    s = Srv(tmp_path, home / "projA", MACE_GUI_TEST_HOOKS="1", MACE_GUI_TEST_DETAILS_HOLD=str(hold))
    got = {}
    th = threading.Thread(target=lambda: got.update(r=s.req("api/files?details=1")), daemon=True)
    th.start()

    def held():
        return any(e.get("route") == "details-hold" for e in s.req("api/test/log")[1]["log"])
    H._poll(held, 60)
    assert held()
    return s, got, th


def test_no_chunk_of_the_left_folder_is_queued_after_the_open(tmp_path, home):
    # 1200 CIFs: 19 chunks shown as tasks; the reading is held after its first 2, so the open comes in the middle of
    # the submits, as on a busy machine (GitHub's 4 vCPUs under 4 workers): no later chunk may be queued
    s, got, th = _held_reading(tmp_path, home, 1200, 2)
    try:
        assert len(_details(s)) == 2, _details(s)
        st, body = s.req("api/open-folder", {"path": str(home / "projB")})
        assert st == 200, body
        th.join(60)
        assert not th.is_alive() and "r" in got                       # the old page's request answered
        H._poll(lambda: not any(t["state"] in ("queued", "running") for t in _details(s)), 60)
        tasks = _details(s)
        assert len(tasks) == 2, [(t["title"], t["state"]) for t in tasks]
        assert not {t["state"] for t in tasks} & {"queued", "running"}, tasks
        assert len(got["r"][1]["details"]) <= 2 * 64, len(got["r"][1]["details"])
    finally:
        s.stop()


def test_a_small_folder_s_quiet_details_reading_stops_at_the_open_too(tmp_path, home):
    # 200 CIFs: 4 chunks read quietly (no task listed), held after the first: the other three are never read
    s, got, th = _held_reading(tmp_path, home, 200, 1)
    try:
        st, body = s.req("api/open-folder", {"path": str(home / "projB")})
        assert st == 200, body
        th.join(60)
        assert not th.is_alive() and "r" in got
        assert len(got["r"][1]["details"]) <= 64, len(got["r"][1]["details"])
    finally:
        s.stop()


def test_another_running_task_still_blocks_the_open(tmp_path, home):
    s = Srv(tmp_path, home / "projA", MACE_GUI_TEST_HOOKS="1")
    try:
        assert s.req("api/test/task", {"seconds": 6, "job": "sleep", "wait": 0})[0] == 202
        st, body = s.req("api/open-folder", {"path": str(home / "projB")})
        assert st == 409, body
    finally:
        s.stop()
