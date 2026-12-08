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


def test_another_running_task_still_blocks_the_open(tmp_path, home):
    s = Srv(tmp_path, home / "projA", MACE_GUI_TEST_HOOKS="1")
    try:
        assert s.req("api/test/task", {"seconds": 6, "job": "sleep", "wait": 0})[0] == 202
        st, body = s.req("api/open-folder", {"path": str(home / "projB")})
        assert st == 409, body
    finally:
        s.stop()
