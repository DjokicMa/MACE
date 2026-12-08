"""The Volume document's slice, plane, grid check and surface-potential tasks are ordinary tasks: a
route whose wait runs out answers 202, and the page then follows the task by its events, so the task
must be broadcast and listed (api/tasks, what the page reconciles on a reconnect), as the orbitals
index is. A quiet task is neither, so the page waited for an event that never came.

In process: the routes run against a server state whose task manager has a stub pool that holds
each job until the test lets it finish, and whose wait gives up at once."""
import json
import queue
import shutil
import sys
from concurrent.futures import Future
from pathlib import Path

import pytest

import guiharness as H

pytest.importorskip("numpy")
sys.path.insert(0, str(H.REPO_ROOT))
CUBE = H.REPO_ROOT / "tests" / "data" / "orbitals" / "ref" / "h2o_ech3.cube"


class Pool:
    """Holds every job's future; ``finish()`` ends them all."""

    def __init__(self):
        self.futures = []

    def acquire_slot(self):
        return len(self.futures)

    def release_slot(self, slot):
        pass

    def set_cancel(self, slot):
        pass

    def submit(self, job, payload, slot):
        f = Future()
        self.futures.append((job, f))
        return f

    def finish(self):
        for _, f in self.futures:
            if not f.done():
                f.set_result({"stub": True})


class Handler:
    def __init__(self, st):
        self.state = st
        self.headers = {}
        self.out = None

    def _q(self, query, name, default=None):
        return (query.get(name) or [default])[0]

    def _json(self, obj, status=200, timing=""):
        self.out = (status, json.loads(json.dumps(obj, default=str)))

    def _error(self, status, message):
        self._json({"error": message}, status)


@pytest.fixture
def state(tmp_path, monkeypatch):
    from mace.gui import server
    from mace.gui.tasks import TaskManager
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    root = tmp_path / "root"
    root.mkdir()
    for name in ("a_DENS.cube", "b_DENS.cube", "c_POT.cube"):
        shutil.copy2(CUBE, root / name)
    st = server.GuiState(root, "t")
    own = st.tasks
    pool = Pool()
    tm = TaskManager(lambda m: pool)
    tm.wait = lambda t, seconds=0.3: t.done.wait(0.05)      # the route's wait runs out: a 202
    st.tasks = tm
    try:
        yield st, tm, pool
    finally:
        pool.finish()
        st.tasks = own
        st.close()


def _events(q, tid, timeout=10):
    """The task events of ``tid`` seen within ``timeout`` (stops at the first finished one)."""
    import time
    out, end = [], time.monotonic() + timeout
    while time.monotonic() < end:
        try:
            ev, data = q.get(timeout=0.2)
        except queue.Empty:
            continue
        q.task_done()
        if ev == "task" and data.get("id") == tid:
            out.append(data["state"])
            if data["state"] in ("done", "failed", "canceled"):
                break
    return out


def _slice(st, h):
    from mace.gui import server
    return server._volume_get(h, "volume/slice", {"path": ["a_DENS.cube"], "axis": ["c"], "index": ["0"]})


def _plane(st, h):
    from mace.gui import volume
    return volume.plane_route(h, {"path": ["a_DENS.cube"], "mode": ["hkl"]})


def _check(st, h):
    from mace.gui import server
    return server._volume_post(h, "volume/check", {"a": "a_DENS.cube", "b": "b_DENS.cube"})


def _mep(st, h):
    from mace.gui import server
    return server._volume_post(h, "volume/mep_range", {"path": "c_POT.cube", "vertices": [0.0, 0.0, 0.0, 1.0, 0.0, 0.0]})


@pytest.mark.parametrize("route, job", [(_slice, "volume.slice"), (_plane, "volume.plane"), (_check, "volume.check"),
                                        (_mep, "volume.mep")], ids=["slice", "plane", "check", "mep"])
def test_a_slow_volume_task_is_broadcast_and_listed(state, route, job):
    st, tm, pool = state
    q = tm.subscribe()
    h = Handler(st)
    route(st, h)
    status, r = h.out
    assert status == 202 and r["detached"], h.out
    tid = r["task"]["id"]
    assert [j for j, _ in pool.futures] == [job]
    assert tid in [t["id"] for t in tm.list()], tm.list()
    pool.finish()
    seen = _events(q, tid)
    assert seen and seen[-1] == "done" and "queued" in seen, seen
    assert tid in [t["id"] for t in tm.list()]
