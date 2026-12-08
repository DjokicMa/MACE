"""A `mace gui` server killed (SIGKILL) while its pool is still starting a worker leaves no process behind: the
worker ends on its own once it finds its server gone, also when the server died before the worker's initializer
ran. Such a worker found its parent already gone, set no watch and waited on its call queue forever, with its
resource tracker (FIX-P456i row (a): 20 such pairs on one dev node, up to 13 days old, all from
test_update_api's test_running_tasks_block_update_now, which kills its server about a second after it starts a
task). Here the worker's interpreter start is held on a FIFO until the server is dead, so the kill always falls
between the worker's fork and its initializer."""
import os
import signal
from pathlib import Path

import pytest

import guiharness as H
from test_shutdown_api import Srv

pytestmark = pytest.mark.skipif(not (Path("/proc/self/stat").is_file() and hasattr(os, "mkfifo")),
                                reason="reads each process's session in /proc; holds the worker on a FIFO")

# imported by every Python the server starts (its PYTHONPATH): a pool worker (spawn_main) reads the FIFO to its end
# before it goes on, so it waits there while the test holds the FIFO open
HOLD = """import os
try:
    if b"spawn_main" in open("/proc/self/cmdline", "rb").read() and os.environ.get("HOLD_POOL_WORKER_FIFO"):
        with open(os.environ["HOLD_POOL_WORKER_FIFO"], "rb") as f:
            f.read()
except OSError:
    pass
"""


def _in_session(sid):
    """The processes in session `sid` (the server leads its own: its pool workers and their tracker are in it)."""
    out = []
    for p in Path("/proc").iterdir():
        if p.name.isdigit():
            try:
                fields = (p / "stat").read_text().rsplit(")", 1)[1].split()
                # the whole command line: a worker's "spawn_main" follows its interpreter's path, past the first
                # 100 characters for a venv at a long path (a CI venv on scratch)
                cmd = (p / "cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
            except OSError:
                continue
            if int(fields[3]) == sid:
                out.append((int(p.name), cmd))
    return out


def test_a_worker_whose_server_died_before_it_started_ends(tmp_path):
    hold = tmp_path / "hold"
    hold.mkdir()
    (hold / "sitecustomize.py").write_text(HOLD)
    fifo = tmp_path / "worker.fifo"
    os.mkfifo(fifo)
    held = os.open(fifo, os.O_RDWR)         # a writer that never writes: a worker's read waits until it is closed
    s = Srv(tmp_path, MACE_GUI_TEST_HOOKS="1", PYTHONPATH=str(hold), HOLD_POOL_WORKER_FIFO=str(fifo))
    sid = s.p.pid
    try:
        st, t, _ = s.req("api/test/task", {"seconds": 30, "job": "sleep", "wait": 0})
        assert st == 202, t
        assert H._poll(lambda: [p for p, cmd in _in_session(sid) if "spawn_main" in cmd], 60), "no pool worker started"
        s.p.kill()
        s.p.wait(5)
        os.close(held)                      # the server is gone: the held workers go on to their initializer
        held = None
        # a worker's own watch ends it within a second; 60 s for a slow node
        left = H._poll(lambda: not _in_session(sid), 60) or _in_session(sid)
        assert left is True, f"left behind by the killed server: {left}"
    finally:
        if held is not None:
            os.close(held)
        for pid, _cmd in _in_session(sid):
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
