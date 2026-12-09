"""The process pool's release gates (plan section 5.2).

* pool.py relies on two CPython internals: fail loudly here when a Python
  version moves them (the pool then falls back to the stock spawn context);
* the automatic worker count is at most a quarter of the cores, and within SLURM;
* no worker outlives the server: SIGTERM, Ctrl+C (SIGINT to the process
  group, quietly), a hangup (SIGHUP to the group) and SIGKILL, each with a
  pool job running; a kill waits for the executor's own cleanup, so Python's
  exit hook prints nothing.
"""
import inspect
import os
import re
import signal
import subprocess
import sys
import threading
import time

import pytest

import guiharness as H
import p4util as U
from mace.gui import pool, resources


def test_spawn_internals_are_where_pool_expects_them():
    from multiprocessing import popen_spawn_posix, spawn
    assert list(inspect.signature(popen_spawn_posix.Popen._launch).parameters) == ["self", "process_obj"]
    assert list(inspect.signature(spawn.get_preparation_data).parameters) == ["name"]
    assert pool.internals_ok()
    assert isinstance(pool.make_context(), pool.CleanSpawnContext)


def test_a_moved_internal_falls_back_to_the_stock_spawn_context(monkeypatch, capsys):
    from multiprocessing import spawn
    monkeypatch.setattr(spawn, "get_preparation_data", lambda name, extra: {})
    monkeypatch.setattr(pool, "_WARNED", False)
    ctx = pool.make_context()
    assert not isinstance(ctx, pool.CleanSpawnContext) and ctx.get_start_method() == "spawn"
    assert "standard spawn start method" in capsys.readouterr().err
    pool.make_context()
    assert capsys.readouterr().err == ""                 # once


@pytest.mark.parametrize("ncores,slurm,most", [(24, None, 6), (4, None, 1), (2, None, 1), (64, None, 8),
                                               (24, "2", 2), (24, "16", 6)])
def test_auto_worker_count_is_a_quarter_of_the_cores(monkeypatch, ncores, slurm, most):
    monkeypatch.setattr(resources, "cores", lambda: ncores)
    monkeypatch.delenv("MACE_GUI_MAX_WORKERS", raising=False)
    if slurm is None:
        monkeypatch.delenv("SLURM_CPUS_ON_NODE", raising=False)
    else:
        monkeypatch.setenv("SLURM_CPUS_ON_NODE", slurm)
    assert 1 <= resources.effective_workers(None) <= most
    assert resources.effective_workers(None) == min(max(1, ncores // 4), most)


# --- no orphans ------------------------------------------------------------------------

def _session_pids(sid):
    out = []
    for e in os.listdir("/proc"):
        if not e.isdigit():
            continue
        try:
            with open(f"/proc/{e}/stat") as fh:
                fields = fh.read().rsplit(")", 1)[1].split()
        except OSError:
            continue
        if int(fields[3]) == sid and fields[0] != "Z":       # field 6: session id
            out.append(int(e))
    return out


def _foreground_sigint():
    """The server as a terminal starts it: Ctrl+C at its default. A pytest
    started in the background of a script inherits SIGINT ignored, and the
    server would inherit that in turn."""
    signal.signal(signal.SIGINT, signal.SIG_DFL)


def _nice(pid):
    with open(f"/proc/{pid}/stat") as fh:
        return int(fh.read().rsplit(")", 1)[1].split()[16])


@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGINT, signal.SIGHUP, signal.SIGKILL],
                         ids=["sigterm", "ctrl-c", "hangup", "sigkill"])
def test_no_worker_outlives_the_server(tmp_path, sig):
    root, xdg = H.examples_copy(tmp_path), tmp_path / "xdg"
    log = tmp_path / "server.log"          # a file, not a pipe: an orphan holding it never blocks the test
    with open(log, "w") as fh:
        proc = subprocess.Popen(
            [sys.executable, str(H.MACE_CLI), "--no-banner", "gui", "--dir", str(root), "--port", "0",
             "--token", H.TOKEN],
            stdin=subprocess.DEVNULL, stdout=fh, stderr=subprocess.STDOUT, text=True,
            env=H.env(xdg, MACE_GUI_TEST_HOOKS="1", MACE_GUI_NO_WARMUP="1", MACE_GUI_MAX_WORKERS="2"),
            start_new_session=True, preexec_fn=_foreground_sigint)
    sid = proc.pid
    try:
        base = None
        end = time.time() + 60
        while time.time() < end and base is None and proc.poll() is None:
            m = re.search(H.URL_RE, log.read_text())
            base = m.group(1) if m else None
            time.sleep(0.1)
        assert base, log.read_text()
        st, _, r = U.post(base, "api/test/task", {"job": "sleep", "seconds": 30, "steps": 60, "wait": 0})
        assert st in (200, 202), r
        workers = []
        end = time.time() + 20
        while time.time() < end and not workers:
            workers = (U.req(base, "api/test/pool")[2].get("pool") or {}).get("pids") or []
            time.sleep(0.2)
        assert workers, "no pool worker started"
        assert all(_nice(w) >= 10 for w in workers)
        if sig in (signal.SIGINT, signal.SIGHUP):
            os.killpg(sid, sig)                    # Ctrl+C and a hangup reach the whole group
        else:
            os.kill(proc.pid, sig)
        proc.wait(timeout=10)
        end = time.time() + 10
        left = _session_pids(sid)
        while left and time.time() < end:
            time.sleep(0.2)
            left = _session_pids(sid)
        out = log.read_text()
        assert not left, (left, out[-2000:])
        if sig != signal.SIGKILL:
            assert "KeyboardInterrupt" not in out and "Traceback" not in out, out[-3000:]
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)
        for p in _session_pids(sid):
            try:
                os.kill(p, signal.SIGKILL)
            except OSError:
                pass


def test_one_worker_still_writes_a_deck(tmp_path):
    """One worker (MACE_GUI_MAX_WORKERS=1, as on a 4-core salloc): the deck
    task holds the only slot and reads a P1 CIF, whose symmetry (for the
    "this CIF is P1" note) is a gated call; it runs in the task's own slot
    instead of waiting for ever."""
    pytest.importorskip("ase")
    import json
    from ase.io import read, write
    root, xdg = H.examples_copy(tmp_path), tmp_path / "xdg"
    write(str(root / "structures" / "MgO_p1.cif"), read(str(root / "structures" / "MgO.cif")))   # every atom, P 1
    proc, base, _ = H.start_server(root, xdg, MACE_GUI_MAX_WORKERS="1", MACE_GUI_NO_WARMUP="1")
    try:
        cfg = json.loads((H.REPO_ROOT / "mace" / "codes" / "crystal" / "d12" / "example_configs" / "high_accuracy_sp.json").read_text())
        st, _, r = U.post(base, "api/deck/preview", {"mode": "cif2d12", "json": cfg, "structure": "structures/MgO_p1.cif"},
                          timeout=90)
        assert st == 200 and "CRYSTAL" in r["deck"], r
        st, _, info = U.req(base, "api/resources")
        assert st == 200
    finally:
        proc.terminate()
        proc.wait(timeout=15)


def test_nothing_is_submitted_once_the_pool_was_killed():
    """A task dispatched while the server stops must not start a worker the
    exiting server would leave half started (EOFError on stderr)."""
    p = pool.Pool(lambda: 1, lambda *a: None)
    p.shutdown(kill=True)
    with pytest.raises(RuntimeError, match="stopping"):
        p.submit("sleep", {}, 0)
    assert p.ex is None and p.started == 0


def test_a_kill_returns_once_the_executor_closed_its_wakeup_pipe():
    """GitHub's CI on Python 3.11.18 (round 400): `mace gui` stopped by SIGTERM printed "Exception ignored in:
    <module 'threading'> ... concurrent/futures/process.py ... _python_exit ... thread_wakeup.wakeup() ... OSError:
    [Errno 9] Bad file descriptor". 3.11's exit hook writes to each executor's wake-up pipe without the lock its
    manager thread closes the pipe under (3.12 takes one), so a server that exits while that thread is still
    closing the pipe races it. A kill returns only once the manager thread has closed the pipe and ended. Here
    its close is held back 1 s, so a kill that does not wait for the thread returns first every time."""
    p = pool.Pool(lambda: 1, lambda *a: None)
    try:
        slot = p.acquire_slot()
        p.submit("sleep", {"seconds": 30, "steps": 60}, slot)
        manager, wakeup = p.ex._executor_manager_thread, p.ex._executor_manager_thread_wakeup
        close = wakeup.close

        def held_close():
            threading.Event().wait(1.0)
            close()
        wakeup.close = held_close
        assert H._poll(lambda: p.slot_pids[slot] != 0, 60), "the worker never started the job"
        p.shutdown(kill=True)
        assert wakeup._closed and not manager.is_alive()
    finally:
        p.shutdown(kill=True)


def _pool_server(tmp_path):
    root, xdg = tmp_path / "served", tmp_path / "xdg"
    root.mkdir()
    return H.start_server(root, xdg, MACE_GUI_MAX_WORKERS="1", MACE_GUI_NO_WARMUP="1", MACE_GUI_TEST_HOOKS="1")


def _task(base, job, **body):
    return U.post(base, "api/test/task", {"job": job, "wait": 60, **body}, timeout=120)


@pytest.mark.parametrize("job,status,text", [
    # a refusal comes back as one (400 with its list, as the in-process route answers it)
    ("test.refuse", 400, "the test job is refused on purpose"),
    # an exception that cannot be rebuilt from its args (e.g. an error class with two required arguments)
    ("test.unpicklable", 500, "the test job's two-argument error"),
    # the worker process itself exits: reported, and the next task runs on a fresh pool
    ("test.exit", 500, "The worker process stopped"),
])
def test_a_failed_pool_task_leaves_the_pool_usable(tmp_path, job, status, text):
    """BUILDER_UX_AUDIT.md §2 issue 1 (S1): a refusal in a pool worker broke the GUI's process pool for the
    session (RefusedError did not unpickle: BrokenProcessPool, and every later pool task failed at once, the
    pool never recovering); Marcus saw it in the HPCC preview ("A child process terminated abruptly, the process
    pool is not usable anymore"). One worker, so the next task needs the pool the failure left behind."""
    proc, base, _ = _pool_server(tmp_path)
    try:
        st, _, r = _task(base, job)
        assert st == status and text in r["error"], (st, r)
        if job == "test.refuse":
            assert [x["reason"] for x in r["refusals"]] == ["the test job is refused on purpose"]
        if job == "test.exit":
            assert "try again" in r["error"], r
        for _ in range(3):
            st, _, ok = _task(base, "sleep", seconds=0.2, steps=2)
            assert st == 200 and ok.get("pid"), (st, ok)
    finally:
        proc.terminate()
        proc.wait(timeout=15)


@pytest.mark.skipif(not hasattr(signal, "SIGKILL"), reason="POSIX signals")
def test_a_worker_that_dies_between_tasks_is_replaced(tmp_path):
    """S1's second cause (Marcus, HPCC preview: a valid SMILES built once, the next build of it failed with "A
    child process terminated abruptly, the process pool is not usable anymore", and so did every pool task after
    it): a worker that dies while idle breaks its executor with no task running, so nothing replaced it and every
    later submit failed at once. The next task now gets a fresh pool."""
    proc, base, _ = _pool_server(tmp_path)
    try:
        st, _, first = _task(base, "sleep", seconds=0.2, steps=2)
        assert st == 200, first
        os.kill(first["pid"], signal.SIGKILL)

        def reaped():                           # the executor's manager thread saw the dead worker and joined it
            try:
                os.kill(first["pid"], 0)
            except ProcessLookupError:
                return True
            return False
        assert H._poll(reaped, 15)
        for _ in range(3):
            st, _, ok = _task(base, "sleep", seconds=0.2, steps=2)
            assert st == 200 and ok.get("pid") and ok["pid"] != first["pid"], (st, ok)
    finally:
        proc.terminate()
        proc.wait(timeout=15)
