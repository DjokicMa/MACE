"""F456-195: a Setup job queued or running when the GUI's state is closed (``GuiState.close``) never makes the GUI's
cache folder (``mace_gui_cache_*``) again after ``close`` removed it: close cancels the Setup ("deck") tasks and waits
for them before the folder goes (f3's classing run: one empty ``mace_gui_cache_*`` folder, mode 755, left per CI
shard-2 run).

In process, as the shard's tests close their states. The leftover's cause: a Setup task waiting for a free core
(``compute.GATE``) when ``close`` ran started after it, and its first step (``st.disk.acquire``: the job's folder
with its parents) made the cache folder again. Here the one core is held while the task is submitted and released
after ``close``."""
import shutil
import threading
import time

import guiharness as H

CIF = H.REPO_ROOT / "examples" / "suite" / "2-dense-3d" / "diamond" / "OPT" / "diamond_opt.cif"


def test_a_setup_job_waiting_at_close_leaves_no_cache_folder(tmp_path, monkeypatch):
    from mace.gui import compute, server
    monkeypatch.setenv("MACE_SITE_CONFIG", "none")
    root = tmp_path / "proj"
    root.mkdir()
    shutil.copyfile(CIF, root / CIF.name)
    st = server.GuiState(root, "t")
    cache = st.cache
    cap = compute.GATE.cap
    compute.GATE.resize(1)
    held, free = threading.Event(), threading.Event()

    def hold():
        with compute.GATE.slot(pool=False):
            held.set()
            free.wait(60)
    holder = threading.Thread(target=hold, daemon=True)
    holder.start()
    try:
        assert held.wait(30)
        job, title = server._setup_job(st, {"source": {"path": CIF.name}, "calc_type": "SP", "preview": True})
        t = server.cli_task(st, "deck", title, job)
        end = time.monotonic() + 30
        while not compute.GATE.cond._waiters:                   # the task's thread waits for the one core
            assert time.monotonic() < end and t.state == "queued", t.state
            free.wait(0.01)
        assert t.state == "queued", t.state
        st.close()
        assert not cache.exists(), "close() removed the cache folder"
        free.set()
        assert t.done.wait(120), t.state
        assert not cache.exists(), (t.state, sorted(str(p.relative_to(cache)) for p in cache.rglob("*")))
        assert t.state == "canceled", (t.state, t.error)
    finally:
        free.set()
        holder.join(30)
        compute.GATE.resize(cap)
        shutil.rmtree(cache, ignore_errors=True)
