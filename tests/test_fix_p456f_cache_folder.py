"""F456-56: every stop of the GUI server removes its cache folder (``mace_gui_cache_*`` in the temp
folder), also a stop whose shutdown steps raise, and a process that ends without reaching
``GuiState.close`` (an exception in the CLI's cleanup before it, Ctrl+C inside it).

Seen on HPCC (INT-FIX-P3: 4 of 20 Chromium chunk runs of tests/gui/test_connect_e2e.py, "assert not
[PosixPath('…/nodetmp/mace_gui_cache_…')]" after "Stopped the server"); ``close()`` ran four shutdowns
before its ``rmtree``, so a raise in one of them skipped the removal (CRT-FIX-P456-fghi m7)."""
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from conftest import REPO_ROOT


@pytest.fixture
def tmp_env(tmp_path, monkeypatch):
    for k, sub in (("XDG_CONFIG_HOME", "xdg"), ("XDG_STATE_HOME", "state"), ("XDG_CACHE_HOME", "cache")):
        monkeypatch.setenv(k, str(tmp_path / sub))
    monkeypatch.delenv("MACE_GUI_HISTORY_DIR", raising=False)
    t = tmp_path / "t"
    t.mkdir()
    monkeypatch.setattr("tempfile.tempdir", str(t))
    root = tmp_path / "root"
    root.mkdir()
    return tmp_path, t, root


def test_a_shutdown_step_that_raises_still_removes_the_cache_folder(tmp_env, monkeypatch):
    from mace.gui import server
    _, t, root = tmp_env
    st = server.GuiState(root, "t")
    assert st.cache.parent == t and st.cache.is_dir()

    def broken():
        raise RuntimeError("the ML host did not stop")
    monkeypatch.setattr(st.mlip_host, "shutdown", broken)
    with pytest.raises(RuntimeError):
        st.close()
    assert not st.cache.exists(), sorted(p.name for p in t.iterdir())


def test_a_server_process_that_ends_without_close_removes_its_cache_folder(tmp_env):
    """The real process end: a GuiState made, then the interpreter exits (no close())."""
    tmp, t, root = tmp_env
    code = textwrap.dedent(f"""
        import sys
        sys.path.insert(0, {str(REPO_ROOT)!r})
        from pathlib import Path
        from mace.gui import server
        st = server.GuiState(Path({str(root)!r}), "t")
        print(st.cache, flush=True)
        raise SystemExit(0)
    """)
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env.update(TMPDIR=str(t), XDG_CONFIG_HOME=str(tmp / "xdg"), XDG_STATE_HOME=str(tmp / "state"),
               XDG_CACHE_HOME=str(tmp / "cache"), PYTHONDONTWRITEBYTECODE="1")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=120)
    assert r.returncode == 0, r.stderr
    made = Path(r.stdout.strip().splitlines()[-1])
    assert made.parent == t and made.name.startswith("mace_gui_cache_")
    assert not made.exists(), sorted(p.name for p in t.iterdir())

