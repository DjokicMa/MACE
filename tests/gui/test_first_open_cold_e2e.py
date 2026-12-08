"""The first structure a fresh server opens, cold (F456-109).

With MACE_GUI_NO_WARMUP=1 the server imports nothing heavy in the background, so the first structure request pays
the import of numpy, spglib and ASE: 0.83-0.94 s of a 1.0-1.1 s first open on dev-amd24 (2026-11-20, five fresh
servers; a second open 0.2 s), and far more where the shared file system answers slowly (INT-FIX-P3.md:430: Python
took 31 s to start on dev-amd24 in the hour shard 2's first opens timed out). The other browser tests warm their
server first (guiharness.warm); this one keeps the cold open as its subject. While it is under way the status bar
says so ("Opening MgO.cif…", shown after 300 ms: shell.js openDoc), and it completes. The structure request is held
in the page (the test wraps window.fetch; nothing in the product), so the status bar is read while the open waits;
once released, the open must end within BOUND_S: 120 s, about four times the slowest start recorded (31 s)."""
import pytest

import guiharness as H

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
pytest.importorskip("ase")

BOUND_S = 120
HOLD = ("window.__held = []; const f0 = window.fetch;"
        "window.fetch = (...a) => /api\\/structure\\?/.test(String(a[0])) ?"
        " new Promise((ok, no) => window.__held.push(() => f0(...a).then(ok, no))) : f0(...a)")


@pytest.fixture
def served(tmp_path_factory):
    """A fresh server for each browser: the first open of each is cold."""
    tmp = tmp_path_factory.mktemp("first_open_cold")
    root = H.examples_copy(tmp)
    proc, base, _ = H.start_server(root, tmp / "xdg", MACE_GUI_NO_WARMUP="1")
    yield base
    proc.terminate()
    proc.wait(timeout=30)


@pytest.mark.parametrize("name", ["firefox", "chromium"])
def test_the_first_open_on_a_cold_server_says_it_is_opening_and_completes(served, name):
    try:
        drv = H.browser(name, width=1280, height=800)
    except Exception as e:                       # noqa: BLE001
        if name == "chromium":
            pytest.skip(f"no Chromium: {e}")
        raise
    try:
        H.load(drv, served)
        drv.execute_script(HOLD)
        drv.execute_script("window.__opened = window.__mace.open('structures/MgO.cif').then(() => true, (e) => String(e))")
        H.wait(drv, "const t = document.getElementById('st-task'); return !!t && t.textContent.trim() === 'Opening MgO.cif…'", 10)
        assert drv.execute_script("const d = window.__mace.activeDoc(); return d ? d.path : null") is None
        drv.set_script_timeout(BOUND_S)
        drv.execute_script("(window.__held || []).splice(0).forEach((go) => go())")
        assert drv.execute_async_script("const done = arguments[0]; window.__opened.then(done)") is True
        assert drv.execute_script("return window.__mace.activeDoc().path") == "structures/MgO.cif"
        H.wait(drv, "return !document.getElementById('st-task')", 10)
        assert not [e for e in H.errors(drv) if "ResizeObserver loop" not in e]
    finally:
        drv.quit()
