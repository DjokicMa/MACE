"""The run-frame banner of a run's Atoms, Coordination and Measurements panels names CRYSTAL's POINT (p2's seen).

The banner ("Frame k of M · POINT p (read-only). ...") took POINT k + 1, which is wrong for a restart; it now reads the
server's point map, as the Timeline's "Step k of M" does: examples/gui's Ag2Br3 optimization starts at POINT 3 (frame
1) and stops in POINT 7, so frame 1 is POINT 3, frame 4 POINT 6, and frame 0, before the run's first point, its
initial geometry. A fresh run's frame 0 stays POINT 1 (tests/gui/test_run_panels_e2e.py). The real `mace gui`;
MACE_GUI_BROWSER's browser."""
import pytest

import guiharness as H
import p4util as U

pytest.importorskip("selenium.webdriver")

RUN = "outputs/Ag2Br3_opt_unfinished.out"
BANNER = "const b = document.querySelector('.bottom-pane.atoms .run-ro-t'); return b ? b.textContent : ''"


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("p3_banner")
    a = U.start_app(tmp)
    try:
        yield a
    finally:
        U.stop_app(a)


def _frame(drv, k):
    drv.execute_script("const f = document.getElementById('o-frame'); f.value = arguments[0]; f.dispatchEvent(new Event('input'))", k)
    H.wait(drv, "return window.MACE.state.frame === arguments[0]", 10, k)


@pytest.mark.parametrize("k, words", [(1, "Frame 1 of 5 · POINT 3"), (4, "Frame 4 of 5 · POINT 6"),
                                      (0, "Frame 0 of 5 · Initial geometry")])
def test_the_banner_names_the_point_of_a_restart(app, k, words):
    drv = app[0]
    if not drv.execute_script("const d = window.__mace.doc(); return !!d && d.path === arguments[0]", RUN):
        U.reset(drv)
        assert U.open_doc(drv, RUN, wait_atoms=False) == "trajectory"
        H.wait(drv, "const t = window.MACE.state.traj, c = window.MACE.state.trajConv;"
                    " return !!(t && t.path === arguments[0] && c && c.path === arguments[0])", 60, RUN)
        drv.find_element("css selector", "#bottom-tabs [data-bottom=atoms]").click()
        H.wait(drv, "return document.querySelector('.bottom-pane.atoms').classList.contains('active')", 5)
    _frame(drv, k)
    H.wait(drv, "const b = document.querySelector('.bottom-pane.atoms .run-ro-t'); return !!b && b.textContent.startsWith(arguments[0])",
           15, words)
    assert drv.execute_script(BANNER).startswith(words + " (read-only)."), drv.execute_script(BANNER)
    U.no_errors(drv)
