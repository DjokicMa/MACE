"""U-195, U-201, U-196, U-214, U-228 (G3-18, G3b-23, G3-23): one Timeline for every run that steps.

A CRYSTAL optimization's Timeline has the five buttons a LAMMPS dump has (First, Previous, Play/Pause, Next, Last, a
group named "Steps"), and its slider counts as CRYSTAL does: frame 0 reads "Initial geometry", frame k "Step k of M ·
E = … Ha", with POINT p's geometry at step p − 1, so the last step of an unfinished run is the point the run stopped
after ("Unfinished: no OPT END line after point 6." beside "Step 6 of 6"), and a converged run ends at the point it
converged at. The sliders are named "Step" and "Arrow scale", each with its value as aria-valuetext; the Step slider
takes the toolbar's free width. At 1280x800 with the Inspector open the legend's cell line
wraps, the 3D view is at least 280 px high and no control is cut (the tab scrolls to what is below).

The runs: examples/gui's Ag2Br3 optimization (a restart that starts at POINT 3 and stops in POINT 7) and the corpus's
1_dia_opt_rev1 (a run from POINT 1 that converged); the point numbers are read from the outputs' own lines (V2).
The real `mace gui`; MACE_GUI_BROWSER's browser."""
import os
import re
import shutil
import time

import pytest

import guiharness as H
import p4util as U

pytest.importorskip("selenium.webdriver")
from test_workflow_api import TEST_DATA  # noqa: E402

RUN = "outputs/Ag2Br3_opt_unfinished.out"
FRESH = "fresh/dia_opt.out"


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    src = TEST_DATA / "OPT" / "1_dia_opt_rev1.out"
    if not src.exists():
        pytest.skip("test/ data corpus not present")
    tmp = tmp_path_factory.mktemp("p2_timeline")
    root = H.examples_copy(tmp)
    # the unfinished run dated an hour back, as a run stopped long ago: a copy keeps the checkout's time, and an
    # output written in the last 10 minutes reads as still running
    old = time.time() - 3600
    os.utime(root / RUN, (old, old))
    (root / "fresh").mkdir()
    shutil.copy(src, root / FRESH)
    shutil.copy(src.with_suffix(".d12"), root / "fresh" / "dia_opt.d12")
    a = U.start_app(tmp, root=root)
    try:
        yield a
    finally:
        U.stop_app(a)


def _points(path):
    """CRYSTAL's POINT numbers in the output's own lines, and the point count of its OPT END line (None: unfinished)."""
    text = path.read_text(errors="replace")
    pts = [int(x) for x in re.findall(r"OPTIMIZATION - POINT\s+(\d+)", text)]
    end = re.search(r"OPT END - CONVERGED.*POINTS\s+(\d+)", text)
    return pts, int(end.group(1)) if end else None


def _open_run(drv, path):
    U.reset(drv)
    assert U.open_doc(drv, path, wait_atoms=False) == "trajectory"
    H.wait(drv, "const t = window.MACE.state.traj, c = window.MACE.state.trajConv;"
                " return !!(t && t.path === arguments[0] && c && c.path === arguments[0] && window.MACE.state.cmp)", 60, path)


def _go(drv, k):
    drv.execute_script("const f = document.getElementById('o-frame'); f.value = arguments[0]; f.dispatchEvent(new Event('input'))", k)
    H.wait(drv, "return window.MACE.state.frame === arguments[0]", 10, k)
    return drv.execute_script("const f = document.getElementById('o-frame'), o = document.getElementById('o-frame-out');"
                              " return [o.textContent, f.getAttribute('aria-valuetext')]")


def _shown(drv, sel):
    return drv.execute_script("const e = document.querySelector(arguments[0]); return !!(e && e.offsetParent !== null)", sel)


def test_an_unfinished_restart_counts_as_crystal_does(app):
    drv, root = app[0], app[2]
    pts, end = _points(root / RUN)
    assert end is None and pts[0] == 3 and pts[-1] == 7, pts          # stopped in POINT 7: after point 6
    _open_run(drv, RUN)
    n = drv.execute_script("return window.MACE.state.traj.frames.length")
    assert n == 6
    text, value = _go(drv, 0)
    assert text == value == "Initial geometry"
    last = pts[-1] - 1
    text, value = _go(drv, n - 1)
    assert text == value == f"Step {last} of {last}", text
    text, value = _go(drv, n - 2)
    assert text == f"Step {last - 1} of {last}", text                 # p3 (d): the readout without E
    assert re.fullmatch(rf"Step {last - 1} of {last} · E = −16032\.\d{{6}} Ha", value), value   # a true minus
    text, value = _go(drv, 1)                                          # POINT 3's geometry: step 2
    assert text == f"Step {pts[0] - 1} of {last}" and value.startswith(f"Step {pts[0] - 1} of {last} · E = "), value
    # the run's own sentence names the same number
    H.wait(drv, "return [...document.querySelectorAll('#problems-list li, .problems li, .problem-row')]"
                ".some((e) => e.textContent.includes(arguments[0]))", 30, f"after point {last}.")
    U.no_errors(drv)


def test_a_converged_run_ends_at_its_point(app):
    drv, root = app[0], app[2]
    pts, end = _points(root / FRESH)
    assert end == 4 and pts[0] == 1, (pts, end)
    _open_run(drv, FRESH)
    n = drv.execute_script("return window.MACE.state.traj.frames.length")
    assert _go(drv, 0)[0] == "Initial geometry"
    text, value = _go(drv, n - 1)
    assert text == f"Step {end} of {end}" and value.startswith(f"Step {end} of {end} · E = "), value
    assert _go(drv, 1)[1].startswith(f"Step 1 of {end} · E = ")
    U.no_errors(drv)


def test_the_five_buttons_step_a_crystal_run(app):
    drv = app[0]
    _open_run(drv, RUN)
    assert drv.execute_script("const g = document.getElementById('o-transport'); return g && [g.getAttribute('role'), g.getAttribute('aria-label')]") \
        == ["group", "Steps"]
    for sel in ("#o-first", "#o-prev", "#o-play", "#o-next", "#o-last"):
        assert _shown(drv, sel), sel
    drv.execute_script("document.getElementById('o-first').click()")
    H.wait(drv, "return window.MACE.state.frame === 0 && document.getElementById('o-frame-out').textContent === 'Initial geometry'", 10)
    drv.execute_script("document.getElementById('o-next').click()")
    H.wait(drv, "return window.MACE.state.frame === 1", 10)
    drv.execute_script("document.getElementById('o-play').click()")
    H.wait(drv, "return document.getElementById('o-play').textContent.trim() === 'Pause'", 10)
    H.wait(drv, "return window.MACE.state.frame === 5 && document.getElementById('o-play').textContent.trim() === 'Play'", 30)
    assert drv.execute_script("return document.getElementById('o-frame-out').textContent") == "Step 6 of 6"
    drv.execute_script("document.getElementById('o-prev').click()")
    H.wait(drv, "return window.MACE.state.frame === 4", 10)
    drv.execute_script("document.getElementById('o-last').click()")
    H.wait(drv, "return window.MACE.state.frame === 5", 10)
    U.no_errors(drv)


def test_two_structures_compared_have_no_steps(app):
    drv = app[0]
    U.reset(drv)
    U.open_doc(drv, "structures/MgO.cif")
    drv.execute_async_script("const done = arguments[1]; window.__mace.compareWith(arguments[0]).then(() => done(1))", "structures/MgO.cif")
    H.wait(drv, "return !!window.MACE.state.cmp", 20)
    assert not _shown(drv, "#o-frame-wrap") and not _shown(drv, "#o-play")
    U.no_errors(drv)


def test_the_sliders_names_and_widths(app):
    drv = app[0]
    _open_run(drv, RUN)
    H.set_viewport(drv, 1920, 1080)
    try:
        got = drv.execute_script("""const f = document.getElementById('o-frame'), s = document.getElementById('o-scale');
          return {frame: [f.getAttribute('aria-label'), f.getAttribute('aria-valuetext'), f.getBoundingClientRect().width],
                  scale: [s.getAttribute('aria-label'), s.getAttribute('aria-valuetext'), s.getBoundingClientRect().width, s.value],
                  out: document.getElementById('o-frame-out').textContent}""")
        assert got["frame"][0] == "Step" and got["frame"][1].startswith(got["out"]), got
        assert got["scale"][0] == "Arrow scale" and got["scale"][1] == f"{got['scale'][3]} times", got
        assert abs(got["scale"][2] - 96) <= 1, got                    # the arrow scale keeps its width
        assert got["frame"][2] > 150, got                               # the Step slider takes the free width
        drv.execute_script("const s = document.getElementById('o-scale'); s.value = 40; s.dispatchEvent(new Event('input'))")
        assert drv.execute_script("return document.getElementById('o-scale').getAttribute('aria-valuetext')") == "40 times"
    finally:
        H.set_viewport(drv, 1280, 800)
    U.no_errors(drv)


def test_the_optimization_document_at_1280x800(app):
    drv = app[0]
    _open_run(drv, RUN)
    H.set_viewport(drv, 1280, 800)
    drv.execute_script("const f = document.getElementById('o-frame'); f.value = 5; f.dispatchEvent(new Event('input'))")
    H.wait(drv, "return window.MACE.state.frame === 5 && !!window.MACE.state.cmp && !!document.querySelector('#o-legend .lg-cell')", 20)
    H.wait(drv, "const i = document.getElementById('inspector'); return !!i && i.offsetWidth > 200", 10)
    m = drv.execute_script("""const tab = document.getElementById('tab-opt'), tb = document.querySelector('#tab-opt .viewer-toolbar'), t = tab.getBoundingClientRect();
      const shown = [...tb.children].filter((c) => c.offsetParent !== null && getComputedStyle(c).display !== 'none');
      const cell = document.querySelector('#o-legend .lg-cell'), out = [];
      for (const e of tab.querySelectorAll('button, input, select, output')) { if (e.offsetParent === null) continue;
        const r = e.getBoundingClientRect(); if (r.right > t.right + 0.5 || r.left < t.left - 0.5) out.push(e.id || e.textContent.trim()); }
      return {view: document.getElementById('opt-viewers').getBoundingClientRect().height,
              rows: new Set(shown.map((c) => Math.round(c.getBoundingClientRect().top))).size,
              cell: [cell.scrollWidth, cell.clientWidth, cell.getClientRects().length && cell.getBoundingClientRect().height], out}""")
    assert m["view"] >= 280, m
    assert m["cell"][0] <= m["cell"][1] + 1, m                          # the cell line wraps, nothing cut
    assert not m["out"], m
    U.no_errors(drv)
