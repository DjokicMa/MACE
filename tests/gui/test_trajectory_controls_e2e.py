"""A trajectory's controls in the page, in Firefox and in Chromium (MACE_GUI_BROWSER).

A long LAMMPS dump opens with every frame of the file on the Step slider: Previous and Next move one frame of the
file, a frame not among those the open read comes from the file when it is shown (one request, the frames beside it
asked ahead), and the frames read so far are bounded by the "Frames shown by Auto" setting; a dump that grows while
it is open says so in its frame count, and a frame being written is never shown. Go to takes a frame or a timestep
(the nearest frame, the earlier one on a tie, the first of a restart's repeated timestep) and says in a sentence why
it cannot go. Play moves at a Speed from x1/4 to x1024 (x1 is 10 frames a second; above 30 a second it steps over
frames and says so), on a clock the FREQ document shares: FREQ's Speed row, its values and its frames stay as they
were, and so does the page of a CRYSTAL optimization.

``tests/data/ux/trj2_dom_base.json`` holds the CRYSTAL optimization's Timeline and Inspector and FREQ's Mode section
as the page built them before these controls, per browser (``MACE_UX_DOM_WRITE=1`` with ``MACE_UX_DOM_FILE`` writes
it). The made dumps are the made MD runs of ``tests/test_long_dumps_read_by_index.py`` (TIMESTEP 0, 1000, ...)."""
import json
import math
import os
import re
import shutil
import sys
from pathlib import Path

import pytest

import guiharness as H
import p4util as U

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
pytest.importorskip("ase")
from selenium.webdriver.common.keys import Keys  # noqa: E402

sys.path.insert(0, str(H.REPO_ROOT / "tests"))
from test_long_dumps_read_by_index import made  # noqa: E402
from test_trajectory_frames_on_demand import walk, write_dump  # noqa: E402

BR = "chromium" if os.environ.get("MACE_GUI_BROWSER", "firefox").startswith("chrom") else "firefox"
DOM = H.REPO_ROOT / "tests" / "data" / "ux" / "trj2_dom_base.json"
WRITE = os.environ.get("MACE_UX_DOM_WRITE") == "1"
CORPUS = H.REPO_ROOT / "test" / "FREQ"
FREQ = "2_dia2_opt_rev1_freq_B3LYP-D3-D3_optimized.out"
CRYSTAL_OPT = "outputs/Ag2Br3_opt_unfinished.out"
CONVERGED = "outputs/Ag2Br3_opt_converged.out"          # the same run with CRYSTAL's OPT END line appended
P401, P1001, GROW = "p401/rec/job.lammpstrj", "p1001/alone/solo.lammpstrj", "grow/alone/solo.lammpstrj"
P1001_REC, BIG = "p1001/rec/job.lammpstrj", "big/alone/solo.lammpstrj"
RESTART, C11 = "md/restart.lammpstrj", "c11/rec/job.lammpstrj"
XYZ = "alone/ar_md_traj.extxyz"
STEP_ROW = """const f = document.getElementById('o-frame'), o = document.getElementById('o-frame-out'), s = window.MACE.state;
  return {value: Number(f.value), max: Number(f.max), out: o.textContent, frame: s.frame,
          shown: !!(s.traj && s.traj.frames[s.frame]), atoms: s.traj && s.traj.frames[s.frame] ? s.traj.frames[s.frame].cart.length : 0}"""
ASKED = """return performance.getEntriesByType('resource').map((r) => r.name).filter((n) => /properties\\/frames\\?/.test(n))
  .map((n) => new URL(n).searchParams).map((p) => p.get('at') === null ? (p.get('step') === null ? 'open' : 'step=' + p.get('step')) : 'at=' + p.get('at'))"""
DOM_JS = """const out = (sel) => { const e = document.querySelector(sel); if (!e) return null;
    const c = e.cloneNode(true); c.querySelectorAll('canvas').forEach((x) => x.remove()); return c.outerHTML; };
  return {view: out('#opt-view'), transport: out('#o-transport'), inspector: out('#inspector'), freq: out('#freq-opts')}"""
# after a dump: the Timeline and its Steps group without the nodes these controls add (the capture and the check strip
# them alike)
VIEW_STRIP = """const c = document.getElementById('opt-view').cloneNode(true);
    c.querySelectorAll('canvas, [data-trj]').forEach((x) => x.remove()); return c.outerHTML"""
TRANSPORT_STRIP = """const c = document.getElementById('o-transport').cloneNode(true);
    c.querySelectorAll('[data-trj]').forEach((x) => x.remove()); return c.outerHTML"""
# the page's clock driven by the test: requestAnimationFrame queued, performance.now and the window's focus given
# (the browser's own requestAnimationFrame kept as window.__rAF for SETTLED)
CLOCK = """const q = new Map(); let id = 0, T = arguments[0];
  window.__rAF = window.__rAF || window.requestAnimationFrame.bind(window);
  window.requestAnimationFrame = (cb) => { q.set(++id, cb); return id; };
  window.cancelAnimationFrame = (i) => { q.delete(i); };
  performance.now = () => T; document.hasFocus = () => true;
  window.__tickTo = (t) => { T = t; const cbs = [...q.values()]; q.clear(); cbs.forEach((cb) => cb(t)); return cbs.length; };"""
# the page settled: no request of the page open and no change in the document for three of the browser's frames
SETTLED = """const done = arguments[arguments.length - 1], raf = window.__rAF || window.requestAnimationFrame.bind(window);
  if (window.__open === undefined) { window.__open = 0; const f = window.fetch.bind(window);
    window.fetch = (...a) => { window.__open++; return f(...a).finally(() => { window.__open--; }); }; }
  let quiet = 0, n = 0; const o = new MutationObserver(() => { quiet = -1; });
  o.observe(document.body, {subtree: true, childList: true, attributes: true, characterData: true});
  const step = () => { n++; quiet = window.__open ? 0 : quiet + 1;
    if (quiet >= 3 || n > 1200) { o.disconnect(); done(quiet >= 3 ? n : -1); } else raf(step); };
  raf(step);"""
# Go to's sentence shown whole: inside the window and every box that clips it, on top at its four corners
WHOLE = """const m = document.getElementById('o-goto-msg'), r = m.getBoundingClientRect(), bad = [];
  if (!r.width || !r.height) bad.push('no box');
  if (m.scrollWidth > m.clientWidth + 1 || m.scrollHeight > m.clientHeight + 1) bad.push('text cut inside its box');
  if (r.left < 0 || r.top < 0 || r.right > innerWidth || r.bottom > innerHeight) bad.push('outside the window');
  for (let e = m.parentElement; e && e !== document.documentElement; e = e.parentElement) {
    const s = getComputedStyle(e);
    if (s.overflowX === 'visible' && s.overflowY === 'visible') continue;
    const c = e.getBoundingClientRect();
    if (r.left < c.left - 0.5 || r.right > c.right + 0.5 || r.top < c.top - 0.5 || r.bottom > c.bottom + 0.5)
      bad.push('cut by ' + (e.id || e.className)); }
  for (const [x, y] of [[r.left + 2, r.top + 2], [r.right - 2, r.top + 2], [r.left + 2, r.bottom - 2], [r.right - 2, r.bottom - 2]]) {
    const h = document.elementFromPoint(x, y);
    if (!h || !m.contains(h)) bad.push(`covered at ${Math.round(x)},${Math.round(y)} by ${h ? h.id || h.className : null}`); }
  return {bad, rect: [r.left, r.top, r.right, r.bottom].map(Math.round), text: m.textContent}"""


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("trj2")
    root = H.examples_copy(tmp)
    if (CORPUS / FREQ).is_file():
        (root / "freq").mkdir()
        shutil.copy2(CORPUS / FREQ, root / "freq" / FREQ)
    made(root, 100, 401, "p401")
    made(root, 100, 1001, "p1001")
    made(root, 100, 41, "grow")
    made(root, 100, 11, "c11")
    # a restart: timesteps 0 ... 3000, then 2000 ... 4000 again
    frames = walk(lambda f: 1.0 + 0.1 * f, frames=7)
    write_dump(root / RESTART, [(ts, a, b) for ts, (_, a, b) in zip([0, 1000, 2000, 3000, 2000, 3000, 4000], frames)],
               "x y z ix iy iz")
    # an extended XYZ trajectory with no run record, more frames than Auto shows at 10,000 atom positions
    from ase import Atoms
    from ase.io import write
    (root / "alone").mkdir(exist_ok=True)
    write(root / XYZ, [Atoms("Ar100", positions=[[(k % 10) * 3.0 + 0.01 * f, (k // 10) * 3.0, 1.0] for k in range(100)],
                             cell=[30, 30, 30], pbc=True) for f in range(201)], format="extxyz")
    # the optimization's live chip says how long ago its file was written: an old file, the age left out of the pins
    os.utime(root / CRYSTAL_OPT, (1.7e9, 1.7e9))
    (root / CONVERGED).write_text((root / CRYSTAL_OPT).read_text(encoding="utf-8")
                                  + " * OPT END - CONVERGED * E(AU):  -1.0000000000000E+04  POINTS    7 *\n", encoding="utf-8")
    os.utime(root / CONVERGED, (1.7e9, 1.7e9))
    a = U.start_app(tmp / "app", width=1280, height=800, root=root)
    a[0].set_script_timeout(180)
    try:
        yield a
    finally:
        U.stop_app(a)


def _fresh(drv, base):
    """A new page: nothing built that a document of another kind built before."""
    H.load(drv, base)
    U.reset(drv)
    drv.execute_script("window.__mace.settings.set('reduceMotion', 'on')")


def _open(drv, path):
    kind = drv.execute_async_script("""const d = arguments[arguments.length - 1];
        Promise.resolve(window.__mace.open(arguments[0])).then((x) => d(x ? x.kind : null), (e) => d('error: ' + e))""", path)
    H.wait(drv, """const d = window.__mace.doc(), t = window.MACE.state.traj;
        return !!d && d.path === arguments[0] && !!t && !document.getElementById('opt-view').classList.contains('hidden')""", 60, path)
    _settled(drv)
    return kind


def _settled(drv):
    assert drv.execute_async_script(SETTLED) > 0, "the page did not settle in 1,200 frames"


def _open_dump(drv, path, shown=250000):
    """The dump opened with "Frames shown by Auto" at ``shown`` (saved first: the server's Auto reads it)."""
    drv.execute_async_script("""const done = arguments[arguments.length - 1]; window.__mace.settings.set('files.atomFramesShown', arguments[0]);
        Promise.resolve(window.__mace.settings.flush()).then(() => done(1), () => done(0))""", shown)
    drv.execute_script("window.__mace.closeAll(); performance.clearResourceTimings()")
    assert _open(drv, path) == "trajectory"


def _row(drv):
    return drv.execute_script(STEP_ROW)


def _press(drv, cmd):
    drv.execute_script("window.__mace.run(arguments[0])", cmd)


def _go(drv, text, kind="frame"):
    drv.execute_script("const k = document.getElementById('o-goto-kind'); k.value = arguments[0]; k.dispatchEvent(new Event('change'))", kind)
    box = drv.find_element("css selector", "#o-goto")
    box.clear()
    if text:
        box.send_keys(text)
    # Enter always writes the sentence (empty when it goes): a mark no sentence has, then the wait for Enter's answer
    drv.execute_script("document.getElementById('o-goto-msg').textContent = '[waiting]'")
    box.send_keys(Keys.ENTER)
    H.wait(drv, "return document.getElementById('o-goto-msg').textContent !== '[waiting]'", 10)
    return drv.execute_script("return document.getElementById('o-goto-msg').textContent")


def _dom(drv):
    return {k: _norm(v) if v else v for k, v in drv.execute_script(DOM_JS).items()}


def _open_run(drv, path):
    """A CRYSTAL optimization opened and settled: its point map (out/convergence) in, two frames painted."""
    _open(drv, path)
    H.wait(drv, "const c = window.MACE.state.trajConv, t = window.MACE.state.traj; return !!c && !!t && c.path === t.path", 60)
    drv.execute_async_script("const done = arguments[0]; requestAnimationFrame(() => requestAnimationFrame(() => setTimeout(done, 300)))")


def _norm(html):
    """The page as the pins hold it: the static files' version in their paths and a file's age left out."""
    html = re.sub(r"static/v-[0-9A-Za-z]+/", "static/v-X/", html or "")
    return re.sub(r"\d+(?:\.\d+)? (?:s|min|h) ago", "N ago", html)


def _same(got, want, key):
    got, want = _norm(got), _norm(want)
    if got == want:
        return
    i = next((k for k in range(min(len(got), len(want))) if got[k] != want[k]), min(len(got), len(want)))
    raise AssertionError(f"{key} differs at {i}: {got[max(0, i - 150):i + 150]!r} != {want[max(0, i - 150):i + 150]!r}")


def _capture(drv, base):
    """The pieces invariant 1 pins: the CRYSTAL optimization's Timeline (#opt-view), its Steps group and Inspector on a
    fresh page and after a dump opened, and FREQ's Mode section with its Inspector on a fresh page."""
    got = {}
    _fresh(drv, base)
    _open_run(drv, CRYSTAL_OPT)
    d = _dom(drv)
    got.update(opt_view=d["view"], opt_transport=d["transport"], opt_inspector=d["inspector"])
    _open_dump(drv, C11)
    drv.execute_script("window.__mace.closeAll()")
    _open_run(drv, CRYSTAL_OPT)
    got.update(opt_view_after_dump=_norm(drv.execute_script(VIEW_STRIP)),
               opt_transport_after_dump=_norm(drv.execute_script(TRANSPORT_STRIP)))
    if (CORPUS / FREQ).is_file():
        _fresh(drv, base)
        drv.execute_async_script("const done = arguments[1]; window.__mace.openModes(arguments[0]).then(() => done(1))", f"freq/{FREQ}")
        H.wait(drv, "const v = window.__mace.freqView, s = v && v.state(); return s && s.mode", 60)
        _settled(drv)
        d = _dom(drv)
        got.update(freq_opts=d["freq"], freq_inspector=d["inspector"])
    return got


def test_the_optimization_and_freq_pages_are_the_ones_built_before(app):
    """Invariant 1 a and b: byte-equal where nothing is added; after a dump, only nodes it added, each hidden."""
    drv, base = app[0], app[1]
    got = _capture(drv, base)
    if WRITE:
        out = Path(os.environ.get("MACE_UX_DOM_FILE") or DOM)
        old = json.loads(out.read_text(encoding="utf-8")) if out.is_file() else {}
        old[BR] = got
        out.write_text(json.dumps(old, indent=1, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
        pytest.skip(f"written: {out}")
    want = json.loads(DOM.read_text(encoding="utf-8"))[BR]
    # FREQ's pieces only where its output is (the test/ corpus is not in a clone: CI has none)
    freq = ("freq_opts", "freq_inspector") if (CORPUS / FREQ).is_file() else ()
    for key in ("opt_view", "opt_transport", "opt_inspector") + freq:
        if key in want:
            _same(got.get(key), want[key], key)
    # after a dump (the capture's order: the run, the dump, the run): the nodes these controls add, each display:
    # none, and nothing else changed
    _fresh(drv, base)
    _open_run(drv, CRYSTAL_OPT)
    _open_dump(drv, C11)
    drv.execute_script("window.__mace.closeAll()")
    _open_run(drv, CRYSTAL_OPT)
    added = drv.execute_script("""return [...document.querySelectorAll('#opt-view [data-trj]')].map((e) => [e.id,
        getComputedStyle(e).display])""")
    assert added and all(d == "none" for _, d in added), added
    _same(drv.execute_script(VIEW_STRIP), want["opt_view_after_dump"], "opt_view_after_dump")
    _same(drv.execute_script(TRANSPORT_STRIP), want["opt_transport_after_dump"], "opt_transport_after_dump")
    U.no_errors(drv)


def _old_freq_frames(nows, speed, t0, frame):
    """FREQ's clock as it was (docs/freq.js tick: at most 30 draws a second, 24 frames a cycle), the oracle."""
    phase, last, out = 0.0, t0, []
    for now in nows:
        if now - last >= 1000 / 30 - 1:
            phase = (phase + ((now - last) / 1000) * speed) % 1
            last = now
            k = math.floor(phase * 24) % 24
            if k != frame:
                frame = k
        out.append(frame)
    return out


@pytest.mark.parametrize("speed", ["0.2", "1", "3"])
def test_freq_speed_row_and_its_frames_are_as_they_were(app, speed):
    """FREQ's Speed slider: its markup, values and readout, and the frames its clock draws for a given list of times."""
    if not (CORPUS / FREQ).is_file():
        pytest.skip("test/ corpus not present (gitignored)")
    drv, base = app[0], app[1]
    _fresh(drv, base)            # reduced motion: no autoplay, the clock's phase starts at 0
    drv.execute_async_script("const done = arguments[1]; window.__mace.openModes(arguments[0]).then(() => done(1))", f"freq/{FREQ}")
    H.wait(drv, "const v = window.__mace.freqView, s = v && v.state(); return s && s.mode", 60)
    _settled(drv)
    row = drv.execute_script("""const s = document.getElementById('fo-speed'), u = s.parentElement.querySelector('.po-u');
        return [s.outerHTML, s.parentElement.outerHTML, u.textContent]""")
    assert row[0] == '<input type="range" id="fo-speed" min="0.2" max="3" step="0.1" value="1">', row
    assert row[2] == "1.0/s", row
    drv.execute_script("const s = document.getElementById('fo-speed'); s.value = arguments[0]; s.dispatchEvent(new Event('input', {bubbles: true}))", speed)
    assert drv.execute_script("return document.getElementById('fo-speed').parentElement.querySelector('.po-u').textContent") == f"{float(speed):.1f}/s"
    _settled(drv)
    drv.execute_script(CLOCK, 1000.0)
    f0 = drv.execute_script("window.__mace.freqView.play(true); return window.__mace.freqView.stats().frame")
    # 8.25 ms apart: four steps are 33.0 ms, a draw under the clock's 1 ms of slack below 1000 / 30 and none without it
    nows = [1000.0 + 8.25 * k for k in range(1, 400)]
    got = []
    for now in nows:
        got.append(drv.execute_script("window.__tickTo(arguments[0]); return window.__mace.freqView.stats().frame", now))
    assert got == _old_freq_frames(nows, float(speed), 1000.0, f0)
    # hidden: no frame moves, and the clock waits for the page to show again
    drv.execute_script("Object.defineProperty(document, 'hidden', {configurable: true, get: () => true})")
    k = drv.execute_script("return window.__mace.freqView.stats().frame")
    for now in (5000.0, 5100.0, 5200.0):
        assert drv.execute_script("window.__tickTo(arguments[0]); return window.__mace.freqView.stats().frame", now) == k
    drv.execute_script("delete document.hidden; window.__mace.freqView.play(false)")


def test_next_reads_one_frame_of_the_file_and_the_page_keeps_a_bounded_few(app):
    """B1-b: 401 frames of 100 atoms at 10,000 atom positions shown by Auto (one frame in 5 read at the open)."""
    drv = app[0]
    _open_dump(drv, P401, shown=10000)
    assert drv.execute_script("return window.MACE.state.traj.index.length") == 81
    drv.execute_script("performance.clearResourceTimings()")
    _press(drv, "traj.first")
    H.wait(drv, "return window.MACE.state.frame === 0", 10)
    r = _row(drv)
    assert r["max"] == 400 and r["out"] == "Frame 1 of 401 · timestep 0", r
    _press(drv, "traj.next")
    H.wait(drv, "return window.MACE.state.frame === 1 && !!window.MACE.state.traj.frames[1]", 20)
    r = _row(drv)
    assert r["out"] == "Frame 2 of 401 · timestep 1000" and r["shown"] and r["atoms"] == 100, r
    asked = drv.execute_script(ASKED)
    assert asked.count("at=1") == 1, asked
    # every frame, one Next at a time: the frames read on demand stay within 10,000 / 100 = 100
    for k in range(2, 401):
        _press(drv, "traj.next")
        H.wait(drv, "return window.MACE.state.frame === arguments[0] && !!window.MACE.state.traj.frames[arguments[0]]", 20, k)
    held = drv.execute_script("const t = window.MACE.state.traj; return [t.fetched.size, t.frames.filter(Boolean).length]")
    assert 0 < held[0] <= 100 and held[1] <= 81 + 100, held
    assert _row(drv)["out"] == "Frame 401 of 401 · timestep 400000"
    U.no_errors(drv)


def test_a_dump_that_grows_shows_its_new_count_and_never_a_frame_being_written(app):
    drv, root = app[0], app[2]
    _open_dump(drv, GROW, shown=10000)
    assert _row(drv)["max"] == 40
    p = root / GROW
    text = p.read_text()
    one = text[text.rindex("ITEM: TIMESTEP"):]
    with open(p, "a") as fh:
        for ts in (41000, 42000):
            fh.write(one.replace("ITEM: TIMESTEP\n40000\n", f"ITEM: TIMESTEP\n{ts}\n", 1))
        fh.write(one.replace("ITEM: TIMESTEP\n40000\n", "ITEM: TIMESTEP\n43000\n", 1)[:len(one) // 2])
    _press(drv, "traj.last")
    H.wait(drv, "return window.MACE.state.frame === 42 && !!window.MACE.state.traj.frames[42]", 20)
    r = _row(drv)
    assert r["out"] == "Frame 43 of 43 · timestep 42000" and r["atoms"] == 100, r
    U.no_errors(drv)


def test_go_to_a_frame_or_a_timestep(app):
    """B2: Frame k is the readout's k; a timestep goes to the nearest frame, the earlier one on a tie."""
    drv = app[0]
    _open_dump(drv, P1001, shown=10000)
    drv.execute_script("performance.clearResourceTimings()")
    assert _go(drv, "777") == ""
    H.wait(drv, "return window.MACE.state.frame === 776 && !!window.MACE.state.traj.frames[776]", 20)
    assert _row(drv)["out"] == "Frame 777 of 1001 · timestep 776000"
    assert drv.execute_script(ASKED).count("at=776") == 1
    assert _go(drv, "776500", "timestep") == ""
    H.wait(drv, "return window.MACE.state.frame === 776", 20)
    assert _go(drv, "776501", "timestep") == ""
    H.wait(drv, "return window.MACE.state.frame === 777", 20)
    assert _go(drv, "1002") == "No frame 1,002: this trajectory has frames 1 to 1,001."
    assert _go(drv, "0") == "No frame 0: this trajectory has frames 1 to 1,001."
    assert _go(drv, "-3") == "No frame -3: this trajectory has frames 1 to 1,001."
    assert _go(drv, "1.5") == "Enter a whole number."
    assert _go(drv, "abc", "timestep") == "Enter a whole number."
    assert _go(drv, "") == "Enter a frame number."
    assert _go(drv, "", "timestep") == "Enter a timestep."
    assert _go(drv, "2000000", "timestep") == "No timestep 2000000: this dump has timesteps 0 to 1000000."
    assert _go(drv, "-1", "timestep") == "No timestep -1: this dump has timesteps 0 to 1000000."
    assert _row(drv)["frame"] == 777          # a refusal moves nothing
    # the palette command puts the cursor in the field
    _press(drv, "traj.goto")
    assert drv.execute_script("return document.activeElement && document.activeElement.id") == "o-goto"
    U.no_errors(drv)


def test_go_to_a_repeated_timestep_of_a_restart_takes_its_first_frame(app):
    drv = app[0]
    _open_dump(drv, RESTART)
    for ts in ("2000", "2500"):
        assert _go(drv, ts, "timestep") == ""
        H.wait(drv, "return window.MACE.state.frame === 2", 20)
        assert _row(drv)["out"] == "Frame 3 of 7 · timestep 2000"
        _press(drv, "traj.last")
    U.no_errors(drv)


def test_go_to_a_frame_not_shown_of_an_xyz_trajectory_shows_the_nearest_and_says_so(app):
    drv = app[0]
    _open_dump(drv, XYZ, shown=10000)
    every, kinds = drv.execute_script("""const t = window.MACE.state.traj; return [t.every,
        [...document.getElementById('o-goto-kind').options].map((o) => o.value)]""")
    assert every >= 3 and kinds == ["frame"], (every, kinds)
    k = every + 1 + every // 2 + 1                 # between two kept frames, nearer the second
    j = 2 * every + 1
    assert _go(drv, str(k)) == f"Frame {k} is not one of the frames shown: showing frame {j}, the nearest (one in {every})."
    H.wait(drv, "return window.MACE.state.frame === 2", 20)
    U.no_errors(drv)


def test_go_to_s_sentence_shows_whole_in_a_1280x800_window(app):
    """B2 at 1280x800, a dump with its run record (its table in the bottom panel): the sentence Go to writes is whole
    and on top (inside the window and every box that clips it), the longest of a frame's and a timestep's."""
    drv = app[0]
    _open_dump(drv, P1001_REC, shown=10000)
    for text, kind in (("1002", "frame"), ("2000000", "timestep")):
        assert _go(drv, text, kind)
        got = drv.execute_script(WHOLE)
        assert not got["bad"], got
    U.no_errors(drv)


def _speed(drv, speed_index):
    drv.execute_script("const s = document.getElementById('tr-speed'); s.value = arguments[0]; s.dispatchEvent(new Event('input', {bubbles: true}))", speed_index)


def _ready_to_play(drv, speed_index):
    """The Speed stop set, every frame read, the first frame shown, the page's clock the test's: the draws so far."""
    _speed(drv, speed_index)
    drv.execute_async_script("""const done = arguments[arguments.length - 1], t = window.MACE.state.traj;
        window.MACE.fetchFrames(t, 0, t.frames.length, 1).then(() => done(1), (e) => done(String(e)))""")
    _press(drv, "traj.first")
    H.wait(drv, "return window.MACE.state.frame === 0", 10)
    _settled(drv)
    drv.execute_script(CLOCK, 1000.0)
    return drv.execute_script("return window.MACE.state.dumpDraws")


def _play_for(drv, speed_index, seconds):
    """Play from the first frame at a Speed stop, every frame read first, the page clock stepped at 60 Hz: (frames
    moved, frames drawn, the drawn-rate line while playing)."""
    d0 = _ready_to_play(drv, speed_index)
    _press(drv, "traj.play")
    t = 1000.0
    for _ in range(round(seconds * 60)):
        t += 1000 / 60
        drv.execute_script("window.__tickTo(arguments[0])", t)
    _settled(drv)
    got = drv.execute_script("return [window.MACE.state.frame, window.MACE.state.dumpDraws, document.getElementById('tr-rate').textContent]")
    _press(drv, "traj.play")
    return got[0], got[1] - d0, got[2]


def test_play_moves_at_the_speed_and_steps_over_frames_above_30_a_second(app):
    """S: x1 is 10 frames a second; x8 (80 a second) steps over frames, at most 80 / ceil(80 / 30) draws a second."""
    drv = app[0]
    _open_dump(drv, P401)
    assert drv.execute_script("return document.querySelectorAll('#inspector #tr-speed').length") == 1
    row = drv.execute_script("""const s = document.getElementById('tr-speed');
        return [s.min, s.max, s.step, s.value, s.parentElement.querySelector('.po-u').textContent, s.getAttribute('aria-valuetext')]""")
    assert row == ["0", "12", "1", "2", "×1", "×1: 10 frames a second"], row
    moved, drawn, line = _play_for(drv, 2, 2.0)
    assert moved == 20 and drawn == 20, (moved, drawn)
    assert line == "Drawn: 10 frames a second", line
    moved, drawn, line = _play_for(drv, 5, 2.0)
    assert abs(moved - 160) <= 3 and drawn <= 54, (moved, drawn)
    said = drv.execute_script("""const s = document.getElementById('tr-speed');
        return [s.parentElement.querySelector('.po-u').textContent, s.getAttribute('aria-valuetext')]""")
    assert said == ["×8", "×8: 80 frames a second, one in 3 drawn"], said
    assert line == "Drawn: 20 frames a second, one frame in 4", line
    U.no_errors(drv)


def test_the_playback_line_is_timed_by_the_draws_when_each_draw_is_slow(app):
    """S: the Playback line says the frames drawn a second by the draws' own times. The page's clock stepped 1.25 s at
    a time (a page whose every draw takes that long): x1 draws 0.8 frames a second, 12 or 13 frames apart, and the
    line says so from the second draw on (one draw times nothing: the line is empty until then)."""
    drv = app[0]
    _open_dump(drv, P401)
    d0 = _ready_to_play(drv, 2)
    _press(drv, "traj.play")
    lines = []
    for k in range(1, 7):
        drv.execute_script("window.__tickTo(arguments[0])", 1000.0 + 1250 * k)
        lines.append(drv.execute_script("return document.getElementById('tr-rate').textContent"))
    drawn = drv.execute_script("return window.MACE.state.dumpDraws") - d0
    _press(drv, "traj.play")
    assert drawn == 6, drawn
    assert lines[0] == "" and all(re.fullmatch(r"Drawn: 0\.8 frames a second, one frame in 1[23]", x) for x in lines[1:]), lines
    U.no_errors(drv)


def test_the_playback_line_reads_across_its_section_at_1280x800_and_1920x1200(app):
    """S: the Speed row of a trajectory is laid out as FREQ's (css/plot.css, whether or not a FREQ or plot document was
    opened before), and the Playback line under it reads across its section (from its left edge, two lines at most),
    in either window."""
    drv = app[0]
    _open_dump(drv, P401)
    got = {}
    try:
        for w, h in ((1920, 1200), (1280, 800)):
            H.set_viewport(drv, w, h)
            _settled(drv)
            H.wait(drv, "return getComputedStyle(document.getElementById('tr-speed').closest('label')).display === 'grid'", 10)
            _ready_to_play(drv, 5)
            _press(drv, "traj.play")
            for k in range(1, 61):
                drv.execute_script("window.__tickTo(arguments[0])", 1000.0 + k * 1000 / 60)
            # the text's own boxes (a Range over it), against the section's piece that holds the row and the line
            got[w] = drv.execute_script("""const p = document.getElementById('tr-rate'), g = document.createRange();
                g.selectNodeContents(p); const boxes = [...g.getClientRects()], s = p.parentElement.getBoundingClientRect();
                const left = Math.min(...boxes.map((b) => b.left)), right = Math.max(...boxes.map((b) => b.right));
                return {text: p.textContent, at: [Math.round(left - s.left), Math.round(s.right - right)], of: Math.round(s.width),
                        lines: new Set(boxes.map((b) => Math.round(b.top))).size}""")
            _press(drv, "traj.play")
    finally:
        H.set_viewport(drv, 1280, 800)
    for w, g in got.items():
        assert g["text"].startswith("Drawn: ") and abs(g["at"][0]) <= 2 and g["at"][1] >= -1 and g["lines"] <= 2, (w, got)
    U.no_errors(drv)


# the test's own record of Play: each frame the step handler shows (its time), and when the Playback line was written
DRAWS = """window.__draws = []; window.__lineAt = null; window.__t0 = performance.now();
  document.addEventListener('mace-frame-changed', () => window.__draws.push(performance.now()));
  new MutationObserver((ms) => { if (ms.some((m) => (m.target.id || (m.target.parentElement || {}).id) === 'tr-rate'))
    window.__lineAt = performance.now(); }).observe(document.body, {subtree: true, childList: true, characterData: true});"""


def _rate(draws, at, span):
    """frames a second among the draws up to ``at`` that lie in the last ``span`` ms (at least the latest two)"""
    ds = [d for d in draws if d <= at]
    win = [d for d in ds if d >= at - span]
    win = ds[-2:] if len(win) < 2 else win
    return (len(win) - 1) * 1000 / (at - win[0])


def test_the_playback_line_is_the_rate_really_drawn_at_10000_atoms(app):
    """S at a large size: 10,000 atoms a frame, 80 frames (one in 4 read at the open, the rest read as Play needs
    them), Play at x1/2 on the browser's own clock: the frames a second the Playback line says are within a fifth (and
    0.3 a second) of the test's own count of the frames shown, timed by the test over the line's last 1.75 to 2.25 s."""
    drv, base, root = app[0], app[1], app[2]
    if not (root / BIG).is_file():
        made(root, 10000, 80, "big")
    _fresh(drv, base)                  # the browser's own clock (an earlier case drives the page's)
    _open_dump(drv, BIG)
    assert drv.execute_script("return !!window.MACE.state.traj.ondemand")
    _speed(drv, 1)
    _press(drv, "traj.first")
    H.wait(drv, "return window.MACE.state.frame === 0 && !!window.MACE.state.traj.frames[0]", 30)
    _settled(drv)
    drv.execute_script(DRAWS)
    _press(drv, "traj.play")
    H.wait(drv, "return (window.__draws.length >= 6 && performance.now() - window.__t0 >= 3000) || !window.MACE.state.playing", 120)
    line, at, draws, playing = drv.execute_script("""return [document.getElementById('tr-rate').textContent, window.__lineAt,
        window.__draws, window.MACE.state.playing]""")
    if playing:
        _press(drv, "traj.play")
    assert playing, ("Play reached the last frame before six frames were drawn", draws)
    said = re.fullmatch(r"Drawn: (\d+(?:\.\d)?) frames a second(?:, one frame in \d+)?(?:: frames not read yet are skipped)?", line)
    assert said and at, (line, at)
    lo, hi = sorted((_rate(draws, at, 1750), _rate(draws, at, 2250)))
    assert lo * 0.8 - 0.3 <= float(said[1]) <= hi * 1.2 + 0.3, (line, lo, hi, len(draws))
    U.no_errors(drv)


def test_play_pauses_while_the_page_is_hidden(app):
    drv = app[0]
    _open_dump(drv, P401)
    _press(drv, "traj.first")
    drv.execute_script(CLOCK, 1000.0)
    _press(drv, "traj.play")
    drv.execute_script("Object.defineProperty(document, 'hidden', {configurable: true, get: () => true})")
    for k in range(1, 60):
        drv.execute_script("window.__tickTo(arguments[0])", 1000.0 + k * 50)
    assert drv.execute_script("return window.MACE.state.frame") == 0
    # shown again: the clock wakes and Play goes on
    drv.execute_script("delete document.hidden; document.dispatchEvent(new Event('visibilitychange'))")
    for k in range(1, 61):
        drv.execute_script("window.__tickTo(arguments[0])", 4000.0 + k * 1000 / 60)
    _settled(drv)
    assert drv.execute_script("return window.MACE.state.frame") >= 8
    _press(drv, "traj.play")


def test_the_trajectory_settings_have_their_rows(app):
    """Settings › Files and data: the speed Play starts at, the frames it asks ahead, the arrows' bound and the reference."""
    drv = app[0]
    drv.execute_script("document.querySelectorAll('dialog[open]').forEach((d) => d.close()); window.__mace.run('file.settings')")
    H.wait(drv, "return !!document.querySelector('dialog#settings[open]')", 20)
    drv.execute_script("document.querySelector(`#settings .set-nav-item[data-sec='files']`).click()")
    rows = drv.execute_script("""return Object.fromEntries([...document.querySelectorAll('#settings [data-row^="trajectory."]')]
        .map((r) => [r.dataset.row, r.textContent.replace(/\\s+/g, ' ')]))""")
    labels = {"trajectory.playSpeed": "Trajectory playback speed", "trajectory.prefetchFrames": "Frames asked ahead",
              "trajectory.playArrowsAtoms": "Arrows while a trajectory plays", "trajectory.reference": "Trajectory reference"}
    assert sorted(rows) == sorted(labels), rows
    for key, label in labels.items():
        assert label in rows[key], (key, rows[key])
    assert drv.execute_script("return document.querySelector(\"#settings [data-row='trajectory.playSpeed'] select\").selectedOptions[0].textContent") == "×1"
    drv.execute_script("document.querySelectorAll('dialog[open]').forEach((d) => d.close())")
    U.no_errors(drv)


LAZY = ["js/lazy/traj_frames.js", "js/lazy/traj_play.js", "css/traj_play.css", "js/playspeed.js", "js/lazy/trajectory.js",
        "js/lazy/traj_cmp.js", "js/lazy/traj_tables.js"]
# a trajectory's Timeline parts (app.js trj()): the dump's table, readout, comparison, its tables and energy card
TRAJ = ["js/lazy/trajectory.js", "js/lazy/traj_cmp.js", "js/lazy/traj_frames.js", "js/lazy/traj_tables.js"]
LOADED = """return performance.getEntriesByType('resource').map((r) => new URL(r.name).pathname)
  .filter((n) => arguments[0].some((f) => n.endsWith('/' + f))).map((n) => arguments[0].find((f) => n.endsWith('/' + f)))"""


def test_a_fresh_page_loads_no_trajectory_control_and_a_dump_loads_each_once(app):
    """The page's first load carries none of a trajectory's controls (the frame reader, Play, Go to, their rules and
    the Speed module): the first dump read from its file loads each once, the next dump none again."""
    drv, base = app[0], app[1]
    _fresh(drv, base)
    _settled(drv)
    assert drv.execute_script(LOADED, LAZY) == []
    _open_dump(drv, P1001, shown=10000)
    H.wait(drv, "return !!document.getElementById('o-goto') && !!document.getElementById('tr-speed')", 20)
    assert sorted(drv.execute_script(LOADED, LAZY)) == sorted(LAZY)
    _open_dump(drv, P401, shown=10000)
    H.wait(drv, "return !!document.getElementById('o-goto') && !!document.getElementById('tr-speed')", 20)
    assert drv.execute_script(LOADED, LAZY) == []
    U.no_errors(drv)


def test_a_structure_only_session_loads_no_trajectory_part(app):
    """A structure opened, viewed and closed: none of a trajectory's modules is loaded."""
    drv, base = app[0], app[1]
    _fresh(drv, base)
    _settled(drv)
    kind = drv.execute_async_script("""const d = arguments[arguments.length - 1];
        Promise.resolve(window.__mace.open(arguments[0])).then((x) => d(x ? x.kind : null), (e) => d('error: ' + e))""", "structures/MgO.cif")
    assert kind == "structure", kind
    H.wait(drv, "const d = window.__mace.doc(); return !!d && d.kind === 'structure'", 30)
    _settled(drv)
    assert drv.execute_script(LOADED, LAZY) == []
    U.no_errors(drv)


def test_an_extended_xyz_trajectory_opened_cold_loads_its_timeline_parts_once(app):
    """An extended XYZ trajectory first on a fresh page: the trajectory module and the three it imports, once each; a
    dump after it loads none again."""
    drv, base = app[0], app[1]
    _fresh(drv, base)
    _settled(drv)
    assert _open(drv, XYZ) == "trajectory"
    H.wait(drv, "return !!document.getElementById('o-ref') && document.querySelectorAll('#o-dump tbody tr').length > 0", 30)
    assert sorted(drv.execute_script(LOADED, TRAJ)) == sorted(TRAJ)
    drv.execute_script("performance.clearResourceTimings()")
    _open_dump(drv, C11)
    assert drv.execute_script(LOADED, TRAJ) == []
    U.no_errors(drv)


TITLE = """return [document.getElementById('o-title').textContent, document.getElementById('o-status').textContent,
  window.MACE.state.traj.frames.length]"""


def test_the_timeline_names_the_run_by_its_file_and_says_how_it_ended(app):
    """The Timeline's heading is the file's name, as its tab reads, and the line under it says in words how the
    optimization ended (CRYSTAL's OPT END line read, never shown raw); a dump's and an extended XYZ's heading is its
    file's name too."""
    drv, base = app[0], app[1]
    _fresh(drv, base)
    _open_run(drv, CRYSTAL_OPT)
    title, status, n = drv.execute_script(TITLE)
    assert title == "Ag2Br3_opt_unfinished.out" and status == f"Optimization not finished, {n} points", (title, status)
    _open_run(drv, CONVERGED)
    assert drv.execute_script(TITLE)[:2] == ["Ag2Br3_opt_converged.out", "Optimization converged, 7 points"]
    _open_dump(drv, C11)
    title, status, _ = drv.execute_script(TITLE)
    assert title == "job.lammpstrj" and status.startswith("LAMMPS dump · "), (title, status)
    assert _open(drv, XYZ) == "trajectory"
    title, status, _ = drv.execute_script(TITLE)
    assert title == "ar_md_traj.extxyz" and status.startswith("Extended XYZ · "), (title, status)
    U.no_errors(drv)


def test_no_color_literal_in_the_controls():
    """Colors only from css/tokens.css in the Speed module, the Playback and Go to code and their rules, and a
    trajectory's tables and energy card."""
    import re
    static = H.REPO_ROOT / "mace" / "gui" / "static"
    parts = {name: (static / name).read_text(encoding="utf-8")
             for name in ("js/playspeed.js", "js/lazy/traj_play.js", "css/traj_play.css", "js/lazy/traj_tables.js")}
    for name, text in parts.items():
        assert not re.search(r"#[0-9a-fA-F]{3,8}\b|rgba?\(|hsla?\(", text), name
