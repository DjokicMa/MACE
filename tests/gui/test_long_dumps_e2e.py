"""Long LAMMPS dumps in the page: the Timeline's frames table and readout name each frame's LAMMPS timestep; a dump
refused for its size says so in one error notice and is not read again as one structure or as text; the Frames
player keeps its frames when an Every is refused for its size and says why by the Every field; a dump frame too
large for its symmetry to be computed says so in the listing and in the Inspector, whose Compute Now computes it.

The real `mace gui` on a copy of examples/gui with made MD runs of Ar atoms (the made runs of
``tests/test_long_dumps_read_by_index.py``), and MACE_GUI_BROWSER's browser. The settings file of the test's own
XDG folder sets ``files.maxAtomFrames`` to its least value (100,000), so a small dump shows the refusal; a made dump
of 2,001 atoms is one over the symmetry setting's default (2,000)."""
import json
import re
import sys
from pathlib import Path

import pytest

import guiharness as H
import p4util as U

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")

sys.path.insert(0, str(H.REPO_ROOT / "tests"))
from test_long_dumps_read_by_index import made  # noqa: E402

STATIC = H.REPO_ROOT / "mace" / "gui" / "static"
C11 = "c11/rec/job.lammpstrj"
SOLO = "c11/alone/solo.lammpstrj"
LOG1001 = "p1001/rec/job.log"
BIG = "big/rec/job.lammpstrj"
WIDE = "w1000/rec/job.lammpstrj"
# the visible part of an element: its rect cut by every ancestor that clips (overflow not visible) and the window
RECTS = """const vis = (el) => { const r = el.getBoundingClientRect(), pane = [0, 0, innerWidth, innerHeight];
  for (let a = el.parentElement; a; a = a.parentElement) { const s = getComputedStyle(a);
    if (s.overflowY !== 'visible' || s.overflowX !== 'visible') { const q = a.getBoundingClientRect();
      pane[0] = Math.max(pane[0], q.left); pane[1] = Math.max(pane[1], q.top); pane[2] = Math.min(pane[2], q.right); pane[3] = Math.min(pane[3], q.bottom); } }
  return {rect: [r.left, r.top, r.right, r.bottom].map(Math.round), pane: pane.map(Math.round),
          inside: r.left >= pane[0] - 1 && r.top >= pane[1] - 1 && r.right <= pane[2] + 1 && r.bottom <= pane[3] + 1 && r.height > 0}; };
return {wrap: vis(document.getElementById('o-frame-wrap')), transport: vis(document.getElementById('o-transport')),
        window: [innerWidth, innerHeight]}"""


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("longdumps")
    root = H.examples_copy(tmp)
    made(root, 100, 11, "c11")
    made(root, 100, 1001, "p1001")
    made(root, 2001, 3, "big")
    made(root, 100, 1000, "w1000")
    conf = tmp / "app" / "xdg" / "mace"
    conf.mkdir(parents=True)
    (conf / "gui.json").write_text(json.dumps({"version": 2, "settings": {"files.maxAtomFrames": 100000}}))
    a = U.start_app(tmp / "app", width=1280, height=800, root=root)
    a[0].set_script_timeout(180)
    a[0].execute_script("window.__mace.settings.set('reduceMotion', 'on')")
    try:
        yield a
    finally:
        U.stop_app(a)


def _clean(drv, width=1280, height=800):
    """No document, dialog or notice left; the settings stay as the test's settings file has them."""
    drv.execute_script("window.__mace.closeAll(); document.querySelectorAll('dialog[open]').forEach((d) => d.close());"
                       "document.querySelectorAll('#toasts > *').forEach((t) => t.remove()); window.__maceErrors.length = 0;")
    H.set_viewport(drv, width, height)


def _open(drv, path):
    return drv.execute_async_script("""const d = arguments[arguments.length - 1];
        Promise.resolve(window.__mace.open(arguments[0])).then((x) => d(x ? x.kind : null), (e) => d('error: ' + e))""", path)


def _frames(drv, path):
    return drv.execute_async_script("""const done = arguments[arguments.length - 1];
        fetch('api/properties/frames?path=' + encodeURIComponent(arguments[0]) + '&every=auto',
              {headers: {'X-Requested-With': 'mace-gui'}}).then((r) => r.json()).then(done, (e) => done(String(e)))""", path)


def _timeline(drv, path, n):
    assert _open(drv, path) == "trajectory", path
    H.wait(drv, f"const f = document.getElementById('o-frame'); return window.__mace.doc().path === '{path}' && "
                f"f && Number(f.max) === {n - 1} && !document.getElementById('o-frame-wrap').classList.contains('hidden')", 60)


@H.needs_ase
def test_the_timeline_names_each_frame_s_timestep_in_its_table_and_readout(app):
    drv = app[0]
    labels = [f["label"] for f in _frames(drv, C11)["frames"]]
    _timeline(drv, C11, 11)
    head = drv.execute_script("return [...document.querySelectorAll('#o-dump-table thead th')].map((h) => h.textContent)")
    assert head == ["Frame", "Timestep", "E (eV)", "t (ps)"], head
    last = drv.execute_script("return [...document.querySelectorAll('#o-dump-table tbody tr')].pop().cells[1].textContent")
    assert last == "10000", last
    out = drv.execute_script("const o = document.getElementById('o-frame-out'); return [o.textContent, o.dataset.tip, "
                             "document.getElementById('o-frame').getAttribute('aria-valuetext')]")
    assert labels[-1].startswith("Frame 11 of 11 · timestep 10000 · E = "), labels[-1]
    assert out == ["Frame 11 of 11 · timestep 10000", labels[-1], labels[-1]], out
    U.no_errors(drv)


@H.needs_ase
def test_a_dump_refused_for_its_size_says_so_and_is_not_read_again(app):
    from mace.core.trajectory import out_of_memory
    drv = app[0]
    sentence = str(out_of_memory(Path(app[2]) / SOLO))
    assert sentence.startswith("solo.lammpstrj (") and "ran out of memory" in sentence, sentence
    _clean(drv)
    drv.execute_script("""window.__urls = []; const f0 = window.__fetch0 = window.fetch, said = arguments[0];
        window.fetch = (u, ...a) => { const s = String(u); window.__urls.push(s);
          return /properties\\/frames/.test(s) ? Promise.resolve(new Response(JSON.stringify({error: said, refused: 'size'}),
            {status: 400, headers: {'Content-Type': 'application/json'}})) : f0(u, ...a); }""", sentence)
    try:
        _open(drv, SOLO)
        H.wait(drv, "return [...document.querySelectorAll('#toasts .toast2')].some((t) => t.textContent.includes(arguments[0]))",
               30, sentence)
        seen = drv.execute_script("""const t = [...document.querySelectorAll('#toasts .toast2')].find((x) => x.textContent.includes(arguments[0]));
            const d = window.__mace.doc();
            return {kind: t.className, timer: t._timer === undefined, urls: window.__urls,
                    doc: d && d.path === arguments[1] ? d.kind : (d && d.srcPath === arguments[1] ? d.kind : null)}""",
                                  sentence, SOLO)
    finally:
        drv.execute_script("if (window.__fetch0) { window.fetch = window.__fetch0; delete window.__fetch0; }")
    assert seen["kind"] == "toast2 error" and seen["timer"], seen
    after = seen["urls"][next(i for i, u in enumerate(seen["urls"]) if "properties/frames" in u) + 1:]
    assert not [u for u in after if re.search(r"api/(structure|text|file)\?", u)], seen["urls"]
    assert seen["doc"] is None, seen


@H.needs_ase
def test_the_frames_player_keeps_its_frames_when_an_every_is_refused(app):
    drv = app[0]
    pane = ".bottom-pane.properties"
    _clean(drv)
    U.open_doc(drv, LOG1001, wait_atoms=False)
    drv.execute_script("document.querySelector('.bottom-tab[data-bottom=properties]').click()")
    H.wait(drv, f"return !!document.querySelector('{pane} [data-pview=frames]')", 60)
    drv.execute_script(f"document.querySelector('{pane} [data-pview=frames]').click()")
    # auto: every 6 of 1,001 frames, the last one added (168 frames)
    H.wait(drv, f"return document.querySelector('{pane} .thm-frame')?.max === '167'", 60)
    H.wait(drv, f"return !!document.querySelector('{pane} .thm-view canvas')", 30)
    assert drv.execute_script(f"return document.querySelector('{pane} .thm-every').value") == "6"
    drv.execute_script(f"const e = document.querySelector('{pane} .thm-every'); e.value = '1'; e.dispatchEvent(new Event('change'))")
    note = H.wait(drv, f"const n = document.querySelector('{pane} .thm-refused'); return n && n.textContent", 60)
    assert note == ("Every 1 would send 1,001 frames of 100 atoms (100,100 atom positions), more than the 100,000 set in "
                    "Settings › Files › Frames sent at once. Every 2 or more fits."), note
    kept = drv.execute_script(f"""const p = document.querySelector('{pane} .thm-player');
        return [p.querySelector('.thm-every').value, p.querySelector('.thm-frame').max, !!p.querySelector('.thm-view canvas'),
                p.querySelector('.thm-frame-out').textContent]""")
    assert kept[:3] == ["6", "167", True], kept
    assert kept[3].startswith("Frame 1 of 1001 · timestep 0"), kept
    U.no_errors(drv)


@H.needs_ase
def test_a_frame_too_large_for_its_symmetry_says_so_in_the_listing_and_the_inspector(app):
    drv = app[0]
    _clean(drv)
    row = f"#file-list .file[data-path=\"{BIG}\"]"
    H.wait(drv, f"return !!document.querySelector('{row} .file-det')", 60)
    det = drv.execute_script(f"""const r = document.querySelector('{row}'), d = r.querySelector('.file-det');
        return [d.textContent, d.classList.contains('cut'), d.offsetParent !== null && d.getBoundingClientRect().width > 0, r.title]""")
    note = "Not computed for a trajectory frame of 2,001 atoms (more than 2,000): Compute Now finds it"
    assert det[:3] == ["Ar · 2001 atoms, symmetry n/a", False, True], det
    assert det[3].endswith(f"· Ar · 2001 atoms, symmetry n/a · {note}"), det
    _timeline(drv, BIG, 3)
    drv.execute_script("if (!document.querySelector('.inspector') || document.querySelector('.inspector').offsetParent === null) "
                       "window.__mace.run('view.inspector')")
    sym = H.wait(drv, "const s = [...document.querySelectorAll('.inspector .insp-section')].find((x) => /symmetry/i.test("
                      "(x.querySelector('.insp-head') || {}).textContent || '')); return s && s.textContent.includes('Not computed') && "
                      "[s.querySelector('.insp-body').innerText.split('\\n').filter(Boolean)[0], !!s.querySelector('.sym-compute')]", 30)
    assert sym == [note, True], sym
    # the existing request computes it on demand
    drv.execute_script("[...document.querySelectorAll('.inspector .sym-compute')][0].click()")
    got = H.wait(drv, "const s = [...document.querySelectorAll('.inspector .insp-section')].find((x) => /symmetry/i.test("
                      "(x.querySelector('.insp-head') || {}).textContent || '')); return s && !s.textContent.includes('Not computed') && "
                      "s.querySelector('.insp-body').innerText", 120)
    assert got and "Compute Now" not in got, got
    U.no_errors(drv)


def test_rows_under_the_threshold_are_as_before(app):
    """A dump frame under the threshold and a file that is no trajectory keep their rows: formula and atoms shown, the
    space group in the tooltip."""
    drv = app[0]
    for path, det, sg in ((C11, "Ar · 100 atoms", "P1"), ("structures/MgO.cif", "MgO · 8 atoms", "Fm-3m")):
        row = f"#file-list .file[data-path=\"{path}\"]"
        got = H.wait(drv, f"const d = document.querySelector('{row} .file-det'); return d && [d.textContent, document.querySelector('{row}').title]", 60)
        assert got[0] == det, got
        assert got[1].endswith(f"· {det} · {sg}") and "n/a" not in got[1], got


@H.needs_ase
def test_the_step_row_is_in_view_when_a_dump_opens_in_a_1280x800_window(app):
    """A window of 1280x800 (its page shorter than that by the browser's own bars): the Step row and its five buttons
    are inside the document pane when a dump opens."""
    drv = app[0]
    _clean(drv)
    drv.set_window_size(1280, 800)
    try:
        _timeline(drv, WIDE, 1000)
        try:
            H.wait(drv, "const f = () => {" + RECTS + "}; const r = f(); return r.wrap.inside && r.transport.inside", 10)
        except AssertionError:
            pass
        got = drv.execute_script(RECTS)
        assert got["wrap"]["inside"] and got["transport"]["inside"], got
    finally:
        _clean(drv)


def test_no_sleep_and_no_color_literal():
    """No fixed sleep in this file; the page's lines for long dumps hold no color literal (colors only from
    css/tokens.css)."""
    me = Path(__file__).read_text()
    assert "time." + "sleep" not in me
    # a dump's Timeline parts: the trajectory module the page loads with the first trajectory
    traj = (STATIC / "js" / "lazy" / "trajectory.js").read_text()
    thermo = (STATIC / "js" / "results" / "thermo.js").read_text()
    parts = [traj[traj.index("function dumpShort("):traj.index("/** The readout's text of frame i")],
             traj[traj.index("function renderDumpTable("):traj.index("function markDumpRow(")],
             thermo[thermo.index("function refusedNote("):thermo.index("function player(")]]
    for p in parts:
        assert not re.search(r"#[0-9a-fA-F]{3,8}\b|rgba?\(|hsla?\(", p), p[:80]
