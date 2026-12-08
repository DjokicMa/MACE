"""The viewport commands in every atomistic view, in Firefox and Chromium: each cell of the declared table
(tests/gui/view_commands_table.py) does what its target says: it works on the view in use (and on no other view),
opens its dialog, or is grayed with its reason. Never "no effect".

One case per view: the view is opened once, every cell runs in the page in one script (the command by
window.__mace.run, which the menu, the toolbar and the palette call; a key cell by its first key, sent to the element
that holds the focus after one real click in the view), each read from the model (the camera, what is drawn, the axis
triad, the open dialogs, the tool, the selection) and put back before the next cell. Then a few cells by real input:
one key per focus rule after the real click, and for each kind of view one command through the real View menu and
one through the command palette, which take the focus away from the view before the command runs.

The whole table is its own set (marker guitable, MACE_GUI_TABLE=1: about 25 minutes per browser on a shared node);
the ordinary suite runs the cells of view_commands_table.ALWAYS (each cause once per view)."""
import json
import lzma
import os
from pathlib import Path

import pytest

import guiharness as H
import test_view_commands_table_complete as complete
import view_commands_table as T

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
from selenium.webdriver.common.action_chains import ActionChains  # noqa: E402
from selenium.webdriver.common.by import By  # noqa: E402
from selenium.webdriver.common.keys import Keys  # noqa: E402

BROWSERS = ("firefox", "chromium")
TARGET_VIEWS = ("SLAB", "RED", "NANO", "THM", "BZ")    # views that are not a document's own (js/view_target.js)
WHOLE = os.environ.get("MACE_GUI_TABLE") == "1"
KLASS = dict(T.COMMANDS)
OLD_REASONS = ("Needs a structure", "Needs a structure or a volume")


def store_run(folder):
    """The MD run of ``folder`` stored into ``folder/materials.db`` by the product's own writer (as ``mace database``
    stores a LAMMPS run: tests/gui/test_results_thermo.py), so its Thermo view draws its series and its player."""
    from mace.codes.lammps import extract, read
    from mace.database.materials import MaterialDatabase
    log = next(p for p in sorted(folder.glob("*.log")) if p.with_suffix(".mace.json").is_file())
    mid = json.loads(log.with_suffix(".mace.json").read_text(encoding="utf-8"))["material_id"]
    db = MaterialDatabase(str(folder / "materials.db"), str(folder / "structures.db"))
    if db.get_material(mid) is None:
        db.create_material(mid, "X")
    cid = db.create_calculation(mid, read.Run(log).kind, input_file=str(log.with_suffix(".lmp")), work_dir=str(folder))
    extract.store(db, log, calc_id=cid)


@pytest.fixture(scope="module", params=BROWSERS)
def app(request, tmp_path_factory):
    tmp = tmp_path_factory.mktemp(f"view_table_{request.param}")
    root = tmp / "files"
    for dst, src in T.FILES.items():
        s = H.REPO_ROOT / src
        # a folder ("md/"): every file of it, as the run left them (a run is found by its input beside its log)
        for f, d in ([(x, root / dst / (x.stem if x.suffix == ".xz" else x.name)) for x in sorted(s.iterdir()) if x.is_file()]
                     if dst.endswith("/") and s.is_dir() else [(s, root / dst)]):
            if not f.is_file():
                pytest.skip("the bundled example suite is not here")
            d.parent.mkdir(parents=True, exist_ok=True)
            d.write_bytes(lzma.decompress(f.read_bytes()) if f.suffix == ".xz" else f.read_bytes())
    store_run(root / "md")
    proc, base, _ = H.start_server(root, tmp / "xdg", MACE_GUI_TEST_HOOKS="1")
    drv = None
    try:
        drv = H.browser(request.param, width=1280, height=800)
        drv.set_script_timeout(900)
        H.load(drv, base)
        drv.execute_script("window.__mace.settings.set('theme', 'light'); window.__mace.settings.set('reduceMotion', 'on')")
        yield drv, request.param
    finally:
        if drv is not None:
            drv.quit()
        proc.terminate()
        proc.wait(timeout=15)


# ------------------------------------------------------------------------------------------------- opening a view
STEP_JS = r"""
const done = arguments[arguments.length - 1], [kind, arg] = arguments, w = window.__mace;
const call = (p) => Promise.resolve(p).then(() => done({ok: true}), (e) => done({ok: false, e: String(e).slice(0, 300)}));
try {
  if (kind === 'open') call(w.open(arg));
  else if (kind === 'openStructure') call(w.openStructure(arg));
  else if (kind === 'compareWith') call(w.compareWith(arg));
  else if (kind === 'toSide') call(window.__maceGroups.openToSide(arg));
  else if (kind === 'run') call(w.run(arg));
  else if (kind === 'look') { document.querySelector(`.seg-btn[data-layout="${arg}"]`).click(); call(null); }
  else if (kind === 'pauseModes') { const b = document.querySelector('.fv-play'); if (b && b.getAttribute('aria-pressed') === 'true') b.click(); call(null); }
  else if (kind === 'slice') {
    // the Inspector builds the slice's switch once the cube is read: wait for it (at most 30 s), and for the switch of
    // this document (the cube opened again shows the last one's switch, still on, until the Inspector is built again);
    // then the slice turned on, and on in the document
    const t0 = performance.now(), on = () => { const d = w.doc(); return !!(d && d.opts && d.opts.slice); };
    const go = () => { const c = document.getElementById('vo-slice');
      if (on()) { call(null); return; }
      if (performance.now() - t0 > 30000) { done({ok: false, e: 'the slice is not on after 30 s'}); return; }
      if (c && !c.checked && !c.__sent) { c.__sent = 1; c.checked = true; c.dispatchEvent(new Event('change', {bubbles: true})); }
      setTimeout(go, 100); };
    go();
  }
  else if (kind === 'thermo') {
    // the bottom panel tall enough for the player's view to be clicked at 1280x800 (tests/gui/test_results_thermo.py)
    document.querySelector('.shell').style.setProperty('--h-bottom', '460px');
    document.querySelector('.bottom-tab[data-bottom=properties]').click();
    const t0 = performance.now(), P = '.bottom-pane.properties';
    // the Thermo view's player (its run is stored in md/materials.db by the product's own writer: the fixture)
    const step = () => { const v = document.querySelector(`${P} [data-pview=thermo]`), play = document.querySelector(`${P} .thm-play`);
      if (v && !v.classList.contains('active') && !v.__clicked) { v.__clicked = 1; v.click(); }
      if (play && !play.__clicked) { play.__clicked = 1; play.click(); }
      if (document.getElementById('thm-view-gl') || performance.now() - t0 > 60000) {
        const p2 = document.querySelector(`${P} .thm-play`); if (p2 && p2.textContent === 'Pause') p2.click(); call(null); }
      else setTimeout(step, 250); };
    step();
  }
  else if (kind === 'zone') { const d = document.querySelector('#inspector details.po-cat[data-cat="bz"]'); if (d) d.open = true; call(null); }
  else if (kind === 'reducePick') call(null);
  else done({ok: false, e: 'no step ' + kind});
} catch (e) { done({ok: false, e: String(e).slice(0, 300)}); }
"""

# the viewer a view's commands act on: its id ("side:" in the right group's page, "kp-bz-*" the first zone view
# shown), whether it is shown with something drawn, and its canvas point for a real click
FIND_JS = r"""
const [spec] = arguments;
const fr = document.querySelector('iframe.group-frame');
const side = spec.startsWith('side:'), id0 = side ? spec.slice(5) : spec, win = side ? (fr && fr.contentWindow) : window;
if (!win || !win.MACE) return null;
const vs = win.MACE.state.viewers || {};
const id = id0.endsWith('*') ? Object.keys(vs).find((k) => k.startsWith(id0.slice(0, -1)) && win.document.getElementById(k)
  && win.document.getElementById(k).offsetParent) : id0;
const v = id && vs[id], el = id && win.document.getElementById(id);
if (!v || !el || !el.offsetParent || el.getBoundingClientRect().width < 20) return null;
// still loading: a volume view's message ("Reading the grid…", "Evaluating the orbital…") covers it, so a click there
// lands on the message (a view opened after another still draws the other's grid until then)
const msg = el.parentElement && el.parentElement.querySelector('.vv-msg');
if ((msg && !msg.hidden) || el.closest('[aria-busy="true"]')) return null;
let n = 0; try { n = v.getModel() ? v.getModel().selectedAtoms({}).length : 0; } catch (e) {}
n += (v.shapes || []).length;
return n > 0 ? (side ? 'side:' : '') + id : null;
"""
STRUCTURE_ONLY = ("S3", "S2", "S0", "SUP")
OWN_JS = ("const f = document.querySelector('iframe.group-frame');"
          " return [window, ...(f ? [f.contentWindow] : [])].every((w) => !!(w && w.MACE && w.MACE.own))")
PICK_JS = "const li = document.querySelectorAll('.br-list li[data-i]')[arguments[0]]; if (li) li.click(); return !!li;"


def open_view(drv, view):
    """Open a view as its column says; returns (the target viewer's id, the ids that must not move)."""
    drv.execute_script("if (document.querySelector('iframe.group-frame')) { try { window.__mace.run('view.closeGroup'); } catch (e) {} }"
                       " window.__mace.closeAll();"
                       "document.querySelectorAll('dialog[open]').forEach((d) => d.close());")
    spec = T.VIEWS[view]
    for kind, arg in spec["open"]:
        if kind == "reducePick":
            H.wait(drv, "return document.querySelectorAll('.br-list li[data-i]').length > arguments[0]", 60, arg)
            drv.execute_script(PICK_JS, arg)
            continue
        if kind == "run":   # a Builder kind's command is registered once its manifest has arrived (actions.js)
            H.wait(drv, "try { window.__mace.menuReason(arguments[0]); return true; } catch (e) { return false; }", 30, arg)
        r = drv.execute_async_script(STEP_JS, kind, arg)
        assert r and r.get("ok"), f"{view}: opening step {kind} {arg}: {r}"
        if kind in ("open", "openStructure", "compareWith", "toSide"):
            H.wait(drv, "return document.readyState === 'complete'", 30)
    H.wait(drv, f"return !!(function () {{ {FIND_JS} }})(arguments[0])", 90, spec["viewer"])
    target = drv.execute_script(FIND_JS, spec["viewer"])
    # every view but a structure view: its commands come with js/lazy/view_own.js, loaded when the view is made (in a
    # split window by each group's page)
    if view not in STRUCTURE_ONLY:
        H.wait(drv, OWN_JS, 30)
    still = [x for x in spec.get("still", []) if drv.execute_script(FIND_JS, x)]
    return target, spec.get("also", []), still


# ------------------------------------------------------------------------------------------------- the in-page runner
RUNNER = r"""
const done = arguments[arguments.length - 1];
const [cells, target, also, still, refocus, capSlow, oldReasons, pressFirst, flagOnly, slowCells, SLICE_STEP] = arguments;
// the cube's slice (its index along the axis, or its plane's place)
const sliceAt = () => { try { const o = tw.doc().opts; return JSON.stringify([o.index, o.pos]); } catch (e) { return null; } };
let capMs = 1200, needT = false;
const fr = () => document.querySelector('iframe.group-frame');
const winOf = (id0) => (id0.startsWith('side:') ? fr().contentWindow : window);
const idOf = (id0) => (id0.startsWith('side:') ? id0.slice(5) : id0);
const V = (id0) => winOf(id0).MACE.state.viewers[idOf(id0)];
const TW = winOf(target), tw = TW.__mace, w = window.__mace;
const raf = () => new Promise((r) => requestAnimationFrame(() => r()));
const wait = (ms) => new Promise((r) => setTimeout(r, ms));
const focusEl = TW.document.activeElement;
// an image exported or copied is counted (the export's hook; a clipboard that takes the image), not saved or shown
for (const W of new Set([window, TW])) {
  W.__tableOut = 0; W.__maceExportHook = () => { W.__tableOut++; };
  try { if (!W.ClipboardItem) W.ClipboardItem = function (o) { this.items = o; }; } catch (e) {}
  try { Object.defineProperty(W.navigator, 'clipboard', {configurable: true, value: {write: async () => { W.__tableOut++; }, writeText: async () => {}, readText: async () => ''}}); } catch (e) {}
}
// the document's display (its boundary atoms and polyhedra too: a toggle made in a preview never changes them)
function vs() { try { const s = tw.viewState(); return JSON.stringify({c: s.cell, b: s.bonds, l: s.labels, r: s.range, s: s.style, p: s.projection, t: s.tool,
  bd: s.boundary, ph: TW.MACE.setting('showPolyhedra')}); } catch (e) { return ''; } }
function cam(id0) { const v = V(id0); return v ? v.getView().map((x) => +x.toFixed(3)).join(',') : null; }
function drawn(id0) {
  const v = V(id0); if (!v) return null;
  // every model's atoms (the document's first, a preview's ghost after it), and the last model's first style
  let st = ''; try { const ms = [], seen = new Set(); for (let i = 0; i < 20; i++) { const m = v.getModel(i); if (!m || seen.has(m)) break; seen.add(m); ms.push(m.selectedAtoms({}).length); }
    const a = v.getModel().selectedAtoms({}); st = ms.join('/') + ':' + JSON.stringify(a[0] && a[0].style || {}); } catch (e) {}
  return {cam: cam(id0), ortho: v.camera ? !!v.camera.ortho : null, shapes: (v.shapes || []).length, labels: (v.labels || []).length, st};
}
const s0camOf = (s) => { try { return JSON.parse(s.t).cam; } catch (e) { return null; } };
function snap() {
  const s = {t: JSON.stringify(drawn(target)), a: also.map((x) => JSON.stringify(drawn(x))).join('|'), vs: vs()};
  const doc = TW.document;
  s.tri = [...doc.querySelectorAll('.axis-triad')].filter((e) => e.getBoundingClientRect().width > 0 && getComputedStyle(e).display !== 'none').map((e) => e.id + e.innerHTML.length).join(',');
  s.dlg = [window.document, doc].map((d) => [...d.querySelectorAll('dialog[open], .menu.open, .ctx-menu, .menu[role=menu]')].filter((e) => e.offsetParent || getComputedStyle(e).position === 'fixed').length).join(',');
  // an Inspector section opened, or brought to the focus when it was open already
  // (in the page of the view in use: the right group's own Inspector)
  s.insp = DOCS.map((d) => { const a = d.activeElement, ia = a && a.closest && a.closest('#inspector .insp-section');
    return [...d.querySelectorAll('#inspector details[open], #inspector .insp-section:not(.collapsed)')].length + ':' + (ia ? ia.dataset.key || 'section' : ''); }).join('|');
  try { s.sel = tw.editor ? String(tw.editor.selection().length) : ''; } catch (e) { s.sel = ''; }
  s.out = window.__tableOut + (TW === window ? 0 : TW.__tableOut);
  return s;
}
function pix(id0) { const v = V(id0); let h = 0; try { v.render(); const u = v.getCanvas().toDataURL('image/png'); for (let i = 0; i < u.length; i += 7) h = (h * 31 + u.charCodeAt(i)) | 0; } catch (e) { h = 'x'; } return h; }
const diff = (a, b) => Object.keys(a).filter((k) => a[k] !== b[k]);
function keyEvent(text) {
  const parts = text === '+' ? ['+'] : text.endsWith('++') ? [...text.slice(0, -2).split('+'), '+'] : text.split('+');
  const key = parts.pop(), mods = parts.map((m) => m.toLowerCase());
  const o = {bubbles: true, cancelable: true, shiftKey: mods.includes('shift'), altKey: mods.includes('alt'), ctrlKey: mods.includes('mod') || mods.includes('ctrl')};
  const NAMED = {Left: 'ArrowLeft', Right: 'ArrowRight', Up: 'ArrowUp', Down: 'ArrowDown', Home: 'Home', End: 'End', Esc: 'Escape', Enter: 'Enter', Space: 'Space'};
  const SYM = {'[': 'BracketLeft', ']': 'BracketRight', '-': 'Minus', '=': 'Equal', '+': 'Equal', ',': 'Comma', '.': 'Period', '/': 'Slash', '\\': 'Backslash'};
  if (/^[a-z]$/i.test(key)) { o.code = 'Key' + key.toUpperCase(); o.key = o.shiftKey ? key.toUpperCase() : key.toLowerCase(); }
  else if (/^[0-9]$/.test(key)) { o.code = 'Digit' + key; o.key = key; }
  else if (NAMED[key]) { o.code = NAMED[key]; o.key = NAMED[key] === 'Space' ? ' ' : NAMED[key]; }
  else if (/^F[0-9]+$/.test(key)) { o.code = key; o.key = key; }
  else { o.key = key; if (SYM[key]) o.code = SYM[key]; }
  return new TW.KeyboardEvent('keydown', o);
}
// the camera moved by an array the page made: 3Dmol's setView refuses an array of the script's own realm (Firefox)
function nudge(v) { const g = v.getView(), q = [0.2588, 0.1, 0.05, 0.9603], n = Math.hypot(...q);
  g[0] += 1.7; g[1] -= 1.1; g[2] += 0.6; g[3] *= 1.15; for (let i = 0; i < 4; i++) g[4 + i] = q[i] / n; v.setView(g); v.render(); }
function disturb() { for (const id0 of [target, ...also]) { const v = V(id0); if (v) nudge(v); } }
async function settle(s0) {
  const t0 = performance.now(); let last = s0, lastAt = t0, changed = false;
  for (;;) {
    await raf();
    const s = snap(), now = performance.now();
    if (diff(last, s).length) { last = s; lastAt = now; changed = true; }
    // a slow cell's radio (an orbital drawn again over more cells) changes its flag at once and its drawing later
    if (changed && now - lastAt >= 200 && (!needT || last.t !== s0.t)) break;
    if (!changed && now - t0 >= capMs) break;
    if (now - t0 >= 3 * capMs) break;
  }
  return last;
}
// the dialogs the view was opened with (a Builder dialog holding its preview) stay open: only a cell's own close
const DOCS = [...new Set([window.document, TW.document])];
const keepDlg = new Set(DOCS.flatMap((d) => [...d.querySelectorAll('dialog[open]')]));
// a menu or dialog a cell opened is closed as a user closes it, by Esc in that menu or dialog; never an Esc sent to
// wherever the focus is: a closed dialog gives the focus back to its opener, which may be inside the view's own
// dialog, and that dialog closes on Esc too
const escIn = (el) => el.dispatchEvent(new el.ownerDocument.defaultView.KeyboardEvent('keydown', {key: 'Escape', code: 'Escape', bubbles: true, cancelable: true}));
const shown = (e) => e.isConnected && (e.offsetParent || getComputedStyle(e).position === 'fixed');
async function closeAll() {
  for (const d of DOCS) {
    for (const m of [...d.querySelectorAll('.menu.open, .ctx-menu, .menu[role=menu]')]) if (shown(m)) { escIn(m.contains(d.activeElement) ? d.activeElement : m); await raf(); }
    for (const x of [...d.querySelectorAll('dialog[open]')]) if (x.open && !keepDlg.has(x)) { escIn(x.contains(d.activeElement) ? d.activeElement : x); await raf(); }
    d.querySelectorAll('dialog[open]').forEach((x) => { if (!keepDlg.has(x)) { try { x.close(); } catch (e) {} } });
  }
}
let lostAt = null;
const runIt = (id) => { if (refocus) w.run(refocus); return w.run(id); };
(async () => {
  const out = [];
  for (const [cid, klass, route, chord, want] of cells) {
    const r = {cid, route, want};
    capMs = !slowCells || slowCells.includes(cid) ? capSlow : 1200;
    needT = capMs > 1200 && klass === 'radio';
    try {
      if (refocus) { w.run(refocus); await raf(); }
      // a preview, the player or a zone view is the view in use while it was pointed at last: a dialog command's
      // menu or panel may take the focus to the structure view, so each cell starts with a press in the view again
      if (pressFirst) { const el = TW.document.getElementById(idOf(target)); (el.querySelector('canvas') || el).dispatchEvent(new PointerEvent('pointerdown', {bubbles: true, button: 0})); await raf(); }
      // a command on the selection is read with atoms selected
      if ((cid === 'view.pivotSelection' || cid === 'select.none') && want === 'works') { try { runIt('select.all'); } catch (e) {} await settle(snap()); }
      let why = ''; try { why = w.menuReason(cid) || ''; } catch (e) { why = 'ERR ' + e; }
      r.why = why;
      if (want !== 'works' && want !== 'dialog' && want !== 'host' && want !== SLICE_STEP) {
        r.ok = !!why && (want === 'owed' ? !oldReasons.includes(why) : want === 'later' ? /not available/i.test(why) : why === want);
        if (!r.ok) r.got = why ? 'grayed: ' + why : 'not grayed';
        out.push(r); continue;
      }
      if (why) { r.ok = false; r.got = 'grayed: ' + why; out.push(r); continue; }
      // the state a command changes, made to differ first
      const camKlass = klass === 'camera';
      r.cam0 = cam(target); const camSave = V(target) ? V(target).getView() : null;
      if (camKlass) { disturb(); await raf(); await raf(); }
      if (klass === 'tool') { try { runIt(cid === 'tool.orbit' ? 'tool.select' : 'tool.orbit'); } catch (e) {} await settle(snap()); }
      // the labels cycle starts from Off each time (a cycle put back by running it again would not be Off)
      if (cid === 'view.labelsCycle') { try { runIt('view.labels.off'); } catch (e) {} await settle(snap()); }
      if (klass === 'radio') {
        const other = cid.startsWith('view.labels') ? (cid === 'view.labels.off' ? 'view.labels.element' : 'view.labels.off')
          : cid.startsWith('view.range') ? (cid === 'view.range1' ? 'view.range2' : 'view.range1')
          : (cid === 'view.style.ballstick' ? 'view.style.stick' : 'view.style.ballstick');
        try { runIt(other); } catch (e) {} await settle(snap());
      }
      if (camKlass && cam(target) === r.cam0) { r.ok = false; r.got = 'the camera did not move first'; out.push(r); continue; }
      if (route === 'key' && focusEl && TW.document.activeElement !== focusEl) { try { focusEl.focus({preventScroll: true}); } catch (e) {} }
      const s0 = snap(), p0 = pix(target), still0 = still.map(cam), stillDrawn0 = still.map((x) => JSON.stringify(drawn(x)));
      const chk0 = flagOnly.includes(cid) ? tw.commandChecked(cid) : null, sl0 = sliceAt();
      delete r.cam0;
      if (route === 'run') runIt(cid); else (TW.document.activeElement || TW.document.body).dispatchEvent(keyEvent(chord));
      const s1 = await settle(s0);
      let what = diff(s0, s1);
      if (!what.length) { await wait(150); if (pix(target) !== p0) what = ['pixels']; }
      const moved = still.filter((x, i) => cam(x) !== still0[i]);
      // a flag (the view state's checkmarks) is not a drawn change; a dialog or panel opened is a dialog command's effect
      const drew = what.filter((k) => k !== 'dlg' && k !== 'insp' && (k !== 'vs' || klass === 'tool'));
      r.what = what; r.moved = moved;
      // a toggle whose host has nothing to show (the table's NOTHING_TO_SHOW, each with its reason): its checkmark
      if (want === SLICE_STEP) { r.ok = sliceAt() !== sl0 && cam(target) === s0camOf(s0) && !moved.length; if (!r.ok) r.got = sliceAt() === sl0 ? 'the slice did not move' : 'the camera moved'; }
      else if (flagOnly.includes(cid) && !drew.length) { r.flag = tw.commandChecked(cid) !== chk0; r.ok = r.flag && !moved.length; }
      else if (want === 'works' && klass !== 'dialog') r.ok = drew.length > 0 && !moved.length;
      else r.ok = (what.includes('dlg') || what.includes('insp') || drew.length > 0) && !moved.length;
      if (!r.ok && !r.got) r.got = moved.length ? 'moved ' + moved.join(',') : 'no effect';
      // a preview's or the player's display toggle is its own: the document's display and the views under it stay
      if (r.ok && pressFirst && (klass === 'toggle' || klass === 'radio')) {
        const redrawn = still.filter((x, i) => JSON.stringify(drawn(x)) !== stillDrawn0[i]);
        if (what.includes('vs') || redrawn.length) { r.ok = false; r.got = what.includes('vs') ? "changed the document's display" : 'redrew ' + redrawn.join(','); }
      }
      // a dialog about the document, opened while another view is in use, names its subject
      if (r.ok && want === 'host' && ![window.document, TW.document].some((d) => d.querySelector('.dlg-subject'))) { r.ok = false; r.got = 'its subject not named'; }
      // put things back
      if (camKlass && camSave) { const v = V(target); v.setView(camSave); v.render(); }
      if (cid === 'view.labelsCycle') { try { runIt('view.labels.off'); } catch (e) {} await settle(snap()); }
      else if (klass === 'toggle' && (drew.length || r.flag)) { try { runIt(cid); } catch (e) {} await settle(snap()); }
      if (klass === 'radio') { try { runIt(cid.startsWith('view.labels') ? 'view.labels.off' : cid.startsWith('view.range') ? 'view.range1' : 'view.style.ballstick'); } catch (e) {} await settle(snap()); }
      if (klass === 'tool') { try { runIt('tool.select'); } catch (e) {} }
      if (klass === 'selection' || cid === 'view.pivotSelection') { try { runIt('select.none'); } catch (e) {} }
      if (what.includes('dlg') || klass === 'dialog') await closeAll();
      // the dialog that holds the view in use closed: this cell closed it (every later cell has no view)
      if (!lostAt && [...keepDlg].some((x) => !x.open)) { lostAt = cid; r.ok = false; r.got = "closed the view's dialog"; }
    } catch (e) { r.ok = false; r.got = 'error ' + String(e).slice(0, 200); }
    out.push(r);
  }
  done(out);
})().catch((e) => done([{cid: '*', ok: false, got: 'runner ' + String(e)}]));
"""

CANVAS_PT = r"""
const [id0] = arguments, side = id0.startsWith('side:'), id = side ? id0.slice(5) : id0;
const f = document.querySelector('iframe.group-frame'), win = side ? f.contentWindow : window, el = win.document.getElementById(id);
el.scrollIntoView({block: 'nearest', inline: 'nearest'});
const fr = side ? f.getBoundingClientRect() : {left: 0, top: 0}, r = el.getBoundingClientRect();
for (const fy of [0.75, 0.5, 0.3, 0.85]) for (const fx of [0.2, 0.5, 0.8, 0.35]) {
  const x = r.left + r.width * fx, y = r.top + r.height * fy, e = win.document.elementFromPoint(x, y);
  if (e && e.tagName === 'CANVAS' && el.contains(e)) return {x: Math.round(fr.left + x), y: Math.round(fr.top + y)};
}
// no point of the canvas on top: the viewer's middle (the pointer lands on what is on top there)
return {x: Math.round(fr.left + r.left + r.width / 2), y: Math.round(fr.top + r.top + r.height / 2), under: true};
"""
FOCUS_JS = r"""
const f = document.querySelector('iframe.group-frame'), [side] = arguments, d = side ? f.contentWindow.document : document;
const a = d.activeElement; return a ? (a.id || a.tagName + '.' + String(a.className).slice(0, 40)) : null;
"""


def real_click(drv, target):
    """One real click in the view's canvas (where the canvas is on top): the focus a user's click gives."""
    pt = drv.execute_script(CANVAS_PT, target)
    assert pt, f"no point of {target}'s canvas is on top"
    a = ActionChains(drv)
    a.w3c_actions.pointer_action.move_to_location(pt["x"], pt["y"])
    a.w3c_actions.pointer_action.click()
    a.perform()
    return drv.execute_script(FOCUS_JS, target.startswith("side:"))


KEYMAP = {"Shift": Keys.SHIFT, "Alt": Keys.ALT, "Mod": Keys.CONTROL, "Left": Keys.ARROW_LEFT, "Right": Keys.ARROW_RIGHT,
          "Up": Keys.ARROW_UP, "Down": Keys.ARROW_DOWN, "Home": Keys.HOME}


def press(drv, chord):
    parts = ["+"] if chord == "+" else chord.split("+")
    mods, key = parts[:-1], parts[-1]
    a = ActionChains(drv)
    for m in mods:
        a = a.key_down(KEYMAP[m])
    a = a.send_keys(KEYMAP.get(key, key.lower() if len(key) == 1 else key))
    for m in reversed(mods):
        a = a.key_up(KEYMAP[m])
    a.perform()


CAMS_JS = r"""
const f = document.querySelector('iframe.group-frame');
return arguments[0].map((id0) => { const side = id0.startsWith('side:'), w = side ? f.contentWindow : window;
  const v = w.MACE.state.viewers[side ? id0.slice(5) : id0]; return v ? v.getView().map((x) => +x.toFixed(3)).join(',') : null; });
"""
DISTURB_JS = r"""
const f = document.querySelector('iframe.group-frame');
for (const id0 of arguments[0]) { const side = id0.startsWith('side:'), w = side ? f.contentWindow : window;
  const v = w.MACE.state.viewers[side ? id0.slice(5) : id0]; if (!v) continue;
  const g = v.getView(), q = [0.2588, 0.1, 0.05, 0.9603], n = Math.hypot(...q);
  g[0] += 1.7; g[1] -= 1.1; g[2] += 0.6; g[3] *= 1.15; for (let i = 0; i < 4; i++) g[4 + i] = q[i] / n; v.setView(g); v.render(); }
return true;
"""


def camera_moved_by(drv, view, target, still, act):
    """Disturb the cameras, act, and say whether the target's camera moved and none of the others did."""
    drv.execute_script(DISTURB_JS, [target, *still])
    before = drv.execute_script(CAMS_JS, [target, *still])
    act()
    try:
        H.wait(drv, "const c = (function () { " + CAMS_JS + " })(arguments[0]); return c[0] !== arguments[1];", 3, [target, *still], before[0])
    except Exception:
        pass
    after = drv.execute_script(CAMS_JS, [target, *still])
    moved = [x for x, a, b in zip([target, *still], before, after) if a != b]
    return moved


def menu_click(drv, cid):
    """The real menu route: View in the menu bar, then the entry (the menu holds the focus when it runs)."""
    top = [b for b in drv.find_elements(By.CSS_SELECTOR, "#menus .menu-top, #menus > button, #menus [role=menuitem]")
           if b.text.strip().startswith("View")]
    assert top, "no View menu"
    ActionChains(drv).move_to_element(top[0]).click().perform()
    H.wait(drv, f"return [...document.querySelectorAll('.menu .menu-item[data-cmd-id=\"{cid}\"]')].some((e) => e.offsetParent)", 10)
    item = [i for i in drv.find_elements(By.CSS_SELECTOR, f'.menu .menu-item[data-cmd-id="{cid}"]') if i.is_displayed()][0]
    ActionChains(drv).move_to_element(item).click().perform()


def palette_run(drv, cid):
    """The palette route: the palette open, the command's title typed, Enter (the palette's field holds the focus)."""
    title = drv.execute_script("return window.__mace.commands.find((c) => c.id === arguments[0]).title", cid)
    drv.execute_script("window.__mace.run('view.palette')")
    H.wait(drv, "const a = document.activeElement; return !!a && a.tagName === 'INPUT' && !!a.closest('dialog, .palette, [role=dialog]')", 10)
    ActionChains(drv).send_keys(title).perform()
    H.wait(drv, "const a = document.activeElement; return a && a.value === arguments[0]", 10, title)
    ActionChains(drv).send_keys(Keys.ENTER).perform()


def _cells(view, whole):
    out = []
    pick = None if whole else {(c, r) for c, v, r in T.ALWAYS if v == view and r in ("run", "key")}
    for cid, row in T.CELLS.items():
        cell = row[view]
        menu, key = (cell if isinstance(cell, tuple) else (cell, None))
        if pick is None or (cid, "run") in pick:
            out.append([cid, KLASS[cid], "run", None, menu])
        if key is not None and (pick is None or (cid, "key") in pick):
            out.append([cid, KLASS[cid], "key", "<key>", key])
    return out


def app_name(drv):
    return drv.capabilities.get("browserName", "browser")


# the page's half of completeness: every viewer the page has made and every keyed View command it registers is in the
# table (a column's viewer, a computed id's pattern, a row or an exclusion), or the case fails naming it
UNKNOWN_JS = r"""
const [known, prefixes, rows] = arguments, vs = (window.MACE.state || {}).viewers || {};
return {viewers: Object.keys(vs).filter((id) => !known.includes(id) && !prefixes.some((p) => id.startsWith(p))),
  commands: window.__mace.commands.filter((c) => c.category === 'View' && (c.keys || []).length && !rows.includes(c.id)).map((c) => c.id)};
"""


def unknown_to_table(drv):
    prefixes = [v["viewer"][:-1] for v in T.VIEWS.values() if v["viewer"].endswith("*")]
    got = drv.execute_script(UNKNOWN_JS, list(T.VIEWERS), prefixes, [*T.CELLS, *T.EXCLUDED])
    return [f"viewer {i} has no column in view_commands_table.py" for i in got["viewers"]] + \
        [f"keyed View command {c} has no row in view_commands_table.py" for c in got["commands"] if not complete._known(c)
         and c not in complete._window_menu()]


def check_view(drv, view, whole):
    target, also, still = open_view(drv, view)
    bad = [f"{view}: {m}" for m in unknown_to_table(drv)]
    keys = drv.execute_script("const o = {}; for (const c of window.__mace.commands) o[c.id] = c.keys || []; return o;")
    cells = _cells(view, whole)
    for c in cells:
        if c[2] == "key":
            c[3] = keys[c[0]][0]
    focus = real_click(drv, target) if any(c[2] == "key" for c in cells) else None
    # the click that gives the focus may land on an atom and select it (the structure views pick on a click): the
    # cells start with nothing selected, as the view opened
    if focus is not None:
        drv.execute_script("try { if (!window.__mace.menuReason('select.none')) window.__mace.run('select.none'); } catch (e) {}")
    refocus = T.VIEWS[view].get("refocus")
    flag = [c for c, v in T.NOTHING_TO_SHOW if v == view]
    res = drv.execute_async_script(RUNNER, cells, target, also, still, refocus, T.VIEWS[view].get("settleMs", 1200), list(OLD_REASONS),
                                   view in TARGET_VIEWS, flag, T.VIEWS[view].get("slowCells"), T.SLICE_STEP)
    bad += [f"{view} {r['cid']} [{r.get('route')}]: wants {r.get('want')}, {r.get('got')}" for r in res if not r.get("ok")]
    if os.environ.get("MACE_GUI_TABLE_OUT"):          # every cell's reading, for a count by cause
        out = Path(os.environ["MACE_GUI_TABLE_OUT"]) / f"{app_name(drv)}-{view}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"view": view, "target": target, "focus": focus, "cells": res}, indent=1))
    # real input: one key per focus rule after a real click (a key that needs the view's focus, one that does not),
    # and the real View menu and the palette, which hold the focus when the command runs; after each, the dialogs it
    # opened are closed, never the one the view was opened with (a Builder or Slab dialog holding its preview)
    drv.execute_script("document.querySelectorAll('dialog[open]').forEach((d) => { d.dataset.tableView = '1'; })")
    for cid, route in [(c, r) for c, v, r in T.ALWAYS if v == view and r in ("menu", "palette")] + \
            [("view.rotate15Right", "realkey"), ("view.snapNearestAxis", "realkey")]:
        cell = T.CELLS[cid][view]
        want = cell[1] if route == "realkey" and isinstance(cell, tuple) else (cell[0] if isinstance(cell, tuple) else cell)
        if route == "realkey" and not isinstance(cell, tuple):
            continue
        if want != T.W or KLASS[cid] != "camera":
            continue
        if refocus:
            drv.execute_script("window.__mace.run(arguments[0])", refocus)
        if route == "realkey":
            real_click(drv, target)
            act = lambda: press(drv, keys[cid][0])  # noqa: E731
        elif route == "menu":
            act = lambda: menu_click(drv, cid)  # noqa: E731
        else:
            act = lambda: palette_run(drv, cid)  # noqa: E731
        moved = camera_moved_by(drv, view, target, still, act)
        if moved != [target]:
            bad.append(f"{view} {cid} [{route}]: wants works, moved {moved or 'nothing'}")
        drv.execute_script("document.querySelectorAll('dialog[open]').forEach((d) => { if (!d.dataset.tableView) d.close(); })")
    drv.execute_script("document.querySelectorAll('dialog[data-table-view]').forEach((d) => { delete d.dataset.tableView; })")
    return bad


@pytest.mark.parametrize("view", T.COLUMNS)
def test_each_cause_once_in_every_view(app, view):
    """The ordinary suite: in each view the first cell of each cause by the menu route and by key, a key per focus
    rule after a real click, and one command through the real View menu and one through the palette."""
    bad = check_view(app[0], view, whole=False)
    assert not bad, "\n".join(bad)


@pytest.mark.guitable
@pytest.mark.skipif(not WHOLE, reason="the whole table: MACE_GUI_TABLE=1")
@pytest.mark.parametrize("view", T.COLUMNS)
def test_every_cell_of_the_table(app, view):
    bad = check_view(app[0], view, whole=True)
    assert not bad, "\n".join(bad)


def test_a_viewer_the_table_does_not_know_fails_the_case(app):
    """The page's half of completeness is not vacuous: a viewer made by viewer(id) with an id the table does not know
    is named by the check every view's case runs."""
    drv = app[0]
    open_view(drv, "S3")
    assert unknown_to_table(drv) == []
    drv.execute_script("const d = document.createElement('div'); d.id = 'viewer-unlisted'; d.style.cssText = 'width:40px;height:40px';"
                       "document.body.appendChild(d); window.MACE.viewer('viewer-unlisted');")
    try:
        assert unknown_to_table(drv) == ["viewer viewer-unlisted has no column in view_commands_table.py"]
    finally:
        drv.execute_script("delete window.MACE.state.viewers['viewer-unlisted']; document.getElementById('viewer-unlisted').remove();")


def test_the_view_in_use_follows_the_last_press(app):
    """With no preview, player or zone view in use the command context says so (viewTarget "") and names the document;
    a press in the Slab preview makes it the view in use; a press on the structure view's toolbar gives the view back,
    so View > Reset View then moves the structure view and not the preview."""
    drv = app[0]
    open_view(drv, "S3")
    c = drv.execute_script("return window.__macePane.ctx()")
    assert c["viewTarget"] == "" and c["docKind"] == "structure", c
    target, _, still = open_view(drv, "SLAB")
    real_click(drv, target)
    assert drv.execute_script("return window.__macePane.ctx().viewTarget") == "pane"
    assert drv.execute_script("const t = document.querySelector('#views .viewer-toolbar, #views .tb-group'); if (!t) return false;"
                              "t.dispatchEvent(new PointerEvent('pointerdown', {bubbles: true})); return true;")
    assert drv.execute_script("return window.__macePane.ctx().viewTarget") == ""
    moved = camera_moved_by(drv, "SLAB", "viewer-main", [target], lambda: menu_click(drv, "view.reset"))
    assert moved == ["viewer-main"], moved


STYLES_JS = r"""
const M = window.MACE, cs = M.colorSpec(), out = {};
for (const b of [true, false]) {
  out['spacefill' + b] = [M.styleFor('spacefill', b), {sphere: {scale: M.spaceScale(), ...cs, opacity: 1}}];
  out['stick' + b] = [M.styleFor('stick', b), {stick: {radius: M.stickRadius(), ...cs, opacity: 1}}];
  out['ballstick' + b] = [M.styleFor('ballstick', b), b ? {sphere: {scale: M.sphereScale(true), ...cs, opacity: 1}, stick: {radius: M.styleFor('ballstick', true).stick.radius, ...cs, opacity: 1}}
    : {sphere: {scale: M.sphereScale(false), ...cs, opacity: 1}}];
  out['wireframe' + b] = [M.styleFor('wireframe', b), {line: {...cs, opacity: 1}, sphere: {scale: 0.1, ...cs, opacity: 1}}];
}
return JSON.stringify(Object.fromEntries(Object.entries(out).map(([k, [a, e]]) => [k, [JSON.stringify(a), JSON.stringify(e)]])));
"""


def test_the_trajectory_styles_draw_as_the_structure_views(app):
    """Ball and stick, Space-Filling and Sticks draw as before; Wireframe draws thin lines and small balls (as the
    structure view's scene does), where it drew ball and stick in a trajectory's view."""
    got = json.loads(app[0].execute_script(STYLES_JS))
    assert {k: a for k, (a, e) in got.items()} == {k: e for k, (a, e) in got.items()}


SLICE_JS = r"""
const v = window.MACE.state.viewers['viewer-volume'], d = window.__mace.doc();
return {cam: v.getView().map((x) => +x.toFixed(3)).join(','), at: d && d.opts ? JSON.stringify([d.opts.index, d.opts.pos]) : null, on: d && d.opts ? !!d.opts.slice : null};
"""


def test_the_slice_keys_step_the_slice_and_alt_turns_the_view(app):
    """In the cube's slice view Up and Down step the slice (as the CLI's slice browser does) and leave the camera;
    Shift+Up steps it too, as before; Alt+Up and Alt+Down turn the view 90 degrees (View > Rotate 90 degrees) and leave
    the slice; Right turns the view 15 degrees."""
    drv = app[0]
    target, _, _ = open_view(drv, "SLICE")
    focus = real_click(drv, target)
    bad = []
    for chord, steps in (("Up", True), ("Down", True), ("Shift+Up", True), ("Alt+Up", False), ("Alt+Down", False), ("Right", False)):
        b = drv.execute_script(SLICE_JS)
        press(drv, chord)
        try:
            H.wait(drv, "const n = (function () { " + SLICE_JS + " })(); return n.at !== arguments[0].at || n.cam !== arguments[0].cam;", 5, b)
        except AssertionError:
            pass
        drv.execute_async_script("const d = arguments[0]; requestAnimationFrame(() => requestAnimationFrame(() => setTimeout(d, 300)));")
        a = drv.execute_script(SLICE_JS)
        got = (a["at"] != b["at"], a["cam"] != b["cam"])
        if got != ((True, False) if steps else (False, True)):
            bad.append(f"{chord}: slice moved {got[0]}, camera moved {got[1]} ({b} -> {a}); focus {drv.execute_script(FOCUS_JS, False)}")
    assert not bad, f"after the click the focus was {focus}\n" + "\n".join(bad)


# the target view's atoms near a cell face (fractional coordinate within 0.02 of 0 or 1 along a periodic axis)
FACES_JS = r"""
const v = window.MACE.state.viewers[arguments[0]], o = v.maceView, C = o && o.cell ? o.cell() : null;
if (!C) return {cell: null};
const a = v.getModel().selectedAtoms({});
const det = (m) => m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
const D = det(C), frac = (p) => [0, 1, 2].map((k) => { const M = C.map((r) => r.slice()); M[k] = p; return det(M) / D; });
const pbc = o.pbc ? o.pbc() : [true, true, true];
const near = a.map((x) => frac([x.x, x.y, x.z])).filter((f) => f.some((g, k) => { if (!pbc[k]) return false; const w = g - Math.floor(g); return w < 0.02 || w > 0.98; }));
return {cell: true, atoms: a.length, near: near.length};
"""


@pytest.mark.parametrize("view", sorted(v for c, v in T.NOTHING_TO_SHOW if c == "view.boundary" and v in TARGET_VIEWS))
def test_a_view_with_nothing_to_show_has_no_atom_on_a_face(app, view):
    """The table's Boundary Atoms cells with nothing to show in a view of its own: its atoms lie on no cell face (so a
    boundary atom has nowhere to be drawn), read in the page."""
    drv = app[0]
    target, _, _ = open_view(drv, view)
    got = drv.execute_script(FACES_JS, target)
    assert got["cell"] and got["atoms"] > 0 and got["near"] == 0, got
