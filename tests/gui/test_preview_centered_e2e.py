"""The Builder's live preview is centered on every new result and keeps the user's turn (Marcus, round 304: "none of
the symm are centered").

Reduce Symmetry… on the suite's diamond (diamond_opt.cif, its first 16 subgroups in list order): before each row is picked the
preview is turned, as a user drags it; the new result's preview then shows that turn (the same orientation), its cell
centered in the canvas (the projected cell box's middle within 5 % of the canvas's width and height of its center) and
wholly inside it. Reset view gives the result its own view again, centered. The nanotube (a document-free kind) keeps
the turn across an edit and is centered by its atoms. The real `mace gui` on a copy of examples/gui, in Firefox and,
when a chromedriver is found, in Chromium.

Sources: measured in both browsers before this fix (round 304): rows 4 and 8-13 were 20-30 % of the width off center
while every other preview was within 5 %, the bound used here."""
import os
import shutil

import pytest

import guiharness as H
import p4util as U

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")

DIAMOND = H.REPO_ROOT / "examples" / "suite" / "2-dense-3d" / "diamond" / "OPT" / "diamond_opt.cif"
CLEAR = "Object.keys(localStorage).filter((k) => k.startsWith('mace.gui.builder.')).forEach((k) => localStorage.removeItem(k))"
RDLG = "document.querySelector('dialog.builder-dialog.br-dialog[open]')"
TDLG = "document.getElementById('builder-nano.tube')"
V = "window.MACE.state.viewers['bld-preview-gl']"
# the user's turn: as a drag does, the view's rotation changes (3Dmol's rotate), then the orientation it left
TURN = f"const v = {V}; v.rotate(arguments[0], 'y'); v.rotate(arguments[1], 'x'); v.render(); return v.getView().slice(4)"
# the drawn result in the canvas: its cell box (origin + the cell's corners, as the pane draws it) or its atoms' box,
# projected; the box's middle as a fraction of the canvas from its center, and whether it is wholly inside
FRAME = """const d = arguments[0], by = arguments[1], b = d.__bp, s = b.structure, v = window.MACE.state.viewers['bld-preview-gl'];
v.render();
const cv = v.getCanvas(), r = cv.getBoundingClientRect();
let pts;
if (by === 'cell') {
  const o = s.origin || [0, 0, 0], C = s.cell;
  pts = [];
  for (const i of [0, 1]) for (const j of [0, 1]) for (const k of [0, 1]) pts.push([0, 1, 2].map((x) => o[x] + i * C[0][x] + j * C[1][x] + k * C[2][x]));
} else pts = s.cart;
const P = pts.map((p) => { const q = v.modelToScreen({x: p[0], y: p[1], z: p[2]}); return [q.x - r.left, q.y - r.top]; });
const xs = P.map((p) => p[0]), ys = P.map((p) => p[1]), x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
return {fx: +(((x0 + x1) / 2 - r.width / 2) / r.width).toFixed(3), fy: +(((y0 + y1) / 2 - r.height / 2) / r.height).toFixed(3),
        inside: x0 >= -1 && y0 >= -1 && x1 <= r.width + 1 && y1 <= r.height + 1, q: v.getView().slice(4), n: s.numbers.length,
        sg: d.querySelector('.br-list li[aria-selected="true"]') ? d.querySelector('.br-list li[aria-selected="true"]').dataset.n : null}"""
DRAWN = "const b = arguments[0] && arguments[0].__bp; return !!b && b.drawnAt !== undefined && b.drawnAt !== arguments[1] && b.el.querySelector('.bp-view').dataset.state === 'fresh'"


def _chromium_or_skip():
    driver = os.environ.get("MACE_GUI_CHROMEDRIVER") or shutil.which("chromedriver")
    binary = os.environ.get("MACE_GUI_CHROME") or next((shutil.which(n) for n in H.CHROME_NAMES if shutil.which(n)),
                                                      None)
    if not (driver and binary):
        pytest.skip("[needs Chromium] no chromedriver or no Chromium-family browser found "
                    "(set MACE_GUI_CHROMEDRIVER and MACE_GUI_CHROME)")
    return H.chromium()


@pytest.fixture(scope="module")
def served(tmp_path_factory):
    pytest.importorskip("ase")
    pytest.importorskip("spglib")
    tmp = tmp_path_factory.mktemp("preview_centered")
    root = H.examples_copy(tmp)
    shutil.copy(DIAMOND, root / "structures" / "diamond_opt.cif")
    proc, base, _ = H.start_server(root, tmp / "xdg", MACE_GUI_TEST_HOOKS="1", MACE_GUI_NO_WARMUP="1",
                                   MACE_GUI_MAX_WORKERS="2", MACE_SITE_CONFIG=str(tmp / "site.toml"))
    yield base
    proc.terminate()
    proc.wait(timeout=15)


@pytest.fixture(scope="module", params=["firefox", "chromium"])
def browser(request, served):
    drv = H.firefox() if request.param == "firefox" else _chromium_or_skip()
    try:
        H.load(drv, served)
        drv.set_script_timeout(60)
        yield drv
    finally:
        drv.quit()


@pytest.fixture
def page(browser):
    drv = browser
    drv.execute_script("window.__mace.closeAll && window.__mace.closeAll()")
    drv.execute_script(CLEAR)
    U.reset(drv)
    H.wait(drv, "return window.__mace.commands.some((c) => c.id === 'build.nano.tube')", 60)
    yield drv
    drv.execute_script("document.querySelectorAll('dialog.builder-dialog[open]').forEach((d) => { const c = d.querySelector('[data-close]');"
                       " if (c) c.click(); })")
    U.no_errors(drv)


def _same_turn(q, w):
    """Two orientations (quaternions) are the same turn: q and -q included."""
    return abs(sum(a * b for a, b in zip(q, w))) >= 1 - 1e-6


def _drawn(drv, dlg, at):
    H.wait(drv, DRAWN, 60, dlg, at)


def _centered(f):
    return abs(f["fx"]) <= 0.05 and abs(f["fy"]) <= 0.05 and f["inside"]


def test_every_reduce_symmetry_row_is_centered_and_keeps_the_turn(page):
    drv = page
    U.open_doc(drv, "structures/diamond_opt.cif")
    H.wait(drv, "return window.__mace.menuReason('build.crystal.reduce') === ''", 15)
    drv.execute_script("window.__mace.run('build.crystal.reduce')")
    H.wait(drv, f"const d = {RDLG}; return d && d.querySelectorAll('.br-list li[data-n]').length > 2", 40)
    dlg = drv.execute_script(f"return {RDLG}")
    _drawn(drv, dlg, None)
    rows = drv.execute_script("return [...arguments[0].querySelectorAll('.br-list li[data-i]')]"
                              ".filter((li) => li.getAttribute('aria-disabled') !== 'true').map((li) => li.dataset.i)", dlg)
    assert len(rows) >= 16, rows
    rows = rows[:16]                                       # the first 16 in list order (the rows measured)
    seen, bad = [], []
    for k, i in enumerate(rows):
        if drv.execute_script("return arguments[0].querySelector(`.br-list li[data-i=\"${arguments[1]}\"]`).getAttribute('aria-selected') === 'true'", dlg, i):
            continue                                       # already shown: picking it again draws nothing new
        turn = drv.execute_script(TURN, 20 + k, 10)
        at = drv.execute_script("return arguments[0].__bp.drawnAt", dlg)
        drv.execute_script("const li = arguments[0].querySelector(`.br-list li[data-i=\"${arguments[1]}\"]`);"
                           " li.scrollIntoView({block: 'nearest'}); li.click()", dlg, i)
        _drawn(drv, dlg, at)
        f = drv.execute_script(FRAME, dlg, "cell")
        kept = _same_turn(f["q"], turn)
        seen.append((k, f["sg"], f["n"], f["fx"], f["fy"], f["inside"], kept))
        if not (_centered(f) and kept):
            bad.append(seen[-1])
    assert len(seen) >= 15, seen
    assert not bad, f"(row, group, atoms, fx, fy, inside, turn kept) off: {bad}; all: {seen}"
    # Reset view: the result's own view again (not the user's turn), centered
    turn = drv.execute_script(TURN, 40, 25)
    at = drv.execute_script("return arguments[0].__bp.drawnAt", dlg)
    drv.execute_script("arguments[0].querySelector('.bp-reset').click()", dlg)
    _drawn(drv, dlg, at)
    f = drv.execute_script(FRAME, dlg, "cell")
    assert _centered(f) and not _same_turn(f["q"], turn), f


def test_the_nanotube_keeps_the_turn_across_an_edit_and_is_centered(page):
    drv = page
    drv.execute_script("window.__mace.run('build.nano.tube')")
    H.wait(drv, f"const d = {TDLG}; return d && d.open && !!d.__bp", 30)
    dlg = drv.execute_script(f"return {TDLG}")
    _drawn(drv, dlg, None)
    for n in ("5", "8"):                                   # 20 atoms, then 32 (an extent change of more than 20 %)
        turn = drv.execute_script(TURN, 30, 15)
        at = drv.execute_script("return arguments[0].__bp.drawnAt", dlg)
        drv.execute_script("const i = arguments[0].querySelector('#sf-tube_n'); i.value = arguments[1];"
                           " i.dispatchEvent(new Event('input', {bubbles: true})); i.dispatchEvent(new Event('change', {bubbles: true}))", dlg, n)
        _drawn(drv, dlg, at)
        f = drv.execute_script(FRAME, dlg, "atoms")
        assert _same_turn(f["q"], turn) and _centered(f), (n, f)
