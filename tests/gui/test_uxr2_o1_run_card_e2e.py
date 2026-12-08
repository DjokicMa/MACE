"""U-185, U-433 (UXR-G3 G3-24): the Inspector's Run card in words a user reads, in Firefox and Chromium at 1280x800.

diamond_opt.out: a value that does not fit beside its key goes under it, left-aligned, in the UI font, and no value
takes more than two lines; "Started 2026-01-10 17:43" (the .out's "10 01 2026 TIME 17:43:18.1"); "Dimensionality
3D (bulk)" (the structure chip's word, app.js DIM_LABEL); the energy and the energy without D3/gCP/SRB stay two rows.
Ag2Br3_opt_unfinished.out (still being written): Time left as two lines, each stage's line kept under Stages."""
import lzma
import shutil

import pytest

import guiharness as H

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")

OPT = H.REPO_ROOT / "examples" / "suite" / "2-dense-3d" / "diamond" / "OPT" / "diamond_opt.out.xz"
CARD = """const t = document.querySelector('#inspector .rc-kv'); if (!t) return null;
const lines = (td) => { const r = document.createRange(); r.selectNodeContents(td); return new Set([...r.getClientRects()].map((x) => Math.round(x.top))).size; };
const rows = []; const trs = [...t.querySelectorAll('tr')];
for (let i = 0; i < trs.length; i++) {
  const tr = trs[i];
  if (tr.classList.contains('rc-under')) { const v = trs[++i].cells[0], cs = getComputedStyle(v);
    rows.push({k: tr.cells[0].textContent, v: v.textContent, under: true, lines: lines(v), align: cs.textAlign, font: cs.fontFamily}); continue; }
  const v = tr.cells[1], cs = getComputedStyle(v);
  rows.push({k: tr.cells[0].textContent, v: v.textContent, under: false, lines: lines(v), align: cs.textAlign, font: cs.fontFamily});
}
const i = document.getElementById('inspector');
return {rows, sideways: i.scrollWidth > i.clientWidth};"""


@pytest.fixture(scope="module", params=["firefox", "chromium"])
def app(request, tmp_path_factory):
    tmp = tmp_path_factory.mktemp("o1card")
    root = H.examples_copy(tmp)
    (root / "suite").mkdir()
    (root / "suite" / "diamond_opt.out").write_bytes(lzma.decompress(OPT.read_bytes()))
    proc, base, _ = H.start_server(root, tmp / "xdg", MACE_GUI_TEST_HOOKS="1")
    drv = None
    try:
        drv = H.browser(request.param, width=1280, height=800)
        drv.set_script_timeout(120)
        H.load(drv, base)
        yield drv
    finally:
        if drv is not None:
            drv.quit()
        proc.terminate()
        proc.wait(timeout=15)


def open_card(drv, path):
    drv.execute_script("window.__mace.closeAll()")
    drv.execute_async_script("const d = arguments[1]; window.__mace.open(arguments[0]).then(() => d(1), () => d(0))", path)
    H.wait(drv, "return /Calculation/.test((document.querySelector('#inspector .rc-kv') || {}).textContent || '')", 90)
    # the card measures its rows one frame after it is drawn
    drv.execute_async_script("const done = arguments[0]; requestAnimationFrame(() => requestAnimationFrame(() => done(1)))")
    return drv.execute_script(CARD)


def test_values_fit_and_read_as_words(app):
    drv = app
    card = open_card(drv, "suite/diamond_opt.out")
    rows = {r["k"]: r for r in card["rows"]}
    assert rows["Started"]["v"] == "2026-01-10 17:43" and rows["Ended"]["v"] == "2026-01-10 17:45", rows["Started"]
    assert rows["Dimensionality"]["v"] == "3D (bulk)", rows["Dimensionality"]
    assert all(r["lines"] <= 2 for r in card["rows"]), [(r["k"], r["lines"]) for r in card["rows"] if r["lines"] > 2]
    under = [r for r in card["rows"] if r["under"]]
    assert {"Functional", "CRYSTAL"} <= {r["k"] for r in under}, [r["k"] for r in under]
    assert all(r["align"] in ("left", "start") and "mono" not in r["font"].lower() for r in under), under
    # a's two energy rows stay: the energy with D3, then the energy without the corrections
    keys = [r["k"] for r in card["rows"]]
    assert keys[-2].startswith("Final energy") and keys[-1] == "Without D3/gCP/SRB", keys
    assert not card["sideways"]
    assert not H.errors(drv), H.errors(drv)


def test_time_left_in_two_lines(app):
    drv = app
    open_card(drv, "outputs/Ag2Br3_opt_unfinished.out")
    H.wait(drv, "return document.querySelectorAll('#inspector .rc-eta-now').length > 0", 60)
    now = drv.execute_script("return [...document.querySelectorAll('#inspector .rc-eta-now')].map((e) => e.textContent)")
    assert now == ["Time left unknown", "point 4, at about 1 min - 3 min per point"], now
    why = drv.execute_script("return document.querySelector('#inspector .rc-eta-now').title")
    assert why == "the energy trend is flat or rising over the last points", why
    # each stage's own line (the Job document's words) under Stages, closed
    st = drv.execute_script("const d = document.querySelector('#inspector .rc-eta-more'); return d && {open: d.open, n: d.querySelectorAll('li').length}")
    assert st and not st["open"] and st["n"] >= 2, st
    assert not H.errors(drv), H.errors(drv)
