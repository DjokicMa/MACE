"""Run Analysis (js/docs/runplot.js) and the results documents' view strip, read as a user reads them, on the example
suite's diamond optimization (examples/suite/2-dense-3d/diamond/OPT, the run the audits read) (UXR-G2 G2-40; UXR-G2b G2b-13, G2b-34; UXR-116b 116b-06 (c)):

* U-157: Tracked with nothing tracked keeps its sentence and draws no axes under it; SCF's cycle bars are the
  neutral ink (the theme's --text-2), not the error red;
* U-131: a log axis prints powers of ten at the decades only, horizontally (never "100µ", never "2" or "5" between
  decades); the view strip (Energy, Convergence, ...; Results, Young's modulus, ...) is one segmented control in
  the UI font, its buttons side by side;
* 116b-06 (c): SCF in a 475 px card (the Inspector 460 px wide, as the audit's capture) has its legend at the right
  and each of its two panels at least 90 px high.
"""
import lzma
import re
import shutil

import pytest

import guiharness as H
import p4util as U

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
pytest.importorskip("plotly")

MECH = H.REPO_ROOT / "tests" / "data" / "hpcc_116" / "mechanics"
OPT = H.REPO_ROOT / "examples" / "suite" / "2-dense-3d" / "diamond" / "OPT"


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("m1_runplot")
    root = tmp / "root"
    (root / "runs").mkdir(parents=True)
    (root / "runs" / "diamond_opt.out").write_bytes(lzma.decompress((OPT / "diamond_opt.out.xz").read_bytes()))
    shutil.copy(OPT / "diamond_opt.d12", root / "runs" / "diamond_opt.d12")
    shutil.copy(MECH / "dia_elastcon.out", root / "dia_elastcon.out")
    a = U.start_app(tmp, root=root)
    a[0].execute_script("window.__mace.settings.set('reduceMotion', 'on')")
    try:
        yield a
    finally:
        U.stop_app(a)


def _analysis(drv, tab):
    if not drv.execute_script("const v = window.__mace.runView; return !!(v && v.state() && v.state().drawn && document.querySelector('#runplot-host').offsetParent)"):
        drv.execute_script("window.__mace.closeAll()")
        drv.execute_script("window.__mace.open(arguments[0])", "runs/diamond_opt.out")
        H.wait(drv, "const b = document.querySelector('#o-e-plot'); return b && b.offsetParent !== null", 60)
        drv.execute_script("const b = document.querySelector('#o-e-plot'); b.scrollIntoView({block: 'center'}); b.click()")
        H.wait(drv, "return window.__mace.runView && window.__mace.runView.state() && window.__mace.runView.state().drawn", 60)
    drv.find_element("css selector", f"#runplot-host .rp-tabs [data-tab={tab}]").click()
    H.wait(drv, "const s = window.__mace.runView.state(); return s && s.drawn && s.drawn.endsWith('|' + arguments[0])", 40, tab)


def _ticks(drv, ax):
    return drv.execute_script("return [...window.__mace.runView.el().querySelectorAll('g.' + arguments[0] + 'tick text')].map((t) => [t.textContent, t.getAttribute('transform') || ''])", ax)


def test_tracked_with_nothing_tracked_keeps_its_sentence_and_draws_no_axes(app):
    drv = app[0]
    H.set_viewport(drv, 1280, 800)
    _analysis(drv, "tracked")
    note = drv.execute_script("return document.querySelector('#runplot-host .pv-note').textContent")
    assert note == "Measure a distance or angle on the run (Measurements), then Track Along the Run."
    drawn = drv.execute_script("""const el = window.__mace.runView.el();
      return {ticks: el.querySelectorAll('g.xtick text, g.ytick text').length, lines: el.querySelectorAll('.shapelayer path').length,
        titles: [...el.querySelectorAll('.g-xtitle text, .g-ytitle text')].map((t) => t.textContent).filter(Boolean)}""")
    assert drawn == {"ticks": 0, "lines": 0, "titles": []}, drawn


def test_the_scf_cycle_bars_are_the_neutral_ink(app):
    drv = app[0]
    _analysis(drv, "scf")
    got = drv.execute_script("""const el = window.__mace.runView.el(); const c = document.createElement('canvas').getContext('2d');
      const rgb = (x) => { c.fillStyle = '#000'; c.fillStyle = x; return c.fillStyle; };
      const bar = el.querySelector('.barlayer .point path'); const cs = getComputedStyle(document.documentElement);
      return [rgb(bar.style.fill), rgb(cs.getPropertyValue('--text-2').trim()), rgb(cs.getPropertyValue('--danger').trim()), rgb(cs.getPropertyValue('--plot-1').trim())]""")
    assert got[0] == got[1] and got[0] not in (got[2], got[3]), got


@pytest.mark.parametrize("tab,ax", [("convergence", "y"), ("scf", "y2")])
def test_a_log_axis_prints_powers_of_ten_at_the_decades(app, tab, ax):
    drv = app[0]
    _analysis(drv, tab)
    ticks = _ticks(drv, ax)
    assert len(ticks) >= 2, ticks
    words = [t.replace("\u200b", "") for t, _ in ticks]      # plotly wraps the exponent in zero-width spaces
    # a decade: 10 with its exponent (10−5; 10⁴ reads "104"), or one plotly writes out (0.001 to 1000); never 2, 5, 100µ or 1n
    assert all(re.fullmatch(r"10[−-]?\d+|0\.0*1|1|10", w) for w in words), " | ".join(words)
    assert not any("rotate" in tr for _, tr in ticks), ticks
    # the labels stand apart: no two boxes overlap (a short panel labels every n-th decade)
    boxes = drv.execute_script("return [...window.__mace.runView.el().querySelectorAll('g.' + arguments[0] + 'tick text')]"
                               ".map((t) => { const r = t.getBoundingClientRect(); return [r.top, r.bottom]; }).sort((a, b) => a[0] - b[0])", ax)
    assert all(b[0] >= a[1] - 0.5 for a, b in zip(boxes, boxes[1:])), boxes


def _strip(drv, host):
    return drv.execute_script("""const tabs = [...document.querySelectorAll(arguments[0] + ' .rp-tabs [role=tab]')].filter((b) => !b.hidden);
      const r = tabs.map((b) => b.getBoundingClientRect());
      return {fonts: [...new Set(tabs.map((b) => getComputedStyle(b).fontFamily))], body: getComputedStyle(document.body).fontFamily,
        gaps: r.slice(1).map((x, i) => (Math.round(x.top) === Math.round(r[i].top) ? Math.round(x.left - r[i].right) : 0)), tops: [...new Set(r.map((x) => Math.round(x.top)))],
        heights: [...new Set(r.map((x) => Math.round(x.height)))], n: tabs.length}""", host)


def test_the_run_analysis_strip_is_a_segmented_control_in_the_ui_font(app):
    drv = app[0]
    _analysis(drv, "energy")
    s = _strip(drv, "#runplot-host")
    assert s["n"] == 5 and s["fonts"] == [s["body"]], s
    assert s["gaps"] == [0] * 4 and len(s["tops"]) == 1 and len(s["heights"]) == 1, s


def test_the_results_document_strip_is_a_segmented_control_in_the_ui_font(app):
    drv = app[0]
    drv.execute_script("window.__mace.openMech('dia_elastcon.out')")
    H.wait(drv, "const v = window.__mace.mechView; const s = v && v.state(); return s && (s.drawn || '').split('|')[0] === 'dia_elastcon.out'", 60)
    s = _strip(drv, "#mech-host")
    assert s["n"] >= 3 and s["fonts"] == [s["body"]], s
    assert s["gaps"] == [0] * (s["n"] - 1) and len(s["heights"]) == 1, s
    drv.execute_script("window.__mace.closeAll()")


def test_scf_in_a_475_px_card_has_its_legend_at_the_right_and_room_for_both_panels(app):
    drv = app[0]
    H.set_viewport(drv, 1280, 800)
    drv.execute_script("window.__mace.closeAll()")
    drv.execute_script("document.querySelector('.shell').style.setProperty('--w-inspector', '460px')")
    try:
        _analysis(drv, "scf")
        H.wait(drv, """const el = window.__mace.runView.el(), L = el._fullLayout; return !el.__fitting && !!L.legend""", 20)
        H.wait(drv, """const el = window.__mace.runView.el(), L = el._fullLayout; return !el.__fitting && L.legend.orientation === 'v' && L.legend.x >= 1""", 20)
        got = drv.execute_script("""const el = window.__mace.runView.el(), L = el._fullLayout, r = el.getBoundingClientRect();
          const lg = el.querySelector('.infolayer .legend').getBoundingClientRect();
          return {w: Math.round(r.width), y: Math.round(L.yaxis._length), y2: Math.round(L.yaxis2._length), right: lg.left >= r.left + L._size.l + L._size.w - 1}""")
        assert 420 <= got["w"] <= 480 and got["right"] and got["y"] >= 90 and got["y2"] >= 90, got
    finally:
        drv.execute_script("document.querySelector('.shell').style.removeProperty('--w-inspector'); window.__mace.closeAll()")
