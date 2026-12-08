"""U-112 (UXR-G2 G2-33): at 1280x800 a band or DOS document's toolbar is one row, and the energy window leads the
shared "⋯ Plot Options" popover under the heading "Axes & Ranges".

A band or DOS plot had a toolbar button of its own, "Axes & Ranges ▾", in place of "⋯ Plot Options"; the toolbar took
two rows and the figure lost their height. On the real ``mace gui`` with the example suite's diamond band and DOS runs
and the spin-polarized Fe band run (tests/data/spin_fe), in Firefox and Chromium, in the page's own font and, where the
browser has it, in Noto Sans: the toolbar is as high as one of its buttons; its last button is "⋯ Plot Options", whose
popover starts with "Axes & Ranges" and holds "Energy from"; with the bottom panel closed the figure is at least
380 px high."""
import lzma
import shutil

import pytest

import guiharness as H
import p4util as U

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
pytest.importorskip("plotly")

BROWSERS = ("firefox", "chromium")
SUITE = H.REPO_ROOT / "examples" / "suite"
FILES = ("2-dense-3d/diamond/BAND/diamond_band.BAND.DAT", "2-dense-3d/diamond/BAND/diamond_band.d3", "2-dense-3d/diamond/BAND/diamond_band.out",
         "2-dense-3d/diamond/DOSS/diamond_doss.DOSS.DAT", "2-dense-3d/diamond/DOSS/diamond_doss.d3", "2-dense-3d/diamond/DOSS/diamond_doss.out")
DOCS = ["2-dense-3d/diamond/BAND/diamond_band.BAND.DAT", "2-dense-3d/diamond/DOSS/diamond_doss.DOSS.DAT", "spin_fe/fe_band.BAND.DAT"]


def copy_data(root):
    for rel in FILES:
        dst = root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if (SUITE / rel).exists():
            shutil.copyfile(SUITE / rel, dst)
        else:
            dst.write_bytes(lzma.decompress((SUITE / (rel + ".xz")).read_bytes()))
    shutil.copytree(H.REPO_ROOT / "tests" / "data" / "spin_fe", root / "spin_fe")


@pytest.fixture(scope="module", params=BROWSERS)
def app(request, tmp_path_factory):
    tmp = tmp_path_factory.mktemp(f"uxr2j_toolbar_{request.param}")
    root = tmp / "root"
    copy_data(root)
    proc, base, _ = H.start_server(root, tmp / "xdg", MACE_GUI_TEST_HOOKS="1")
    drv = None
    try:
        drv = H.browser(request.param, width=1280, height=800)
        drv.set_script_timeout(120)
        H.load(drv, base)
        H.set_viewport(drv, 1280, 800)
        yield drv
    finally:
        if drv is not None:
            drv.quit()
        proc.terminate()
        proc.wait(timeout=15)


def show(drv, path):
    r = drv.execute_async_script("const done = arguments[arguments.length - 1];"
                                 "window.__mace.open(arguments[0]).then((d) => done(d && d.kind), (e) => done('ERR ' + e))", path)
    assert not str(r).startswith("ERR"), r
    H.wait(drv, "const v = window.__mace.plotView; const s = v && v.state(); return !!(s && s.drawn && document.querySelector('#plot-host .pv-title').textContent.includes(arguments[0]))",
           60, path.split("/")[-1])


# the page in Noto Sans (one of system-ui's own fallbacks): only where the browser has that font
NOTO = """const c = document.createElement('canvas').getContext('2d'), w = (f) => { c.font = '14px ' + f; return c.measureText('Reference Export Labels mmmm').width; };
if (Math.abs(w('"Noto Sans", monospace') - w('monospace')) < 0.5) return false;
let s = document.getElementById('uxr2j-noto'); if (!s) { s = document.createElement('style'); s.id = 'uxr2j-noto'; document.head.appendChild(s); }
s.textContent = 'body, button, input, select { font-family: "Noto Sans", sans-serif !important; }'; return true;"""


@pytest.mark.parametrize("font", ["page", "noto"])
@pytest.mark.parametrize("path", DOCS, ids=["band", "dos", "fe-band"])
def test_toolbar_is_one_row_and_the_window_leads_plot_options(app, path, font):
    drv = app
    drv.execute_script("const s = document.getElementById('uxr2j-noto'); if (s) s.remove();")
    if font == "noto" and not drv.execute_script(NOTO):
        pytest.skip("this browser has no Noto Sans")
    try:
        show(drv, path)
        H.wait(drv, "return !!document.querySelector('#plot-host .pv-acts .pk-catpop')", 30, "categories")
        t = drv.execute_script("""const a = document.querySelector('#plot-host .pv-acts'), b = [...a.querySelectorAll('button')];
          return {h: a.getBoundingClientRect().height, bh: Math.max(...b.map((x) => x.getBoundingClientRect().height)),
                  tops: [...new Set(b.map((x) => Math.round(x.getBoundingClientRect().top)))], last: b[b.length - 1].textContent.trim()}""")
        assert t["h"] <= t["bh"] + 1 and len(t["tops"]) == 1, t
        assert t["last"] == "⋯ Plot Options", t
        drv.find_element("css selector", "#plot-host .pk-more").click()
        H.wait(drv, "return !!document.querySelector('.pk-pop')", 10, "popover")
        pop = drv.execute_script("const p = document.querySelector('.pk-pop'); return [p.firstElementChild.textContent.trim(), p.innerText]")
        assert pop[0] == "Axes & Ranges" and "Energy from" in pop[1], pop
        drv.execute_script("document.querySelector('.pk-pop').close()")
    finally:
        drv.execute_script("const s = document.getElementById('uxr2j-noto'); if (s) s.remove();")
    U.no_errors(drv)


def test_figure_height_with_the_bottom_panel_closed(app):
    drv = app
    show(drv, DOCS[0])
    # View › Bottom Panel toggles the panel: the figure measured in both states, the bottom panel closed in the taller
    H_ = "return document.querySelector('#plot-host .pv-plot').getBoundingClientRect().height"
    settle = "const d = arguments[arguments.length - 1]; requestAnimationFrame(() => requestAnimationFrame(() => requestAnimationFrame(d)))"
    h0 = drv.execute_script(H_)
    drv.execute_script("window.__mace.run('view.bottom')")
    drv.execute_async_script(settle)
    h1 = drv.execute_script(H_)
    if h1 < h0:
        drv.execute_script("window.__mace.run('view.bottom')")
        drv.execute_async_script(settle)
    assert h1 != h0, (h0, h1)
    H.wait(drv, "return document.querySelector('#plot-host .pv-plot').getBoundingClientRect().height >= 380", 10, "figure height")
    U.no_errors(drv)
