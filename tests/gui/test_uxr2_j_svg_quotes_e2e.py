"""U-119 (UXR-G2b G2b-04): a plot's SVG holds real quotes in its font lists.

Plotly writes the quotes of ``"Segoe UI"`` inside a style attribute as its marker ``TOBESTRIPPED``; the exported file
kept it. On the real ``mace gui`` with ``tests/data/spin_fe``, in Firefox and Chromium, both SVG routes of a plot
(Export ▾ › SVG, written into the download folder, and Image… with SVG, read through the page's export hook) give a
file that parses as XML and has no marker in any font-family."""
import shutil
import xml.etree.ElementTree as ET

import pytest

import guiharness as H
import p4util as U

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
from selenium.webdriver.support.ui import Select, WebDriverWait  # noqa: E402
pytest.importorskip("plotly")

BROWSERS = ("firefox", "chromium")
SVG = "{http://www.w3.org/2000/svg}"
FE = H.REPO_ROOT / "tests" / "data" / "spin_fe"


@pytest.fixture(scope="module", params=BROWSERS)
def app(request, tmp_path_factory):
    tmp = tmp_path_factory.mktemp(f"uxr2j_svgq_{request.param}")
    root, dl = tmp / "root", tmp / "downloads"
    (root / "fe").mkdir(parents=True)
    dl.mkdir()
    for f in ("fe_band.BAND.DAT", "fe_band.d3", "fe_doss.DOSS.DAT", "fe_doss.d3"):
        shutil.copyfile(FE / f, root / "fe" / f)
    proc, base, _ = H.start_server(root, tmp / "xdg", MACE_GUI_TEST_HOOKS="1")
    drv = None
    try:
        drv = H.browser(request.param, width=1280, height=800, download_dir=dl)
        drv.set_script_timeout(120)
        H.load(drv, base)
        H.set_viewport(drv, 1280, 800)
        r = drv.execute_async_script("const done = arguments[arguments.length - 1];"
                                     "window.__mace.open('fe/fe_doss.DOSS.DAT').then((d) => done(d && d.kind), (e) => done('ERR ' + e))")
        assert not str(r).startswith("ERR"), r
        H.wait(drv, "const v = window.__mace.plotView, s = v && v.state(); return !!(s && s.drawn) && !v.el().__fitting", 60, "drawn")
        yield drv, dl
    finally:
        if drv is not None:
            drv.quit()
        proc.terminate()
        proc.wait(timeout=15)


def check(svg):
    assert "TOBESTRIPPED" not in svg, svg[svg.index("TOBESTRIPPED") - 120:svg.index("TOBESTRIPPED") + 60]
    root = ET.fromstring(svg)
    fams = [t.get("style") for t in root.iter(f"{SVG}text") if "font-family" in (t.get("style") or "")]
    assert fams and any("'" in f for f in fams), fams[:2]


def test_export_svg_parses_with_real_quotes(app):
    drv, dl = app
    for f in dl.iterdir():
        f.unlink()
    drv.find_element("css selector", "#plot-host .pk-export").click()
    H.wait(drv, "return !!document.querySelector('.pk-menu [data-v=svg]')", 10, "menu")
    drv.execute_script("document.querySelector('.pk-menu [data-v=svg]').click()")
    seen = {}

    def done(_):
        fs = [f for f in dl.iterdir() if f.name.endswith(".svg")]
        n = fs[0].stat().st_size if len(fs) == 1 else -1
        ok = n > 0 and seen.get("n") == n and not any(f.name.endswith((".part", ".crdownload")) for f in dl.iterdir())
        seen["n"] = n
        return ok
    WebDriverWait(None, 30, poll_frequency=0.25).until(done)
    files = [f for f in dl.iterdir() if f.name.endswith(".svg")]
    assert files, sorted(f.name for f in dl.iterdir())
    check(files[0].read_text(encoding="utf-8"))
    U.no_errors(drv)


def test_image_dialog_svg_parses_with_real_quotes(app):
    drv, dl = app
    drv.execute_script("window.__svg = null; window.__maceExportHook = (t, kind) => { if (kind === 'svg') window.__svg = t; };")
    drv.find_element("css selector", "#plot-host .pk-export").click()
    H.wait(drv, "return !!document.querySelector('.pk-menu [data-v=image]')", 10, "menu")
    drv.execute_script("document.querySelector('.pk-menu [data-v=image]').click()")
    d = H.wait(drv, "const d = document.getElementById('export-image'); return d && d.open && d", 10, "Image dialog")
    Select(d.find_element("css selector", '[data-k="format"]')).select_by_value("svg")
    d.find_element("css selector", '[data-v="export"]').click()
    svg = H.wait(drv, "return window.__svg", 30, "svg")
    drv.execute_script("window.__maceExportHook = null")
    check(svg)
    U.no_errors(drv)
