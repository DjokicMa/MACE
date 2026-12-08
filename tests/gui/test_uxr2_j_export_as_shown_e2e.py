"""U-118 (UXR-G2b G2b-03): a plot's Export ▾ writes the figure as shown, and one file in another Plot style.

On the real ``mace gui`` with ``tests/data/spin_fe`` (a band structure with its DOS) and the example suite's diamond
POTENTIAL map, in Firefox and Chromium; every file is written by the menu into the browser's download folder and read
back:

(a) Background "Theme": in the Light theme the PNG's corner pixel is opaque white and the SVG's page rect is white;
    in the Dark theme the corner is the pane's own surface and the axis text is light; a plot with Background White
    in the Dark theme is white;
(b) Export ▾ › In Another Style › Publication SVG of a plot shown in Default: the file's axis lines are the
    Publication ink and the energy axis has no grid (the k-point lines stay, in the ink), while the pane's layout, the plot's options and its History are unchanged;
    Presentation's text is the display's size plus the preset's font_delta (read from the preset data);
(c) the group lists every Plot style of the plot's family but the one shown: the map lists VESTA-like, the band
    plot does not;
(d) Image… still writes a see-through page."""
import base64
import io
import lzma
import re
import shutil
import xml.etree.ElementTree as ET

import pytest

import guiharness as H
import p4util as U

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
from selenium.webdriver.support.ui import WebDriverWait  # noqa: E402
pytest.importorskip("plotly")
PIL = pytest.importorskip("PIL.Image")

BROWSERS = ("firefox", "chromium")
SVG = "{http://www.w3.org/2000/svg}"
SUITE = H.REPO_ROOT / "examples" / "suite" / "2-dense-3d" / "diamond" / "CHARGE+POTENTIAL"
FE = H.REPO_ROOT / "tests" / "data" / "spin_fe"


@pytest.fixture(scope="module", params=BROWSERS)
def app(request, tmp_path_factory):
    tmp = tmp_path_factory.mktemp(f"uxr2j_export_{request.param}")
    root, dl = tmp / "root", tmp / "downloads"
    (root / "fe").mkdir(parents=True)
    (root / "map").mkdir()
    dl.mkdir()
    for f in ("fe_band.BAND.DAT", "fe_band.d3", "fe_doss.DOSS.DAT", "fe_doss.d3"):
        shutil.copyfile(FE / f, root / "fe" / f)
    for f in ("diamond_potential.f25", "diamond_potential.d3", "diamond_potential.out"):
        src = SUITE / f
        if src.exists():
            shutil.copyfile(src, root / "map" / f)
        else:
            (root / "map" / f).write_bytes(lzma.decompress((SUITE / (f + ".xz")).read_bytes()))
    proc, base, _ = H.start_server(root, tmp / "xdg", MACE_GUI_TEST_HOOKS="1")
    drv = None
    try:
        drv = H.browser(request.param, width=1280, height=800, download_dir=dl)
        drv.set_script_timeout(120)
        H.load(drv, base)
        H.set_viewport(drv, 1280, 800)
        yield drv, dl
    finally:
        if drv is not None:
            drv.quit()
        proc.terminate()
        proc.wait(timeout=15)


def show(drv, path, theme="light"):
    drv.execute_script("window.__mace.closeAll(); window.__mace.settings.set('theme', arguments[0]);"
                       "Object.keys(localStorage).filter((k) => k.startsWith('mace.gui.plot.')).forEach((k) => localStorage.removeItem(k))", theme)
    r = drv.execute_async_script("const done = arguments[arguments.length - 1];"
                                 "window.__mace.open(arguments[0]).then((d) => done(d && d.kind), (e) => done('ERR ' + e))", path)
    assert not str(r).startswith("ERR"), r
    H.wait(drv, "const v = window.__mace.plotView, s = v && v.state(); return !!(s && s.drawn) && v.el().dataset.drawn === arguments[0]", 60, path)
    settle(drv)


def settle(drv):
    """The figure drawn and its legends fitted (no redraw or fit running)."""
    H.wait(drv, "const el = window.__mace.plotView.el(); return !!el.dataset.drawn && !el.__fitting && !!el._fullLayout", 30, "settled")


def menu(drv, value):
    """Export ▾, then the entry whose data-v is ``value``; the items of the menu (data-v, text)."""
    drv.find_element("css selector", "#plot-host .pk-export").click()
    H.wait(drv, "return !!document.querySelector('.pk-menu')", 10, "export menu")
    items = drv.execute_script("return [...document.querySelectorAll('.pk-menu button, .pk-menu .pk-head')].map((b) => [b.dataset.v || 'head', b.textContent.trim()])")
    if value is None:
        drv.execute_script("document.body.dispatchEvent(new PointerEvent('pointerdown', {bubbles: true}))")      # a press outside closes it
    else:
        drv.execute_script("document.querySelector(`.pk-menu button[data-v=\"${arguments[0]}\"]`).click()", value)
    return items


def fetch(dl, name, timeout=30):
    """The bytes of a finished download (no browser temp file left, the size steady between two looks)."""
    p, seen = dl / name, {}

    def done(_):
        if not p.exists() or any(f.name.endswith((".part", ".crdownload")) or f.name.startswith(".org.chromium.") for f in dl.iterdir()):
            return False
        n = p.stat().st_size
        ok = n > 0 and seen.get("n") == n
        seen["n"] = n
        return ok
    try:
        WebDriverWait(None, timeout, poll_frequency=0.25).until(done)
    except Exception:
        raise AssertionError(f"{name} not downloaded: {sorted(f.name for f in dl.iterdir())}")
    return p.read_bytes()


def clear(dl):
    for f in dl.iterdir():
        f.unlink()


def corner(png):
    return PIL.open(io.BytesIO(png)).convert("RGBA").getpixel((1, 1))


def page_rect(svg):
    """The fill and fill-opacity of the SVG's page: the root's first rect (plotly's paper)."""
    root = ET.fromstring(svg)
    rect = next(c for c in root if c.tag == f"{SVG}rect")
    st = dict(kv.split(":", 1) for kv in (rect.get("style") or "").replace(" ", "").split(";") if ":" in kv)
    return st.get("fill", rect.get("fill")), float(st.get("fill-opacity", "1"))


def rgb(text):
    return tuple(int(v) for v in re.findall(r"\d+", text)[:3])


def stem(drv):
    return drv.execute_script("return window.__mace.plotView.state() && document.querySelector('#plot-host .pv-title').textContent")


def test_light_theme_page_is_white(app):
    drv, dl = app
    show(drv, "fe/fe_band.BAND.DAT", "light")
    clear(dl)
    menu(drv, "png")
    png = fetch(dl, "fe_band.png")
    menu(drv, "svg")
    svg = fetch(dl, "fe_band.svg").decode("utf-8")
    page = page_rect(svg)
    # $BASE: (255, 255, 255, 0) and ('rgb(255,255,255)', 0.0): a see-through page
    assert corner(png) == (255, 255, 255, 255) and rgb(page[0]) == (255, 255, 255) and page[1] == 1, (corner(png), page)
    U.no_errors(drv)


def test_dark_theme_page_is_the_panes_surface(app):
    drv, dl = app
    show(drv, "fe/fe_band.BAND.DAT", "dark")
    pane = rgb(drv.execute_script("return getComputedStyle(window.__mace.plotView.el()).backgroundColor"))
    clear(dl)
    menu(drv, "png")
    png = fetch(dl, "fe_band.png")
    menu(drv, "svg")
    svg = fetch(dl, "fe_band.svg").decode("utf-8")
    c, page = corner(png), page_rect(svg)
    assert c[3] == 255 and max(abs(a - b) for a, b in zip(c[:3], pane)) <= 2 and rgb(page[0]) == pane and page[1] == 1, (c, page, pane)
    # the axis text is light (the theme's text on its dark surface)
    root = ET.fromstring(svg)
    ticks = [t for g in root.iter(f"{SVG}g") if "ytick" in (g.get("class") or "") for t in g.iter(f"{SVG}text")]
    fill = rgb(re.search(r"fill:\s*(rgb\([^)]*\))", ticks[0].get("style")).group(1))
    assert sum(fill) / 3 > 160 and sum(pane) / 3 < 80, (fill, pane)
    U.no_errors(drv)


def test_own_white_background_in_dark_stays_white(app):
    drv, dl = app
    show(drv, "fe/fe_band.BAND.DAT", "dark")
    drv.execute_script("const s = document.getElementById('po-bg'); s.value = 'white'; s.dispatchEvent(new Event('change', {bubbles: true}))")
    H.wait(drv, "return window.__mace.plotView.state().opts.background === 'white' && window.__mace.plotView.state().drawn", 20, "white")
    settle(drv)
    white = rgb(drv.execute_script("const p = document.createElement('div'); p.style.color = getComputedStyle(document.documentElement).getPropertyValue('--viewport-white');"
                                   "document.body.appendChild(p); const c = getComputedStyle(p).color; p.remove(); return c"))
    clear(dl)
    menu(drv, "png")
    c = corner(fetch(dl, "fe_band.png"))
    assert c == (*white, 255), (c, white)
    U.no_errors(drv)


def figure_state(drv):
    return drv.execute_script("const v = window.__mace.plotView, s = v.state();"
                              "return JSON.stringify([v.el().layout, s.opts, s.hist, s.pos])")


def test_publication_file_display_untouched(app):
    drv, dl = app
    show(drv, "fe/fe_band.BAND.DAT", "light")
    before = figure_state(drv)
    grid_shown = drv.execute_script("return document.querySelectorAll('#plot-host .gridlayer path.ygrid').length")
    clear(dl)
    menu(drv, "as:publication:svg")
    svg = fetch(dl, "fe_band_publication.svg").decode("utf-8")
    settle(drv)
    assert figure_state(drv) == before
    ink = rgb(drv.execute_script("const p = document.createElement('div'); p.className = 'plot-probe'; p.hidden = true; p.setAttribute('data-plot-preset', 'publication');"
                                 "document.body.appendChild(p); const v = getComputedStyle(p).getPropertyValue('--plot-ink').trim(); p.remove();"
                                 "const q = document.createElement('div'); q.style.color = v; document.body.appendChild(q); const c = getComputedStyle(q).color; q.remove(); return c"))
    root = ET.fromstring(svg)
    lines = [p for p in root.iter(f"{SVG}path") if re.search(r"\b[xy]lines-above\b", p.get("class") or "")]
    strokes = {rgb(re.search(r"stroke:\s*(rgb\([^)]*\))", p.get("style")).group(1)) for p in lines if "stroke:" in (p.get("style") or "")}
    ygrid = [p for p in root.iter(f"{SVG}path") if re.search(r"\by\d*grid\b", p.get("class") or "")]
    kgrid = {rgb(re.search(r"stroke:\s*(rgb\([^)]*\))", p.get("style")).group(1)) for p in root.iter(f"{SVG}path") if re.search(r"\bx\d*grid\b", p.get("class") or "")}
    assert lines and strokes == {ink} and not ygrid and grid_shown > 0 and kgrid <= {ink}, (strokes, ink, len(ygrid), grid_shown, kgrid)
    U.no_errors(drv)


def test_presentation_file_text_is_larger(app):
    drv, dl = app
    show(drv, "fe/fe_band.BAND.DAT", "light")
    before = figure_state(drv)
    # the figure's base text size on screen (its layout font; the legend is drawn at that size in a preset)
    shown = drv.execute_script("return window.__mace.plotView.el().layout.font.size")
    delta = drv.execute_script("return window.MACE_PRESETS.SHARED.presets.presentation.font_delta")
    clear(dl)
    menu(drv, "as:presentation:svg")
    svg = fetch(dl, "fe_band_presentation.svg").decode("utf-8")
    settle(drv)
    assert figure_state(drv) == before
    root = ET.fromstring(svg)
    sizes = {float(re.search(r"font-size:\s*([\d.]+)px", t.get("style")).group(1)) for t in root.iter(f"{SVG}text") if "legendtext" in (t.get("class") or "")}
    assert shown and delta and sizes == {shown + delta}, (shown, delta, sizes)
    U.no_errors(drv)


def test_the_group_lists_the_familys_other_styles(app):
    drv, dl = app
    show(drv, "fe/fe_band.BAND.DAT", "light")
    want = drv.execute_script("const S = window.MACE_PRESETS.SHARED; return S.order.filter((id) => S.presets[id].families.includes(arguments[0]) && id !== 'default')", "band")
    items = menu(drv, None)
    got = [v.split(":")[1] for v, _ in items if v.startswith("as:") and v.endswith(":png")]
    assert got == want and "vesta" not in got and len(got) >= 4, (got, want)
    assert ["head", "In Another Style"] in items, items
    show(drv, "map/diamond_potential.f25", "light")
    want = drv.execute_script("const S = window.MACE_PRESETS.SHARED; return S.order.filter((id) => S.presets[id].families.includes('maps') && id !== 'default')")
    items = menu(drv, None)
    got = [v.split(":")[1] for v, _ in items if v.startswith("as:") and v.endswith(":svg")]
    assert got == want and "vesta" in got, (got, want)
    labels = [t for v, t in items if v == "as:vesta:png"]
    assert labels == ["VESTA-like PNG"], labels
    U.no_errors(drv)


def test_image_dialog_still_writes_a_see_through_page(app):
    drv, dl = app
    show(drv, "fe/fe_band.BAND.DAT", "light")
    drv.execute_script("window.__img = null; window.__maceExportHook = (t, kind) => { if (!kind && typeof t === 'string') window.__img = t; };")
    clear(dl)
    menu(drv, "image")
    d = H.wait(drv, "const d = document.getElementById('export-image'); return d && d.open && d", 10, "Image dialog")
    d.find_element("css selector", '[data-v="export"]').click()
    url = H.wait(drv, "return window.__img", 30, "image")
    data = url.split(",", 1)[1]
    c = corner(base64.b64decode(data))
    assert c[3] == 0, c
    drv.execute_script("window.__maceExportHook = null")
    U.no_errors(drv)
