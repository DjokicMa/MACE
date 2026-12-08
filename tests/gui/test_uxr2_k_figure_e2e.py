"""UXR2-k: the band, DOS and COOP figure as the GUI's plot document draws it (bandfig.js), in Firefox and Chromium,
on the real ``mace gui`` with the example suite's runs and tests/data/spin_fe:

* U-134: hBN (5.76 eV gap) is drawn once per band, its legend "α = β (non-magnetic)"; graphene (bands touching at K)
  keeps the overlay and names its dashed line in the legend;
* U-130: diamond's COOP legend heads its curve "Interactions" and, α = β, says so in one line with no β curve;
* U-131: no tick label carries an SI prefix (Units ▾ › meV, Log Y on a DOS);
* U-122: Units ▾ › Ha gives "DOS (states/Ha)";
* U-133: Fe d and Fe s keep their hue family in Light and Dark;
* U-132: in the Default, Publication and Presentation styles, in a pane 460 and 250 px wide, no axis title's box
  meets a tick label's box, and the smoothing note lies under the DOS axis title (boxes measured in the page)."""
import colorsys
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
FILES = ("2-dense-3d/diamond/COOP/diamond_coop.f25", "2-dense-3d/diamond/COOP/diamond_coop.d3", "2-dense-3d/diamond/COOP/diamond_coop.out",
         "3-slab-2d/hBN/BAND/hBN_band.BAND.DAT", "3-slab-2d/hBN/BAND/hBN_band.d3", "3-slab-2d/hBN/BAND/hBN_band.out",
         "3-slab-2d/graphene/BAND/graphene_band.BAND.DAT", "3-slab-2d/graphene/BAND/graphene_band.d3",
         "3-slab-2d/graphene/BAND/graphene_band.out")
FE = H.REPO_ROOT / "tests" / "data" / "spin_fe"


def copy_data(root):
    for rel in FILES:
        dst = root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if (SUITE / rel).exists():
            shutil.copyfile(SUITE / rel, dst)
        else:
            dst.write_bytes(lzma.decompress((SUITE / (rel + ".xz")).read_bytes()))
    (root / "fe").mkdir()
    for name in ("fe_band.BAND.DAT", "fe_band.d3", "fe_doss.d3", "fe_doss.DOSS.DAT"):
        shutil.copyfile(FE / name, root / "fe" / name)


@pytest.fixture(scope="module", params=BROWSERS)
def app(request, tmp_path_factory):
    tmp = tmp_path_factory.mktemp(f"uxr2k_{request.param}")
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
    settle(drv)


def settle(drv):
    H.wait(drv, "return window.__mace.plotView.state().drawn", 30)
    drv.execute_async_script("const d = arguments[arguments.length - 1]; requestAnimationFrame(() => requestAnimationFrame(() => setTimeout(d, 300)))")


def traces(drv):
    return drv.execute_script("return window.__mace.plotView.el().data.map((t) => ({meta: t.meta || null, name: t.name || null, "
                              "line: t.line && t.line.color || null, dash: t.line && t.line.dash || null, marker: t.marker && t.marker.color || null}))")


def legend(drv):
    return drv.execute_script("return [...document.querySelectorAll('#plot-host .legend text')].map((t) => t.textContent)")


def menu(drv, sel, pick):
    drv.execute_script("document.querySelector(arguments[0]).click()", f"#plot-host {sel}")
    H.wait(drv, "return !!document.querySelector('.pk-menu')", 10, sel)
    ok = drv.execute_script("const b = [...document.querySelectorAll('.pk-menu button')].find((b) => arguments[0](b)); if (b) { b.click(); return true; } return false"
                            .replace("arguments[0](b)", f"({pick})(b)"))
    assert ok, (sel, pick)
    settle(drv)


def test_an_insulator_is_drawn_once_per_band(app):
    drv = app
    show(drv, "3-slab-2d/hBN/BAND/hBN_band.BAND.DAT")
    tr = traces(drv)
    assert not [t for t in tr if t["meta"] == "overlay"], tr
    assert "α = β (non-magnetic)" in legend(drv) and not [t for t in legend(drv) if t.startswith("same bands")]
    show(drv, "3-slab-2d/graphene/BAND/graphene_band.BAND.DAT")
    tr = traces(drv)
    over = [t for t in tr if t["meta"] == "overlay"]
    assert len(over) == 1, tr
    key = [t for t in tr if t["meta"] == "key-spin" and (t["name"] or "").startswith("same bands")]
    assert key and key[0]["dash"] == over[0]["dash"] and key[0]["line"] == over[0]["line"], (key, over)
    assert any(t.startswith("same bands: no gap at E") for t in legend(drv)), legend(drv)
    U.no_errors(drv)


def test_coop_legend_names_interactions(app):
    drv = app
    show(drv, "2-dense-3d/diamond/COOP/diamond_coop.f25")
    words = legend(drv)
    assert "Interactions" in words and "Projections" not in words and "α = β (non-magnetic)" in words, words
    assert not [w for w in words if "spin down" in w or "spin up" in w], words
    assert len([t for t in traces(drv) if t["meta"] == "dos"]) == 1
    assert drv.execute_script("return window.__mace.plotView.el().layout.legend.x") >= 1
    U.no_errors(drv)


def tick_texts(drv, axes=("xtick", "x2tick", "ytick")):
    return drv.execute_script("return [...document.querySelectorAll(arguments[0])].map((t) => t.textContent)",
                              ", ".join(f"#plot-host .{a} text" for a in axes))


def test_no_si_prefix_on_the_axes(app):
    drv = app
    show(drv, "fe/fe_band.BAND.DAT")
    menu(drv, ".pk-units", "(b) => b.dataset.v === 'meV' || b.textContent.trim() === 'meV'")
    H.wait(drv, "return window.__mace.plotView.state().opts.unit === 'meV'", 20, "meV")
    settle(drv)
    ys = tick_texts(drv, ("ytick",))
    assert ys and not [t for t in ys if t[-1:] in "kM"], ys
    assert "−4000" in ys or "−5000" in ys or "−6000" in ys, ys
    menu(drv, ".pk-units", "(b) => b.dataset.v === 'eV' || b.textContent.trim() === 'eV'")
    show(drv, "fe/fe_doss.DOSS.DAT")
    drv.execute_script("document.querySelector('#plot-host .pk-logy').click()")
    H.wait(drv, "return window.__mace.plotView.state().opts.ylog === true", 20, "log")
    settle(drv)
    xs = tick_texts(drv, ("xtick",))
    assert xs and not [t for t in xs if t[-1:] in "μµmnk"], xs
    angles = drv.execute_script("return [...document.querySelectorAll('#plot-host .xtick text')].map((t) => t.getAttribute('transform') || '')")
    assert not [a for a in angles if "rotate" in a], angles
    drv.execute_script("document.querySelector('#plot-host .pk-logy').click()")
    U.no_errors(drv)


def test_dos_axis_in_the_unit_shown(app):
    drv = app
    show(drv, "fe/fe_doss.DOSS.DAT")
    menu(drv, ".pk-units", "(b) => b.dataset.v === 'Ha' || b.textContent.trim() === 'Ha'")
    try:
        H.wait(drv, "return window.__mace.plotView.state().opts.unit === 'Ha'", 20, "Ha")
        settle(drv)
        # fe_doss opens beside its bands (the run's pair): the DOS axis is the second x axis
        H.wait(drv, "return [...document.querySelectorAll('#plot-host .g-x2title text, #plot-host .g-xtitle text')].some((t) => /^DOS/.test(t.textContent))", 20, "DOS title")
        title = drv.execute_script("return [...document.querySelectorAll('#plot-host .g-x2title text, #plot-host .g-xtitle text')].map((t) => t.textContent).find((t) => /^DOS/.test(t))")
        assert title == "DOS (states/Ha)", title
    finally:
        menu(drv, ".pk-units", "(b) => b.dataset.v === 'eV' || b.textContent.trim() === 'eV'")
    U.no_errors(drv)


def hue(color):
    c = color.strip()
    if c.startswith("#"):
        rgb = [int(c[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    else:
        rgb = [float(v) / 255 for v in c[c.index("(") + 1:c.index(")")].split(",")[:3]]
    return colorsys.rgb_to_hls(*rgb)[0] * 360


def test_projection_colors_keep_their_hue_in_both_themes(app):
    drv = app
    got = {}
    for theme in ("light", "dark"):
        drv.execute_script("window.__mace.settings.set('theme', arguments[0])", theme)
        show(drv, "fe/fe_doss.DOSS.DAT")
        got[theme] = {t["name"]: t["marker"] for t in traces(drv) if t["meta"] == "key-proj" and t["name"] in ("Fe d", "Fe s")}
    drv.execute_script("window.__mace.settings.set('theme', 'light')")
    assert set(got["light"]) == set(got["dark"]) == {"Fe d", "Fe s"}, got
    for name in ("Fe d", "Fe s"):
        d = abs(hue(got["light"][name]) - hue(got["dark"][name]))
        assert min(d, 360 - d) <= 25, (name, got)
    U.no_errors(drv)


BOXES = """
const host = document.querySelector('#plot-host');
const boxes = (sel) => [...host.querySelectorAll(sel)].filter((e) => (e.textContent || '').trim()).map((e) => {
  const r = e.getBoundingClientRect(); return {t: e.textContent.trim(), l: r.left, r: r.right, top: r.top, b: r.bottom}; }).filter((r) => r.r > r.l);
return {titles: boxes('.g-xtitle text, .g-x2title text, .g-ytitle text'), ticks: boxes('.xtick text, .x2tick text, .ytick text'),
  notes: [...host.querySelectorAll('.annotation')].filter((a) => /smoothed/.test(a.textContent)).map((a) => {
    const r = a.getBoundingClientRect(); return {t: a.textContent.trim(), l: r.left, r: r.right, top: r.top, b: r.bottom}; }),
  width: window.__mace.plotView.el()._fullLayout.width, bottom: window.__mace.plotView.el().getBoundingClientRect().bottom};
"""


def meet(a, b):
    return a["l"] < b["r"] - 0.5 and b["l"] < a["r"] - 0.5 and a["top"] < b["b"] - 0.5 and b["top"] < a["b"] - 0.5


@pytest.mark.parametrize("style", ["default", "publication", "presentation"])
@pytest.mark.parametrize("width", [460, 250])
def test_titles_never_meet_tick_labels(app, style, width):
    drv = app
    drv.execute_script("window.__mace.settings.set('plots.dosSmooth', 0.05)")
    try:
        show(drv, "fe/fe_band.BAND.DAT")
        if style != "default":
            menu(drv, ".pk-cat[data-cat=style]", f"(b) => /:{style}$/.test(b.dataset.v || '') && /^(style|preset|ps)/.test(b.dataset.v)")
        drv.execute_script("const h = document.querySelector('#plot-host'); h.style.width = arguments[0] + 'px'; h.style.flex = '0 0 auto';"
                           "window.dispatchEvent(new Event('resize'))", width)
        H.wait(drv, "const l = window.__mace.plotView.el()._fullLayout; return l && Math.abs(l.width - arguments[0]) < 40", 30, width)
        settle(drv)
        got = drv.execute_script(BOXES)
        assert got["titles"] and got["ticks"], got
        hits = [(t["t"], k["t"]) for t in got["titles"] for k in got["ticks"] if meet(t, k)]
        assert not hits, (style, width, hits, got)
        assert got["notes"], got
        for n in got["notes"]:
            assert not [t["t"] for t in got["titles"] + got["ticks"] if meet(n, t)], (n, got)
            assert n["top"] >= max(t["b"] for t in got["titles"] if "DOS" in t["t"]) - 0.5, (n, got)
            assert n["b"] <= got["bottom"] + 0.5, (n, got["bottom"])          # inside the figure, not cut at its foot
    finally:
        drv.execute_script("window.__mace.settings.set('plots.dosSmooth', 0); const h = document.querySelector('#plot-host'); h.style.width = ''; h.style.flex = '';"
                           "window.dispatchEvent(new Event('resize'))")
    U.no_errors(drv)
