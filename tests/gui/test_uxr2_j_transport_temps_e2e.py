"""U-113, the GUI half (UXR-G2 G2-35): a transport plot of all temperatures draws one hue from faint to strong as the
temperature rises, with a color bar "T (K)" in place of a legend entry per temperature.

On the real ``mace gui`` with the example suite's diamond BOLTZTRA run, in Firefox and Chromium, in Light and Dark:
Plot options › Temperature › All temperatures draws the 15 curves with no legend entries; their colors share one hue,
step monotonically in lightness with the temperature and each keeps 3:1 against the plot's background; a color bar
titled "T (K)" spans the run's temperatures (100 to 800 K) and is drawn inside the figure."""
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
DIR = H.REPO_ROOT / "examples" / "suite" / "2-dense-3d" / "diamond" / "TRANSPORT"
FILES = ("diamond_transport.SEEBECK.DAT", "diamond_transport.d3", "diamond_transport.out")
DOC = "TRANSPORT/diamond_transport.SEEBECK.DAT"


@pytest.fixture(scope="module", params=BROWSERS)
def app(request, tmp_path_factory):
    tmp = tmp_path_factory.mktemp(f"uxr2j_transport_{request.param}")
    root = tmp / "root"
    (root / "TRANSPORT").mkdir(parents=True)
    for f in FILES:
        if (DIR / f).exists():
            shutil.copyfile(DIR / f, root / "TRANSPORT" / f)
        else:
            (root / "TRANSPORT" / f).write_bytes(lzma.decompress((DIR / (f + ".xz")).read_bytes()))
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


def rgb(c):
    c = c.strip()
    if c.startswith("#"):
        return tuple(int(c[i:i + 2], 16) / 255 for i in (1, 3, 5))
    return tuple(float(x) / 255 for x in c[c.index("(") + 1:c.index(")")].split(",")[:3])


def lum(c):
    f = lambda x: x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4  # noqa: E731
    r, g, b = map(f, c)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def contrast(a, b):
    la, lb = lum(a), lum(b)
    return (max(la, lb) + 0.05) / (min(la, lb) + 0.05)


@pytest.mark.parametrize("theme", ["light", "dark"])
def test_all_temperatures_one_hue_and_a_color_bar(app, theme):
    drv = app
    drv.execute_script("window.__mace.settings.set('theme', arguments[0])", theme)
    H.wait(drv, "return document.documentElement.dataset.theme === arguments[0]", 10, theme)
    drv.execute_script("window.__mace.closeAll()")
    r = drv.execute_async_script("const done = arguments[arguments.length - 1];"
                                 "window.__mace.open(arguments[0]).then((d) => done(d && d.kind), (e) => done('ERR ' + e))", DOC)
    assert r == "plot", r
    H.wait(drv, "const v = window.__mace.plotView; const s = v && v.state(); return !!(s && s.drawn && document.getElementById('po-temp'))", 60, "drawn")
    # the Inspector's own control, as a user picks it
    drv.execute_script("const s = document.getElementById('po-temp'); s.value = 'all'; s.dispatchEvent(new Event('change', {bubbles: true}))")
    H.wait(drv, "const el = window.__mace.plotView.el(); return window.__mace.plotView.state().drawn && (el.data || []).filter((t) => t.meta === 'data').length === 15", 60, "15 curves")
    f = drv.execute_script("""const el = window.__mace.plotView.el(), d = el.data;
      const bar = d.find((t) => t.marker && t.marker.showscale);
      const cb = el.querySelector('.colorbar'), pr = el.getBoundingClientRect(), cr = cb ? cb.getBoundingClientRect() : null;
      return {curves: d.filter((t) => t.meta === 'data').map((t) => [t.name, t.line.color, t.showlegend !== false]), names: d.map((t) => t.name),
        bar: bar ? {title: bar.marker.colorbar.title.text, cmin: bar.marker.cmin, cmax: bar.marker.cmax, show: bar.marker.showscale} : null,
        legend: [...el.querySelectorAll('.legend .traces')].map((g) => g.textContent),
        drawn: cb ? [cr.left >= pr.left - 1, cr.right <= pr.right + 1, (cb.textContent || '').includes('T (K)')] : null,
        bg: getComputedStyle(el).backgroundColor}""")
    curves = f["curves"]
    assert [c[0] for c in curves] == [f"{t} K" for t in range(100, 801, 50)], curves
    assert len(f["names"]) == 15, f["names"]                      # no trace of its own for the color bar
    assert not any(c[2] for c in curves), "temperature curves in the legend"
    assert not any(" K" in t for t in f["legend"]), f["legend"]
    assert f["bar"] == {"title": "T (K)", "cmin": 100, "cmax": 800, "show": True}, f["bar"]
    assert f["drawn"] == [True, True, True], f["drawn"]
    cols = [rgb(c[1]) for c in curves]
    hls = [colorsys.rgb_to_hls(*c) for c in cols]
    hues = [h for h, _, _ in hls]
    assert max(hues) - min(hues) < 0.03, hues
    light = [li for _, li, _ in hls]
    step = [b - a for a, b in zip(light, light[1:])]
    assert all(s <= 1e-6 for s in step) or all(s >= -1e-6 for s in step), light
    assert light[0] != light[-1], light
    bg = rgb(f["bg"])
    low = min(contrast(c, bg) for c in cols)
    assert low >= 2.95, (low, f["bg"])
    U.no_errors(drv)
