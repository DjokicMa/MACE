"""The ELASTIC, EOS and CPHF results documents (js/docs/mech.js), read as a user reads them, on the real HPCC runs of
tests/data/hpcc_116/mechanics (UXR-G2 G2-14, G2-28d; UXR-G2b G2b-27; b's CPHF notes):

* U-151: the 3D surface's opening camera keeps the surface and its axis titles inside the plot, in a 1280x800 window
  and in a tall one: no drawn pixel on the plot image's outer band;
* U-156: "Compliance S (TPa<sup>−1</sup>)" (CRYSTAL's unit "TPa^-1" as a superscript); the fit quality as
  "1.9 × 10<sup>−4</sup>"; no tile cuts its number;
* U-116: the note under the document says what is shown: "Elastic results of dia_elastcon.out (3D crystal).";
* b's tiles: CRYSTAL's own ε∞ and n tiles are drawn when MACE does not complete the printed tensor (a run that prints
  XX and YY only: views.document gives no "cphf");
* b's index ellipsoid: its 3D tick labels and color-bar ticks take the theme's ink, Light and Dark;
* b's cut label: no tile's label or number is cut at 1280x800 or 1920x1080.
"""
import re
import shutil
import sys

import pytest

import guiharness as H
import p4util as U

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
pytest.importorskip("plotly")

MECH = H.REPO_ROOT / "tests" / "data" / "hpcc_116" / "mechanics"
sys.path.insert(0, str(H.REPO_ROOT / "tests"))
from cphf_synthetic import cphf_output  # noqa: E402


def _xx_yy_only():
    """A CPHF output whose table prints XX and YY on the diagonal and no ZZ: cphf_fill completes no such set."""
    text = cphf_output({"XX": 4.0, "YY": 4.0, "ZZ": 4.0})
    return "\n".join(ln for ln in text.split("\n") if not ln.startswith("  0.000   ZZ "))


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("m1_results")
    root = tmp / "root"
    root.mkdir()
    for stem in ("dia_elastcon", "dia_eos", "dia_cphf"):
        for suf in (".out", ".d12"):
            shutil.copy(MECH / (stem + suf), root / (stem + suf))
    (root / "xy_cphf.out").write_text(_xx_yy_only())
    a = U.start_app(tmp, root=root)
    a[0].execute_script("window.__mace.settings.set('reduceMotion', 'on')")
    try:
        yield a
    finally:
        U.stop_app(a)


def _open(drv, path, tab="results", size=(1280, 800)):
    drv.execute_script("window.__mace.closeAll()")
    H.set_viewport(drv, *size)
    drv.execute_script("window.__mace.openMech(arguments[0])", path)
    H.wait(drv, "const v = window.__mace.mechView; const s = v && v.state(); return s && (s.drawn || '').split('|')[0] === arguments[0]", 60, path)
    if tab != "results":
        drv.execute_script("window.__mace.mechView.showTab(arguments[0])", tab)
        H.wait(drv, "const s = window.__mace.mechView.state(); return (s.drawn || '').split('|')[1] === arguments[0]", 60, tab)


def _tiles(drv):
    """Each tile's label and number: text, scrollWidth, clientWidth."""
    return drv.execute_script("return [...document.querySelectorAll('#mech-host .mv-tile')].map((t) => [...t.querySelectorAll('.mv-tile-l, .mv-tile-v')]"
                              ".map((e) => [e.textContent, e.scrollWidth, e.clientWidth]))")


# the plot as an image (Plotly.toImage, the Export PNG path): drawn pixels on its outer 3 px band (the paper is transparent:
# a drawn pixel is an opaque one; on a painted paper, one that differs from the corner's color)
EDGE = """const done = arguments[0], el = window.__mace.mechView.el();
  window.Plotly.toImage(el, {format: 'png', width: el.clientWidth, height: el.clientHeight}).then((url) => {
    const im = new Image();
    im.onload = () => { const c = document.createElement('canvas'); c.width = im.width; c.height = im.height;
      const g = c.getContext('2d'); g.drawImage(im, 0, 0); const d = g.getImageData(0, 0, c.width, c.height).data;
      const bg = [d[0], d[1], d[2], d[3]], w = c.width, h = c.height; let n = 0;
      for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
        if (x >= 3 && y >= 3 && x < w - 3 && y < h - 3) continue;
        const i = (y * w + x) * 4;
        if (bg[3] === 0 ? d[i + 3] > 40 : Math.abs(d[i] - bg[0]) + Math.abs(d[i + 1] - bg[1]) + Math.abs(d[i + 2] - bg[2]) > 60) n++; }
      done([w, h, n]); };
    im.src = url; }, (e) => done(String(e)));"""


@pytest.mark.parametrize("size", [(1280, 800), (1280, 1400)])
def test_the_opening_camera_fits_the_surface_and_its_axis_titles(app, size):
    drv = app[0]
    _open(drv, "dia_elastcon.out", "youngs", size)
    w, h, n = drv.execute_async_script(EDGE)
    assert w > 200 and h > 200, (w, h)          # 634x282 at 1280x800 with the bottom panel open
    assert n == 0, f"{n} drawn pixels on the outer band of the {w}x{h} plot: the surface or an axis title is cut"


def test_the_compliance_unit_is_a_superscript(app):
    drv = app[0]
    _open(drv, "dia_elastcon.out")
    heads = drv.execute_script("return [...document.querySelectorAll('#mech-host .mv-sec h3')].map((h) => h.innerHTML).filter((t) => /Compliance/.test(t))")
    assert len(heads) == 1 and "TPa<sup>−1</sup>" in heads[0] and "^" not in heads[0], heads


def test_the_fit_quality_is_written_as_a_power_of_ten(app):
    drv = app[0]
    _open(drv, "dia_eos.out")
    cells = drv.execute_script("""const s = [...document.querySelectorAll('#mech-host .mv-sec')].find((x) => /Fit quality/.test(x.textContent));
      return [...s.querySelectorAll('tr')].slice(1).map((r) => r.cells[3].innerHTML)""")
    assert cells and all(re.fullmatch(r"\d\.\d × 10<sup>−\d+</sup>", c) for c in cells), cells


@pytest.mark.parametrize("size", [(1280, 800), (1920, 1080)])
@pytest.mark.parametrize("path", ["dia_eos.out", "dia_elastcon.out", "dia_cphf.out"])
def test_no_tile_cuts_its_label_or_number(app, path, size):
    drv = app[0]
    _open(drv, path, size=size)
    tiles = _tiles(drv)
    assert tiles
    cut = [t for t in tiles for (_, sw, cw) in t if sw > cw]
    assert not cut, cut


def test_the_note_says_what_the_document_shows(app):
    drv = app[0]
    _open(drv, "dia_elastcon.out")
    assert drv.execute_script("return document.querySelector('#mech-host .pv-note').textContent") == "Elastic results of dia_elastcon.out (3D crystal)."
    _open(drv, "dia_eos.out")
    assert drv.execute_script("return document.querySelector('#mech-host .pv-note').textContent") == "Equation of state results of dia_eos.out (3D crystal)."


def test_crystal_s_own_epsilon_and_n_tiles_without_a_completed_tensor(app):
    drv = app[0]
    _open(drv, "xy_cphf.out")
    assert drv.execute_script("return window.__mace.mechView.state().kind") == "CPHF"
    labels = [t[0][0] for t in _tiles(drv)]
    assert any(lab.startswith("ε∞") for lab in labels) and any(lab.startswith("Refractive index n") for lab in labels), labels
    # the tensor sections stay behind the completed tensor
    assert not drv.execute_script("return [...document.querySelectorAll('#mech-host .mv-sec h3')].some((h) => /Polarizability/.test(h.textContent))")


# the 3D scene as an image: how many pixels are drawn in the theme's ink (--text), the color of the axis tick labels,
# the axis titles and the color bar's ticks; and the colors the figure asked for
INK = """const done = arguments[0], el = window.__mace.mechView.el(), L = el._fullLayout, s = L.scene;
  const c = document.createElement('canvas'), g = c.getContext('2d');
  const rgb = (x) => { g.fillStyle = '#000'; g.fillStyle = x; const v = g.fillStyle; return v.startsWith('#') ? [1, 3, 5].map((k) => parseInt(v.slice(k, k + 2), 16)) : v.match(/[0-9]+/g).slice(0, 3).map(Number); };
  const ink = rgb(getComputedStyle(document.documentElement).getPropertyValue('--text').trim());
  const bar = (el._fullData.find((t) => t.colorbar && t.showscale !== false) || {}).colorbar;
  const asked = ['xaxis', 'yaxis', 'zaxis'].map((k) => rgb(s[k].tickfont.color)).concat(bar ? [rgb(bar.tickfont.color)] : []);
  window.Plotly.toImage(el, {format: 'png', width: el.clientWidth, height: el.clientHeight}).then((url) => {
    const im = new Image();
    im.onload = () => { c.width = im.width; c.height = im.height; g.drawImage(im, 0, 0); const d = g.getImageData(0, 0, c.width, c.height).data; let n = 0;
      for (let i = 0; i < d.length; i += 4) if (d[i + 3] > 200 && Math.abs(d[i] - ink[0]) + Math.abs(d[i + 1] - ink[1]) + Math.abs(d[i + 2] - ink[2]) < 40) n++;
      done({ink, asked, n}); };
    im.src = url; }, (e) => done(String(e)));"""


@pytest.mark.parametrize("theme", ["light", "dark"])
def test_the_index_ellipsoid_s_ticks_are_drawn_in_the_theme_s_ink(app, theme):
    """Opened in Light, then the theme is chosen (as a user does with the document open): the tick labels of the three
    axes and of the color bar are drawn in that theme's ink (pixels), not in the other theme's."""
    drv = app[0]
    drv.execute_script("window.__mace.settings.set('theme', 'light')")
    try:
        _open(drv, "dia_cphf.out", "indicatrix")
        drv.execute_script("window.__mace.settings.set('theme', arguments[0])", theme)
        H.wait(drv, "const s = window.__mace.mechView.state(); return (s.drawn || '').split('|')[1] === 'indicatrix'", 30)
        H.wait(drv, """const el = window.__mace.mechView.el(); const c = document.createElement('canvas').getContext('2d');
          c.fillStyle = getComputedStyle(document.documentElement).getPropertyValue('--text').trim(); const ink = c.fillStyle;
          c.fillStyle = el._fullLayout.scene.xaxis.tickfont.color; return c.fillStyle === ink""", 30)
        got = drv.execute_async_script(INK)
        assert all(a == got["ink"] for a in got["asked"]), got
        assert got["n"] >= 150, got
    finally:
        drv.execute_script("window.__mace.settings.set('theme', 'light')")


def test_the_cphf_settings_table_wraps_inside_the_inspector(app):
    """Row 9 (a's .rc-kv rule covers the results document's settings table): every value wraps at the card's width,
    and no cell is wider than the table (Inspector › Calculation of a CPHF document)."""
    drv = app[0]
    _open(drv, "dia_cphf.out")
    got = drv.execute_script("""const t = document.querySelector('.mv-settings .rc-kv'); if (!t) return null; const r = t.getBoundingClientRect();
      return {w: r.width, cells: [...t.querySelectorAll('td')].map((c) => [getComputedStyle(c).whiteSpace, getComputedStyle(c).overflowWrap, c.scrollWidth <= c.clientWidth + 1,
        c.getBoundingClientRect().right <= r.right + 0.5])}""")
    assert got and got["cells"], got
    assert all(c == ["normal", "anywhere", True, True] for c in got["cells"]), got
