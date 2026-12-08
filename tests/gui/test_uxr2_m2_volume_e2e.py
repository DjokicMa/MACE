"""The volume document's slice map (js/docs/volume.js) in Firefox and Chromium, on the example suite's diamond density.

U-162 (UXR-G3b G3b-26): the map of a density was one dark rectangle: its color range ran linearly from the slice's
minimum to its maximum, and a plane through an atom has the nucleus's spike (about 70 e bohr⁻³ against 0.02 to 1
elsewhere). The map now takes the range of js/maprange.js (the 1st to 99th percentile, the rule of mace plotting's
slices) and a density is drawn in log₁₀ (points at or below zero at the lower bound), with the color bar of the GUI's
other log maps: ticks at 1 and 3 of each decade with the values as text, no "log₁₀" in its title. Plotly's mode bar
shows on hover only; the vertical axis reads "Distance along ⊥ a (Å)"."""
import io
import lzma

import pytest

import guiharness as H
import p4util as U

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
pytest.importorskip("plotly")
np = pytest.importorskip("numpy")
Image = pytest.importorskip("PIL.Image")

BROWSERS = ("firefox", "chromium")
CUBE = H.REPO_ROOT / "examples" / "suite" / "2-dense-3d" / "diamond" / "CHARGE+POTENTIAL" / "diamond_charge+potential_DENS.CUBE.xz"
DENS = "cubes/diamond_DENS.CUBE"
THROUGH_AN_ATOM = 6           # the plane c = 6 of 50 holds C1 (0.12375 fractional): the nucleus's spike


@pytest.fixture(scope="module", params=BROWSERS)
def app(request, tmp_path_factory):
    tmp = tmp_path_factory.mktemp(f"uxr2m2_volume_{request.param}")
    root = H.examples_copy(tmp)
    (root / "cubes").mkdir()
    (root / "cubes" / "diamond_DENS.CUBE").write_bytes(lzma.decompress(CUBE.read_bytes()))
    proc, base, _ = H.start_server(root, tmp / "xdg", MACE_GUI_TEST_HOOKS="1")
    drv = None
    try:
        drv = H.browser(request.param, width=1280, height=800)
        drv.set_script_timeout(120)
        H.load(drv, base)
        yield drv, request.param
    finally:
        if drv is not None:
            drv.quit()
        proc.terminate()
        proc.wait(timeout=15)


@pytest.fixture
def dens(app):
    """The density open, Light, with its slice map shown (the plane c through the middle)."""
    drv = app[0]
    U.reset(drv)
    drv.execute_script("window.__mace.closeAll(); window.__mace.settings.set('theme', 'light')")
    H.wait(drv, "return document.documentElement.dataset.theme === 'light'", 10)
    drv.execute_async_script("const d = arguments[1]; window.__mace.open(arguments[0]).then(() => d(1), () => d(0))", DENS)
    H.wait(drv, "const s = window.__mace.volumeView && window.__mace.volumeView.state(); return s && s.surfaces > 0", 120)
    drv.execute_script("const c = document.getElementById('vo-slice'); c.checked = true; c.dispatchEvent(new Event('change', {bubbles: true}))")
    H.wait(drv, "const s = window.__mace.volumeView.state(); return !!(s.slice && s.map && !s.map.preview)", 60)
    return app


def plane(drv, i):
    drv.execute_script("const e = document.getElementById('vo-index'); e.value = String(arguments[0]); e.dispatchEvent(new Event('input', {bubbles: true}))", i)
    H.wait(drv, "const s = window.__mace.volumeView.state(); return s.slice && s.slice.index === arguments[0] && s.map && !s.map.preview", 60, i)
    settled(drv)


def settled(drv):
    """The map drawn and still: two animation frames with no plotly redraw after the last one."""
    drv.execute_async_script("""const done = arguments[0], p = document.querySelector('#volume-host .vv-slice-plot'); let n = 0, k = 0;
      const on = () => { n = 0; }; p.on && p.on('plotly_afterplot', on);
      const tick = () => { n += 1; k += 1; if (n >= 3 || k > 600) { p.removeListener && p.removeListener('plotly_afterplot', on); done(k); } else requestAnimationFrame(tick); };
      requestAnimationFrame(tick);""")


MAP = """const p = document.querySelector('#volume-host .vv-slice-plot'), t = p._fullData[0], L = p._fullLayout;
  const box = p.querySelector('.nsewdrag').getBoundingClientRect();
  let e = p, bg = 'rgba(0, 0, 0, 0)';
  while (e && /rgba\\(.*, 0\\)|transparent/.test(bg)) { bg = getComputedStyle(e).backgroundColor; e = e.parentElement; }
  const cs = t.colorscale, low = (t.reversescale ? cs[cs.length - 1] : cs[0])[1];
  const rgb = (x) => { const c = document.createElement('canvas').getContext('2d'); c.fillStyle = '#000'; c.fillStyle = x; c.fillRect(0, 0, 1, 1);
    return [...c.getImageData(0, 0, 1, 1).data].slice(0, 3); };
  const s = window.__mace.doc().slice;
  return {box: [box.left, box.top, box.right, box.bottom], bg: rgb(bg), low: rgb(low), zmin: t.zmin, zmax: t.zmax,
    title: t.colorbar.title.text, tickvals: t.colorbar.tickvals || null, ticktext: t.colorbar.ticktext || null,
    y: L.yaxis.title.text, raw: [].concat(...(s.cart || s.z)).filter((v) => v !== null)}"""


def far(p, q, d):
    return abs(p[0] - q[0]) + abs(p[1] - q[1]) + abs(p[2] - q[2]) > d


def share(drv, m):
    """The share of the map's own pixels (not the page behind its plot area) away from the color scale's low end."""
    img = Image.open(io.BytesIO(drv.get_screenshot_as_png())).convert("RGB").crop(tuple(int(round(x)) for x in m["box"]))
    px = [p for p in img.getdata() if far(p, m["bg"], 30)]
    return sum(1 for p in px if far(p, m["low"], 60)) / max(1, len(px)), len(px)


def test_a_densitys_slice_map_shows_its_structure_in_light_and_dark(dens):
    drv = dens[0]
    plane(drv, THROUGH_AN_ATOM)
    m = drv.execute_script(MAP)
    raw = np.asarray(m["raw"], dtype=float)
    assert raw.max() > 50 and np.median(raw) < 1, "the plane holds the nucleus's spike"
    s, n = share(drv, m)
    assert n > 2000 and s > 0.2, ("light", s, n)
    lg = np.log10(raw[raw > 0])
    assert m["zmin"] == pytest.approx(np.percentile(lg, 1), abs=1e-6) and m["zmax"] == pytest.approx(np.percentile(lg, 99), abs=1e-6), m
    assert "log" not in m["title"] and m["title"].startswith("Density"), m["title"]
    assert m["ticktext"] and len(m["ticktext"]) == len(m["tickvals"]) >= 2, m
    assert all(10 ** v == pytest.approx(float(x), rel=0.02) for v, x in zip(m["tickvals"], m["ticktext"])), m
    assert m["y"] == "Distance along ⊥ a (Å)", m["y"]
    U.shot(drv, f"uxr2m2_slice_map_{dens[1]}_light")
    drv.execute_script("window.__mace.settings.set('theme', 'dark')")
    H.wait(drv, "return document.documentElement.dataset.theme === 'dark'", 10)
    settled(drv)
    m = drv.execute_script(MAP)
    s, n = share(drv, m)
    assert n > 2000 and s > 0.2, ("dark", s, n)
    U.shot(drv, f"uxr2m2_slice_map_{dens[1]}_dark")
    drv.execute_script("window.__mace.settings.set('theme', 'light')")
    U.no_errors(drv)


def test_the_slice_maps_mode_bar_shows_on_hover_only(dens):
    from selenium.webdriver.common.action_chains import ActionChains
    drv = dens[0]
    title = drv.find_element("css selector", "#volume-host .vv-title")
    ActionChains(drv).move_to_element(title).perform()
    H.wait(drv, "const m = document.querySelector('#volume-host .vv-slice-plot .modebar'); return !!m && getComputedStyle(m).opacity === '0'", 10)
    plot = drv.find_element("css selector", "#volume-host .vv-slice-plot .nsewdrag")
    ActionChains(drv).move_to_element(plot).perform()
    H.wait(drv, "const m = document.querySelector('#volume-host .vv-slice-plot .modebar'); return !!m && getComputedStyle(m).opacity === '1'", 10)
    ActionChains(drv).move_to_element(title).perform()
    U.no_errors(drv)

