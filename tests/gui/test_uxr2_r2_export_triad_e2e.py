"""UXR2-r2, U-219 (UXR-G3b G3b-06), in Firefox and Chromium, through the real Export Image dialog on the demo's MgO:
the axis triad of an exported PNG sits at the picture's own lower left, whole, with its letters a, b and c, at every
size (Viewport, 2x, 4x, 1920 x 1080); an exported SVG with the triad checked holds it as three lines and three <text>
nodes a, b, c. At the base the letters were wiped by their own halo and the triad was placed from the view's box
(at 1920 x 1080 only the top of the c arm was in the picture); SVG had no triad."""
import base64
import io
import re

import pytest

import guiharness as H
import test_uxr2_q_guard_e2e as G
from test_uxr2_r2_cells_link_e2e import frames
from test_uxr2_r2_hover_e2e import open_mgo

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
pytest.importorskip("ase")
Image = pytest.importorskip("PIL.Image")

# what the exported triad is drawn at: a box of this share of the picture's shorter side, this far from its corner
SIZE, MARGIN = 0.18, 0.02
TRIAD = """return [...document.querySelectorAll('#axis-triad g.ax')].map((g) => [g.querySelector('text').textContent,
  Number(g.querySelector('text').getAttribute('x')), Number(g.querySelector('text').getAttribute('y')),
  getComputedStyle(g.querySelector('line')).stroke.match(/\\d+/g).slice(0, 3).map(Number)])"""


@pytest.fixture(scope="module", params=G.BROWSERS)
def app(request, tmp_path_factory):
    a = G.start(tmp_path_factory.mktemp(f"uxr2r2_triad_{request.param}"), request.param, width=1400, height=900)
    try:
        yield a
    finally:
        G.stop(a)


def export(drv, **o):
    """Export Image… with these choices; the PNG's data URL or the SVG's text (the dialog's test hook)."""
    drv.execute_script("window.__png = null; window.__svg = null; window.__maceExportHook = (t, kind) => { if (kind === 'svg') window.__svg = t; else window.__png = t; };"
                       "document.querySelectorAll('dialog[open]').forEach((d) => d.close()); window.__mace.run('file.exportImage')")
    H.wait(drv, "return !!document.querySelector('#export-image')", 20)
    frames(drv)
    drv.execute_script("""const b = document.querySelector('#export-image'), o = arguments[0];
      for (const [k, v] of Object.entries(o)) { const e = b.querySelector(`[data-k="${k}"]`); if (!e) continue;
        if (e.type === 'checkbox') e.checked = !!v; else e.value = String(v); e.dispatchEvent(new Event('change', {bubbles: true})); }""", o)
    frames(drv)
    shown = drv.execute_script("const e = document.querySelector('#export-image [data-k=triad]'); return !!e && !e.closest('label').hidden")
    drv.execute_script("document.querySelector('#export-image [data-v=export]').click()")
    H.wait(drv, "return !!(window.__png || window.__svg)", 90)
    return drv.execute_script("return window.__png || window.__svg"), shown


def near(p, c, tol=45):
    return abs(p[0] - c[0]) + abs(p[1] - c[1]) + abs(p[2] - c[2]) < tol


@pytest.mark.parametrize("size", ["1", "2", "4", "1920x1080"])
def test_the_exported_triad_is_whole_with_its_letters(app, size):
    drv = app.drv
    open_mgo(drv)
    arms = drv.execute_script(TRIAD)
    assert sorted(a[0] for a in arms) == ["a", "b", "c"], arms
    url, _ = export(drv, format="png", size=size, triad=True, patterns="off", legend="none")
    drv.execute_script("document.querySelectorAll('dialog[open]').forEach((d) => d.close())")
    im = Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1]))).convert("RGB")
    W, Hh = im.size
    px = im.load()
    side = min(W, Hh)
    box, m = round(SIZE * side), round(MARGIN * side)
    k = box / 80
    for letter, tx, ty, col in arms:
        cx, cy = m + (tx + 40) * k, Hh - m - box + (ty + 40) * k
        r = 4 * k
        n = sum(1 for y in range(int(cy - r), int(cy + r) + 1) for x in range(int(cx - r), int(cx + r) + 1)
                if 0 <= x < W and 0 <= y < Hh and near(px[x, y], col))
        assert n >= 3 * k * k, (letter, size, n, (cx, cy), W, Hh)
    # no arm reaches the picture's edge in its lower left quarter
    cols = [a[3] for a in arms]
    edge = [(x, Hh - 1) for x in range(W // 4)] + [(0, y) for y in range(3 * Hh // 4, Hh)]
    assert not [p for p in edge if any(near(px[p], c) for c in cols)], size


def test_an_svg_export_holds_the_triad_as_lines_and_text(app):
    drv = app.drv
    open_mgo(drv)
    text, shown = export(drv, format="svg", triad=True, legend="none")
    drv.execute_script("document.querySelectorAll('dialog[open]').forEach((d) => d.close())")
    assert shown, "the triad's checkbox is offered for SVG"
    g = re.search(r'<g id="axis-triad".*?</g>\s*(?=</svg>|<g id=)', text, re.S) or re.search(r'<g id="axis-triad".*$', text, re.S)
    assert g, text[-600:]
    body = g.group(0)
    assert sorted(re.findall(r"<text[^>]*>([abc])</text>", body)) == ["a", "b", "c"], body[:800]
    assert len(re.findall(r"<line ", body)) == 3, body[:800]
