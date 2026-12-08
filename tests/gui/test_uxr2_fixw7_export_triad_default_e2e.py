"""UXR2-FIXW7 row 1 (Q-1, ruled as option b), in Firefox and Chromium, through the real Export Image dialog on the
demo's diamond: "Include the axis triad" starts checked for PNG and unchecked for SVG, as in 1.1.6 (where an SVG never
held a triad); switching the format sets the box to that format's default until the box is changed by hand in the
dialog. An SVG exported with the defaults holds no triad and is the same text as one exported with the box cleared;
one exported with the box checked holds it; a PNG exported with the defaults has the triad, and an SVG export does not
change the PNG's choice for the next time."""
import base64
import io
import re

import pytest

import guiharness as H
import test_uxr2_q_guard_e2e as G
from test_uxr2_r2_cells_link_e2e import frames
from test_uxr2_r2_export_triad_e2e import MARGIN, SIZE, TRIAD, near

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
pytest.importorskip("ase")
Image = pytest.importorskip("PIL.Image")
from selenium.webdriver.support.ui import Select  # noqa: E402

TRIAD_G = re.compile(r'<g id="axis-triad"')


@pytest.fixture(scope="module", params=G.BROWSERS)
def app(request, tmp_path_factory):
    a = G.start(tmp_path_factory.mktemp(f"uxr2fixw7_triad_{request.param}"), request.param, width=1400, height=900)
    try:
        yield a
    finally:
        G.stop(a)


def open_diamond(drv):
    drv.execute_script("document.querySelectorAll('dialog[open]').forEach((d) => d.close()); window.__mace.closeAll();"
                       "window.__mace.settings.set('reduceMotion', 'on')")
    kind = drv.execute_async_script("const done = arguments[1]; window.__mace.open(arguments[0]).then((d) => done(d && d.kind))",
                                    "structures/diamond.cif")
    assert kind == "structure", kind
    H.wait(drv, "return window.__mace.viewport.displayed() > 0", 30)
    frames(drv, 6)


def dialog(drv):
    """Export Image… opened afresh, the export hook set: the dialog element."""
    drv.execute_script("window.__png = null; window.__svg = null; window.__maceExportHook = (t, kind) => { if (kind === 'svg') window.__svg = t; else window.__png = t; };"
                       "document.querySelectorAll('dialog[open]').forEach((d) => d.close()); document.querySelectorAll('#toasts > *').forEach((t) => t.remove());"
                       "window.__mace.run('file.exportImage')")
    d = H.wait(drv, "const d = document.getElementById('export-image'); return d && d.open && d", 20)
    frames(drv)
    return d


def state(drv):
    return drv.execute_script("const b = document.querySelector('#export-image'), t = b.querySelector('[data-k=triad]');"
                              "return [b.querySelector('[data-k=format]').value, t.checked, !t.closest('label').hidden]")


def fmt(drv, d, value):
    Select(d.find_element("css selector", '[data-k="format"]')).select_by_value(value)
    frames(drv)


def click_box(drv, d):
    d.find_element("css selector", '[data-k="triad"]').click()
    frames(drv)


def export(drv, d):
    # the button by script: the last export's toast may lie over it (as r2's export helper)
    drv.execute_script("document.querySelector('#export-image [data-v=export]').click()")
    H.wait(drv, "return !!(window.__png || window.__svg)", 90)
    out = drv.execute_script("return window.__png || window.__svg")
    drv.execute_script("document.querySelectorAll('dialog[open]').forEach((d) => d.close())")
    return out


def test_the_box_starts_from_each_formats_default(app):
    drv = app.drv
    open_diamond(drv)
    d = dialog(drv)
    fmt(drv, d, "png")
    export(drv, d)
    dialog(drv)
    assert state(drv) == ["png", True, True], "PNG starts with the triad"
    d = dialog(drv)
    fmt(drv, d, "svg")
    export(drv, d)
    dialog(drv)
    assert state(drv) == ["svg", False, True], "SVG starts without the triad, as in 1.1.6"


def test_switching_the_format_flips_the_box_until_it_is_changed_by_hand(app):
    drv = app.drv
    open_diamond(drv)
    d = dialog(drv)
    fmt(drv, d, "png")
    assert state(drv)[:2] == ["png", True]
    fmt(drv, d, "svg")
    assert state(drv)[:2] == ["svg", False]
    fmt(drv, d, "png")
    assert state(drv)[:2] == ["png", True]
    # changed by hand: the user's choice stays whatever the format
    click_box(drv, d)
    assert state(drv)[:2] == ["png", False]
    fmt(drv, d, "svg")
    assert state(drv)[:2] == ["svg", False]
    click_box(drv, d)
    fmt(drv, d, "png")
    assert state(drv)[:2] == ["png", True]
    drv.execute_script("document.querySelectorAll('dialog[open]').forEach((d) => d.close())")


def test_the_default_svg_has_no_triad_and_a_checked_box_adds_it(app):
    drv = app.drv
    open_diamond(drv)
    d = dialog(drv)
    fmt(drv, d, "svg")
    default = export(drv, d)
    assert not TRIAD_G.search(default), default[-600:]
    # the box checked and cleared again by hand: the same SVG, byte for byte
    d = dialog(drv)
    fmt(drv, d, "svg")
    click_box(drv, d)
    click_box(drv, d)
    assert export(drv, d) == default
    # checked for SVG: the triad's three lines and letters
    d = dialog(drv)
    fmt(drv, d, "svg")
    click_box(drv, d)
    assert state(drv)[:2] == ["svg", True]
    text = export(drv, d)
    g = re.search(r'<g id="axis-triad".*?</g>\s*(?=</svg>|<g id=)', text, re.S) or re.search(r'<g id="axis-triad".*$', text, re.S)
    assert g, text[-600:]
    assert sorted(re.findall(r"<text[^>]*>([abc])</text>", g.group(0))) == ["a", "b", "c"], g.group(0)[:800]
    assert len(re.findall(r"<line ", g.group(0))) == 3, g.group(0)[:800]
    # before the triad the file is the default one
    head, tail = text[:text.index('<g id="axis-triad"')].rstrip(), default.rstrip()
    assert tail.endswith("</svg>") and head == tail[:-len("</svg>")].rstrip()


def test_the_default_png_has_the_triad_after_an_svg_export(app):
    drv = app.drv
    open_diamond(drv)
    arms = drv.execute_script(TRIAD)
    assert sorted(a[0] for a in arms) == ["a", "b", "c"], arms
    d = dialog(drv)
    fmt(drv, d, "svg")
    export(drv, d)
    d = dialog(drv)
    fmt(drv, d, "png")
    assert state(drv)[:2] == ["png", True], "an SVG export keeps the PNG's choice"
    url = export(drv, d)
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
        assert n >= 3 * k * k, (letter, n, (cx, cy), W, Hh)
    assert not H.errors(drv)
