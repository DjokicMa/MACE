"""U-174, the Open Editors half (UXR-G3 G3-47), in Firefox and Chromium: with seven documents open at 1280x800,
Open Editors shows whole rows (its scroller's height is a whole multiple of its first row's, and it is scrolled to a
row's start), at UI scale 100 and 130 %; after the user sizes the section with its splitter, the section keeps the
user's height.

Expected values: the rows' heights are the page's own; the documents are the demo copy's structures and outputs."""
import pytest

import guiharness as H
import test_uxr2_n1_toolbar_e2e as T

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
pytest.importorskip("ase")

ROWS = """const r = document.getElementById('editors-rows'), f = r && r.querySelector('.file'); if (!f) return null;
const cs = getComputedStyle(r), pad = parseFloat(cs.paddingTop) + parseFloat(cs.paddingBottom);
const z = window.maceZoom.of(r), h = f.getBoundingClientRect().height / z, inner = r.clientHeight - pad;
return {n: r.querySelectorAll('.file').length, h, inner, k: inner / h, scrolls: r.scrollHeight > r.clientHeight + 1,
        whole: Math.abs(inner - Math.round(inner / h) * h) <= 1 && Math.abs(r.scrollTop - Math.round(r.scrollTop / h) * h) <= 1};"""


@pytest.fixture(scope="module", params=T.G.BROWSERS)
def app(request, tmp_path_factory):
    a = T.start(tmp_path_factory.mktemp(f"uxr2n1_oe_{request.param}"), request.param)
    try:
        files = a.drv.execute_script("return [...document.querySelectorAll('#file-list .file[data-path]')].map((f) => f.dataset.path)"
                                     ".filter((p) => /\\.(cif|out|d12)$/.test(p) && p !== 'structures/MgO.cif')")
        for p in files[:8]:
            a.drv.execute_async_script("const done = arguments[1]; window.__mace.open(arguments[0]).then(() => done(1), () => done(0))", p)
        H.wait(a.drv, "return document.querySelectorAll('#editors-rows .file').length >= 7", 30)
        yield a
    finally:
        T.stop(a)


@pytest.mark.parametrize("s", [100, 130])
def test_open_editors_shows_whole_rows(app, s):
    drv = app.drv
    try:
        T.size(drv, 1280, 800)
        T.scale(drv, s)
        got = None
        try:
            H.wait(drv, "const x = (function () {" + ROWS + "})(); return !!x && x.whole", 10)
        finally:
            got = drv.execute_script(ROWS)
        assert got and got["n"] >= 7 and got["scrolls"] and got["whole"], got
    finally:
        T.scale(drv, 100)


def test_a_sized_section_keeps_the_users_height(app):
    from selenium.webdriver.common.action_chains import ActionChains
    from selenium.webdriver.common.keys import Keys
    drv = app.drv
    T.size(drv, 1280, 800)
    T.scale(drv, 100)
    sep = drv.execute_script("const s = document.getElementById('open-editors').nextElementSibling;"
                             " return s && s.matches('.splitter') ? s : null")
    assert sep is not None
    drv.execute_script("arguments[0].focus()", sep)
    for _ in range(3):
        ActionChains(drv).send_keys(Keys.ARROW_DOWN).perform()
    H.wait(drv, "return document.getElementById('open-editors').classList.contains('sized')", 10)
    want = drv.execute_script("const s = document.getElementById('open-editors'); return parseFloat(s.style.flexBasis || s.style.flex.split(' ').pop())")
    H.wait(drv, "const s = document.getElementById('open-editors'); return Math.abs(s.getBoundingClientRect().height / window.maceZoom.of(s)"
                " - arguments[0]) <= 1.5", 10, want)
    assert drv.execute_script("return document.getElementById('editors-rows').style.maxHeight") == ""
    drv.execute_script("const s = document.getElementById('open-editors').nextElementSibling; s.dispatchEvent(new MouseEvent('dblclick', {bubbles: true}))")
    assert not H.errors(drv), H.errors(drv)
