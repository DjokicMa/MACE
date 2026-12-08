"""The CPHF results document of the suite's diamond run in the browser (UXR2-b row 1, U-008).

CRYSTAL prints one component for this cubic crystal (XX: alpha 26.2346, epsilon 5.3870, chi(1)
4.3870) and its own principal values, 5.387002 three times. The document showed the warning
"the CPHF tensor is unphysical", tensors with yy = zz = 0, "alpha (trace / 3)" 8.7449 and a
birefringence of 2.3210. It now shows the completed tensors (mace.elastic.tensor.cphf_fill), an
isotropic crystal and its index ellipsoid. Runs on Firefox ESR and, with MACE_GUI_BROWSER=chromium,
on Chromium.
"""
import io
import lzma
import re
import shutil
from pathlib import Path

import pytest

import guiharness as H

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
pytest.importorskip("plotly")

CPHF = H.REPO_ROOT / "examples" / "suite" / "2-dense-3d" / "diamond" / "CPHF"
STATIC = H.REPO_ROOT / "mace" / "gui" / "static"


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("uxr2b")
    root = tmp / "root"
    root.mkdir()
    (root / "diamond_cphf.out").write_bytes(lzma.open(CPHF / "diamond_cphf.out.xz").read())
    shutil.copy(CPHF / "diamond_cphf.d12", root / "diamond_cphf.d12")
    proc, base, _ = H.start_server(root, tmp / "xdg", MACE_GUI_TEST_HOOKS="1")
    try:
        drv = H.browser(width=1280, height=800, download_dir=tmp)
        H.load(drv, base)
    except BaseException:
        proc.terminate()
        raise
    try:
        yield drv
    finally:
        drv.quit()
        proc.terminate()
        proc.wait(timeout=15)


def _open(drv):
    drv.execute_script("window.__mace.openMech('diamond_cphf.out')")
    H.wait(drv, "const v = window.__mace.mechView; const s = v && v.state(); return s && s.drawn === 'diamond_cphf.out'"
                " && document.querySelector('#mech-host').offsetParent !== null", 60)


def _tables(drv):
    """Each tensor table's diagonal as the page shows it, by its section heading."""
    return drv.execute_script("""
      const out = {};
      for (const s of document.querySelectorAll('#mech-host .mv-sec')) {
        const h = s.querySelector('h3'), t = s.querySelector('table.mx-table');
        if (!h || !t) continue;
        const rows = [...t.querySelectorAll('tr')].filter((r) => r.querySelector('td'));
        if (rows.length !== 3) continue;
        out[h.textContent.split('(')[0].trim()] = rows.map((r, i) => r.querySelectorAll('td')[i].textContent);
      }
      return out;""")


def test_the_results_show_the_completed_tensors(app):
    drv = app
    _open(drv)
    assert drv.execute_script("return document.querySelectorAll('#mech-host .mv-warn').length") == 0
    tables = _tables(drv)
    assert tables["Dielectric tensor ε∞"] == ["5.3870"] * 3, tables
    assert tables["Polarizability α"] == ["26.2346"] * 3, tables
    assert tables["Susceptibility χ"] == ["4.3870"] * 3, tables
    tiles = dict(drv.execute_script(
        "return [...document.querySelectorAll('#mech-host .mv-tile')].map((t) => [t.querySelector('.mv-tile-l').textContent,"
        " t.querySelector('.mv-tile-v').textContent])"))
    assert tiles["α (trace / 3)"].split()[0] == "26.2346", tiles
    text = drv.execute_script("return window.__mace.mechView.body().textContent")
    assert "isotropic" in text and "unphysical" not in text
    biref = drv.execute_script(
        "const r = [...document.querySelectorAll('#mech-host tr')].find((r) => /Birefringence/.test(r.textContent));"
        " return r ? r.querySelector('td').textContent : null")
    assert biref is not None and biref != "2.3210" and float(biref) == 0.0, biref
    assert not H.errors(drv)


def test_the_index_ellipsoid_is_drawn(app):
    drv = app
    _open(drv)
    assert "indicatrix" in drv.execute_script("return window.__mace.mechView.state().views")
    drv.execute_script("document.querySelector('#mech-host [data-tab=\"indicatrix\"]').click()")
    H.wait(drv, "const s = window.__mace.mechView.state(); return s.tab === 'indicatrix' && s.drawn && s.drawn.split('|')[1] === 'indicatrix'", 60)
    traces = drv.execute_script("const f = window.__mace.mechView.figure(); return f ? f.traces.map((t) => t.type) : []")
    assert traces and traces[0] == "surface", traces
    note = drv.execute_script("const n = document.querySelector('#mech-host .pv-note'); return n ? n.textContent : ''")
    assert "isotropic" in note and "unphysical" not in note, note
    # the plot's canvas holds a drawn ellipsoid: more than a background's few colors in its middle
    from PIL import Image
    H.wait(drv, "const c = document.querySelector('#mech-host canvas'); return c && c.getBoundingClientRect().width > 100", 30)
    el = drv.find_element("css selector", "#mech-host .js-plotly-plot, #mech-host canvas")
    img = Image.open(io.BytesIO(el.screenshot_as_png)).convert("RGB")
    w, h = img.size
    mid = img.crop((w // 4, h // 4, 3 * w // 4, 3 * h // 4))
    assert len(set(mid.getdata())) > 20, len(set(mid.getdata()))
    assert not H.errors(drv)


def test_no_sleep_and_no_color_literal():
    """The guard set's GUI rules: no fixed sleep here; this row adds no CSS or JavaScript line (the page
    builds the tables from the matrices the server sends), and the CPHF block it fills uses no color literal."""
    me = Path(__file__).read_text()
    assert "time." + "sleep" not in me
    src = (STATIC / "js" / "docs" / "mech.js").read_text()
    block = src[src.index("function cphfHtml"):src.index("const warningsHtml")]
    assert not re.search(r"#[0-9a-fA-F]{3,8}\b|rgba?\(|hsla?\(", block)
