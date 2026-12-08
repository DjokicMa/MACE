"""U-155: the QHA results document (js/docs/mech.js) as a user reads it, on the example suite's diamond QHA (UXR-G2b
G2b-26, the audit's r04): the alpha_V tile shows the stored qha_thermal_expansion_300k_per_k (CRYSTAL's Grueneisen
table at 300 K, 4.3112E-07 1/K) as "4.31 x 10^-7" (no e-notation); the table's highlighted 300 K row and the alpha(T)
plot show the same number; V(T) and B(T) are drawn as markers at the printed points, with no connecting line.
"""
import sys

import pytest

import guiharness as H
import p4util as U

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
pytest.importorskip("plotly")

sys.path.insert(0, str(H.REPO_ROOT / "tests"))
from test_uxr2_aa_util import SUITE, unpack  # noqa: E402

#: the stored qha_thermal_expansion_300k_per_k of this run (tests/gui/test_uxr2_m1_qha_api.py reads it from materials.db)
STORED = 4.3112e-07
SHOWN = "4.31 × 10−7"


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("m1_qha")
    root = unpack(SUITE / "2-dense-3d" / "diamond" / "QHA", tmp / "root")
    a = U.start_app(tmp, root=root)
    a[0].execute_script("window.__mace.settings.set('reduceMotion', 'on')")
    try:
        yield a
    finally:
        U.stop_app(a)


def _open(drv, tab="results"):
    drv.execute_script("window.__mace.closeAll()")
    H.set_viewport(drv, 1280, 800)
    drv.execute_script("window.__mace.openMech(arguments[0])", "diamond_qha.out")
    H.wait(drv, "const v = window.__mace.mechView; const s = v && v.state(); return s && (s.drawn || '').split('|')[0] === arguments[0]", 60,
           "diamond_qha.out")
    if tab != "results":
        # the tab's chip, clicked again until that tab is drawn (a click while the results are still being drawn is lost)
        H.wait(drv, """const s = window.__mace.mechView.state(), t = arguments[0];
          if (s.tab !== t) { const b = document.querySelector(`#mech-host [data-tab="${t}"]`); if (b) b.click(); }
          return s.tab === t && (s.drawn || '').split('|')[1] === t""", 60, tab)


def test_the_tile_and_the_highlighted_row_show_the_stored_value(app):
    drv = app[0]
    _open(drv)
    tile = drv.execute_script("""const t = [...document.querySelectorAll('#mech-host .mv-tile')].find((x) => /^αV\\(/.test(x.querySelector('.mv-tile-l').textContent));
      return t ? [t.querySelector('.mv-tile-l').textContent, t.querySelector('.mv-tile-v').textContent] : null""")
    assert tile == ["αV(300 K)", f"{SHOWN} K−1"], tile
    row = drv.execute_script("""const r = document.querySelector('#mech-host .mx-table tr.mv-hl');
      return r ? [...r.cells].map((c) => c.textContent) : null""")
    assert row and row[0] == "300.0" and row[2] == SHOWN, row


def test_the_expansion_plot_reads_the_same_table(app):
    drv = app[0]
    _open(drv, "expansion")
    y = drv.execute_script("""const el = window.__mace.mechView.el(), t = el.data[0];
      const i = [...t.x].findIndex((x) => Math.abs(x - 300) < 1e-9); return i < 0 ? null : t.y[i]""")
    assert y == STORED, y


@pytest.mark.parametrize("view", ["volume", "bulk"])
def test_v_and_b_of_t_are_markers_without_a_line(app, view):
    drv = app[0]
    _open(drv, view)
    modes = drv.execute_script("return window.__mace.mechView.el().data.map((t) => t.mode)")
    assert modes and all(m == "markers" for m in modes), modes
