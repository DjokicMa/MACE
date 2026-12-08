"""U-174, U-176 (G3-47, G3-50), the Explorer's own text: a name cut in the middle shows no gap between the ellipsis
and its tail; the footer counts what the filter shows ("2 of 20 files"); an empty folder says "This folder has no
files MACE opens." and draws no "0" chips. The real `mace gui`; MACE_GUI_BROWSER's browser."""
import pytest

import guiharness as H
import p4util as U

pytest.importorskip("selenium.webdriver")

LONG = "1_dia_opt_rev1_sp_B3LYP-D3-D3_optimized_band.BANDS.png"
GAP = """const out = [], g = document.createElement('canvas').getContext('2d');
  for (const a of document.querySelectorAll('#file-list .nm.mid .mid-a')) {
    if (a.scrollWidth <= a.clientWidth + 1) continue;
    g.font = getComputedStyle(a).font;
    const t = a.textContent; let lo = 0, hi = t.length;
    while (lo < hi) { const m = (lo + hi + 1) >> 1; if (g.measureText(t.slice(0, m) + '…').width <= a.clientWidth) lo = m; else hi = m - 1; }
    out.push([t, Math.round(a.clientWidth - g.measureText(t.slice(0, lo) + '…').width)]);
  }
  return out;"""


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("extext")
    root = H.examples_copy(tmp)
    (root / "plots").mkdir()
    (root / "plots" / LONG).write_bytes(b"\x89PNG\r\n\x1a\n")
    a = U.start_app(tmp, root=root)
    try:
        yield a
    finally:
        U.stop_app(a)


def test_a_middle_cut_has_no_gap(app):
    drv = app[0]
    U.reset(drv)
    H.wait(drv, "return document.querySelector(`#file-list .file[data-path=\"plots/${arguments[0]}\"]`)", 30, LONG)
    gaps = drv.execute_script(GAP)
    assert gaps and all(g <= 1 for _, g in gaps), gaps


def test_the_footer_counts_what_the_filter_shows(app):
    drv = app[0]
    U.reset(drv)
    n = drv.execute_script("return window.MACE.state.files.length")
    assert drv.execute_script("return document.querySelector('#side-foot').textContent") == f"{n} files"
    put = "const b = document.querySelector('#file-filter'); b.value = arguments[0]; b.dispatchEvent(new Event('input'))"
    drv.execute_script(put, "Si_sp")
    H.wait(drv, "return document.querySelector('#side-foot').textContent === arguments[0]", 10, f"2 of {n} files")
    drv.execute_script(put, "")
    H.wait(drv, "return document.querySelector('#side-foot').textContent === arguments[0]", 10, f"{n} files")


def test_an_empty_folder(tmp_path):
    root = tmp_path / "empty"
    root.mkdir()
    a = U.start_app(tmp_path, root=root)
    drv = a[0]
    try:
        t = H.wait(drv, "const p = document.querySelector('#file-list p'); return p && p.textContent", 30)
        assert t == "This folder has no files MACE opens.", t
        assert drv.execute_script("return document.querySelectorAll('#kind-chips .kind-chip').length") == 0
        assert drv.execute_script("return document.querySelector('#side-foot').textContent") == "0 files"
        U.no_errors(drv)
    finally:
        U.stop_app(a)
