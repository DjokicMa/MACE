"""The code pane's launch row at the minimum window (FIX-P456f part f3; f1's measurement, `UX-R/INBOX.md`), in a
browser (Firefox; Chromium with MACE_GUI_BROWSER=chromium), on the real server, under Noto Sans and under a
DejaVu-only fontconfig (a2's F456-13 font class: text that fits under one font only).

At 1024x700 the Setup drawer is narrower than 600 px, where the launch row was two equal grid columns whose
buttons cut their own labels with an ellipsis ("Run on This Node…" and "Batch Prepare + Submit…" were wider than
their 143-px cells in both fonts). Now the row wraps as CRYSTAL's footer does (``.su-foot-acts``): every label whole,
inside the drawer, in reading order (the tab order is the DOM order, which the drawn order must equal), and
Preview, the primary action, stays on the first line, never alone there; the same at 1280x800.

Expected values are the test's own: the labels are the five the pane writes (code_switch.js), read at 1280x800."""
import os
import shutil
from pathlib import Path

import pytest

import guiharness as H
import p4util as U
from test_setup_code_switch import code_pane

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
pytest.importorskip("ase")

MGO = Path(__file__).resolve().parents[2] / "examples" / "gui" / "structures" / "MgO.cif"
LABELS = ["Preview", "Write Input", "Run on This Node…", "Submit…", "Batch Prepare + Submit…"]
# each visible launch button: label, cut (content wider or taller than its box), its box, and the drawer's box
ROW = """const bar = document.querySelector('#inspector .su-code-foot'), fb = bar.getBoundingClientRect();
  return [...bar.querySelectorAll('.su-code-acts > button')].filter((b) => b.offsetParent !== null).map((b) => {
    const r = b.getBoundingClientRect();
    return {label: b.textContent.trim(), cut: b.scrollWidth > b.clientWidth + 1 || b.scrollHeight > b.clientHeight + 1,
      left: r.left, right: r.right, top: Math.round(r.top), inside: r.left >= fb.left - 0.5 && r.right <= fb.right + 0.5,
      primary: b.classList.contains('primary'), tabindex: b.getAttribute('tabindex')};
  })"""


def _open(tmp, font):
    site = tmp / "site.toml"
    site.write_text("")
    (tmp / "pseudo").mkdir()
    root = tmp / "root"
    root.mkdir()
    shutil.copyfile(MGO, root / "MgO.cif")
    if font == "dejavu":
        from test_shell_e2e import _dejavu_only
        conf = _dejavu_only(tmp)
        if conf is None:
            pytest.skip("no DejaVu Sans on this machine")
        os.environ["FONTCONFIG_FILE"] = str(conf)
    try:
        a = U.start_app(tmp, width=1280, height=800, root=root, MACE_SITE_CONFIG=str(site),
                        MACE_QE_PSEUDO_ROOT=str(tmp / "pseudo"))
    finally:
        os.environ.pop("FONTCONFIG_FILE", None)
    H.wait(a[0], "return !!window.MACE.fileByPath('MgO.cif')", 30)
    return a


@pytest.mark.parametrize("font", ["noto", "dejavu"])
def test_the_launch_row_fits_whole_at_the_minimum_window(tmp_path, font):
    a = _open(tmp_path, font)
    drv = a[0]
    try:
        for code in ("qe", "lammps"):
            got = {}
            for size in ((1280, 800), (1024, 700)):
                U.reset(drv, *size)
                code_pane(drv, "MgO.cif", code=code, calc_type="SP")
                # below 1100 px the Inspector is a drawer: Setup opens it (as test_fix_p456f_liv_e2e does)
                drv.execute_script("window.__mace.run('calc.setup', {open: true})")
                H.wait(drv, "const b = document.querySelector('#inspector .su-code-acts > button'); return !!b && b.offsetParent !== null", 30)
                got[size] = drv.execute_script(ROW)
            for size, row in got.items():
                assert [b["label"] for b in row] == LABELS, (code, size, row)
                cut = [(b["label"], b["cut"], b["inside"]) for b in row if b["cut"] or not b["inside"]]
                assert cut == [], (code, font, size, cut)
                # drawn in reading order (line by line, left to right) = the DOM order = the tab order
                drawn = sorted(row, key=lambda b: (b["top"], b["left"]))
                assert [b["label"] for b in drawn] == LABELS, (code, size, [(b["label"], b["top"], b["left"]) for b in row])
                assert all(b["tabindex"] is None for b in row), row
                primary = [b for b in row if b["primary"]]
                assert [b["label"] for b in primary] == ["Preview"], row
                assert primary[0]["top"] == min(b["top"] for b in row), (code, size, row)     # on the first line
                lines = {}
                for b in row:
                    lines.setdefault(b["top"], []).append(b["label"])
                assert all(len(v) > 1 for k, v in lines.items() if "Preview" in v), lines  # never alone on it
        assert H.errors(drv) == []
    finally:
        U.stop_app(a)
