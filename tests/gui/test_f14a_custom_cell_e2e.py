"""FR-D-1 in a browser (Firefox; Chromium with MACE_GUI_BROWSER=chromium): Calculation Setup, CRYSTAL, NiO.cif,
Antiferromagnetic with "Cells up to 2×", then Custom. Search in under Custom offers This cell and A supercell only
(MAG-SPEC §4.1's table): choosing Custom drops the searched cell in the same change, the searched cells are grayed
with their reason, and the deck is written from this cell (no refusal, Write Input not blocked).
"""
import pytest

import p4util as U
from mace.magnetic import texts
from test_mag_e_setup_e2e import ROW, _choose, _setup, _state, app  # noqa: F401

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
pytest.importorskip("ase")


def test_custom_after_a_searched_cell_writes_this_cell(app):  # noqa: F811
    drv = app[0]
    U.reset(drv)
    _setup(drv, "NiO.cif")
    _choose(drv, "magnetic.order", "Antiferromagnetic")
    _state(drv)
    _choose(drv, "magnetic.cell", "Cells up to 2× the primitive cell")
    _state(drv)
    assert drv.execute_script("return (window.__mace.setup.state().answers || {})['magnetic.cell']") == "2x"
    _choose(drv, "magnetic.order", "Custom")
    st = _state(drv)
    got = drv.execute_script("""const s = window.__mace.setup.state(), r = s.result;
        const row = document.querySelector(arguments[0]), sel = row && row.querySelector('select[data-part]');
        return {refused: r.refused || '', deck: !!r.deck, cell: (s.answers || {})['magnetic.cell'] || null,
          shown: sel ? sel.options[sel.selectedIndex].textContent : null,
          options: sel ? [...sel.options].map((o) => [o.textContent, o.disabled, o.title]) : [],
          text: document.querySelector('#inspector .setup').innerText}""", ROW.format("magnetic.cell"))
    assert "--magnetic-order custom" in st["cmd"] and "--magnetic-cell 2x" not in st["cmd"], st["cmd"]
    assert not got["refused"] and got["deck"], got["refused"]
    assert got["cell"] is None and not st["blocked"], (got["cell"], st["blocked"])
    assert "ValueError" not in got["text"] and "wrote no deck" not in got["text"]
    grayed = {t.replace(" (not available)", ""): (d, title) for t, d, title in got["options"]}
    reason = texts.CUSTOM_CELL
    for label in ("Cells up to 2× the primitive cell", "Cells up to 4× the primitive cell"):
        hit = [v for k, v in grayed.items() if k.endswith(label)]
        assert hit == [(True, reason)], got["options"]
    assert "Cells up to" not in got["shown"], got["shown"]
