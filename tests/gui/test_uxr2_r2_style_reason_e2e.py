"""UXR2-r2, U-215's fixed part (UXR-G3 G3-25), in Firefox and Chromium: a style or atom color that cannot apply to the
document is a grayed option whose tooltip is its reason in one sentence (the spin moments' without the file's name); no
standing paragraph under Inspector › Rendering › Style lists them."""
import pytest

import guiharness as H
import test_uxr2_q_guard_e2e as G
from test_uxr2_r2_cells_link_e2e import expand, open_mgo

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
pytest.importorskip("ase")


@pytest.fixture(scope="module", params=G.BROWSERS)
def app(request, tmp_path_factory):
    a = G.start(tmp_path_factory.mktemp(f"uxr2r2_style_{request.param}"), request.param, width=1400, height=900)
    try:
        yield a
    finally:
        G.stop(a)



SPINS = "Needs the spin moments of a CRYSTAL run of this structure."


def test_a_style_that_cannot_apply_says_why_in_its_tooltip(app):
    drv = app.drv
    open_mgo(drv)
    expand(drv, "render")
    r = drv.execute_script("""const opt = (id, v) => { const o = document.querySelector(`#${id} option[value=${v}]`); return [o.disabled, o.title]; };
      const na = [...document.querySelectorAll('#inspector .insp-section[data-key=render] p')].filter((p) => !p.hidden && /Magnetic|Cartoon/.test(p.textContent));
      return {magnetic: opt('dp-stylePreset', 'magnetic'), spin: opt('dp-atomColor', 'spin'), cartoon: opt('dp-stylePreset', 'cartoon'),
              paragraphs: na.map((p) => p.textContent)};""")
    assert r["magnetic"] == [True, SPINS], r
    assert r["spin"] == [True, SPINS], r
    assert r["cartoon"] == [True, "Needs chain and residue names (a PDB or mmCIF file)"], r
    assert r["paragraphs"] == [], r
