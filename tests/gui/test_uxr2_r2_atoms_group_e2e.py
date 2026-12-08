"""UXR2-r2, row 10 (U-215, the one "Atoms" group; UXR-G3 G3-25), in Firefox and Chromium: atom style, colors and size
sit in one group "Atoms" under Inspector › Rendering, each control once in the Inspector and with a visible label; Display
keeps the cell, bonds, labels and vacuum. Each control still writes the key it wrote before (read back from the saved
profile: gui.json for the two lists of all documents, gui-docprefs.json for the document's own values), and the two
lists stay in the page while no structure is shown (the classic views and the commands read them by id)."""
import json

import pytest

import guiharness as H
import test_uxr2_q_guard_e2e as G
from test_uxr2_r2_cells_link_e2e import expand, frames, open_mgo

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
pytest.importorskip("ase")

from selenium.webdriver.common.keys import Keys  # noqa: E402
from selenium.webdriver.support.ui import Select  # noqa: E402


@pytest.fixture(scope="module", params=G.BROWSERS)
def app(request, tmp_path_factory):
    a = G.start(tmp_path_factory.mktemp(f"uxr2r2_atoms_{request.param}"), request.param, width=1280, height=800)
    try:
        yield a
    finally:
        G.stop(a)


# the Atoms group, in order: the control's id and its visible label
ATOMS = [("dp-stylePreset", "Style"), ("opt-style", "Atom style"), ("dp-atomColor", "Atom colors"),
         ("opt-colors", "Element colors"), ("dp-atomScale", "Atom size")]

GROUP = """const g = document.querySelector('#inspector .insp-section[data-key=render] .dp-atoms');
  if (!g) return null;
  const head = g.querySelector('.dp-sub'), i = document.getElementById('inspector').getBoundingClientRect();
  return {head: head && head.textContent.trim(), name: g.getAttribute('aria-labelledby') && document.getElementById(g.getAttribute('aria-labelledby')).textContent.trim(),
    controls: [...g.querySelectorAll('select, input')].map((c) => {
      const l = c.id && g.querySelector(`label[for="${c.id}"]`), r = c.getBoundingClientRect();
      return [c.id, l ? l.textContent.trim() : null, r.left >= i.left - 0.5 && r.right <= i.right + 0.5 && r.width > 0];
    })};"""


def docvalues(a, name):
    a.drv.execute_async_script("const d = arguments[0]; window.__mace.docprefs.flush().then(() => d(1))")
    data = json.loads((a.xdg / "mace" / "gui-docprefs.json").read_text())
    own = [v["values"] for docs in data["kinds"]["display"].values() for p, v in docs.items() if p.endswith(name)]
    assert own, data
    return own[0]


def setting(a, key):
    a.drv.execute_async_script("const d = arguments[0]; window.__mace.settings.flush().then(() => d(1))")
    return json.loads((a.xdg / "mace" / "gui.json").read_text())["settings"].get(key)


def pick(drv, cid, value):
    el = drv.find_element("css selector", f"#inspector .dp-atoms #{cid}")
    drv.execute_script("arguments[0].scrollIntoView({block: 'center'})", el)
    Select(el).select_by_value(value)
    frames(drv, 6)


def test_atom_controls_are_one_group_in_rendering(app):
    drv = app.drv
    open_mgo(drv)
    expand(drv, "display")
    expand(drv, "render")
    g = drv.execute_script(GROUP)
    assert g is not None, "no Atoms group under Inspector › Rendering"
    assert g["head"] == "Atoms" and g["name"] == "Atoms", g
    assert [c[:2] for c in g["controls"]] == [list(x) for x in ATOMS], g
    assert all(c[2] for c in g["controls"]), g            # whole, inside the Inspector at 1280x800
    # each atom control once in the Inspector; Display keeps cell, bonds, labels and vacuum
    seen = drv.execute_script("""const ins = document.getElementById('inspector');
      const n = (sel) => ins.querySelectorAll(sel).length;
      const disp = ins.querySelector('.insp-section[data-key=display]');
      return {once: arguments[0].map((id) => n('#' + id)), atomScale: n('[data-k=atomScale]'),
              display: [...disp.querySelectorAll('input, select')].filter((x) => !x.hidden).map((x) => x.id)};""", [c[0] for c in ATOMS])
    assert seen["once"] == [1] * len(ATOMS) and seen["atomScale"] == 1, seen
    assert seen["display"] == ["opt-cell", "opt-bonds", "opt-labels", "opt-super", "opt-vacuum-mode"], seen
    assert not H.errors(drv)


def test_each_atom_control_writes_its_key_as_before(app):
    drv = app.drv
    open_mgo(drv)
    expand(drv, "render")
    # Element colors: the color scheme of all documents (Settings › Viewport's Color scheme)
    pick(drv, "opt-colors", "jmol")
    assert setting(app, "colorScheme") == "jmol"
    pick(drv, "opt-colors", "vesta")
    assert setting(app, "colorScheme") in (None, "vesta")        # the default: not stored
    # Style and Atom colors: the document's stylePreset and atomColor
    pick(drv, "dp-stylePreset", "spacefill")
    v = docvalues(app, "structures/MgO.cif")
    assert v.get("stylePreset") == "spacefill" and v.get("atomDraw") == "spacefill", v
    # Atom style picked while the document's Style draws its own: the drawing follows the list, as Custom
    pick(drv, "opt-style", "stick")
    v = docvalues(app, "structures/MgO.cif")
    assert v.get("atomDraw", "auto") == "auto" and v.get("stylePreset") == "custom", v   # "auto" is the default: not stored
    assert drv.execute_script("return document.getElementById('opt-style').value") == "stick"
    pick(drv, "dp-atomColor", "gray")
    assert docvalues(app, "structures/MgO.cif").get("atomColor") == "gray"
    # Atom size: the document's atomScale
    drv.execute_script("""const s = document.querySelector('#inspector .dp-atoms #dp-atomScale'); s.value = 0.65;
      s.dispatchEvent(new Event('input', {bubbles: true})); s.dispatchEvent(new Event('change', {bubbles: true}));""")
    frames(drv, 6)
    assert docvalues(app, "structures/MgO.cif").get("atomScale") == pytest.approx(0.65)
    pick(drv, "opt-style", "ballstick")
    drv.execute_script("const m = window.__mace.display, a = window.__mace.activeDoc(); m.reset(a, 'style');")
    assert not H.errors(drv)


def test_the_two_lists_stay_in_the_page_without_a_structure(app):
    drv = app.drv
    open_mgo(drv)
    expand(drv, "render")
    H.wait(drv, "return !!document.querySelector('#inspector .dp-atoms #opt-style')", 10)
    # read in the same task as the Inspector's redraw (as the classic views and a script that closes all do)
    r = drv.execute_script("""window.__mace.closeAll();
      return ['opt-style', 'opt-colors'].map((id) => { const e = document.getElementById(id); return [!!e, !!(e && e.isConnected)]; });""")
    assert r == [[True, True], [True, True]], r
    frames(drv, 4)
    assert drv.execute_script("return !!document.getElementById('opt-style') && !!document.getElementById('opt-colors')")
    # a keyboard user keeps the focus on the list while its change redraws the group (Arrow Down on the closed list)
    open_mgo(drv)
    expand(drv, "render")
    el = drv.find_element("css selector", "#inspector .dp-atoms #opt-colors")
    drv.execute_script("arguments[0].focus()", el)
    el.send_keys(Keys.ARROW_DOWN)
    frames(drv, 8)
    r = drv.execute_script("const a = document.activeElement; return [a && a.id, document.getElementById('opt-colors').value]")
    assert r[0] == "opt-colors" and r[1] != "vesta", r
    Select(drv.find_element("css selector", "#inspector .dp-atoms #opt-colors")).select_by_value("vesta")
    frames(drv, 4)
    assert not H.errors(drv)
