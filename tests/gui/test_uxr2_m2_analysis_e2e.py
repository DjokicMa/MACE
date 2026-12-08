"""Analysis › Structure Analysis (js/lazy/analysis_panel.js) in Firefox and Chromium, on the example suite's SOD.cif.

U-160 (UXR-G3 G3-35): the tab's command line is a row of its own under the panel's buttons, on one line, with a Copy
button that copies it (it was squeezed into a 70 px column of five lines beside the buttons)."""
import shutil

import pytest

import guiharness as H
import p4util as U

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
pytest.importorskip("ase")

BROWSERS = ("firefox", "chromium")
SOD = H.REPO_ROOT / "examples" / "suite" / "1-porous" / "SOD" / "structure" / "SOD.cif"


@pytest.fixture(scope="module", params=BROWSERS)
def app(request, tmp_path_factory):
    tmp = tmp_path_factory.mktemp(f"uxr2m2_analysis_{request.param}")
    root = H.examples_copy(tmp)
    (root / "porous").mkdir()
    shutil.copyfile(SOD, root / "porous" / "SOD.cif")
    proc, base, _ = H.start_server(root, tmp / "xdg", MACE_GUI_TEST_HOOKS="1")
    drv = None
    try:
        drv = H.browser(request.param, width=1280, height=800)
        drv.set_script_timeout(120)
        H.load(drv, base)
        yield drv, request.param
    finally:
        if drv is not None:
            drv.quit()
        proc.terminate()
        proc.wait(timeout=15)


@pytest.fixture
def panel(app):
    drv = app[0]
    U.reset(drv)
    drv.execute_script("document.querySelectorAll('dialog[open]').forEach((d) => d.close()); window.__mace.closeAll()")
    U.open_doc(drv, "porous/SOD.cif")
    drv.execute_script("window.__mace.run('analysis.structure.porosity')")
    H.wait(drv, "const d = document.getElementById('analysis-panel'); return d && d.open && !!d.querySelector('.an-form')", 30)
    return app


def tab(drv, name):
    drv.execute_script("document.querySelector(`#analysis-panel .an-tab[data-tab=${arguments[0]}]`).click()", name)
    H.wait(drv, "return document.querySelector(`#analysis-panel .an-tab[data-tab=${arguments[0]}]`).getAttribute('aria-selected') === 'true'", 10, name)


FOOT = """const d = document.getElementById('analysis-panel'), r = (e) => { const b = e.getBoundingClientRect(); return [b.left, b.top, b.right, b.bottom]; };
  const cli = d.querySelector('[data-k=cli]'), rg = document.createRange(); rg.selectNodeContents(cli);
  const copy = [...d.querySelectorAll('.dlg-foot button')].find((b) => b.textContent.trim() === 'Copy');
  return {cli: cli.textContent, box: r(cli), lines: new Set([...rg.getClientRects()].map((x) => Math.round(x.top))).size,
    foot: r(d.querySelector('.dlg-foot')),
    buttons: ['batch', 'results', 'clear3d'].map((k) => r(d.querySelector(`[data-k=${k}]`))), copy: copy ? r(copy) : null}"""


def test_the_command_line_is_its_own_row_with_copy(panel):
    drv = panel[0]
    f = drv.execute_script(FOOT)
    assert f["cli"] == "mace analyze porosity FILE", f
    under = max(b[3] for b in f["buttons"])
    assert f["box"][1] >= under - 1, f                                   # under the buttons
    assert f["lines"] == 1, f                                            # on one line
    assert f["box"][2] - f["box"][0] >= 0.4 * (f["foot"][2] - f["foot"][0]), f
    assert f["copy"] and abs((f["copy"][1] + f["copy"][3]) / 2 - (f["box"][1] + f["box"][3]) / 2) <= 8, f
    drv.execute_script("[...document.querySelectorAll('#analysis-panel .dlg-foot button')].find((b) => b.textContent.trim() === 'Copy').click()")
    H.wait(drv, "return window.__maceLastCopy === 'mace analyze porosity FILE'", 10)
    tab(drv, "pxrd")
    f = drv.execute_script(FOOT)
    assert f["cli"] == "mace analyze pxrd FILE" and f["lines"] == 1, f
    U.no_errors(drv)


PAIRS = """const f = document.querySelector('#analysis-panel .an-form'), out = {};
  for (const [text, sel] of arguments[0]) {
    const lab = [...f.querySelectorAll('label, span')].find((e) => e.childNodes.length && [...e.childNodes].some((n) => n.nodeType === 3 && n.textContent.trim() === text));
    const box = f.querySelector(sel);
    if (!lab || !box) { out[text] = null; continue; }
    const a = lab.getBoundingClientRect(), b = box.getBoundingClientRect();
    out[text] = {gap: b.left - a.right, dy: Math.abs((a.top + a.bottom) / 2 - (b.top + b.bottom) / 2), labeled: !!box.closest('label') && box.closest('label').contains(lab)};
  }
  return out;"""
FIELDS = [("Radiation", "select[data-p=source]"), ("2θ from", "input[data-p=min]"), ("to", "input[data-p=max]"),
          ("Structure factors", "select[data-p=factors]"), ("XFAC run", "input[data-p=xfac]")]


def axe_labels(drv):
    """axe-core's form-label rules over the panel: the fields it finds without a label."""
    axe_mod = pytest.importorskip("axe_selenium_python")
    axe = axe_mod.Axe(drv)
    axe.inject()
    res = drv.execute_async_script("const done = arguments[arguments.length - 1];"
                                   "axe.run({include: [['#analysis-panel']]}, {runOnly: {type: 'rule', values: ['label', 'label-title-only']}})"
                                   ".then((r) => done(r), (e) => done({error: String(e)}))")
    assert "error" not in res, res
    return [(v["id"], [n["target"] for n in v["nodes"]]) for v in res["violations"]]


def test_the_powder_pattern_form_keeps_each_label_by_its_box(panel):
    """U-161 (UXR-G3b G3b-25): each label sits left of its box on one line ("Radiation", "2θ from", "to",
    "Structure factors", "XFAC run") and holds it (a screen reader names the field by it); the radiation reads
    "Cu Kα (1.54060 Å)"; the measured pattern's file control is the app's button "Choose File…" with no name beside
    it until a file is chosen (no stray "none"). axe finds no field without its label on the Porosity and Powder
    Pattern tabs (four at the base on Porosity)."""
    drv = panel[0]
    assert axe_labels(drv) == []
    tab(drv, "pxrd")
    m = drv.execute_script(PAIRS, FIELDS)
    for text, _ in FIELDS:
        assert m[text] and 0 <= m[text]["gap"] <= 16 and m[text]["dy"] <= 4 and m[text]["labeled"], (text, m)
    opts = drv.execute_script("return [...document.querySelectorAll('#analysis-panel select[data-p=source] option')].map((o) => o.textContent)")
    assert opts[0] == "Cu Kα (1.54060 Å)" and not any("Ka" in o for o in opts), opts
    pick = drv.execute_script("""const f = document.querySelector('#analysis-panel .an-form'), inp = f.querySelector('input[type=file]');
      const b = [...f.querySelectorAll('button')].find((x) => x.textContent.trim() === 'Choose File…');
      return {file_shown: !!inp && inp.offsetParent !== null, button: !!b && b.offsetParent !== null,
        none: [...f.querySelectorAll('*')].some((e) => e.offsetParent !== null && e.children.length === 0 && e.textContent.trim() === 'none'),
        name: f.querySelector('[data-k=pname]').textContent}""")
    assert pick == {"file_shown": False, "button": True, "none": False, "name": ""}, pick
    assert axe_labels(drv) == []
    U.no_errors(drv)
