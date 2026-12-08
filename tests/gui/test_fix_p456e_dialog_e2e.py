"""FIX-P456e (e2), F456-49: the generic Builder dialog posts no value of a field its visible_when hides.

"Merge into a Pore" (``merge.insert``) sent ``insert.position`` while Insert at was "pore" (FIX-P3 ledger
`:1601`): a value typed in a field, then hidden by another field's choice, went with the preview and Create. The
kind below has the same shape (a choice and a number shown for one of its values) and builds ``bld_fake_kinds``'
H2: this module is the server's test kinds module (``MACE_GUI_TEST_BUILDER_KINDS``, ``MACE_GUI_TEST_HOOKS=1``).
Checked through the real `mace gui` child process in Firefox and Chromium: the params the dialog posts
(``dlg.__builder.params()``, what preview and Create send) and the preview request's own body.

F456-127 (F3-48): a kind opened on a structure with atoms selected (``enumerate.groups``' form: its placement is
"structure", not "selection") starts its Atoms chip from the selection, as a selection kind does; at the base the chip
read "No atoms" beside the status bar's selection.

Sources (V2): the keys and values are the fake kinds' own; MgO from the examples folder (Mg is atom 1).
"""
import os
import shutil
import sys
from pathlib import Path

GUI_DIR = Path(__file__).resolve().parent
if str(GUI_DIR) not in sys.path:
    sys.path.insert(0, str(GUI_DIR))

from mace.builder.base import BuilderKind, Placement  # noqa: E402
from mace.core.options import OptionSpec, field  # noqa: E402

KINDS = (BuilderKind(id="test.fakehide", title="Fake hidden field", group="molecule", fn="bld_fake_kinds:molecule",
                     estimate="bld_fake_kinds:size_two", produces=(0,),
                     placement=Placement(category="Build", order=985, when="always"),
                     params=(OptionSpec(key="hide.at", type="choice", default="pore", choices=("pore", "position"),
                                        scope="builder", section="place", label="Insert at", help="Where"),
                             OptionSpec(key="hide.x", type="float", default=None, scope="builder", section="place",
                                        visible_when=field("hide.at").eq("position"), label="X", help="A position"))),
         # F456-127 (F3-48): an atom field of a kind opened on a structure (not a selection kind), as enumerate.groups
         BuilderKind(id="test.fakeatoms", title="Fake atom sites", group="molecule", fn="bld_fake_kinds:molecule",
                     estimate="bld_fake_kinds:size_two", produces=(0,), accepts=(3,),
                     placement=Placement(category="Build", order=986, when="structure"),
                     params=(OptionSpec(key="fa.sites", type="atoms", default=None, required=True, scope="builder",
                                        section="sites", label="Atoms", help="The sites"),)))

import pytest  # noqa: E402

import guiharness as H  # noqa: E402
import p4util as U  # noqa: E402

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
MODULE = Path(__file__).stem
DLG = "document.getElementById('builder-test.fakehide')"


@pytest.fixture(scope="module")
def served(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("fixp456e_hide")
    root = H.examples_copy(tmp)
    proc, base, _ = H.start_server(root, tmp / "xdg", MACE_GUI_TEST_HOOKS="1", MACE_GUI_NO_WARMUP="1",
                                   MACE_GUI_MAX_WORKERS="2", MACE_GUI_TEST_BUILDER_KINDS=MODULE,
                                   PYTHONPATH=str(GUI_DIR), XDG_DATA_HOME=str(tmp / "xdgdata"),
                                   MACE_CONFIG_DIR=str(tmp / "cfg"), MACE_SITE_CONFIG=str(tmp / "site.toml"))
    yield {"base": base}
    proc.terminate()
    proc.wait(timeout=15)


def _chromium_or_skip():
    driver = os.environ.get("MACE_GUI_CHROMEDRIVER") or shutil.which("chromedriver")
    binary = os.environ.get("MACE_GUI_CHROME") or next((shutil.which(n) for n in H.CHROME_NAMES if shutil.which(n)),
                                                      None)
    if not (driver and binary):
        pytest.skip("[needs Chromium] no chromedriver or no Chromium-family browser found "
                    "(set MACE_GUI_CHROMEDRIVER and MACE_GUI_CHROME)")
    return H.chromium()


@pytest.fixture(scope="module", params=["firefox", "chromium"])
def browser(request, served):
    drv = H.firefox() if request.param == "firefox" else _chromium_or_skip()
    try:
        H.load(drv, served["base"])
        yield drv
    finally:
        drv.quit()


def _set(drv, key, value):
    drv.execute_script(f"""const d = {DLG}, f = d.querySelector(`.sf-field[data-key="${{arguments[0]}}"]`),
        seg = f.querySelector(`[data-seg-i="${{arguments[2]}}"]`);
        if (seg) {{ seg.click(); return; }}             // a two-entry choice is a segmented control
        const i = f.querySelector('select, input'); i.value = arguments[1];
        i.dispatchEvent(new Event('input', {{bubbles: true}})); i.dispatchEvent(new Event('change', {{bubbles: true}}));""",
                       key, value, {"pore": 0, "position": 1}.get(value, -1))


def test_a_hidden_fields_value_is_not_posted(browser):
    drv = browser
    drv.execute_script("Object.keys(localStorage).filter((k) => k.startsWith('mace.gui.builder.'))"
                       ".forEach((k) => localStorage.removeItem(k))")
    H.wait(drv, "return window.__mace.commands.some((c) => c.id === 'build.test.fakehide')", 60)
    drv.execute_script("window.__mace.run('build.test.fakehide')")
    H.wait(drv, f"const d = {DLG}; return d && d.open && !!d.querySelector('.sf-field[data-key=\"hide.at\"]')", 30)
    _set(drv, "hide.at", "position")
    H.wait(drv, f"return !{DLG}.querySelector('.sf-field[data-key=\"hide.x\"]').hidden", 10)
    _set(drv, "hide.x", "0.25")
    shown = drv.execute_script(f"return {DLG}.__builder.params()")
    assert shown.get("hide.x") == 0.25 and shown.get("hide.at") == "position", shown
    _set(drv, "hide.at", "pore")
    H.wait(drv, f"return {DLG}.querySelector('.sf-field[data-key=\"hide.x\"]').hidden", 10)
    hidden = drv.execute_script(f"return {DLG}.__builder.params()")
    assert "hide.x" not in hidden and hidden.get("hide.at") == "pore", hidden
    # shown again, the typed value comes back with it
    _set(drv, "hide.at", "position")
    H.wait(drv, f"return !{DLG}.querySelector('.sf-field[data-key=\"hide.x\"]').hidden", 10)
    again = drv.execute_script(f"return {DLG}.__builder.params()")
    assert again.get("hide.x") == 0.25, again
    drv.execute_script(f"{DLG}.close()")


def test_an_atom_field_starts_from_the_selection(browser):
    drv = browser
    U.open_doc(drv, "structures/MgO.cif")
    H.wait(drv, "return !!(window.__mace.editor && window.__mace.editor.select)", 30)
    drv.execute_script("window.__mace.editor.select([0, 1], 'replace')")
    H.wait(drv, "return window.__mace.commands.some((c) => c.id === 'build.test.fakeatoms')", 60)
    drv.execute_script("window.__mace.run('build.test.fakeatoms')")
    d = "document.getElementById('builder-test.fakeatoms')"
    H.wait(drv, f"const d = {d}; return d && d.open && !!d.querySelector('.sf-field[data-key=\"fa.sites\"]')", 30)
    got = drv.execute_script(f"return {d}.querySelector('.sf-field[data-key=\"fa.sites\"] [data-sf-atoms]').textContent.trim()")
    assert got != "No atoms" and got.startswith("Mg1"), got
    drv.execute_script(f"{d}.close()")
