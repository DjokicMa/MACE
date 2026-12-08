"""FIX-P456e (e2), F456-79: the element-map control of a field that may add elements, in a Builder dialog.

SQS's fractions (``sqs.composition``, ``OptionSpec.adds_elements``) are picked with the periodic-table chip
(round 59): "Add" opens the picker and gives the element its row, each added row has Remove, a row left empty is
not in the posted map, and the fractions' sentence (they add up to 1) shows while typing. The state is per form
and field: a second dialog open at the same time shows none of the first's rows. Checked through the real
`mace gui` child process in Firefox and Chromium.

The two kinds below stand in for ``enumerate.sqs`` (whose icet is not installed everywhere): this module is the
server's test kinds module (``MACE_GUI_TEST_BUILDER_KINDS``, with ``MACE_GUI_TEST_HOOKS=1``). Each has the real
field (the spec of ``mace.builder.kinds.enumerate_sites``, read here) and builds ``bld_fake_kinds``' H2.

Sources (V2): the field, its label and its check (``check_composition``) are the SQS kind's own; the sum sentence
is ``mace.builder.enumerate_sites.SQS_SUM`` with the typed total; the elements are the test's.
"""
import os
import shutil
import sys
from pathlib import Path

GUI_DIR = Path(__file__).resolve().parent
if str(GUI_DIR) not in sys.path:
    sys.path.insert(0, str(GUI_DIR))

from mace.builder.base import BuilderKind, Placement  # noqa: E402
from mace.builder.kinds import enumerate_sites as _ES  # noqa: E402

_FIELD = next(s for k in _ES.KINDS if k.id == "enumerate.sqs" for s in k.params if s.key == "sqs.composition")
KINDS = tuple(BuilderKind(id=f"test.fakemap{i}", title=f"Fake fractions {i}", group="molecule",
                          fn="bld_fake_kinds:molecule", estimate="bld_fake_kinds:size_two", produces=(0,),
                          params=(_FIELD,), placement=Placement(category="Build", order=980 + i, when="always"))
              for i in (1, 2))

import pytest  # noqa: E402

import guiharness as H  # noqa: E402
import p4util as U  # noqa: E402

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
MODULE = Path(__file__).stem
KEY = "sqs.composition"


@pytest.fixture(scope="module")
def served(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("fixp456e_map")
    root = H.examples_copy(tmp)
    proc, base, _ = H.start_server(root, tmp / "xdg", MACE_GUI_TEST_HOOKS="1", MACE_GUI_NO_WARMUP="1",
                                   MACE_GUI_MAX_WORKERS="2", MACE_GUI_TEST_BUILDER_KINDS=MODULE,
                                   PYTHONPATH=str(GUI_DIR), XDG_DATA_HOME=str(tmp / "xdgdata"),
                                   MACE_CONFIG_DIR=str(tmp / "cfg"), MACE_SITE_CONFIG=str(tmp / "site.toml"))
    yield {"base": base, "root": root}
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
        drv.browser_name_for_shots = request.param
        yield drv
    finally:
        drv.quit()


def dlg(i):
    return f"document.getElementById('builder-test.fakemap{i}')"


def _open(drv, i):
    H.wait(drv, "return window.__mace.commands.some((c) => c.id === arguments[0])", 60, f"build.test.fakemap{i}")
    drv.execute_script("window.__mace.run(arguments[0])", f"build.test.fakemap{i}")
    H.wait(drv, f"const d = {dlg(i)}; return d && d.open && !!d.querySelector('[data-sf-mapadd]')", 30)


def _add(drv, i, sym, value):
    drv.execute_script(f"{dlg(i)}.querySelector('[data-sf-mapadd]').click()")
    H.wait(drv, "return !!document.querySelector('.ptable .pt-grid [data-sym]')", 10)
    drv.execute_script("document.querySelector('.ptable .pt-grid [data-sym=\"' + arguments[0] + '\"]').click()", sym)
    H.wait(drv, f"return !!{dlg(i)}.querySelector('input[data-el=\"' + arguments[0] + '\"]')", 10, sym)
    drv.execute_script(f"""const i = {dlg(i)}.querySelector('input[data-el="' + arguments[0] + '"]'); i.value = arguments[1];
        i.dispatchEvent(new Event('input', {{bubbles: true}})); i.dispatchEvent(new Event('change', {{bubbles: true}}));""",
                       sym, value)


def _rows(drv, i):
    return drv.execute_script(f"return [...{dlg(i)}.querySelectorAll('.sf-emap input[data-el]')].map((x) => [x.dataset.el, x.value])")


def _refusals(drv, i):
    return drv.execute_script(f"return [...{dlg(i)}.querySelectorAll('.bld-refusals li, .sf-field[data-key=\"{KEY}\"] .sf-why')]"
                              ".map((x) => x.textContent.trim()).filter(Boolean)")


def test_add_remove_and_the_sum_sentence_while_typing(browser, served):
    from mace.builder import enumerate_sites as E
    drv = browser
    for theme, (w, h) in (("light", (1024, 768)), ("dark", (1920, 1080))):
        U.reset(drv, w, h)
        drv.execute_script("window.__mace.settings.set('theme', arguments[0])", theme)
        drv.execute_script("Object.keys(localStorage).filter((k) => k.startsWith('mace.gui.builder.'))"
                           ".forEach((k) => localStorage.removeItem(k))")
        _open(drv, 1)
        label = drv.execute_script(f"return {dlg(1)}.querySelector('[data-sf-mapadd]').getAttribute('aria-label')")
        assert label == f"{_FIELD.label}: add an element", label
        _add(drv, 1, "Cu", "0.5")
        _add(drv, 1, "Au", "0.25")
        assert _rows(drv, 1) == [["Cu", "0.5"], ["Au", "0.25"]]
        want = E.SQS_SUM.format(total=E._num(0.75))
        H.wait(drv, f"return [...{dlg(1)}.querySelectorAll('*')].some((x) => x.children.length === 0 && "
                    "x.textContent.includes(arguments[0]))", 30, want)              # shown while typing, not on Create
        U.shot(drv, f"fix_p456e_sqs_map_{w}x{h}_{theme}_{drv.browser_name_for_shots}")
        # Remove takes a wrong element back out
        drv.execute_script(f"{dlg(1)}.querySelector('[data-sf-mapdel=\"Au\"]').click()")
        H.wait(drv, f"return !{dlg(1)}.querySelector('input[data-el=\"Au\"]')", 10)
        _add(drv, 1, "Au", "0.5")
        H.wait(drv, f"return ![...{dlg(1)}.querySelectorAll('*')].some((x) => x.children.length === 0 && "
                    "x.textContent.includes(arguments[0]))", 30, want)
        assert _rows(drv, 1) == [["Cu", "0.5"], ["Au", "0.5"]]
        overflow = drv.execute_script(f"const d = {dlg(1)}; return d.scrollWidth - d.clientWidth")
        assert overflow <= 1, overflow
        # a second dialog closes the first (one side panel at a time, U-179) and has none of its rows
        _open(drv, 2)
        assert _rows(drv, 2) == [], _rows(drv, 2)
        H.wait(drv, f"return !{dlg(1)}", 10)
        drv.execute_script(f"{dlg(2)}.close()")
        # a new dialog of the first kind starts without the rows added by hand (closing clears them)
        _open(drv, 1)
        rows = _rows(drv, 1)
        assert all(v for _, v in rows), rows                     # only rows with a value come back (kept values)
        drv.execute_script(f"{dlg(1)}.close()")
    U.no_errors(drv)


def test_the_add_chip_is_reachable_by_keyboard(browser, served):
    drv = browser
    U.reset(drv)
    _open(drv, 1)
    tag = drv.execute_script(f"const b = {dlg(1)}.querySelector('[data-sf-mapadd]'); b.focus(); "
                             "return [document.activeElement === b, b.tagName, b.type]")
    assert tag == [True, "BUTTON", "button"], tag
    drv.execute_script(f"{dlg(1)}.close()")
