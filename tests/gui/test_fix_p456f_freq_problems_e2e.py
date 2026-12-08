"""R456-F-11 (FIX-P456f part f3; REVIEW-P456-F.md:42-46), in a browser (Firefox; Chromium with
MACE_GUI_BROWSER=chromium), on the real server: a FREQ output opened as its modes document (the default route,
``files.openFreqAs = modes``) feeds the Problems panel as the structure route does, so the mode-count warning
(``modes_missing``, PB-SYM-c1/c2) reaches the screen with its Show Modes action.

The outputs are real CRYSTAL23 runs: ammonia (4 atoms, point group 29) whose list holds 7 zero modes and 5
vibrations where a molecule has 6 and 6 (``tests/data/lowdim_groups/freq/README.md``: "the A1 mode near 1411.6 is
missing"), and the polyethylene chain of ``freq_chains`` (6 atoms, 3 zero modes where a chain has 4). The expected
rows are the structure route's own (the same output opened with ``files.openFreqAs = structure``) and the README's
counts."""
import shutil
from pathlib import Path

import pytest

import guiharness as H
import p4util as U

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
pytest.importorskip("ase")

DATA = Path(__file__).resolve().parents[1] / "data" / "lowdim_groups"
FILES = {"freq/ammonia.out": DATA / "freq" / "ammonia29_central_image.out.txt",
         "chains/polyethylene.out": DATA / "freq_chains" / "polyethylene_C_freq_nd2.out.txt"}
ROWS = """const src = 'Output: ' + arguments[0].split('/').pop();
  return window.__mace.problems().filter((p) => p.source === src).map((p) => [p.severity, p.code || '', p.message, p.action])"""


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("f3_freq_problems")
    root = tmp / "root"
    for rel, src in FILES.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, root / rel)
    a = U.start_app(tmp, root=root)
    try:
        for rel in FILES:
            H.wait(a[0], "return !!window.MACE.fileByPath(arguments[0])", 30, rel)
        yield a
    finally:
        U.stop_app(a)


def _open(drv, rel, route):
    drv.execute_script("window.__mace.closeAll(); window.__mace.settings.set('files.openFreqAs', arguments[0])", route)
    drv.execute_async_script("const done = arguments[1]; window.__mace.open(arguments[0]).then(() => done(), () => done())", rel)
    kind = "freq" if route == "modes" else "structure"
    H.wait(drv, "const d = window.__mace.activeDoc(); return !!d && d.kind === arguments[0]", 60, kind)
    # the row arrives with the output's problems (out/problems); what is there after the wait is read
    H._poll(lambda: any(r[1] == "modes_missing" for r in drv.execute_script(ROWS, rel)), 30)
    return drv.execute_script(ROWS, rel)


@pytest.mark.parametrize("rel", list(FILES))
def test_a_freq_output_opened_as_its_modes_shows_the_mode_count_warning(app, rel):
    drv = app[0]
    try:
        modes = _open(drv, rel, "modes")
        structure = _open(drv, rel, "structure")
    finally:
        drv.execute_script("window.__mace.settings.set('files.openFreqAs', 'modes'); window.__mace.closeAll()")
    assert modes == structure, (modes, structure)
    row = [r for r in modes if r[1] == "modes_missing"]
    assert len(row) == 1 and row[0][0] == "warning" and row[0][3] == "Show Modes", modes
    if rel.startswith("freq/"):
        assert "5 vibrations for 4 atoms" in row[0][2] and "6 and 6" in row[0][2], row      # the README's counts
    else:
        assert "for 6 atoms" in row[0][2] and "a chain has 4" in row[0][2], row
    U.no_errors(drv)


def test_show_modes_on_the_row_goes_to_the_modes_document(app):
    drv = app[0]
    rel = "freq/ammonia.out"
    _open(drv, rel, "modes")
    other = "chains/polyethylene.out"          # another document in front: Show Modes brings the ammonia's back
    drv.execute_async_script("const done = arguments[1]; window.__mace.open(arguments[0]).then(() => done(), () => done())", other)
    H.wait(drv, "const d = window.__mace.activeDoc(); return !!d && d.path === arguments[0]", 60, other)
    drv.execute_script("document.querySelector('.bottom-tab[data-bottom=problems]').click()")
    H.wait(drv, "return [...document.querySelectorAll('.bottom-pane.problems [data-problem]')].some((b) => b.textContent.trim() === 'Show Modes')", 30)
    clicked = drv.execute_script("""const name = arguments[0].split('/').pop();
      const b = [...document.querySelectorAll('.bottom-pane.problems li')].filter((li) => li.textContent.includes(name))
        .map((li) => li.querySelector('[data-problem]')).find((x) => x && x.textContent.trim() === 'Show Modes');
      if (b) b.click(); return !!b""", rel)
    assert clicked
    H.wait(drv, "const d = window.__mace.activeDoc(); return !!d && d.kind === 'freq' && d.path === arguments[0]", 30, rel)
    U.no_errors(drv)
    drv.execute_script("window.__mace.closeAll()")
