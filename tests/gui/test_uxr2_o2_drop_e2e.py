"""U-189 (UXR-G3b G3b-15), in Firefox and Chromium: a dropped Quantum ESPRESSO or LAMMPS file said "MACE can't open
.pwi files" while the welcome text listed those files beside the ones that can be dropped, and a dropped deck's tab
carried the chip "CIF". Now the toast says the file is not read yet and where it opens, the welcome text says the
same, and a dropped .d12 carries the chip the Explorer gives a .d12. Drops are synthetic DragEvents (as in
test_drop_paste_e2e.py)."""
import pytest

import guiharness as H

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")

QE = H.REPO_ROOT / "tests" / "data" / "qe" / "F04_diamond_relax"
LMP = H.REPO_ROOT / "examples" / "suite" / "lammps" / "1-porous" / "SOD" / "SP" / "SOD_ff_lmp_sp_UFF4MOF.lmp"
DROP = """const [name, text] = arguments; const dt = new DataTransfer(); dt.items.add(new File([text], name, {type: 'text/plain'}));
for (const t of ['dragenter', 'dragover', 'drop']) document.body.dispatchEvent(new DragEvent(t, {dataTransfer: dt, bubbles: true, cancelable: true}));"""
TOASTS = "return [...document.querySelectorAll('#toasts > *')].map((t) => t.textContent)"


@pytest.fixture(scope="module", params=["firefox", "chromium"])
def drv(request, tmp_path_factory):
    tmp = tmp_path_factory.mktemp("o2drop")
    root = H.examples_copy(tmp)
    proc, base, _ = H.start_server(root, tmp / "xdg", MACE_GUI_TEST_HOOKS="1")
    d = None
    try:
        d = H.browser(request.param, width=1280, height=800)
        d.set_script_timeout(120)
        H.load(d, base)
        yield d
    finally:
        if d is not None:
            d.quit()
        proc.terminate()
        proc.wait(timeout=15)


def test_the_welcome_text(drv):
    drv.execute_script("window.__mace.closeAll()")
    text = H.wait(drv, "const e = document.querySelector('.drop-hint'); return e && e.offsetParent && e.textContent.trim()", 10)
    assert text == "Drop a CIF, POSCAR, XYZ, d12 or out file here, or pick a file in the Explorer. Quantum ESPRESSO and LAMMPS files open from the Explorer.", text


@pytest.mark.parametrize("name,src", [("F04_diamond_relax.pwi", QE / "F04_diamond_relax.pwi"), ("F04_diamond_relax.pwo", QE / "F04_diamond_relax.pwo"),
                                      ("SOD_copy.lmp", LMP)])
def test_a_dropped_code_file_says_where_it_opens(drv, name, src):
    drv.execute_script("document.querySelectorAll('#toasts > *').forEach((t) => t.remove())")
    n = drv.execute_script("return window.__mace.docs().length")
    drv.execute_script(DROP, name, src.read_text())
    ext = name[name.rindex("."):]
    want = f"A dropped {ext} file is not read yet. Open it from the Explorer."
    H.wait(drv, "return [...document.querySelectorAll('#toasts > *')].some((t) => t.textContent.includes(arguments[0]))", 10, want)
    assert not [t for t in drv.execute_script(TOASTS) if "can't open" in t]
    assert drv.execute_script("return window.__mace.docs().length") == n


def test_a_dropped_deck_carries_the_d12_chip(drv):
    drv.execute_script(DROP, "Si_copy.d12", (H.EXAMPLES / "outputs" / "Si_sp.d12").read_text())
    H.wait(drv, "const d = window.__mace.doc(); return d && d.title === 'Si_copy.d12'", 30)
    tab = drv.execute_script("const k = document.querySelector('.doc-tab.active .kb'); return [k.textContent, k.className]")
    row = drv.execute_script("const k = document.querySelector('#file-list .file[data-path=\"outputs/Si_sp.d12\"] .kb'); return k && [k.textContent, k.className]")
    assert tab == ["d12", "kb d12"] and tab == row, (tab, row)
    assert not H.errors(drv), H.errors(drv)
