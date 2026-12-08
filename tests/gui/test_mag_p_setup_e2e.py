"""In Firefox and Chromium: Calculation Setup on an input without its run, and "Save Structure as Magnetic CIF…"
(MAG-SPEC §4.9 (b) and (c); rows 4 to 6).

NiO_afm.pwi as MACE writes it from the suite's antiferromagnetic NiO (its record beside it, no output): Setup opens on
it with the banner "from the input … (no run)", Quantum ESPRESSO as the code and the input's values "· from the
input"; Write Input writes the same bytes. The hand-written NiO input: the Note names what is not read. Saving the
input's structure as a magnetic CIF from Setup's button opens the new file with Setup on it, Custom filled with the
same rows, and the 3D view draws the same arrows (``scene.spins``) on the same atoms as on the input. The suite's
diamond input sets no starting spins: the File menu entry is grayed with that sentence. A finished run's pane is as
before (the parent's banner)."""
import shutil

import pytest

import guiharness as H
import test_uxr2_q_guard_e2e as G
from test_mag_e_setup_e2e import READY, ROW, _choose
from test_mag_k_arrows_e2e import open_doc, spins

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
pytest.importorskip("ase")

SUITE = H.REPO_ROOT / "examples" / "suite" / "qe" / "2-dense-3d"
HAND = H.REPO_ROOT / "tests" / "data" / "mag_golden" / "inputs" / "NiO_scf_hand.pwi"
DIAMOND = SUITE / "diamond" / "SP" / "diamond_dft_qe_sp_HSE06-D3_pdnc04.pwi"
NO_SPINS = "This input sets no starting spins."
CMD = "file.saveMagneticCif"


@pytest.fixture(scope="module", params=G.BROWSERS)
def app(request, tmp_path_factory):
    import sys
    sys.path.insert(0, str(H.REPO_ROOT / "tests"))
    from test_cli_code_qe import child_env, mace
    tmp = tmp_path_factory.mktemp(f"magp_setup_{request.param}")
    cli = tmp / "cli"                  # the CLI child's own HOME and site file (G.start makes tmp/home)
    cli.mkdir()
    env = child_env(cli)
    w = tmp / "w"
    w.mkdir()
    shutil.copy(SUITE / "NiO" / "SP" / "NiO_afm_R-3m.mcif", w / "NiO_afm.mcif")
    p = mace(env, "convert", "--code", "qe", "--batch", "--calc-type", "SP", "NiO_afm.mcif", cwd=w)
    assert p.returncode == 0, p.stderr
    a = G.start(tmp, request.param, width=1400, height=900)
    pwi = next(w.glob("*.pwi"))
    for suffix in (".pwi", ".mace.json", ".pseudo.sha256"):
        shutil.copy(pwi.with_suffix(suffix), a.root / pwi.with_suffix(suffix).name)
    shutil.copy(HAND, a.root / HAND.name)
    shutil.copy(DIAMOND, a.root / "diamond.pwi")
    a.pwi = pwi.name
    names = [a.pwi, HAND.name, "diamond.pwi"]
    a.drv.execute_async_script("const done = arguments[0]; window.MACE.loadFiles().then(() => done(1), () => done(0))")
    H.wait(a.drv, "return arguments[0].every((p) => !!window.MACE.fileByPath(p))", 30, names)
    try:
        yield a
    finally:
        G.stop(a)


#: another code's pane is ready when its form has come (setup/panel.js run() makes no CRYSTAL deck for it, so READY's
#: result never comes there; test_setup_code_switch.py waits on the same)
CODE_READY = "const s = window.__mace.setup.state(); return !!(s && s.code && s.code.form && !s.code.busy)"


def setup(drv, path, ready=CODE_READY):
    drv.execute_script("try { Object.keys(localStorage).filter((k) => k.startsWith('mace.gui.setup.')).forEach((k) => localStorage.removeItem(k)); } catch (e) {}")
    open_doc(drv, path)
    drv.execute_script("if (!document.querySelector('#inspector .setup')) window.__mace.run('calc.setup', {open: true})")
    H.wait(drv, "return !!document.querySelector('#inspector .setup')", 60)
    H.wait(drv, ready, 300)


def text(drv, sel):
    return drv.execute_script("const e = document.querySelector(arguments[0]); return e ? e.textContent : null", sel)


def test_setup_opens_on_an_input_mace_wrote_with_its_banner(app):
    drv = app.drv
    setup(drv, app.pwi)
    H.wait(drv, "return !!document.querySelector('#inspector .su-code-follow')", 60)
    banner = text(drv, "#inspector .su-code-follow")
    assert f"from the input {app.pwi} (no run)" in " ".join(banner.split()), banner
    pane = text(drv, "#inspector .setup")
    assert "Quantum ESPRESSO" in pane and "from the input" in pane and "has no finished run beside it" not in pane
    assert drv.execute_script("return !!document.querySelector('#inspector [data-mag-cif]')")


def test_a_hand_written_input_names_what_is_not_read(app):
    drv = app.drv
    setup(drv, HAND.name)
    H.wait(drv, "return !!document.querySelector('#inspector .su-code-input-note')", 60)
    notes = drv.execute_script("return [...document.querySelectorAll('#inspector .su-code-input-note')].map((e) => e.textContent)")
    assert any(n.startswith("Note: read from the input itself; not read: ") and "pseudopotential family" in n
               for n in notes), notes


def test_save_as_magnetic_cif_opens_setup_on_it_with_the_same_arrows(app):
    drv = app.drv
    setup(drv, app.pwi)
    H.wait(drv, "const sc = window.__mace.viewport.scene(); return sc.spins(sc.doc).length > 0", 60)
    before = sorted((a["atom"], a["sign"]) for a in spins(drv) if not a["image"])
    drv.execute_script("document.querySelector('#inspector [data-mag-cif]').click()")
    H.wait(drv, "return !!document.querySelector('dialog#save-mcif[open]')", 30)
    name = drv.execute_script("return document.querySelector('dialog#save-mcif input').value")
    assert name == app.pwi.rsplit(".", 1)[0] + ".mcif", name
    assert "The input's other settings are not saved in a magnetic CIF." in text(drv, "dialog#save-mcif")
    drv.execute_script("document.querySelector('dialog#save-mcif [data-v=save]').click()")
    H.wait(drv, "const ed = window.__maceEd && window.__maceEd.active(); return !!(ed && ed.path === arguments[0])", 60, name)
    H.wait(drv, READY, 300)                       # a magnetic CIF opens CRYSTAL's pane (its deck preview)
    assert (app.root / name).is_file()
    H.wait(drv, "const sc = window.__mace.viewport.scene(); return sc.spins(sc.doc).length > 0", 60)
    after = sorted((a["atom"], a["sign"]) for a in spins(drv) if not a["image"])
    assert after == before, (before, after)
    _choose(drv, "magnetic.order", "Custom")
    H.wait(drv, READY, 300)
    rows = drv.execute_script("""return [...document.querySelectorAll(arguments[0] + ' input[data-el]')]
      .map((i) => [i.dataset.el, i.value])""", ROW.format("magnetic.moments"))
    assert rows and {float(v) for _, v in rows if float(v)} and any(float(v) < 0 for _, v in rows), rows


#: the File menu's entry of the command ``arguments[0]`` as [aria-disabled, title], the menu opened as a pointer opens
#: it (menus.js opens a top menu on pointerdown, not on click) and closed again; null while the menu has no such entry
ITEM = """const top = [...document.querySelectorAll('.menu-top')].find((b) => b.textContent.trim() === 'File');
  const press = () => top.dispatchEvent(new PointerEvent('pointerdown', {button: 0, bubbles: true}));
  press();
  const e = document.querySelector('.menu-item[data-cmd-id="' + arguments[0] + '"]');
  const got = e ? [e.getAttribute('aria-disabled'), e.getAttribute('title') || ''] : null;
  press();
  return got;"""


def test_the_file_menu_entry_is_grayed_for_an_input_without_starting_spins(app):
    drv = app.drv
    assert "file.saveMagneticCif" in drv.execute_script("return window.__mace.menus().find((m) => m.label === 'File').items")
    open_doc(drv, "diamond.pwi")
    # the file's spins are asked when the menu first reads the entry: the menu is opened until the answer is in
    H.wait(drv, "const g = (() => { %s })(); return !!(g && g[0] === 'true' && g[1].includes(arguments[1]))" % ITEM, 30,
           CMD, NO_SPINS)
    open_doc(drv, app.pwi)
    H.wait(drv, "const g = (() => { %s })(); return !!(g && g[0] !== 'true')" % ITEM, 30, CMD)
