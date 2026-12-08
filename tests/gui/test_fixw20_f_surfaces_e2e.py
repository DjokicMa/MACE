"""FIX-W20 group F, the plot, file and database surfaces (REV-W20b findings 24, 25, 28, 45 and the UX-PAIR, UX-BLD1 and
UX-5 carries), through the real `mace gui` child process in Firefox:
- a band plot whose found DOS is refused draws the Band structure + DOS switch grayed with the refusal as its
  title; while the pair chip names the other half the title names the opened file alone;
- a band + DOS gallery pane draws its note (the pair refused, or no DOSS file beside it);
- the Database's Open Structure opens a Builder-saved material's file (it has no run);
- the Explorer hides a database's pre-1.1.6 backup and its Setup filter lists QE and LAMMPS inputs;
- the Inspector's structure chip reads the setup menus' "3D (bulk)" on a QE input, never "CRYSTAL";
- the welcome page names QE and LAMMPS files; Settings' active section stays on one line and the deck preview's
  help names CRYSTAL23.

The suite layout and the mismatched DOSS run are tests/test_ux_pair.py's (SOD's DOSS run under diamond's names)."""
import shutil
import sys
from pathlib import Path

import pytest

import guiharness as H
import p4util as U

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
pytest.importorskip("ase")

sys.path.insert(0, str(H.REPO_ROOT / "tests"))
import test_ux_pair as P  # noqa: E402

DATA = Path(__file__).resolve().parents[1] / "data"
MIS = "mis/BAND/diamond_band.BAND.DAT"
BAND = "diamond/BAND/diamond_band.BAND.DAT"
BACKUP = "materials_pre116_backup_20261107_120000.db"
# an element's text on one line: white-space nowrap and its box under two lines of its font
ONE_LINE = """const e = document.querySelector(arguments[0]), s = getComputedStyle(e);
  return [e.textContent, s.whiteSpace, e.getBoundingClientRect().height < 1.8 * parseFloat(s.fontSize)];"""


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("fixw20f-surf")
    root = H.examples_copy(tmp)
    P.suite_layout(root)
    P.mismatched_dos(P.suite_layout(root / "mis_", ("BAND", "DOSS")))
    (root / "mis_" / "diamond").rename(root / "mis")
    (root / "mis_").rmdir()
    P.suite_layout(root / "alone_", ("BAND",))
    (root / "alone_" / "diamond").rename(root / "alone")
    (root / "alone_").rmdir()
    shutil.copy(root / "materials.db", root / BACKUP)
    shutil.copytree(DATA / "qe" / "F03_diamond_pbe_scf", root / "qe")
    shutil.copytree(DATA / "lammps" / "h2-ph3-85", root / "ph3")
    # a material the Builder saved: its file beside its database, no calculation (builder/store.py's row)
    from mace.database.materials import MaterialDatabase
    (root / "built").mkdir()
    shutil.copy(root / "structures" / "NaCl.cif", root / "built" / "NaCl_built.cif")
    MaterialDatabase(str(root / "built" / "materials.db")).create_material(
        "NaCl_built", "Cl4Na4", 225, dimensionality="CRYSTAL", source_type="builder", source_file="NaCl_built.cif")
    proc, base, _ = H.start_server(root, tmp / "xdg", MACE_GUI_TEST_HOOKS="1", MACE_SITE_CONFIG=str(tmp / "site.toml"))
    drv = None
    try:
        drv = H.browser("firefox", width=1400, height=900)
        drv.set_script_timeout(240)
        H.load(drv, base)
        drv.execute_script("window.__mace.settings.set('reduceMotion', 'on');"
                           "Object.keys(localStorage).filter((k) => k.startsWith('mace.gui.plot.')).forEach((k) => localStorage.removeItem(k))")
        yield drv, root
    finally:
        if drv is not None:
            drv.quit()
        proc.terminate()
        proc.wait(timeout=15)


def open_plot(drv, path):
    drv.execute_script("window.__mace.closeAll()")
    drv.execute_async_script("const done = arguments[1]; window.__mace.open(arguments[0]).then(() => done())", path)
    H.wait(drv, "const v = window.__mace.plotView, s = v && v.state(); return s && s.drawn && v.el().dataset.drawn === arguments[0]", 60, path)
    H.wait(drv, "return !!document.querySelector('#po-autopair')", 30)


def test_a_refused_pair_grays_the_switch_and_a_drawn_pair_titles_the_opened_file(app):
    pytest.importorskip("plotly")
    drv, root = app
    open_plot(drv, MIS)
    sw = drv.execute_script("""const s = document.querySelector('#po-autopair'), row = s.closest('.po-pair');
        return [s.disabled, s.checked, s.title, row.classList.contains('refused'), row.querySelector('.su-switch > span').textContent,
          getComputedStyle(row.querySelector('.su-switch')).opacity]""")
    note = drv.execute_script("return document.querySelector('#plot-host .pv-pair-note').textContent")
    assert sw[0] is True and sw[1] is False and sw[3] is True and sw[4] == "Not drawn", sw
    assert sw[2] and sw[2] in note, (sw, note)                 # the refusal the note line shows
    assert float(sw[5]) < 1
    # the refused chip names the other half relative to the band file's folder, as pair_check and the CLI do
    chip = drv.execute_script("return document.querySelector('#plot-host .pv-chips .pv-chip.warn').textContent")
    assert chip == "../DOSS/diamond_doss.DOSS.DAT not drawn", chip
    open_plot(drv, BAND)
    assert drv.execute_script("return document.querySelector('#plot-host .pv-title').textContent") == "diamond_band.BAND.DAT"
    assert "with ../DOSS/diamond_doss.DOSS.DAT" in drv.execute_script("return document.querySelector('#plot-host .pv-chips').textContent")
    # the switch's label on one line
    lab = drv.execute_script(ONE_LINE, "#po-autopair-l")
    assert lab == ["Band structure + DOS", "nowrap", True], lab
    U.no_errors(drv)


def test_a_band_dos_gallery_pane_draws_its_note(app):
    pytest.importorskip("plotly")
    drv, root = app
    drv.execute_script("window.__mace.closeAll()")
    for folder, want in (("alone", "No DOSS file of this run beside it"), ("mis", "not the same system")):
        drv.execute_script("window.__mace.closeAll(); window.__mace.openGallery({source: {type: 'folder', folder: arguments[0]}, kind: 'bandos', label: arguments[0]})", folder)
        H.wait(drv, "const v = window.__mace.galleryView, s = v && v.state(); return s && s.items > 0 && s.drawn > 0 && s.loading === 0", 90)
        got = drv.execute_script("const n = document.querySelector('#gallery-host .gal-pane .gal-pane-note'); return n ? [n.textContent, n.title] : null")
        assert got and want in got[0] and got[1] == got[0], (folder, got)
    U.no_errors(drv)


def test_open_structure_opens_a_builder_saved_material(app):
    drv, root = app
    drv.execute_script("window.__mace.closeAll()")
    U.open_doc(drv, "built/materials.db", wait_atoms=False)
    H.wait(drv, "return document.querySelectorAll('#tab-db .dbv-tr[data-id]').length > 0", 30)
    drv.execute_script("document.querySelector('#tab-db .dbv-tr[data-id=NaCl_built]').click()")
    H.wait(drv, "return !!document.querySelector('#inspector .dbd [data-act=structure]')", 20)
    b = drv.execute_script("const b = document.querySelector('#inspector .dbd [data-act=structure]'); return [b.disabled, b.dataset.open, b.title]")
    assert b == [False, "built/NaCl_built.cif", "built/NaCl_built.cif"], b
    drv.execute_script("document.querySelector('#inspector .dbd [data-act=structure]').click()")
    H.wait(drv, "const d = window.__mace.activeDoc(); return d && d.kind === 'structure' && d.path === 'built/NaCl_built.cif'", 30)
    U.no_errors(drv)


def test_explorer_hides_the_backup_and_setup_lists_code_inputs(app):
    drv, root = app
    H.wait(drv, "return !!document.querySelector('#file-list .file[data-path=\"materials.db\"]')", 30)
    listed = drv.execute_script("return window.MACE.state.files.map((f) => f.path)")
    assert "materials.db" in listed and BACKUP not in listed
    drv.execute_script("window.MACE.state.filter = 'setup'; window.MACE.renderFiles()")
    try:
        st = drv.execute_script("return [...document.querySelectorAll('#file-list .file')].map((b) => b.dataset.path)")
        assert {"qe/F03_diamond_pbe_scf.pwi", "ph3/job.lmp"} <= set(st), st
        assert "qe/F03_diamond_pbe_scf.pwo" not in st, st
    finally:
        drv.execute_script("window.MACE.state.filter = 'all'; window.MACE.renderFiles()")
    U.no_errors(drv)


def test_the_structure_chip_reads_the_menus_dimensionality(app):
    drv, root = app
    drv.execute_script("window.__mace.closeAll()")
    U.open_doc(drv, "qe/F03_diamond_pbe_scf.pwi")
    H.wait(drv, "return !!document.querySelector('#s-badges #s-dim')", 20)
    chip = drv.execute_script("const c = document.querySelector('#s-badges #s-dim'); return [c.textContent, c.title]")
    assert chip == ["3D (bulk)", ""], chip
    badges = drv.execute_script("return [...document.querySelectorAll('#s-badges .badge')].map((b) => b.textContent)")
    assert "CRYSTAL" not in badges, badges
    U.no_errors(drv)


def test_welcome_and_settings_texts(app):
    drv, root = app
    drv.execute_script("window.__mace.closeAll()")
    H.wait(drv, "return !!document.querySelector('#tab-welcome .drop-hint')", 20)
    drop = drv.execute_script("return document.querySelector('#tab-welcome .drop-hint').textContent")
    assert "Quantum ESPRESSO" in drop and "LAMMPS" in drop, drop
    schema = (H.REPO_ROOT / "mace" / "gui" / "static" / "js" / "lazy" / "settings_schema.js").read_text(encoding="utf-8")
    line = next(x for x in schema.splitlines() if '"setupAutoPreview"' in x)
    assert "CRYSTAL23" in line, line
    drv.execute_script("window.__mace.run('file.settings')")
    H.wait(drv, "return !!document.querySelector('.set-nav-item[data-sec=cluster]')", 20)
    drv.execute_script("document.querySelector('.set-nav-item[data-sec=cluster]').click()")
    H.wait(drv, "return document.querySelector('.set-nav-item[data-sec=cluster]').classList.contains('active')", 10)
    lines = drv.execute_script(ONE_LINE, ".set-nav-item[data-sec=cluster] > span")
    assert lines == ["Cluster and scheduler", "nowrap", True], lines
    drv.execute_script("document.querySelector('.settings-dlg [data-close], .settings-dlg .dlg-close') && document.querySelector('.settings-dlg [data-close], .settings-dlg .dlg-close').click()")
    U.no_errors(drv)
