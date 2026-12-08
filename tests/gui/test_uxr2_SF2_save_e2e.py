"""Row 5 of UXR2-SF2b (U-015, U-036; G1-23, G1-37) and row 7 (U-036, the code pane's layout): the Save step.
(a) For every code the step names the target before anything is written: a CIF offers "Own folder: setup/<stem>/"
(the default) and "In place: beside <file>" (CRYSTAL's keeps "converts all N CIFs in <dir>" for a folder of CIFs
and posts ``inplace`` to setup/save; the code panes post ``layout`` ``own`` or ``beside`` to setup/code/write); a
run's follow-up says "Files go beside <parent>". (b) The file name row is "File" and its field at the row's width.
(c) The "Write decks now" box is gone: Write Input runs the command (``write_decks`` true), Save Settings JSON…
saves the settings file only; while a properties parent still runs Write Input is off with its reason. (d) No
"Saved ..." toast over the result card. Run in Firefox and Chromium (``MACE_GUI_BROWSER``)."""
import shutil

import pytest

import guiharness as H
import p4util as U
from test_setup_code_switch import CMD, code_pane, open_setup

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
pytest.importorskip("ase")

MGO = H.REPO_ROOT / "examples" / "gui" / "structures" / "MgO.cif"
F9_LIVE = "The run is still going; its wavefunction (.f9) is copied when the run ends."
# every setup/save and setup/code/write body the page posts
SPY = """if (!window.__sfSave) { window.__sfSave = []; const f = window.fetch;
  window.fetch = function (u, o) { try { const s = String(u && u.url || u);
    if ((s.includes('setup/save') || s.includes('setup/code/write')) && o && o.body) window.__sfSave.push([s.includes('setup/save') ? 'save' : 'code', JSON.parse(o.body)]); } catch (e) { /* not JSON */ }
    return f.apply(window, arguments); }; }
  window.__sfSave.length = 0;"""
LAYOUT = """return [...document.querySelectorAll(arguments[0] + ' .su-radio')].map((l) => [l.querySelector('input').value,
    l.querySelector('input').checked, l.innerText.replace(/\\s+/g, ' ').trim()])"""


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("sf2_save")
    site = tmp / "site.toml"
    site.write_text("")
    (tmp / "pseudo").mkdir()
    root = H.examples_copy(tmp)
    (root / "outputs" / "Si_sp.f9").write_text("wavefunction placeholder\n")
    (root / "one").mkdir()
    shutil.copyfile(MGO, root / "one" / "MgO.cif")
    (root / "two").mkdir()
    shutil.copyfile(MGO, root / "two" / "MgO.cif")
    shutil.copyfile(MGO, root / "two" / "MgO_b.cif")
    a = U.start_app(tmp, width=1280, height=800, root=root, MACE_SITE_CONFIG=str(site), MACE_QE_PSEUDO_ROOT=str(tmp / "pseudo"))
    try:
        for p in ("one/MgO.cif", "two/MgO.cif"):
            H.wait(a[0], "return !!window.MACE.fileByPath(arguments[0])", 30, p)
        yield a
    finally:
        U.stop_app(a)


def _crystal(drv, path):
    U.reset(drv, 1280, 800)
    open_setup(drv, path)
    drv.execute_script("""const s = document.querySelector('#su-code-name');
        if (s && s.value !== s.options[0].value) { s.value = s.options[0].value; s.dispatchEvent(new Event('change', {bubbles: true})); }""")
    H.wait(drv, "return !!document.querySelector('#inspector .su-foot')", 120)
    H.wait(drv, "const s = window.__mace.setup.state(); return !!s && !!s.result && !s.busy && !s.pendingRun", 120)
    drv.execute_script("window.__mace.run('calc.saveJson')")         # opens 3 Save (nothing written)
    H.wait(drv, "return !!document.querySelector('#su-name')", 30)


def test_crystal_s_save_step_names_the_target_and_has_no_box(app):
    drv, root = app[0], app[2]
    _crystal(drv, "one/MgO.cif")
    assert drv.execute_script(LAYOUT, "#inspector .su-layout") == [
        ["own", True, "Own folder: setup/MgO/ a copy of the CIF and its settings"], ["inplace", False, "In place: beside MgO.cif"]]
    got = drv.execute_script("""const i = document.getElementById('su-name'), l = document.querySelector('.su-saverow > label');
        const s = document.querySelector('#inspector [data-act=save]');
        return {width: i.getBoundingClientRect().width, label: l.textContent, box: !!document.getElementById('su-write'),
          save: s.querySelector('span').textContent, primary: s.classList.contains('primary')}""")
    assert got["width"] >= 200 and got["label"] == "File" and not got["box"], got
    assert got["save"] == "Save Settings JSON…" and not got["primary"], got
    # Save Settings JSON… writes the settings file only; Write Input writes the deck too, and no toast covers the card
    drv.execute_script(SPY)
    drv.execute_script("document.querySelector('#inspector [data-act=save]').click()")
    H.wait(drv, "const s = window.__mace.setup.state(); return !!s.saved && !s.busy", 180)
    assert drv.execute_script("return window.__sfSave.map((x) => [x[0], x[1].write_decks, x[1].layout])") == [["save", False, "own"]]
    drv.execute_script("const o = document.querySelector('#su-over'); if (!o.checked) o.click();")
    drv.execute_script("document.querySelector('#inspector [data-act=writeNow]').click()")
    H.wait(drv, "const s = window.__mace.setup.state(); return !!s.saved && (s.saved.written || []).some((w) => w.endsWith('.d12')) && !s.busy", 180)
    assert drv.execute_script("return window.__sfSave.map((x) => [x[0], x[1].write_decks])")[-1] == ["save", True]
    over = drv.execute_script("""const bs = [...document.querySelectorAll('#inspector .su-saved-acts button')].map((b) => b.getBoundingClientRect());
        const ts = [...document.querySelectorAll('#toasts > *')].map((t) => [t.textContent, t.getBoundingClientRect()]);
        return {buttons: bs.length, saved: ts.filter((t) => t[0].includes('Saved ')).length,
          over: ts.filter((t) => bs.some((b) => !(t[1].right <= b.left || t[1].left >= b.right || t[1].bottom <= b.top || t[1].top >= b.bottom))).map((t) => t[0])}""")
    assert over["buttons"] >= 1 and over["saved"] == 0 and over["over"] == [], over
    U.no_errors(drv)


def test_crystal_in_place_on_a_folder_of_two_cifs(app):
    drv = app[0]
    _crystal(drv, "two/MgO.cif")
    assert drv.execute_script(LAYOUT, "#inspector .su-layout")[1] == ["inplace", False, "In place: beside MgO.cif converts all 2 CIFs in two/"]
    drv.execute_script("document.querySelector('#inspector .su-layout input[value=inplace]').click()")
    drv.execute_script(SPY)
    drv.execute_script("const o = document.querySelector('#su-over'); if (!o.checked) o.click();")
    drv.execute_script("document.querySelector('#inspector [data-act=writeNow]').click()")
    H.wait(drv, "return window.__sfSave.length > 0", 60)
    assert drv.execute_script("return window.__sfSave.map((x) => [x[0], x[1].layout, x[1].write_decks])")[0] == ["save", "inplace", True]
    H.wait(drv, "const s = window.__mace.setup.state(); return !!s.saved && !s.busy", 300)
    U.no_errors(drv)


def test_a_follow_up_says_its_files_go_beside_its_parent_and_waits_for_a_live_run(app):
    drv = app[0]
    _crystal(drv, "outputs/Si_sp.out")
    assert drv.execute_script("return document.querySelector('#inspector .su-target').textContent.trim()") == "Files go beside Si_sp.out"
    assert not drv.execute_script("return !!document.querySelector('#inspector .su-layout')")
    # a properties parent still running (r.f9.live): Write Input is off with its reason
    drv.execute_script("document.querySelector(`#inspector .su-calc [data-calc='BAND']`).click()")
    H.wait(drv, "const s = window.__mace.setup.state(); return s.calc === 'BAND' && s.result && s.result.f9 && !s.busy && !s.pendingRun", 180)
    drv.execute_script("""const s = window.__mace.setup.state(); s.result.f9 = {...s.result.f9, live: true}; window.__mace.setup.refresh();""")
    got = H.wait(drv, """const w = document.querySelector('#inspector [data-act=writeNow]');
        return w && w.disabled && {title: w.title, line: (document.querySelector('#inspector .su-warnline') || {}).textContent || ''}""", 30)
    assert got["title"] == F9_LIVE and F9_LIVE in got["line"], got
    U.no_errors(drv)


@pytest.mark.parametrize("code", ["qe", "lammps"])
def test_a_code_pane_names_the_target_and_writes_into_its_own_folder(app, code):
    drv, root = app[0], app[2]
    U.reset(drv, 1280, 800)
    code_pane(drv, "one/MgO.cif", code=code, calc_type="SP")
    H.wait(drv, CMD, 120)
    assert drv.execute_script(LAYOUT, "#inspector .su-code-layout") == [
        ["own", True, "Own folder: setup/MgO/"], ["beside", False, "In place: beside MgO.cif"]]
    if code == "lammps":
        drv.execute_script(SPY)
        drv.execute_script("const o = document.querySelector('#inspector [data-cs=overwrite]'); if (!o.checked) o.click()")
        drv.execute_script("document.querySelector('#inspector [data-cs=write]').click()")
        status = H.wait(drv, "const s = document.getElementById('su-code-status'); return s && !s.textContent.startsWith('Running ') && s.textContent", 300)
        assert status.startswith("Wrote "), status
        assert drv.execute_script("return window.__sfSave.map((x) => [x[0], x[1].layout])") == [["code", "own"]]
        written = status[len("Wrote "):].split(" (kept ")[0].split(", ")
        assert written and all(w.startswith("setup/MgO/") and (root / w).is_file() for w in written), written
    U.no_errors(drv)
