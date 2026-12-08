"""CRYSTAL Setup's Starting spins row (ATOMSPIN), in a browser (Firefox; Chromium with MACE_GUI_BROWSER=chromium):
"q5 yes" (Marcus Djokic, 2026-11-14), confirming that "CRYSTAL Setup and `mace convert` read per-site spins, write
the moment-allowed symmetry and ATOMSPIN, one HPCC CRYSTAL NiO AFM run".

The row is one row of the Charged system group. Once the Setup run's result is in (its ``site_labels``), it holds one
select per site as Quantum ESPRESSO's starting magnetization rows do ("Ni1 (Ni)", "Ni2 (Ni)", "O" on
``tests/data/mcif/NiO_afm.cif``; "C" on diamond); 1 and -1 there put ``--atomspin Ni1=1 --atomspin Ni2=-1`` on the
printed command, and the deck the pane shows is the one that command writes (R-3m with ATOMSPIN). An ``.mcif`` opens in
cif2d12 from its own path, its rows say the file's spins where nothing is set, and its deck carries them.
"""
import shutil

import pytest

import guiharness as H
import p4util as U

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
pytest.importorskip("ase")

DATA = H.REPO_ROOT / "tests" / "data" / "mcif"
NIO = DATA / "NiO_afm.cif"
MCIF = DATA / "NiO_afm_R-3m.mcif"
DIAMOND = H.REPO_ROOT / "examples" / "suite" / "2-dense-3d" / "diamond" / "OPT" / "diamond_opt.cif"
READY = """const m = window.__mace.setup; const s = m && m.state(); return !!(s && s.result && !s.busy && !s.pendingRun)"""
SEC = '#inspector .sf-sec[data-sec="charged"]'
ROWS = """return [...document.querySelectorAll('#inspector [data-charge-row="atomspin"] select[data-site]')]
    .map((s) => [s.dataset.site, s.closest('tr').querySelector('th').textContent, s.options[0].textContent])"""


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("crystal_mag")
    site = tmp / "site.toml"
    site.write_text("")
    a = U.start_app(tmp, width=1400, height=1000, MACE_SITE_CONFIG=str(site))
    for src in (NIO, MCIF, DIAMOND):
        shutil.copyfile(src, a[2] / src.name)
    try:
        for src in (NIO, MCIF, DIAMOND):
            H.wait(a[0], "return !!window.MACE.fileByPath(arguments[0])", 30, src.name)
        yield a + (site,)
    finally:
        U.stop_app(a)


def _setup(drv, path):
    drv.execute_script("""try { Object.keys(localStorage).filter((k) => k.startsWith('mace.gui.setup.')).forEach((k) => localStorage.removeItem(k)); } catch (e) {}""")
    U.open_doc(drv, path)
    drv.execute_script("if (!document.querySelector('#inspector .setup')) window.__mace.run('calc.setup', {open: true})")
    H.wait(drv, "return !!document.querySelector('#inspector .setup')", 60)
    H.wait(drv, READY, 300)
    if "su-folded" in drv.find_element("css selector", SEC).get_attribute("class"):
        drv.execute_script(f"document.querySelector('{SEC} .su-fold').click()")
    return H.wait(drv, "const r = (() => { " + ROWS + " })(); return r.length ? r : null", 60)


def _pick(drv, site, value):
    drv.execute_script("""const s = document.querySelector(`#inspector select[data-site="${arguments[0]}"]`); s.value = arguments[1];
        s.dispatchEvent(new Event('change', {bubbles: true}))""", site, value)


def test_the_starting_spins_row_writes_the_afm_deck(app):
    drv = app[0]
    U.reset(drv)
    rows = _setup(drv, NIO.name)
    assert rows == [["Ni1", "Ni1 (Ni)", "Not set"], ["Ni2", "Ni2 (Ni)", "Not set"], ["O", "O", "Not set"]]
    row = drv.execute_script("""const r = document.querySelector('#inspector [data-charge-row="atomspin"]');
        return [r.querySelector('label').textContent, r.querySelector('.cf-switch').textContent, r.querySelector('.su-h').textContent]""")
    assert row == ["Starting spins", "--atomspin",
                   "Per-site starting spin (1 alpha, -1 beta, 0) by CIF site label (a follow-up: the deck's atom "
                   "number) or element · CRYSTAL: ATOMSPIN"]
    _pick(drv, "Ni1", "1")
    H.wait(drv, READY[:-1] + " && s.flags.atomspin && s.flags.atomspin.Ni1 === 1)", 300)
    _pick(drv, "Ni2", "-1")
    H.wait(drv, READY[:-1] + " && s.flags.atomspin && s.flags.atomspin.Ni2 === -1 && /--atomspin Ni2=-1/.test(s.result.command || ''))", 300)
    st = drv.execute_script("const s = window.__mace.setup.state(); return {cmd: s.result.command, deck: s.result.deck || ''}")
    assert "--atomspin Ni1=1 --atomspin Ni2=-1" in st["cmd"], st["cmd"]
    lines = st["deck"].splitlines()
    assert lines[3] == "166" and lines[lines.index("ATOMSPIN") + 1:lines.index("ATOMSPIN") + 3] == ["2", "1 1 2 -1"]
    U.no_errors(drv)


def test_a_magnetic_cif_opens_in_cif2d12_with_its_spins(app):
    drv = app[0]
    U.reset(drv)
    rows = _setup(drv, MCIF.name)
    assert drv.execute_script("return window.__mace.setup.state().mode") == "cif2d12"
    assert rows == [["Ni1", "Ni1 (Ni)", "Not set: +1 from the structure"],
                    ["Ni2", "Ni2 (Ni)", "Not set: -1 from the structure"], ["O", "O", "Not set: 0 from the structure"]]
    st = drv.execute_script("const s = window.__mace.setup.state(); return {cmd: s.result.command, deck: s.result.deck || ''}")
    assert "--atomspin" not in st["cmd"], st["cmd"]
    lines = st["deck"].splitlines()
    assert lines[3] == "166" and lines[lines.index("ATOMSPIN") + 1:lines.index("ATOMSPIN") + 3] == ["2", "1 1 2 -1"]
    U.no_errors(drv)


def test_diamond_has_one_row(app):
    drv = app[0]
    U.reset(drv)
    assert _setup(drv, DIAMOND.name) == [["C", "C", "Not set"]]
