"""QE's starting magnetization per CIF site in Calculation Setup, in a browser (Firefox; Chromium with
MACE_GUI_BROWSER=chromium): "both a and b" (Marcus Djokic, 2026-11-14), answering "(a) site labels in QE's moment
flags on CLI/GUI/MCP in 1.1.7; (b) a magnetic CIF (mcif) reader".

On ``tests/data/mcif/NiO_afm.cif`` (Ni1 on 3a, Ni2 on 3b, O1) the Starting magnetization table has the rows
"Ni1 (Ni)", "Ni2 (Ni)" and "O" (an element whose sites carry several labels gets one row per label, any other element
its element row); 0.6 and -0.6 typed there put one flag per pair in the command, Preview shows the input that command
writes (the 4-atom AFM cell, species Ni1 and Ni2), and Write Input writes those bytes. On diamond the rows are
today's: one row, "C".
"""
import os
import re
import shutil
import subprocess
import sys

import pytest

import guiharness as H
import p4util as U
from test_setup_code_switch import CMD, code_pane, form
from test_setup_renderer import settle

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
pytest.importorskip("ase")

NIO = H.REPO_ROOT / "tests" / "data" / "mcif" / "NiO_afm.cif"
MCIF = H.REPO_ROOT / "tests" / "data" / "mcif" / "NiO_afm_R-3m.mcif"
DIAMOND = H.REPO_ROOT / "examples" / "suite" / "2-dense-3d" / "diamond" / "OPT" / "diamond_opt.cif"
KEY = "qe.starting_magnetization"
# the preview's input, opened as a text document beside Setup (LIV D4: as CRYSTAL's preview)
PREVIEW = ("const d = window.__mace.doc(), b = document.getElementById('text-body'); "
           "return d && d.kind === 'text' && b && b.offsetParent !== null && b.textContent")
ROWS = """return [...document.querySelectorAll(`#inspector .sf-field[data-key="${arguments[0]}"] .sf-emap tr`)]
    .map((r) => [r.querySelector('input').dataset.el, r.querySelector('th').textContent])"""
HOLDERS = """return [...document.querySelectorAll(`#inspector .sf-field[data-key="${arguments[0]}"] .sf-emap input`)]
    .map((i) => i.placeholder)"""


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("qe_mag")
    site = tmp / "site.toml"
    site.write_text("")
    pseudo = tmp / "pseudo"
    pseudo.mkdir()
    a = U.start_app(tmp, width=1400, height=1000, MACE_SITE_CONFIG=str(site), MACE_QE_PSEUDO_ROOT=str(pseudo))
    for src in (NIO, DIAMOND, MCIF):
        shutil.copyfile(src, a[2] / src.name)
    try:
        for src in (NIO, DIAMOND, MCIF):
            H.wait(a[0], "return !!window.MACE.fileByPath(arguments[0])", 30, src.name)
        yield a + (site, pseudo)
    finally:
        U.stop_app(a)
        for d, _, names in os.walk(pseudo):        # the unpacked families are read-only (tests/conftest.py)
            os.chmod(d, 0o755)
            for n in names:
                os.chmod(os.path.join(d, n), 0o644)


def _advanced(drv):
    """Every section's Advanced switch on (test_ux_polish_e2e's walk), so the spin rows are drawn."""
    for _ in range(40):
        if not drv.execute_script("""const b = [...document.querySelectorAll('#inspector button[data-su-tier="advanced"]')]
            .find((x) => x.getAttribute('aria-checked') !== 'true' && x.offsetParent !== null); if (b) { b.click(); return true; }
            return false"""):
            break
    settle(drv)


def _rows(drv):
    _advanced(drv)
    return H.wait(drv, "const rs = (() => { " + ROWS + " })(); return rs.length ? rs : null", 60, KEY)


def _type_rows(drv, values):
    """Type ``values`` ({row key: text}) into the table and wait for the next form and command."""
    drv.execute_script("window.__suOld = window.__mace.setup.state().code.form")
    drv.execute_script("""const f = document.querySelector(`#inspector .sf-field[data-key="${arguments[0]}"]`);
        let last = null;
        for (const [k, v] of Object.entries(arguments[1])) { const i = f.querySelector(`input[data-el="${k}"]`); i.value = v; last = i; }
        last.dispatchEvent(new Event('input', {bubbles: true})); last.dispatchEvent(new Event('change', {bubbles: true}));""",
                       KEY, values)
    H.wait(drv, "const s = window.__mace.setup.state(); return s.code.form !== window.__suOld", 60)
    return form(drv)


def _cli(app, folder, argv):
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env.update(MACE_SITE_CONFIG=str(app[6]), MACE_QE_PSEUDO_ROOT=str(app[7]), MACE_NO_BANNER="1")
    return subprocess.run([sys.executable, str(H.REPO_ROOT / "mace_cli"), "--no-banner", *argv], cwd=str(folder),
                          capture_output=True, text=True, env=env, timeout=600)


def test_the_site_rows_write_the_afm_input(app, tmp_path):
    drv, root = app[0], app[2]
    U.reset(drv)
    code_pane(drv, NIO.name, calc_type="SP")
    assert _rows(drv) == [["Ni1", "Ni1 (Ni)"], ["Ni2", "Ni2 (Ni)"], ["O", "O"]]
    f = _type_rows(drv, {"Ni1": "0.6", "Ni2": "-0.6"})
    assert not f["refusals"], f["refusals"]
    argv = drv.execute_script(CMD)["argv"]
    assert [argv[i + 1] for i, a in enumerate(argv) if a == "--qe-starting-magnetization"] == ["Ni1=0.6", "Ni2=-0.6"]
    drv.execute_script("document.querySelector('#inspector [data-cs=preview]').click()")
    status = H.wait(drv, "const s = document.getElementById('su-code-status'); return s && !s.textContent.startsWith('Running ') && s.textContent", 300)
    assert status.startswith("Preview of "), status
    text = H.wait(drv, PREVIEW, 30)
    assert re.search(r"nat = 4\b", text) and "\n  Ni1 58.693400 " in text and "\n  Ni2 58.693400 " in text, text
    assert "starting_magnetization(1) = 0.6" in text and "starting_magnetization(2) = -0.6" in text, text
    # the command the pane prints, run by the CLI in a folder of its own: the same input
    twin = tmp_path / "twin"
    twin.mkdir()
    shutil.copyfile(root / NIO.name, twin / NIO.name)
    p = _cli(app, twin, argv)
    assert p.returncode == 0, p.stdout + p.stderr
    (cli_pwi,) = twin.glob("*.pwi")
    assert cli_pwi.read_text(encoding="utf-8") == text
    drv.execute_script("const o = document.querySelector('#inspector [data-cs=overwrite]'); if (!o.checked) o.click()")
    drv.execute_script("document.querySelector('#inspector [data-cs=write]').click()")
    status = H.wait(drv, "const s = document.getElementById('su-code-status'); return s && s.textContent.startsWith('Wrote ') && s.textContent", 300)
    inp = next(w for w in status[len("Wrote "):].split(" (kept ")[0].split(", ") if w.endswith(".pwi"))
    assert (root / inp).read_text(encoding="utf-8") == text
    U.no_errors(drv)


def test_diamond_keeps_its_element_row(app):
    drv = app[0]
    U.reset(drv)
    code_pane(drv, DIAMOND.name, calc_type="SP")
    assert _rows(drv) == [["C", "C"]]


def test_a_magnetic_cif_opens_with_its_moments_as_the_rows_defaults(app, tmp_path):
    """The .mcif opens as a structure (the 12 atoms of its hexagonal cell); the QE pane's rows show the file's moments
    where nothing is typed, and the untouched form writes what mace convert writes from the file (its moments)."""
    drv, root = app[0], app[2]
    U.reset(drv)
    code_pane(drv, MCIF.name, calc_type="SP")
    assert drv.execute_script("const d = window.__mace.doc(); return [d.kind, d.structure.numbers.length]") == \
        ["structure", 12]
    assert _rows(drv) == [["Ni1", "Ni1 (Ni)"], ["Ni2", "Ni2 (Ni)"], ["O", "O"]]
    assert drv.execute_script(HOLDERS, KEY) == ["From the structure: 1.9 μB", "From the structure: -1.9 μB", "Not set"]
    argv = drv.execute_script(CMD)["argv"]
    assert "--qe-starting-magnetization" not in argv, argv
    drv.execute_script("document.querySelector('#inspector [data-cs=preview]').click()")
    status = H.wait(drv, "const s = document.getElementById('su-code-status'); return s && !s.textContent.startsWith('Running ') && s.textContent", 300)
    assert status.startswith("Preview of "), status
    text = H.wait(drv, PREVIEW, 30)
    twin = tmp_path / "twin"
    twin.mkdir()
    shutil.copyfile(root / MCIF.name, twin / MCIF.name)
    p = _cli(app, twin, argv)
    assert p.returncode == 0, p.stdout + p.stderr
    (cli_pwi,) = twin.glob("*.pwi")
    assert cli_pwi.read_text(encoding="utf-8") == text
    assert "starting_magnetization(1) = 0.1055555556" in text and "starting_magnetization(2) = -0.1055555556" in text
    U.no_errors(drv)
