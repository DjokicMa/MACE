"""UXR2-SF3c row 6 in the browser (Firefox, and Chromium under ``MACE_GUI_BROWSER=chromium``): GUI Setup opened on a
Quantum ESPRESSO or LAMMPS run, Code CRYSTAL23 (``mace next --code crystal``), shows CRYSTAL's form of the questions
``mace next`` asks (the Method section with Functional, Dispersion and Basis set; no Dimensionality row) under the
hand-off rows, and Functional set to PBE0 writes the deck the CLI writes with the same answers typed into it.

Runs: the suite's Quantum ESPRESSO SP and LAMMPS SP of diamond. Expected decks: ``mace_cli next`` on a copy of the
same folder with the pane's answers piped, read at test time."""
import os
import shutil
import subprocess
import sys

import pytest

import guiharness as H

pytestmark = pytest.mark.gui
pytest.importorskip("ase", reason="the parent run's structure is read with ASE")
pytest.importorskip("spglib", reason="the CRYSTAL deck writer checks symmetry with spglib")

SUITE = H.REPO_ROOT / "examples" / "suite"
RUNS = {"qe": ("qe/2-dense-3d/diamond/SP", "diamond_dft_qe_sp_HSE06-D3_pdnc04.pwo"),
        "lammps": ("lammps/2-dense-3d/diamond/SP", "diamond_ff_lmp_sp_UFF4MOF.log")}
PANE = "#inspector .su-next-pane"
FORM = PANE + " .su-next-form"
STATUS = ("const s = document.getElementById('su-code-status'); return s && s.textContent && "
          "!s.textContent.startsWith('Running ') && s.textContent")


def _copy(dst, code):
    dst.mkdir(parents=True)
    for f in (SUITE / RUNS[code][0]).iterdir():
        shutil.copyfile(f, dst / f.name)
    return dst


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    pytest.importorskip("selenium.webdriver")
    import p4util as U
    tmp = tmp_path_factory.mktemp("sf3c_next_e2e")
    root = tmp / "root"                        # the two runs only (a whole examples copy is listed late on a busy node)
    for code in RUNS:
        _copy(root / code, code)
    a = U.start_app(tmp, width=1400, height=1000, root=root, MACE_SITE_CONFIG="none")
    try:
        for code in RUNS:
            H.wait(a[0], "return !!window.MACE.fileByPath(arguments[0])", 60, f"{code}/{RUNS[code][1]}")
        # each run's code read from its files (the listing's details), so Setup opens it as that code's run
        a[0].execute_script("try { sessionStorage.removeItem('mace.gui.details'); } catch (e) {}"
                            "window.MACE.state.detailsAsked = false; window.MACE.loadFiles()")
        for code in RUNS:
            H.wait(a[0], "const d = window.MACE.state.details; return !!(d && d[arguments[0]] && d[arguments[0]].code)",
                   120, f"{code}/{RUNS[code][1]}")
        yield a
    finally:
        U.stop_app(a)


@pytest.mark.parametrize("code", sorted(RUNS))
def test_crystal_after_another_code_s_run_shows_its_form_and_writes_the_typed_deck(app, code, tmp_path):
    import p4util as U
    drv, root = app[0], app[2]
    run = f"{code}/{RUNS[code][1]}"
    U.reset(drv, 1400, 1000)
    drv.execute_script("try { Object.keys(localStorage).filter((k) => k.startsWith('mace.gui.setup.'))"
                       ".forEach((k) => localStorage.removeItem(k)); } catch (e) {}")
    drv.execute_script("window.__mace.run('explorer.setup', {path: arguments[0]})", run)
    H.wait(drv, "const s = document.querySelector('#su-code-name'); return !!s && s.options.length > 1", 120)
    drv.execute_script("const s = document.querySelector('#su-code-name'); s.value = 'crystal';"
                       "s.dispatchEvent(new Event('change', {bubbles: true}))")
    H.wait(drv, f"return !!document.querySelector('{PANE} [data-cs-calc=\"SP\"]')", 60)
    drv.execute_script(f"document.querySelector('{PANE} [data-cs-calc=\"SP\"]').click()")
    H.wait(drv, f"return !!document.querySelector('{FORM} .sf-field[data-key=\"functional\"] select')", 180)
    keys = drv.execute_script(f"return [...document.querySelectorAll('{FORM} .sf-field[data-key]')].map((x) => x.dataset.key)")
    assert {"functional", "dispersion", "basis_set"} <= set(keys), keys
    assert "dimensionality" not in keys and not drv.execute_script(
        f"return !!document.querySelector('{PANE} [data-key=\"dimensionality\"]')")
    # the list's entries are numbered as the CLI lists them ("<n> - PBE0"); its option values are positions
    assert drv.execute_script(f"const s = document.querySelector('{FORM} .sf-field[data-key=\"functional\"] select');"
                              "const o = [...s.options].find((x) => /(^|- )PBE0$/.test(x.textContent.trim()));"
                              "if (!o) return false; s.value = o.value; s.dispatchEvent(new Event('change', {bubbles: true}));"
                              "return true"), "PBE0 is in the Functional list"
    H.wait(drv, f"""const r = document.querySelector('{FORM} .sf-field[data-key="functional"]'), c = document.querySelector('{PANE} .su-code-cmd');
        const s = document.getElementById('su-code-status');
        return !!r && r.textContent.includes('· yours') && !!c && !c.textContent.includes('--batch') && !!s && s.textContent.includes('matches')""", 180)
    piped = drv.execute_script("const s = window.__mace.setup.state(); return s && s.next && s.next.form && s.next.form.piped")
    assert piped, "the pane's answers as typed"
    drv.execute_script("document.querySelector('[data-nx=write]').click()")
    status = H.wait(drv, STATUS, 300)
    assert status.startswith("Wrote "), status
    cli = _copy(tmp_path / "cli", code)
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "COLORTERM", "TERM")}
    env.update(MACE_NO_BANNER="1", MACE_SITE_CONFIG="none")
    p = subprocess.run([sys.executable, str(H.REPO_ROOT / "mace_cli"), "--no-banner", "next", RUNS[code][1], "--code",
                        "crystal", "--calc-type", "SP"], cwd=str(cli), env=env, capture_output=True, text=True,
                       timeout=300, input="\n".join(piped) + "\n")
    assert p.returncode == 0, p.stdout + p.stderr
    want = (cli / "diamond_sp.d12").read_text()
    assert "PBE0-D3" in want.splitlines()
    assert (root / code / "diamond_sp.d12").read_text() == want
