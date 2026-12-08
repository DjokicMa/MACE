"""F456-207 in the browser (Firefox, and Chromium under ``MACE_GUI_BROWSER=chromium``): GUI Setup opened on a Quantum
ESPRESSO run, Code CRYSTAL23 (the default code after another code's run: ``mace next --code crystal``), writes the deck
``mace next`` writes for the same answers, byte for byte: SP with nothing set, and FREQ, refused until its hand-off row
(FREQ geometry) is answered "direct", as ``mace next`` refuses it without ``--freq-geometry direct``.

Run: the suite's Quantum ESPRESSO SP of diamond (pw.x, HSE06-D3, examples/suite/qe/2-dense-3d/diamond/SP) with its run
record. Expected decks and the refusal: ``mace_cli next`` on a copy of the same folder, read at test time."""
import os
import shutil
import subprocess
import sys

import pytest

import guiharness as H

pytestmark = pytest.mark.gui
pytest.importorskip("ase", reason="the QE run's structure is read with ASE")

QE_SP = H.REPO_ROOT / "examples" / "suite" / "qe" / "2-dense-3d" / "diamond" / "SP"
PWO = "diamond_dft_qe_sp_HSE06-D3_pdnc04.pwo"
RUN = "qe/" + PWO
PANE = "#inspector .su-next-pane"
STATUS = ("const s = document.getElementById('su-code-status'); return s && s.textContent && "
          "!s.textContent.startsWith('Running ') && s.textContent")


def _copy(dst):
    dst.mkdir(parents=True)
    for f in QE_SP.iterdir():
        shutil.copyfile(f, dst / f.name)
    return dst


def _cli(cwd, *argv):
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "COLORTERM", "TERM")}
    env.update(MACE_NO_BANNER="1", MACE_SITE_CONFIG="none")
    return subprocess.run([sys.executable, str(H.REPO_ROOT / "mace_cli"), "--no-banner", "next", *argv], cwd=str(cwd),
                          env=env, capture_output=True, text=True, timeout=300)


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    pytest.importorskip("selenium.webdriver")
    import p4util as U
    tmp = tmp_path_factory.mktemp("next_deck_e2e")
    a = U.start_app(tmp, width=1400, height=1000, MACE_SITE_CONFIG="none")
    root = a[2]
    try:
        _copy(root / "qe")
        H.wait(a[0], "return !!window.MACE.fileByPath(arguments[0])", 60, RUN)
        yield a, tmp
    finally:
        U.stop_app(a)


def _open(drv):
    drv.execute_script("try { Object.keys(localStorage).filter((k) => k.startsWith('mace.gui.setup.'))"
                       ".forEach((k) => localStorage.removeItem(k)); } catch (e) {}")
    drv.execute_script("window.__mace.run('explorer.setup', {path: arguments[0]})", RUN)
    H.wait(drv, "const s = document.querySelector('#su-code-name'); return !!s && s.options.length > 1", 120)
    drv.execute_script("const s = document.querySelector('#su-code-name'); s.value = 'crystal';"
                       "s.dispatchEvent(new Event('change', {bubbles: true}))")
    H.wait(drv, f"return !!document.querySelector('{PANE} [data-cs-calc]')", 60)


def _ready(drv):
    """The command of the answers on screen has come back: the launch row is on, or off with a reason."""
    return H.wait(drv, f"""const w = document.querySelector('{PANE} #su-code-why'), b = document.querySelector('[data-nx=write]');
        const c = document.querySelector('{PANE} .su-code-cmd');
        if (!b || !c) return null; if (w) return {{why: w.textContent, cmd: c.textContent, off: b.disabled}};
        const s = document.getElementById('su-code-status'); return s && s.textContent.includes('matches') ? {{why: '', cmd: c.textContent, off: b.disabled}} : null""", 120)


def _write(drv):
    drv.execute_script("document.querySelector('[data-nx=write]').click()")
    return H.wait(drv, STATUS, 300)


def test_crystal_after_a_qe_run_writes_mace_next_s_deck(app, tmp_path):
    import p4util as U
    (drv, base, root, *_), tmp = app
    U.reset(drv, 1400, 1000)
    _open(drv)
    drv.execute_script(f"document.querySelector('{PANE} [data-cs-calc=\"SP\"]').click()")
    H.wait(drv, f"const c = document.querySelector('{PANE} .su-code-cmd'); return c && c.textContent.includes('--calc-type SP')", 120)
    got = _ready(drv)
    assert not got["why"] and not got["off"], got
    assert got["cmd"] == f"mace next --code crystal --calc-type SP --batch {RUN}", got
    status = _write(drv)
    assert status.startswith("Wrote "), status
    cli = _copy(tmp_path / "sp")
    p = _cli(cli, PWO, "--code", "crystal", "--calc-type", "SP", "--batch")
    assert p.returncode == 0, p.stdout + p.stderr
    assert (root / "qe" / "diamond_sp.d12").read_bytes() == (cli / "diamond_sp.d12").read_bytes()
    assert (root / "qe" / "diamond_sp.handoff" / "handoff.json").read_bytes() == \
        (cli / "diamond_sp.handoff" / "handoff.json").read_bytes()


def test_freq_is_refused_until_its_geometry_row_says_direct(app, tmp_path):
    import p4util as U
    (drv, base, root, *_), tmp = app
    U.reset(drv, 1400, 1000)
    _open(drv)
    drv.execute_script(f"document.querySelector('{PANE} [data-cs-calc=\"FREQ\"]').click()")
    H.wait(drv, "return !!document.querySelector('#su-next-freq_geometry')", 120)
    got = _ready(drv)
    p = _cli(root, RUN, "--code", "crystal", "--calc-type", "FREQ", "--batch")
    assert p.returncode == 2, p.stdout + p.stderr
    assert got["off"] and got["why"] == p.stderr.strip().splitlines()[-1], got
    line = drv.execute_script("return document.querySelector('.su-next-row[data-key=freq_geometry] .su-code-meta').textContent")
    assert line == "Default 1 - reoptimize · MACE", line
    drv.execute_script("const s = document.querySelector('#su-next-freq_geometry'); s.value = 'direct';"
                       "s.dispatchEvent(new Event('change', {bubbles: true}))")
    H.wait(drv, f"const c = document.querySelector('{PANE} .su-code-cmd'); return c && c.textContent.includes('--freq-geometry direct')", 120)
    got = _ready(drv)
    assert not got["why"] and got["cmd"] == f"mace next --code crystal --calc-type FREQ --batch --freq-geometry direct {RUN}", got
    status = _write(drv)
    assert status.startswith("Wrote "), status
    cli = _copy(tmp_path / "freq")
    p = _cli(cli, PWO, "--code", "crystal", "--calc-type", "FREQ", "--batch", "--freq-geometry", "direct")
    assert p.returncode == 0, p.stdout + p.stderr
    assert (root / "qe" / "diamond_freq.d12").read_bytes() == (cli / "diamond_freq.d12").read_bytes()
