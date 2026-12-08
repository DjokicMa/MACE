"""Setup's "Own folder" names the folder it will write (C2N-209), in headless Firefox and Chromium at 1280x800:
``setup/NiO/`` holds ``A/NiO.cif``'s files, so for a different ``B/NiO.cif`` the choice reads ``setup/NiO_B/``, and
after Save the card says why. For ``A/NiO.cif`` itself it reads ``setup/NiO/`` as before. Every file Save writes
there carries the folder's name (``NiO_B.cif``, ``NiO_B_options.json``), and the card's ``mace submit`` names the
deck its printed command writes; a name typed in File is written as typed."""
import os
import shlex
import shutil
import subprocess
import sys

import pytest

import guiharness as H
import p4util as U
from test_setup_code_switch import code_pane, open_setup

pytestmark = [pytest.mark.gui, H.needs_ase]
pytest.importorskip("selenium.webdriver")
LAYOUT = """return [...document.querySelectorAll('#inspector .su-layout .su-radio')].map((l) => [l.querySelector('input').value,
    l.innerText.replace(/\\s+/g, ' ').trim()])"""


@pytest.fixture(params=["firefox", "chromium"])
def app(request, tmp_path, monkeypatch):
    monkeypatch.setenv("MACE_GUI_BROWSER", request.param)
    root = tmp_path / "root"
    for sub, src in (("A", "NaCl.cif"), ("B", "LiF.cif")):
        (root / sub).mkdir(parents=True)
        shutil.copy2(H.EXAMPLES / "structures" / src, root / sub / "NiO.cif")
    pseudo = tmp_path / "pseudo"
    pseudo.mkdir()
    a = U.start_app(tmp_path, width=1280, height=800, root=root, MACE_SITE_CONFIG="none", MACE_QE_PSEUDO_ROOT=str(pseudo))
    try:
        for p in ("A/NiO.cif", "B/NiO.cif"):
            H.wait(a[0], "return !!window.MACE.fileByPath(arguments[0])", 30, p)
        yield a
    finally:
        U.stop_app(a)
        for d, _, names in os.walk(pseudo):        # the unpacked families are read-only (tests/conftest.py)
            os.chmod(d, 0o755)
            for n in names:
                os.chmod(os.path.join(d, n), 0o644)


def _save_step(drv, path):
    U.reset(drv, 1280, 800)
    open_setup(drv, path)
    H.wait(drv, "const s = window.__mace.setup.state(); return !!s && !!s.result && !s.busy && !s.pendingRun", 180)
    drv.execute_script("window.__mace.run('calc.saveJson')")
    H.wait(drv, "return !!document.querySelector('#su-name')", 30)


def test_the_own_folder_names_the_folder_it_will_write(app):
    drv, root = app[0], app[2]
    _save_step(drv, "A/NiO.cif")
    assert drv.execute_script(LAYOUT)[0] == ["own", "Own folder: setup/NiO/ a copy of the CIF and its settings"]
    drv.execute_script("document.querySelector('#inspector [data-act=save]').click()")
    H.wait(drv, "const s = window.__mace.setup.state(); return !!s.saved && !s.busy", 180)
    assert (root / "setup" / "NiO" / "NiO.cif").is_file()
    _save_step(drv, "B/NiO.cif")
    assert drv.execute_script(LAYOUT)[0] == ["own", "Own folder: setup/NiO_B/ a copy of the CIF and its settings"]
    drv.execute_script("document.querySelector('#inspector [data-act=save]').click()")
    H.wait(drv, "const s = window.__mace.setup.state(); return !!s.saved && !s.busy", 180)
    line = H.wait(drv, "const e = document.querySelector('#inspector [data-part=own-line]'); return e && e.innerText", 30)
    assert line == "setup/NiO/ was written from A/NiO.cif; B/NiO.cif is written as setup/NiO_B/"
    assert (root / "setup" / "NiO_B" / "NiO_B.cif").read_bytes() == (root / "B" / "NiO.cif").read_bytes()


def test_another_code_s_own_folder_names_the_folder_it_will_write(app):
    """Quantum ESPRESSO's 3 Save (the code pane) for B/NiO.cif while setup/NiO/ holds A/NiO.cif's files."""
    drv, base = app[0], app[1]
    st, _, r = U.post(base, "api/setup/run", {"source": {"path": "A/NiO.cif"}, "calc_type": "OPT", "wait": 300})
    assert st == 200, r
    st, _, s = U.post(base, "api/setup/save", {"source": {"path": "A/NiO.cif"}, "calc_type": "OPT",
                                               "json_text": r["json_text"], "layout": "own"})
    assert st == 200, s
    U.reset(drv, 1280, 800)
    code_pane(drv, "B/NiO.cif", code="qe")
    label = H.wait(drv, "const l = document.querySelector('#inspector .su-code-layout .su-radio'); "
                        "return l && /NiO_B/.test(l.innerText) && l.innerText.replace(/\\s+/g, ' ').trim()", 120)
    assert label == "Own folder: setup/NiO_B/"


THEN = """const e = [...document.querySelectorAll('#inspector .su-saved-b .muted.small')]
    .find((x) => x.innerText.startsWith('then:')); return e && e.querySelector('code').innerText"""


def _a_first(base):
    """setup/NiO/ written from A/NiO.cif through the route, as Setup's Save writes it."""
    st, _, r = U.post(base, "api/setup/run", {"source": {"path": "A/NiO.cif"}, "calc_type": "OPT", "wait": 300})
    assert st == 200, r
    st, _, s = U.post(base, "api/setup/save", {"source": {"path": "A/NiO.cif"}, "calc_type": "OPT",
                                               "json_text": r["json_text"], "layout": "own"})
    assert st == 200, s


def _save_b(drv):
    _save_step(drv, "B/NiO.cif")
    name = drv.execute_script("return document.querySelector('#su-name').value")
    drv.execute_script("document.querySelector('#inspector [data-act=save]').click()")
    H.wait(drv, "const s = window.__mace.setup.state(); return !!s.saved && !s.busy", 180)
    return name


def test_every_file_of_the_second_structure_takes_its_folder_s_name(app):
    drv, base, root = app[0], app[1], app[2]
    _a_first(base)
    assert _save_b(drv) == "NiO_B_options.json"
    folder = root / "setup" / "NiO_B"
    assert sorted(p.name for p in folder.iterdir() if not p.name.startswith(".")) == ["NiO_B.cif",
                                                                                     "NiO_B_options.json"]
    then = H.wait(drv, THEN, 30)
    cmd = drv.execute_script("return document.querySelector('#su-cmd').innerText")
    # the printed command, run once: the deck it writes is the one the card names
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "MACE_HOME")}
    (root.parent / "home").mkdir(exist_ok=True)
    env.update(MACE_SITE_CONFIG="none", HOME=str(root.parent / "home"), MACE_NO_BANNER="1")
    argv = shlex.split(cmd)
    assert argv[0] == "mace", cmd
    p = subprocess.run([sys.executable, str(H.MACE_CLI), "--no-banner", *argv[1:]], cwd=str(root), env=env,
                       stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=600)
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    decks = sorted(p.name for p in folder.glob("*.d12"))
    assert len(decks) == 1 and then == "mace submit " + decks[0], (then, decks)


def test_a_file_name_typed_for_the_second_structure_is_written_as_typed(app):
    drv, base, root = app[0], app[1], app[2]
    _a_first(base)
    _save_step(drv, "B/NiO.cif")
    drv.execute_script("const n = document.querySelector('#su-name'); n.value = 'mine_options.json'; "
                       "n.dispatchEvent(new Event('input', {bubbles: true}))")
    drv.execute_script("document.querySelector('#inspector [data-act=save]').click()")
    H.wait(drv, "const s = window.__mace.setup.state(); return !!s.saved && !s.busy", 180)
    folder = root / "setup" / "NiO_B"
    assert sorted(p.name for p in folder.iterdir() if not p.name.startswith(".")) == ["NiO_B.cif", "mine_options.json"]
