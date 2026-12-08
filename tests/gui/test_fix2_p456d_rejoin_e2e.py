"""RF456-R2-4 (20a) in Firefox and Chromium: GUI Setup on a CIF whose folder holds a folder file
``[setup] rejoin = "nearest"`` (``pair_far.cif`` in ``sub/``, the GUI serving the folder one up). QE Setup's row and
CRYSTAL Setup's row (a MOLECULE deck) both read the default line "nearest ... from the folder (setup.rejoin in
<that file>)", the line mace convert run in the CIF's folder follows (the decks are compared in
``test_fix2_p456d_rejoin_api.py``). Expected texts: the folder file's own path and value."""
import shutil

import pytest

import guiharness as H
import p4util as U
import submit_util as SU
from test_rejoin_setup_api import PAIR
from test_setup_code_switch import code_pane

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
pytest.importorskip("ase")

BROWSERS = ["firefox", "chromium"]
NAME = "sub/" + PAIR.name


@pytest.fixture(scope="module", params=BROWSERS)
def app(request, tmp_path_factory):
    tmp = tmp_path_factory.mktemp(f"rejoin_sub_{request.param}")
    pseudo = tmp / "pseudo"
    pseudo.mkdir()
    s = SU.Served(tmp, MACE_SITE_CONFIG="none", MACE_QE_PSEUDO_ROOT=str(pseudo))
    sub = s.root / "sub"
    sub.mkdir()
    shutil.copyfile(PAIR, sub / PAIR.name)
    (sub / "mace-folder.toml").write_text('[setup]\nrejoin = "nearest"\n')
    drv = None
    try:
        drv = H.firefox(1440, 900) if request.param == "firefox" else H.chromium(1440, 900)
        H.load(drv, s.base)
        H.wait(drv, "return !!window.MACE.fileByPath(arguments[0])", 30, NAME)
        yield drv, s, request.param
    finally:
        if drv is not None:
            drv.quit()
        s.stop()


def _where(srv):
    return "from the folder (setup.rejoin in %s)" % (srv.root / "sub" / "mace-folder.toml")


def test_qe_setup_s_row_names_the_folder_file(app):
    drv, srv, browser = app
    U.reset(drv)
    f = code_pane(drv, NAME, calc_type="SP")
    row = next(x for x in f["fields"] if x["key"] == "rejoin")
    assert row["default"]["line"] == "Default 2 - nearest · " + _where(srv), row["default"]
    css = '#inspector .sf-field[data-key="rejoin"]'
    text = H.wait(drv, f"const e = document.querySelector({css!r}); return e && e.offsetParent ? e.innerText : null", 60)
    assert row["default"]["line"] in text, text
    U.shot(drv, f"rejoin_folder_qe_setup_{browser}")


def test_crystal_setup_s_row_names_the_folder_file(app):
    from test_setup_e2e import open_setup, set_field, wait_ready
    drv, srv, browser = app
    U.reset(drv)
    drv.execute_script("""try { Object.keys(localStorage).filter((k) => k.startsWith('mace.gui.setup.')).forEach((k) => localStorage.removeItem(k)); } catch (e) {}""")
    open_setup(drv, NAME, keys=False)
    set_field(drv, "dimensionality", "MOLECULE")
    H.wait(drv, "const s = window.__mace.setup.state(); return s && s.result && !s.busy && "
                "s.result.form.some((f) => f.id === 'rejoin')", 180)
    wait_ready(drv)
    row = '#inspector .sf-field[data-key="rejoin"]'
    text = H.wait(drv, f"const e = document.querySelector({row!r}); return e && e.offsetParent ? e.innerText : null", 60)
    assert ("Default nearest · " + _where(srv)) in text.replace("\n", " "), text
    U.shot(drv, f"rejoin_folder_crystal_setup_{browser}")
    U.no_errors(drv)
