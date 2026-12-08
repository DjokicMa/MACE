"""The Magnetic orderings card's "Continue With…" for a material run in two codes, in a browser (Firefox, and
Chromium with MACE_GUI_BROWSER=chromium): the dialog asks for the code first (a "Code" list naming CRYSTAL and
Quantum ESPRESSO, reached by the keyboard from the Sequence field), says why, ticks nothing and keeps Copy off until
one is chosen; the chosen code's table is then offered (its caption the set's legend, its lowest ticked, its
near-degenerate ones listed as for one code), and the copy writes what ``mace database --action orderings --select
lowest --code`` writes; choosing another code offers that code's table instead, never both. On the example suite's
four magnetic studies (CrI3 in CRYSTAL and in Quantum ESPRESSO), built as tests/test_mag_h_rows.py builds them.
"""
import sys
from pathlib import Path

import pytest

import guiharness as H
import p4util as U

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
TESTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TESTS))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_uxr2_h1_explorer_e2e import _open  # noqa: E402
import test_mag_h_rows as R  # noqa: E402

REAL = "real/materials.db"


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    pytest.importorskip("ase")
    pytest.importorskip("spglib")
    tmp = tmp_path_factory.mktemp("orderings_code_e2e")
    root = tmp / "root"
    root.mkdir()
    R.build(R._copy_studies(root / "real"), tmp)
    a = U.start_app(tmp, width=1280, height=800, root=root)
    try:
        yield a
    finally:
        U.stop_app(a)


def _rows(root, mid):
    from mace.gui import db as gdb
    from mace.properties import rows
    return gdb.read(root / REAL, lambda conn: rows.orderings(conn, mid))


def _dialog(drv, mid):
    drv.execute_script("window.__mace.dbView.openMaterial(arguments[0])", mid)
    H.wait(drv, "const t = document.querySelector('#tab-db .dbm-title'); return t && t.textContent === arguments[0] && "
                "!!document.querySelector('#tab-db .dbm-ord [data-act=ordcont]')", 30, mid)
    drv.execute_script("document.querySelector('#tab-db .dbm-ord [data-act=ordcont]').click()")
    H.wait(drv, "const d = document.getElementById('dbm-ord-continue'); return d && d.open", 10)


def _state(drv):
    return drv.execute_script("""const d = document.getElementById('dbm-ord-continue'), s = d.querySelector('[data-f=code]');
      return {options: s ? [...s.options].map((o) => o.textContent) : null, value: s ? s.value : null,
        label: s && s.getAttribute('aria-label'), copy: d.querySelector('[data-act=ordcopy]').disabled,
        legend: (d.querySelector('.dbm-ord-set legend') || {}).textContent || null,
        picks: [...d.querySelectorAll('.dbm-ord-pick')].filter((l) => !l.hidden).map((l) => [l.querySelector('input').dataset.ord, l.querySelector('input').checked]),
        why: (d.querySelector('.dbm-ord-codes') || {}).textContent || null,
        lines: [...d.querySelectorAll('.dbm-ord-left')].map((p) => p.textContent)}""")


def _choose(drv, code):
    from selenium.webdriver.support.ui import Select
    Select(drv.find_element("css selector", "#dbm-ord-continue [data-f=code]")).select_by_value(code)


def test_the_code_comes_first_and_nothing_is_ticked_until_then(app):
    drv = app[0]
    _open(drv, REAL)
    _dialog(drv, "CrI3")
    got = _state(drv)
    U.shot(drv, "orderings_code_dialog_none")
    assert got["options"] == ["Choose a code…", "CRYSTAL", "Quantum ESPRESSO"] and got["value"] == "", got
    assert got["label"] == "Code" and got["copy"] is True and got["picks"] == [] and got["legend"] is None, got
    assert got["why"] == ("CrI3 was run in 2 codes; their energies are never ranked together. Choose the code whose "
                          "table to go on with."), got
    # the keyboard reaches the list from the Sequence field
    drv.execute_script("document.querySelector('#dbm-ord-continue [data-f=seq]').focus()")
    from selenium.webdriver.common.keys import Keys
    drv.switch_to.active_element.send_keys(Keys.TAB)
    assert drv.execute_script("return document.activeElement.getAttribute('aria-label')") == "Code"
    drv.execute_script("document.getElementById('dbm-ord-continue').close()")
    U.no_errors(drv)


def test_each_code_offers_its_own_table_alone(app):
    drv, root = app[0], app[2]
    _open(drv, REAL)
    _dialog(drv, "CrI3")
    o = _rows(root, "CrI3")
    for code in ("crystal", "qe", "crystal"):
        _choose(drv, code)
        g = next(x for x in o["groups"] if x["code"] == code)
        got = _state(drv)
        assert got["legend"] == g["caption"] and got["copy"] is False, got
        assert got["picks"] and got["picks"][0] == [g["rows"][0]["ordering"], True], got
        assert set(p[0] for p in got["picks"]) <= {r["ordering"] for r in g["rows"]}, got
        assert f"CrI3: ranked within {g['caption']}; the runs of other codes are not ranked against " \
               "it" in got["lines"], got
    U.shot(drv, "orderings_code_dialog_crystal")
    _choose(drv, "")
    got = _state(drv)
    assert got["picks"] == [] and got["copy"] is True and got["legend"] is None, got
    drv.execute_script("document.getElementById('dbm-ord-continue').close()")
    U.no_errors(drv)


def test_copy_with_the_chosen_code_writes_what_the_command_writes(app):
    import filecmp
    import subprocess
    drv, root = app[0], app[2]
    tmp = root.parent
    _open(drv, REAL)
    _dialog(drv, "CrI3")
    _choose(drv, "crystal")
    drv.execute_script("""const d = document.getElementById('dbm-ord-continue');
      d.querySelector('[data-f=dest]').value = 'real/code-dialog'; d.querySelector('[data-act=ordcopy]').click()""")
    H.wait(drv, "return /Selected 1 ordering of 1 material/.test(document.querySelector('#dbm-ord-continue .dbm-ord-res').textContent)", 30)
    U.shot(drv, "orderings_code_dialog_copied")
    cli = subprocess.run([sys.executable, str(R.MACE_CLI), "--no-banner", "database", "--action", "orderings",
                          "--material-id", "CrI3", "--db-path", str(root / REAL), "--select", "lowest", "--code",
                          "crystal", "--copy-to", str(root / "real" / "code-cli")], cwd=str(tmp), env=R._env(tmp),
                         capture_output=True, text=True, timeout=600)
    assert cli.returncode == 0, cli.stderr
    a, b = root / "real" / "code-dialog", root / "real" / "code-cli"
    tree = lambda p: sorted(x.relative_to(p).as_posix() for x in p.rglob("*") if x.is_file())      # noqa: E731
    assert tree(a) == tree(b) == ["CrI3.mcif", "README.txt", "magnetic_ordering.json"]
    assert filecmp.cmp(a / "CrI3.mcif", b / "CrI3.mcif", shallow=False)
    assert drv.execute_script("return !document.querySelector('#dbm-ord-continue .dbm-ord-next').hidden")
    drv.execute_script("document.getElementById('dbm-ord-continue').close()")
    U.no_errors(drv)
