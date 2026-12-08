"""Calculation Setup on NiO, which ``mace convert`` asks Magnetic order about, in a browser (Firefox; Chromium with
MACE_GUI_BROWSER=chromium): the deck comes without an error; a question Setup does not know (the same question
worded anew in the CLI) ends the run at once with the question named in the Setup line and in the Tasks row."""
import shutil

import pytest

import guiharness as H
import p4util as U

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
pytest.importorskip("ase")

from test_uxr2_fix7_magnetic_api import NIO, REWORDED, _reworded  # noqa: E402

DONE = """const m = window.__mace.setup; const s = m && m.state();
    return s && !s.busy && !s.pendingRun && (s.result || s.error) ? {error: s.error || null, deck: (s.result && s.result.deck) || ''} : null"""


def _app(tmp, **env):
    a = U.start_app(tmp, width=1400, height=1000, **env)
    shutil.copyfile(NIO, a[2] / NIO.name)
    H.wait(a[0], "return !!window.MACE.fileByPath(arguments[0])", 30, NIO.name)
    return a


def _setup(drv, wait):
    drv.execute_script("""try { Object.keys(localStorage).filter((k) => k.startsWith('mace.gui.setup.')).forEach((k) => localStorage.removeItem(k)); } catch (e) {}""")
    U.open_doc(drv, NIO.name)
    drv.execute_script("if (!document.querySelector('#inspector .setup')) window.__mace.run('calc.setup', {open: true})")
    H.wait(drv, "return !!document.querySelector('#inspector .setup')", 60)
    return H.wait(drv, DONE, wait)


def test_nio_setup_shows_its_deck_without_an_error(tmp_path):
    a = _app(tmp_path)
    try:
        drv = a[0]
        U.reset(drv)
        got = _setup(drv, 300)
        assert got["error"] is None, got
        lines = got["deck"].splitlines()
        assert "SPIN" in lines and "ATOMSPIN" not in lines, got["deck"][:2000]
        U.no_errors(drv)
    finally:
        U.stop_app(a)


def test_a_question_setup_does_not_know_is_named_in_setup_and_tasks(tmp_path):
    a = _app(tmp_path, MACE_GUI_TEST_CLI_PYTHONPATH=str(_reworded(tmp_path)))
    try:
        drv = a[0]
        U.reset(drv)
        got = _setup(drv, 60)
        named = repr(REWORDED.strip())
        assert got["error"] and named in got["error"], got
        line = drv.execute_script("""const b = [...document.querySelectorAll('#inspector .bad')].map((e) => e.textContent);
            return b.join(' | ')""")
        assert named in line, line
        drv.execute_script("window.__mace.run('view.tasks')")
        row = H.wait(drv, """const r = [...document.querySelectorAll('.bottom-pane.tasks .task-row')].find((r) =>
            r.querySelector('.task-title').textContent.includes('NiO_afm.cif'));
            return r ? {chip: r.querySelector('.task-chip').textContent, log: r.querySelector('.task-log').textContent} : null""", 30)
        assert row["chip"] == "Failed" and named in row["log"], row
    finally:
        U.stop_app(a)
