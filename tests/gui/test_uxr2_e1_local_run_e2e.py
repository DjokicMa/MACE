"""UXR2-e1, U-039: after Run on This Node, one Problems entry per run and one notice (Firefox, and Chromium with
MACE_GUI_BROWSER=chromium).

The real `mace run` through the real `mace gui`, with the stub CRYSTAL tree of the `mace run` suite
(tests/test_mace_run_cli.py: a stub Pcrystal that writes what CRYSTAL would, and fails on request for one job).
The expected class of a failed run is what the code's own reader gives for its output (``classify``), in the words
of ``mace.recovery.failure_text.sentence``; nothing is copied from the dialog.
"""
import re
import sys
from pathlib import Path

import pytest

import guiharness as H
import p4util as U

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import test_mace_run_cli as MR  # noqa: E402
from test_local_run_stop import _box  # noqa: E402

pytestmark = [pytest.mark.gui,
              pytest.mark.skipif(MR._module_in_login_shell(),
                                 reason="a login shell here has `module`: the job script would load the real CRYSTAL")]


def _app(tmp_path, names, fail=""):
    pytest.importorskip("selenium.webdriver")
    env, _ebroot = _box(tmp_path)
    env.update(STUB_SLEEP="", STUB_IGNORE_TERM="", STUB_FAIL_JOB=fail, MACE_VERSION_PROBE="0")
    root = tmp_path / "proj"
    (root / "decks").mkdir(parents=True)
    for n in names:
        (root / "decks" / f"{n}.d12").write_text(MR.DECK)
    return U.start_app(tmp_path, root=root, **env)


def _run_here(drv, paths):
    drv.execute_script("document.getElementById('submit-dialog')?.remove()")
    drv.execute_script("window.__mace.run('calc.runHere', {paths: arguments[0]})", paths)
    H.wait(drv, "const d = document.querySelector('#submit-dialog[open]'); return d && d.querySelector('[data-part=command]')"
                " && !d.querySelector('[data-part=previewing]') && !d.querySelector('[data-act=submit]').disabled", 120)
    drv.execute_script("document.querySelector('#submit-dialog [data-act=submit]').click()")
    H.wait(drv, "return !document.querySelector('#submit-dialog[open]')", 60)


def _toasts(drv):
    return drv.execute_script("""return [...document.querySelectorAll('#toasts .toast2')].map((t) => ({
        kind: [...t.classList].find((c) => c !== 'toast2'), text: t.querySelector('.msg').textContent,
        buttons: [...t.querySelectorAll('.acts button:not(.toast-close)')].map((b) => b.textContent)}))""")


def _problems(drv):
    drv.execute_script("document.querySelector('.bottom-tab[data-bottom=problems]').click()")
    H.wait(drv, "return document.querySelector('.bottom-pane.problems').classList.contains('active')", 10)
    return drv.execute_script("""return [...document.querySelectorAll('.bottom-pane.problems li.problem')]
        .filter((li) => li.querySelector('.p-src').textContent === 'Run on This Node')
        .map((li) => ({severity: [...li.classList].find((c) => c.startsWith('s-')), message: li.querySelector('.p-msg').textContent,
                       button: li.querySelector('button') ? li.querySelector('button').textContent : null}))""")


def _expected_failure(out):
    from mace import codes
    from mace.recovery import failure_text
    status, error_type = codes.get().classify(out)
    assert status != "completed", status
    # an output that names no cause: "the cause is not known"
    return failure_text.sentence(error_type or "unknown_error")


def test_one_finished_run_says_where_its_output_is(tmp_path):
    a = _app(tmp_path, ["a"])
    try:
        drv = a[0]
        _run_here(drv, ["decks/a.d12"])
        H.wait(drv, "return [...document.querySelectorAll('#toasts .toast2 .msg')].some((m) => /finished in/.test(m.textContent))", 180)
        t = [x for x in _toasts(drv) if "finished in" in x["text"]]
        # base: "Run on This Node finished", with no button (and "Running 1 deck on this node: follow it in Tasks")
        assert len(t) == 1 and re.fullmatch(r"decks/a\.d12 finished in \d+\.\d s", t[0]["text"]), _toasts(drv)
        assert t[0]["kind"] == "success" and t[0]["buttons"] == ["Open Output", "Reveal in Explorer"], t
        assert not any("follow it in Tasks" in x["text"] for x in _toasts(drv)), _toasts(drv)
        p = _problems(drv)
        assert len(p) == 1 and p[0]["severity"] == "s-info" and p[0]["message"] == t[0]["text"], p
        assert p[0]["button"] == "Open Output"
        # Reveal in Explorer: the output's row
        drv.execute_script("[...document.querySelectorAll('#toasts .toast2 .acts button')].find((b) => b.textContent === 'Reveal in Explorer').click()")
        H.wait(drv, "return document.activeElement && document.activeElement.dataset && document.activeElement.dataset.path === 'decks/a.out'", 30)
        # the Problems entry's Open Output: the output as a document
        drv.execute_script("[...document.querySelectorAll('.bottom-pane.problems li.problem button')].find((b) => b.textContent === 'Open Output').click()")
        H.wait(drv, "const d = window.__mace.doc(); return !!d && (d.path === 'decks/a.out' || d.srcPath === 'decks/a.out')", 60)
        U.no_errors(drv)
    finally:
        U.stop_app(a)


def test_a_failed_run_is_an_error_that_opens_its_output(tmp_path):
    a = _app(tmp_path, ["a", "b"], fail="b")
    try:
        drv, root = a[0], a[2]
        _run_here(drv, ["decks/a.d12", "decks/b.d12"])
        H.wait(drv, "return [...document.querySelectorAll('#toasts .toast2.error .msg')].some((m) => /failed/.test(m.textContent))", 240)
        why = _expected_failure(root / "decks" / "b.out")
        t = [x for x in _toasts(drv) if x["kind"] == "error"]
        # base: "mace run exited with 1; see the task's log" (a warning) with "Open Tasks"
        assert len(t) == 1 and t[0]["text"] == "1 of 2 decks failed (decks/b.d12)", _toasts(drv)
        assert t[0]["buttons"] == ["Open Output", "Reveal in Explorer"], t
        p = _problems(drv)
        msgs = sorted(x["message"] for x in p)
        assert len(p) == 2 and re.fullmatch(r"decks/a\.d12 finished in \d+\.\d s", msgs[0]), p
        assert msgs[1] == f"decks/b.d12 failed: {why}", p
        assert {x["severity"] for x in p} == {"s-info", "s-error"} and all(x["button"] == "Open Output" for x in p), p
        # the notice's Open Output: the failed run's output
        drv.execute_script("[...document.querySelectorAll('#toasts .toast2.error .acts button')].find((b) => b.textContent === 'Open Output').click()")
        H.wait(drv, "const d = window.__mace.doc(); return !!d && (d.path === 'decks/b.out' || d.srcPath === 'decks/b.out')", 60)
        U.no_errors(drv)
    finally:
        U.stop_app(a)
