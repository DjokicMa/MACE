"""UXR2-e2a's grant (its hand-off, the Jobs tab and Run on This Node): when a Run on This Node ends, the page sends
"mace-jobs-changed" with no job ids and ``local: true``, the event the Jobs tab follows a submit by (Firefox, and
Chromium with MACE_GUI_BROWSER=chromium).

The real `mace run` through the real `mace gui`, with the stub CRYSTAL tree of the `mace run` suite (as UXR2-e1's
local-run file)."""
import pytest

import guiharness as H
import p4util as U
import test_uxr2_e1_local_run_e2e as E

pytestmark = [pytest.mark.gui, *E.pytestmark[1:]]


def test_a_local_run_tells_the_jobs_tab_when_it_ends(tmp_path):
    a = E._app(tmp_path, ["a"])
    try:
        drv = a[0]
        drv.execute_script("window.__n1jobs = []; document.addEventListener('mace-jobs-changed', (e) => window.__n1jobs.push(e.detail))")
        E._run_here(drv, ["decks/a.d12"])
        H.wait(drv, "return [...document.querySelectorAll('#toasts .toast2 .msg')].some((m) => /finished in/.test(m.textContent))", 180)
        H.wait(drv, "return window.__n1jobs.length > 0", 10)
        assert drv.execute_script("return window.__n1jobs") == [{"ids": [], "local": True}]
        assert not H.errors(drv), H.errors(drv)
    finally:
        U.stop_app(a)
