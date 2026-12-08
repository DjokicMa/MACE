"""F456-112: Compare's Plots tab when the database is busy for the first round of db/x/plot answers (503 {busy},
what the server answers while the database is written): the page's own fetch answers the first four (two
calculations x band, dos) so, then the server answers as usual. The plots are drawn (compare.js retries a busy
read as the table does); before, the tab said "None of these calculations has a band structure or DOS" for
good, the red Chromium met once in 31 runs of test_fix_p3d_db_e2e.py."""
import json

import guiharness as H
import test_fix_p3d_db_e2e as D
from test_fix_p3d_db_e2e import browser, page, served  # noqa: F401
import test_fix_p3d_rows as F

BUSY_ONCE = ("const f0 = window.fetch; let n = 0; window.__busyAnswers = 0;"
             "window.fetch = (...a) => (String(a[0]).includes('db/x/plot') && n++ < 4)"
             " ? (window.__busyAnswers++, Promise.resolve(new Response(JSON.stringify({error: 'busy', busy: true, reason: 'busy'}),"
             " {status: 503, headers: {'Content-Type': 'application/json'}}))) : f0(...a)")


def test_compare_plots_after_one_busy_answer(page, served):
    drv = page
    ldb = served["lic"] / "materials.db"
    band, hbn = F.calc_by_type(ldb, "diamond", "BAND"), F.calc_by_type(ldb, "hBN", "BAND")
    D._open(drv, "L/materials.db")
    D._compare(drv, [band, hbn])
    drv.execute_script(BUSY_ONCE)
    drv.execute_script("document.querySelector('#tab-db .dbcmp [data-tab=Plots]').click()")
    try:
        H.wait(drv, "const f = document.querySelector('#tab-db .dbcmp-fig'); return f && Number(f.dataset.traces || 0) > 0",
               60)
    except AssertionError:
        raise AssertionError("Compare drew no plot: " + str(drv.execute_script(
            "const f = document.querySelector('#tab-db .dbcmp-fig'); return f ? [f.isConnected, f.dataset.traces, "
            "f.innerText.slice(0, 300), document.querySelector('#tab-db .dbcmp-body').getAttribute('aria-label'), "
            "!!window.Plotly, window.__busyAnswers] : 'no figure'")))
