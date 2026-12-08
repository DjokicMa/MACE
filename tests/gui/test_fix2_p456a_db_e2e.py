"""The Database explorer in Firefox and Chromium (FIX2-P456a), on the served folder of ``test_fix_p3d_db_e2e`` (the
example suite built through mace_cli; L: a tagged diamond BAND row):

- Compare's Plots tab (m7, ``js/docs/db/compare.js:48``): a 503 ``{busy}`` answer of ``db/x/plot`` (a job recording
  its result, ``mace.gui.dbwriters``; the Materials view retries it, ``table.js`` ``untilFree``) was taken as "no data"
  and the figure said "None of these calculations has a band structure or DOS"; it is asked again and, when it stays
  busy, said. The busy answers are the server's own form (``{"busy": true, "reason": "busy"}``, status 503) given to the
  page's fetch for the first asks;
- F456-196: a nonstationary FREQ run's ZPE and Gibbs on the Material page carry ``status.NONSTATIONARY_NOTE`` (the
  hand-off record ``mace next --freq-geometry direct`` writes, beside the run its ZPE and Gibbs are of);
- the Material page's timeline draws a bar for every calculation it lists (F2-EXPL-LAYOUT: the XFAC run had no lane).
"""
import json

import pytest

import guiharness as H
import p4util as U
from test_fix_p3d_db_e2e import _compare, _material, _open, browser, page, served  # noqa: F401  (fixtures)

pytestmark = pytest.mark.gui

#: Compare's Plots tab drawn while the page's fetch answers the first ``arguments[0]`` asks of db/x/plot with the
#: server's busy answer (in one script, as test_fix_p456f_api_body_e2e stubs fetch; restored at its end); answers
#: [traces, the figure's text, the busy answers given] once the figure shows traces or a sentence (or after 90 s)
PLOTS = """const [busy, done] = [arguments[0], arguments[arguments.length - 1]];
const real = window.fetch;
let left = busy, given = 0;
window.fetch = async (...a) => {
  if (String(a[0]).includes('db/x/plot') && left > 0) {
    left--; given++;
    return new Response(JSON.stringify({busy: true, reason: 'busy'}), {status: 503, headers: {'Content-Type': 'application/json'}});
  }
  return real(...a);
};
document.querySelector('#tab-db .dbcmp [data-tab=Plots]').click();
const t0 = Date.now();
const look = () => {
  const f = document.querySelector('#tab-db .dbcmp-fig');
  const traces = f ? Number(f.dataset.traces || 0) : 0, text = f ? f.innerText.trim() : '';
  if (traces > 0 || text || Date.now() - t0 > 90000) { window.fetch = real; done([traces, text, given]); }
  else setTimeout(look, 100);
};
look();"""


def _plots(drv, served, busy):  # noqa: F811
    from test_fix_p3d_rows import calc_by_type
    ldb = served["lic"] / "materials.db"
    band, hbn = calc_by_type(ldb, "diamond", "BAND"), calc_by_type(ldb, "hBN", "BAND")
    _open(drv, "L/materials.db")
    _compare(drv, [band, hbn])
    drv.set_script_timeout(120)
    return drv.execute_async_script(PLOTS, busy)


def test_compare_plots_waits_out_a_busy_database(page, served):  # noqa: F811
    drv = page
    got = _plots(drv, served, 2)         # the first two asks busy: the band structures of both calculations
    U.shot(drv, "fix2_p456a_compare_busy_then_drawn")
    assert got[2] == 2 and got[0] > 0 and "None of these" not in got[1], got
    U.no_errors(drv)


def test_compare_plots_says_a_database_that_stays_busy(page, served):  # noqa: F811
    drv = page
    got = _plots(drv, served, 1000)      # every ask busy
    U.shot(drv, "fix2_p456a_compare_busy_said")
    assert got[0] == 0 and "busy" in got[1] and "None of these" not in got[1], got
    U.no_errors(drv)


def test_a_nonstationary_freq_s_thermochemistry_on_the_material_page(page, served):  # noqa: F811
    import sqlite3
    from pathlib import Path
    from mace.properties import rows as R
    from mace.workflow import status
    db = served["a"] / "materials.db"
    with sqlite3.connect(str(db)) as conn:
        conn.row_factory = sqlite3.Row
        keys = {r["family"]: r["calc_id"] for r in R.key_results(conn, "diamond")["rows"] if r["primary"]}
        (out,) = conn.execute("SELECT output_file FROM calculations WHERE calc_id = ?", (keys["zpe"],)).fetchone()
    out = Path(out) if Path(out).is_absolute() else served["a"] / out           # the run the ZPE and Gibbs are of
    assert keys["gibbs"] == keys["zpe"] and out.is_file(), (keys, out)
    rec = out.parent / (out.stem + ".handoff")
    rec.mkdir()
    (rec / "handoff.json").write_text(json.dumps({"flags": {"nonstationary": True}}))
    drv = page
    try:
        _open(drv, "A/materials.db")
        _material(drv, "diamond")
        H.wait(drv, "return document.querySelectorAll('#tab-db .dbm-keys tr').length > 3", 30)
        rows = drv.execute_script("return [...document.querySelectorAll('#tab-db .dbm-keys tr')].map((tr) => "
                                  "[tr.querySelector('th').innerText.trim(), tr.innerText])")
        U.shot(drv, "fix2_p456a_material_nonstationary_freq")
        thermo = [th for th, _t in rows if "Zero-point" in th or "Gibbs" in th]
        marked = [th for th, text in rows if status.NONSTATIONARY_NOTE in text]
        assert len(thermo) == 2 and marked == thermo, rows
    finally:
        (rec / "handoff.json").unlink()
        rec.rmdir()
    U.no_errors(drv)


def test_the_timeline_draws_every_calculation_it_lists(page, served):  # noqa: F811
    """Every calculation the Material page shows (newest per type and method) has a bar on the timeline: the XFAC
    run's family (Structure) had no lane, so its bar was dropped (F2-EXPL-LAYOUT: one of its causes)."""
    drv = page
    _open(drv, "A/materials.db")
    _material(drv, "diamond")
    drv.execute_script("document.querySelector('#tab-db [data-mode=timeline]').click()")
    H.wait(drv, "return document.querySelectorAll('#tab-db .dbm-bar').length > 0", 10)
    bars, listed = drv.execute_script("return [[...document.querySelectorAll('#tab-db .dbm-bar')].map((b) => "
                                      "b.dataset.calc).sort(), [...document.querySelectorAll('#tab-db .dbm-order li')]"
                                      ".map((l) => l.dataset.calcOrder).sort()]")
    U.shot(drv, "fix2_p456a_timeline_every_run")
    assert bars == listed and any("XFAC" in c for c in bars), (sorted(set(listed) - set(bars)), len(bars))
    U.no_errors(drv)
