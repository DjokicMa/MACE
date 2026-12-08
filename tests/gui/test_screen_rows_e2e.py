"""Machine-learned pre-screen rows in the GUI (BUILDER §7 option R, its row filter): the Database explorer counts
calculation runs only and lists the pre-screens in its Calculations view with their code; the Properties tab's
reference candidates, the Batch view's child runs and the cluster history leave them out. Through the real
`mace gui` child process in Firefox and Chromium.

Independent sources (V2): database A, the example suite built through mace_cli (it never held a pre-screen row,
so it is the oracle), and database B, a byte copy of A plus pre-screen rows written through the calls
``mace.builder.screen.on_finish`` makes on one material of each periodicity (``tests/test_screen_rows.py``,
``add_screens``). Every count the GUI shows on B is the one it shows on A. The pre-screens' code is shown by its
registered display name (``codes.entry("mlip").display_name``), their method by the descriptor's name.
"""
import os
import re
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

import guiharness as H
import p4util as U

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
pytest.importorskip("ase")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import test_screen_rows as T  # noqa: E402

def _cli(cwd, *args):
    e = {k: v for k, v in os.environ.items() if k not in ("COLORTERM", "TERM", "NO_COLOR", "MACE_HOME", "PYTHONPATH")}
    e.update(MACE_SITE_CONFIG=str(cwd / "site.toml"), MACE_FOLDER_SETTINGS="none", MPLBACKEND="Agg")
    p = subprocess.run([sys.executable, str(H.REPO_ROOT / "mace_cli"), "--no-banner", *args], capture_output=True,
                       text=True, env=e, cwd=str(cwd), timeout=1200)
    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-2000:]


@pytest.fixture(scope="module")
def served(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("screen_rows_gui")
    root = tmp / "root"                                # served: the suite (its runs' files), A and B
    root.mkdir()
    _cli(root, "examples", "copy", "suite")
    _cli(root, "analyze", "--extract-properties", "suite", "--db-path", "suite/materials.db", "--register",
         "--skip-unchanged")
    a, b = root / "A", root / "B"
    T.make_oracle(root / "suite", a)
    T.copy_folder(a, b)
    made = T.add_screens(b)
    for d in (a, b):                                   # a deck beside each database (the cluster estimate)
        shutil.copyfile(next(p for p in sorted(a.rglob("*.d12"))), d / "probe.d12")
    proc, base, _ = H.start_server(root, tmp / "xdg", MACE_GUI_TEST_HOOKS="1")
    yield {"base": base, "root": root, "a": a, "b": b, "made": made}
    proc.terminate()
    proc.wait(timeout=15)


def _chromium_or_skip():
    driver = os.environ.get("MACE_GUI_CHROMEDRIVER") or shutil.which("chromedriver")
    binary = os.environ.get("MACE_GUI_CHROME") or next((shutil.which(n) for n in H.CHROME_NAMES if shutil.which(n)),
                                                      None)
    if not (driver and binary):
        pytest.skip("[needs Chromium] no chromedriver or no Chromium-family browser found "
                    "(set MACE_GUI_CHROMEDRIVER and MACE_GUI_CHROME)")
    return H.chromium()


@pytest.fixture(scope="module", params=["firefox", "chromium"])
def browser(request, served):
    drv = H.firefox() if request.param == "firefox" else _chromium_or_skip()
    try:
        H.load(drv, served["base"])
        yield drv
    finally:
        drv.quit()


@pytest.fixture
def page(browser):
    U.reset(browser)
    return browser


def _open(drv, rel):
    drv.execute_script("const k = document.querySelector('#tab-db .dbv-kpi'); if (k) k.innerHTML = ''; "
                       "document.querySelectorAll('#tab-db .dbv-tr[data-id]').forEach((r) => r.remove())")
    U.open_doc(drv, rel, wait_atoms=False)
    H.wait(drv, "return window.__mace.activeDoc() && window.__mace.activeDoc().path === arguments[0]", 30, rel)
    H.wait(drv, "return document.querySelectorAll('#tab-db .dbv-tr[data-id]').length > 0 && "
                "document.querySelector('#tab-db .dbv-kpi').textContent.trim() !== ''", 60)


def _kpi(drv):
    """The statistics strip without its Property values box (the pre-screens' stored values are values)."""
    # (and without its MLIP pre-screens box)
    text = drv.execute_script("return [...document.querySelector('#tab-db .dbv-kpi').children]"
                              ".filter((e) => !e.classList.contains('screen')).map((e) => e.innerText).join('\\n')")
    return re.sub(r" · [\d,]+ values · ", " · ", text)


def _screen_box(drv):
    return drv.execute_script("const b = document.querySelector('#tab-db .dbv-kpi .dbv-k.screen'); "
                              "return b && [b.querySelector('.k').textContent, b.querySelector('.v').textContent, b.title]")


def _runs(drv):
    """{material: its runs cell} of the Materials table (the cell titled "N of M calculations finished")."""
    return drv.execute_script("""const out = {};
      document.querySelectorAll('#tab-db .dbv-tr[data-id]').forEach((r) => {
        const c = [...r.querySelectorAll('[title$="calculations finished"]')];
        if (c.length) out[r.dataset.id] = c.map((e) => e.textContent.trim() + ' | ' + e.title).join(';'); });
      return out""")


def _type_count(drv, calc_type):
    drv.execute_script("const s = document.querySelector('#tab-db .dbv-type'); s.value = arguments[0]; "
                       "document.querySelector('#tab-db .dbv-count').textContent = ''; "
                       "s.dispatchEvent(new Event('change', {bubbles: true}))", calc_type)
    H.wait(drv, "return document.querySelector('#tab-db .dbv-count').textContent.includes('material')", 30)
    text = drv.execute_script("return document.querySelector('#tab-db .dbv-count').textContent")
    drv.execute_script("const s = document.querySelector('#tab-db .dbv-type'); s.value = ''; "
                       "s.dispatchEvent(new Event('change', {bubbles: true}))")
    return text


def test_explorer_counts_on_b_are_a(page, served):
    drv = page
    _open(drv, "A/materials.db")
    want = (_kpi(drv), _runs(drv), _type_count(drv, "OPT"), _type_count(drv, "SP"))
    assert want[1] and "material" in want[2]
    U.shot(drv, "screen_rows_explorer_a")
    _open(drv, "B/materials.db")
    got = (_kpi(drv), _runs(drv), _type_count(drv, "OPT"), _type_count(drv, "SP"))
    U.shot(drv, "screen_rows_explorer_b")
    assert got == want
    assert _screen_box(drv) == ["MLIP pre-screens", str(len(served["made"])), "Not counted in the calculations"]
    _open(drv, "A/materials.db")
    assert _screen_box(drv) is None
    U.no_errors(drv)


def test_calculations_view_lists_the_screen_rows_with_their_code(page, served):
    from mace import codes
    drv = page
    label = codes.entry("mlip").display_name
    _open(drv, "B/materials.db")
    drv.execute_script("document.querySelector('#tab-db [data-seg=calcs]').click()")
    H.wait(drv, "return document.querySelectorAll('#tab-db .dbl-table tr[data-calc]').length > 0", 30)
    opts = drv.execute_script("return [...document.querySelectorAll('#tab-db .dbl-type option')].map((o) => o.value)")
    assert {"OPT", "SP"} <= set(opts)
    drv.execute_script("const s = document.querySelector('#tab-db .dbl-type'); s.value = 'OPT'; "
                       "document.querySelector('#tab-db .dbl-table tbody').innerHTML = ''; "
                       "s.dispatchEvent(new Event('change', {bubbles: true}))")
    H.wait(drv, "return document.querySelectorAll('#tab-db .dbl-table tr[data-calc]').length > 0", 30)
    while drv.execute_script("const b = document.querySelector('#tab-db .dbl-more'); return b && !b.hidden"):
        n = drv.execute_script("return document.querySelectorAll('#tab-db .dbl-table tr[data-calc]').length")
        drv.execute_script("document.querySelector('#tab-db .dbl-more').click()")
        H.wait(drv, "return document.querySelectorAll('#tab-db .dbl-table tr[data-calc]').length > arguments[0]", 30, n)
    shown = drv.execute_script("""const out = {};
      document.querySelectorAll('#tab-db .dbl-table tr[data-calc]').forEach((r) => {
        out[r.dataset.calc] = [...r.children].map((td) => td.textContent.trim()); });
      return out""")
    U.shot(drv, "screen_rows_calculations_view")
    screens = [(cid, mid) for cid, mid, step, _ in served["made"] if step == "OPT"]
    for cid, mid in screens:
        assert cid in shown, cid
        assert shown[cid][0] == mid and shown[cid][2] == label and shown[cid][3] == T.MODEL, shown[cid]
    crystal = [r for c, r in shown.items() if c not in dict(screens)]
    assert crystal and all(r[2] != label for r in crystal)
    U.no_errors(drv)


def _calc(db, mid, calc_type):
    with sqlite3.connect(str(db)) as conn:
        return conn.execute("SELECT calc_id, output_file FROM calculations WHERE material_id = ? AND calc_type = ? "
                            "AND ifnull(code, 'crystal') = 'crystal' AND status = 'completed' ORDER BY created_at "
                            "LIMIT 1", (mid, calc_type)).fetchone()


def test_reference_candidates_leave_out_the_screen_rows(served):
    """The Properties tab's reference energies (its candidates list) for a CRYSTAL SP of each periodicity."""
    a, b = served["a"], served["b"]
    screens = {cid for cid, _, _, _ in served["made"]}
    for dim, mid in sorted(T.picks(b / "materials.db").items()):
        got = {}
        for side, root in (("A", a), ("B", b)):
            cid, out = _calc(root / "materials.db", mid, "SP")
            out = Path(out)                            # A and B record the suite's runs (copies of its database)
            rel = out.resolve().relative_to(served["root"].resolve()) if out.is_absolute() else Path("suite") / out
            st, _, view = U.req(served["base"], f"api/properties/references?path={rel.as_posix()}"
                                                f"&db={side}/materials.db")
            assert st == 200 and view.get("state") == "db", (dim, view)
            got[side] = [c["calc_id"] for c in view["candidates"]]
        assert got["A"] and not set(got["B"]) & screens and got["B"] == got["A"], dim


def test_batch_view_children_leave_out_the_screen_rows(served):
    got = {}
    for side in ("A", "B"):
        st, _, scan = U.req(served["base"], "api/batch/scan", {"folder": side, "filter": "followup",
                                                               "followup_type": "BAND", "recursive": True,
                                                               "wait": 120})
        assert st == 200 and scan.get("rows"), scan
        got[side] = sorted((r["rel"].split("/", 1)[1], r["eligible"], r["why_not"], sorted(r["followups_present"]))
                           for r in scan["rows"])
    assert got["B"] == got["A"]
    from mace.gui import batch
    for side in ("A", "B"):
        kids = batch.db_children(served["root"] / side)
        got[side] = sorted((Path(k).name, sorted(v)) for k, v in kids.items())
    assert got["B"] == got["A"]


def test_cluster_history_leaves_out_the_screen_rows(served):
    """The Submit dialog's runtime estimate (the cluster history of the deck's folder)."""
    got = {}
    for side in ("A", "B"):
        st, _, est = U.req(served["base"], "api/cluster/estimate", {"deck_rel": f"{side}/probe.d12"})
        assert st == 200, est
        got[side] = est["history"]["records"]
    assert got["A"] > 0 and got["B"] == got["A"]


def _gaps(drv):
    """{material: [the Band gap (eV) cell, its title]} of the Materials table."""
    return drv.execute_script("""const heads = [...document.querySelectorAll('#tab-db .dbv-head .dbv-th')].map((h) => h.innerText.trim());
      const k = heads.indexOf('Band gap (eV)'), out = {};
      document.querySelectorAll('#tab-db .dbv-tr[data-id]').forEach((r) => { const td = r.children[k];
        out[r.dataset.id] = [td.innerText.trim(), td.title]; });
      return out""")


def _material_head(drv, mid):
    drv.execute_script("window.__mace.dbView.openMaterial(arguments[0])", mid)
    H.wait(drv, "const t = document.querySelector('#tab-db .dbm-title'); return t && t.textContent === arguments[0] "
                "&& !!document.querySelector('#tab-db .dbm-keys, #tab-db .dbm-card p')", 30, mid)
    return drv.execute_script("""return [document.querySelector('#tab-db .dbm-card h3').textContent.replace(/\\s+/g, ' ').trim(),
        [...document.querySelectorAll('#tab-db .dbm-keys tr')].map((tr) => tr.innerText.replace(/\\s+/g, ' ').trim())]""")


def test_band_gap_column_and_material_page_on_b_are_a(page, served):
    """A pre-screen never becomes the primary method (FIX-P3d, REV-B M1): the Band gap column and each picked
    material's Key results on B are A's (A: diamond's B3LYP-D3BJ, the others' HSESOL3C)."""
    drv = page
    picked = sorted(T.picks(served["a"] / "materials.db").values())
    _open(drv, "A/materials.db")
    want = _gaps(drv)
    assert want["diamond"][0] not in ("", "—"), want
    heads_a = {mid: _material_head(drv, mid) for mid in picked}
    assert "primary method B3LYP-D3BJ" in heads_a["diamond"][0], heads_a["diamond"]
    _open(drv, "B/materials.db")
    got = _gaps(drv)
    U.shot(drv, "screen_rows_band_gap_b")
    assert {m: got[m] for m in want} == want
    for mid in picked:
        assert _material_head(drv, mid) == heads_a[mid], mid
    U.no_errors(drv)
