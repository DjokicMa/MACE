"""UXR2-FIX10e: Open Editors while the editor is not split, in the browser MACE_GUI_BROWSER names (Firefox, or
Chromium), at 1280x800, on the fixture of test_uxr2_p1_workflow_db_e2e (a workflow "diamond chain" whose OPT step
failed, with its own database).

- Not split, a redraw of Open Editors is shell.js's alone: groups.js's observer writes nothing into it (it wrote the
  section count again on every redraw, and two copies of the page's modules in one window then answered each other
  without end; test_uxr2_p1_workflow_db_e2e.py::test_open_workflow_database_on_a_calculation is the red case).
- The user's path, the Workflow view's failed step, then Open Calculation and Open Database: the page stays, the
  session is kept and the Database view shows the calculation. This case guards the path; it is green before the
  fix too.
- The line the fix adds names no color literal (UXR2 common section 5)."""
import re

import pytest

import guiharness as H
import p4util as U
from conftest import REPO_ROOT

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")

from selenium.webdriver.common.action_chains import ActionChains  # noqa: E402
from selenium.webdriver.common.by import By  # noqa: E402

from test_uxr2_p1_workflow_db_e2e import WID, app  # noqa: E402,F401  (the module's served folder and app)

DB = "diamond chain (workflow database)"
# every record on Open Editors from the call until two frames after it settles
REDRAW = """const done = arguments[arguments.length - 1], recs = [];
const mo = new MutationObserver((ms) => { for (const m of ms) recs.push(m.target.id || m.target.className); });
mo.observe(document.getElementById('open-editors'), {childList: true, subtree: true, characterData: true});
window.__mace.open(arguments[0]).then(() => requestAnimationFrame(() => requestAnimationFrame(() => {
  mo.disconnect();
  done({recs, count: document.querySelector('#editors-toggle .section-count').textContent, docs: window.__mace.docs().length});
})), (e) => done({err: String(e)}));"""


def _click(drv, css):
    el = H.wait(drv, "return document.querySelector(arguments[0])", 30, css)
    drv.execute_script("arguments[0].scrollIntoView({block: 'center'})", el)
    ActionChains(drv).move_to_element(el).click().perform()


def test_a_redraw_of_open_editors_is_shell_js_alone_while_not_split(app):
    drv = app[0]
    U.reset(drv)
    assert not drv.execute_script("return window.__maceGroups.isOpen()")
    # shell.js puts the whole section in again (a record on #open-editors itself); nothing writes inside it after
    first = drv.execute_async_script(REDRAW, "structures/MgO.cif")
    assert first.get("recs") and set(first["recs"]) == {"open-editors"} and first["count"] == "1", first
    second = drv.execute_async_script(REDRAW, "structures/NaCl.cif")
    assert second.get("recs") and set(second["recs"]) == {"open-editors"} and second["count"] == "2", second
    U.no_errors(drv)


def test_the_workflow_views_failed_step_opens_the_workflow_database(app):
    drv = app[0]
    U.reset(drv)
    url, handle = drv.current_url, drv.current_window_handle
    drv.execute_script("window.__mace.run('view.workflows')")
    _click(drv, f"#workflow-host .wfv-item[data-key='wf::{WID}']")
    _click(drv, "#workflow-host .wfv-node[data-mid='diamond'][data-step='OPT_1']")
    step = H.wait(drv, "const b = document.querySelector('.wfv-node-detail [data-calc]'); return b && [b.innerText.trim(), b.dataset.calc]", 30)
    assert step == ["Open Calculation", "diamond_OPT_1"], step
    _click(drv, ".wfv-node-detail [data-calc]")
    H.wait(drv, "return document.querySelector('#db-host .dbx-view[data-view=calc]:not([hidden])')", 30)
    H.wait(drv, "return !document.querySelector('#db-host .dbx-view[data-view=calc]').innerText.includes('Reading ')", 30)
    # the page stayed and the session is the same one
    assert drv.current_url == url and drv.window_handles == [handle]
    assert U.doc(drv)["title"] == DB
    page = drv.execute_script("return document.querySelector('#db-host .dbx-view[data-view=calc]').innerText")
    assert "Failed" in page, page[:600]
    crumbs = drv.execute_script("return document.querySelector('#db-host .dbx-crumbs').innerText.replace(/\\s+/g, ' ').trim()")
    assert crumbs.startswith(DB), crumbs
    # Open Editors: the two documents, the database marked
    rows = drv.execute_script("return [...document.querySelectorAll('#editors-rows > .file')].map((b) => [Number(b.dataset.doc), b.classList.contains('active')])")
    cur = drv.execute_script("return window.__mace.doc().id")
    assert len(rows) == 2 and [r[0] for r in rows if r[1]] == [cur], (rows, cur)
    # back to the view: its Open Database shows the same document
    drv.execute_script("window.__mace.run('view.workflows')")
    _click(drv, "#workflow-host .wfv-meta [data-opendb]")
    H.wait(drv, "const d = window.__mace.doc(); return d && d.kind === 'db' && d.title === arguments[0]", 30, DB)
    assert drv.current_url == url and drv.window_handles == [handle]
    assert drv.find_element(By.CSS_SELECTOR, "#db-host").is_displayed()
    U.no_errors(drv)


def test_no_color_literal_in_the_fixed_line():
    color = re.compile(r"#[0-9a-fA-F]{3,8}\b|\brgba?\(|\bhsla?\(|(?<![-\w])(red|green|blue|white|black|gray|orange|yellow|purple)(?![-\w])")
    lines = (REPO_ROOT / "mace" / "gui" / "static" / "js" / "groups.js").read_text(encoding="utf-8").splitlines()
    at = [ln for ln in lines if "editorsSeen = new MutationObserver(" in ln]
    assert len(at) == 1 and not color.search(at[0].split("//")[0]), at
