"""UXR2-CF2 rows 2 and 3 (round 229 item 9; C3-905, C3-910) and U7-EH-3, in Firefox and Chromium
(``MACE_GUI_BROWSER``).

Each of the three Code rows (Calculation Setup ``#su-code-row``, Batch Setup's ``#bs-code-row``, each step of the
workflow builder ``#wf-code-row-<step>``) carries the button "What This Build Runs…" after its code. It opens a
popover titled "What this build runs: <code> <installed version>" with one table per group (Calculation types, Methods,
Keywords) and the columns Feature, Status here and Note: the rows of ``GET setup/code/features`` (``mace codes CODE
--json``), each status as its word. A finished run's document reads its parent's banner version (the suite's Quantum
ESPRESSO SP, 7.4.1). Escape closes it and gives the focus back to the button; at 1280x800 with the Inspector open it
lies inside the window and no cell is cut; Light and Dark pass the contrast sweep and axe (all impacts) on it.
U7-EH-3: Setup's footer shows an error's first line whole up to 160 characters; a longer one ends in "…" and the
whole error is the line's tooltip. Expected words are read at test time from the route and the registry."""
import json
import shutil
import urllib.parse

import pytest

import guiharness as H
import p4util as U
import test_workflow_builder_codes_e2e as C
from test_setup_code_switch import open_setup, pick
from test_uxr2_SF3a_batch_e2e import CONTRAST

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
pytest.importorskip("ase")

MGO = "structures/MgO.cif"
RUN_DIR = "examples/suite/qe/2-dense-3d/diamond/SP"
RUN = "qe/diamond_dft_qe_sp_HSE06-D3_pdnc04.pwo"
BUTTON = "What This Build Runs…"
POP = """const p = document.querySelector('.code-feat'); if (!p || !p.querySelector('table')) return null;
  return {title: p.querySelector('.code-feat-title').textContent, named: p.getAttribute('aria-labelledby'),
    role: p.getAttribute('role'), note: [...p.querySelectorAll('.code-feat-note')].map((x) => x.textContent),
    groups: [...p.querySelectorAll('table > caption')].map((x) => x.textContent),
    heads: [...p.querySelectorAll('table')].map((t) => [...t.tHead.rows[0].cells].map((c) => c.textContent)),
    rows: [...p.querySelectorAll('table')].flatMap((t) => [...t.tBodies[0].rows].map((r) => [t.caption.textContent,
      r.cells[0].textContent, r.cells[1].lastChild.textContent, r.cells[2].textContent])),
    marks: [...p.querySelectorAll('.code-feat-s > span')].every((m) => m.getAttribute('aria-hidden') === 'true')}"""
FITS = """const p = document.querySelector('.code-feat'), r = p.getBoundingClientRect();
  const cut = [...p.querySelectorAll('td, th, caption, h3, p')].filter((e) => e.scrollWidth > e.clientWidth + 1).map((e) => e.textContent);
  return {inside: r.left >= -0.5 && r.top >= -0.5 && r.right <= innerWidth + 0.5 && r.bottom <= innerHeight + 0.5,
          wide: p.scrollWidth <= p.clientWidth + 1, cut, inspector: !!document.querySelector('#inspector .setup')}"""


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("cf2_e2e")
    root = H.examples_copy(tmp)
    (root / "cifs").mkdir()
    shutil.copyfile(root / MGO, root / "cifs" / "MgO.cif")
    shutil.copytree(H.REPO_ROOT / RUN_DIR, root / "qe")
    site = tmp / "site.toml"
    site.write_text("")
    (tmp / "pseudo").mkdir()
    a = U.start_app(tmp, width=1280, height=800, root=root, MACE_SITE_CONFIG=str(site), MACE_QE_PSEUDO_ROOT=str(tmp / "pseudo"),
                    MACE_VERSION_PROBE="0", MACE_MODULES_NO_PROFILE="1")
    try:
        yield a
    finally:
        U.stop_app(a)


def _route(base, code, path=None):
    q = {"code": code, **({"path": path} if path else {})}
    st, _, r = U.req(base, "api/setup/code/features?" + urllib.parse.urlencode(q))
    assert st == 200, r
    return r


def _title(r):
    return "What this build runs: " + r["label"] + (" " + r["installed"] if r["installed"] else "")


def _close(drv):
    drv.execute_script("document.dispatchEvent(new KeyboardEvent('keydown', {key: 'Escape', bubbles: true}))")
    H.wait(drv, "return !document.querySelector('.code-feat')", 10)


def _host(drv, name):
    """The host ``name`` drawn with its Code row; the button's CSS selector and the row's code."""
    if name == "setup":
        open_setup(drv, MGO)
        sel = "#su-code-row > .code-row-extra > button.code-feat-btn"
        code = lambda: drv.execute_script("return document.querySelector('#su-code-name').value")  # noqa: E731
    elif name == "setup-qe":
        open_setup(drv, MGO)
        pick(drv, "#su-code-name", "qe")
        H.wait(drv, "return !!document.querySelector('#inspector .su-code-foot')", 120)
        sel = "#su-code-row > .code-row-extra > button.code-feat-btn"
        code = lambda: "qe"  # noqa: E731
    elif name == "batch":
        drv.execute_script("window.__mace.run('explorer.batch', {dir: 'cifs'})")
        sel = "#batch-host #bs-code-row > .code-row-extra > button.code-feat-btn"
        code = lambda: drv.execute_script("return window.__mace.doc().batch.code") or C_DEFAULT  # noqa: E731
    else:
        C._open(drv)
        C._chain(drv, ["OPT", "SP"])
        sel = "#wf-code-row-SP_2 > .code-row-extra > button.code-feat-btn"
        code = lambda: drv.execute_script("return document.querySelector('#wf-code-row-SP_2 select.wfb-code').value")  # noqa: E731
    H.wait(drv, f"return !!document.querySelector({sel!r})", 120)
    return sel, code()


def _done_host(drv, name):
    if name == "builder":
        drv.execute_script("const d = document.getElementById('wfb-dialog'); if (d) d.close();")


from mace import codes as _codes  # noqa: E402

C_DEFAULT = _codes.code_or_default(None)
HOSTS = ["setup", "setup-qe", "batch", "builder"]


@pytest.mark.parametrize("name", HOSTS)
def test_the_button_on_each_code_row(app, name):
    drv = app[0]
    U.reset(drv, 1280, 800)
    sel, _ = _host(drv, name)
    try:
        got = drv.execute_script(f"""const b = document.querySelector({sel!r}), row = b.closest('[id]'), menu = row.querySelector('select');
          return {{text: b.textContent, popup: b.getAttribute('aria-haspopup'), expanded: b.getAttribute('aria-expanded'),
                  extras: row.querySelectorAll('.code-row-extra').length, after: !menu || !!(menu.compareDocumentPosition(b) & Node.DOCUMENT_POSITION_FOLLOWING),
                  row: row.id, line: row.id === 'bs-code-row' ? row.querySelector('.bs-code').textContent : null}}""")
        assert {k: got[k] for k in ("text", "popup", "expanded", "extras", "after")} == {
            "text": BUTTON, "popup": "dialog", "expanded": "false", "extras": 1, "after": True}, got
        if name == "batch":
            # SF3a's row 8, placed as a text row (round 229 item 9): a row naming the batch's code as Setup's menu names it
            assert got["line"] == "Code: " + _codes.entry(C_DEFAULT).display_name, got
    finally:
        _done_host(drv, name)


@pytest.mark.parametrize("name", HOSTS)
def test_the_popover_holds_the_routes_rows_and_escape_gives_the_focus_back(app, name):
    drv, base = app[0], app[1]
    U.reset(drv, 1280, 800)
    sel, code = _host(drv, name)
    try:
        C._click(drv, sel)
        got = H.wait(drv, POP, 60)
        want = _route(base, code)
        assert got["title"] == _title(want)
        assert got["role"] == "dialog" and got["named"] and got["marks"], got
        assert got["groups"] == list(dict.fromkeys(r["group"] for r in want["rows"]))
        assert got["heads"] == [["Feature", "Status here", "Note"]] * len(got["groups"])
        assert got["rows"] == [[r["group"], r["feature"], r["status"], r["note"] or ""] for r in want["rows"]]
        assert got["note"] == ([want["note"]] if want["note"] else [])
        assert drv.execute_script(f"return document.querySelector({sel!r}).getAttribute('aria-expanded')") == "true"
        # Escape closes it (and, in the builder, leaves the dialog open) and the focus is on the button again
        from selenium.webdriver.common.action_chains import ActionChains
        from selenium.webdriver.common.keys import Keys
        ActionChains(drv).send_keys(Keys.ESCAPE).perform()
        H.wait(drv, "return !document.querySelector('.code-feat')", 10)
        back = drv.execute_script(f"""const b = document.querySelector({sel!r});
          return {{focus: document.activeElement === b, expanded: b.getAttribute('aria-expanded'),
                  dialog: !!document.querySelector('#wfb-dialog[open]')}}""")
        assert back["focus"] and back["expanded"] == "false", back
        assert back["dialog"] == (name == "builder"), back
    finally:
        _done_host(drv, name)


def test_a_finished_runs_document_names_its_parents_banner_version(app):
    """The suite's Quantum ESPRESSO SP (its output: "Program PWSCF v.7.4.1"): the popover reads that version, the
    installed build's popover (no site record, no probe) knows none."""
    drv, base = app[0], app[1]
    U.reset(drv, 1280, 800)
    H.wait(drv, "return !!window.MACE.fileByPath(arguments[0])", 120, RUN)
    drv.execute_script("window.__mace.run('explorer.setup', {path: arguments[0]})", RUN)
    H.wait(drv, "const s = document.querySelector('#su-code-name'); return !!s && s.options.length > 1", 120)
    if drv.execute_script("return document.querySelector('#su-code-name').value") != "qe":
        pick(drv, "#su-code-name", "qe")
    sel = "#su-code-row > .code-row-extra > button.code-feat-btn"
    H.wait(drv, f"return !!document.querySelector({sel!r})", 120)
    C._click(drv, sel)
    got = H.wait(drv, POP, 60)
    run, plain = _route(base, "qe", RUN), _route(base, "qe")
    assert run["installed"] == "7.4.1" and plain["installed"] is None
    assert got["title"] == _title(run) == "What this build runs: " + _codes.entry("qe").display_name + " 7.4.1"
    assert got["rows"] == [[r["group"], r["feature"], r["status"], r["note"] or ""] for r in run["rows"]]
    _close(drv)


@pytest.mark.parametrize("name", HOSTS)
def test_nothing_is_cut_at_1280x800_with_the_inspector_open(app, name):
    drv = app[0]
    U.reset(drv, 1280, 800)
    sel, _ = _host(drv, name)
    try:
        C._click(drv, sel)
        H.wait(drv, POP, 60)
        got = drv.execute_script(FITS)
        assert got["inside"] and got["wide"] and got["cut"] == [], got
        U.shot(drv, f"cf2_{name}_1280_{drv.name}")
        _close(drv)
    finally:
        _done_host(drv, name)


def _axe_all(drv, sel):
    """axe-core on ``sel``, every impact, with wcag2a, wcag2aa and best-practice (common section 5)."""
    axe_mod = pytest.importorskip("axe_selenium_python")
    axe_mod.Axe(drv).inject()
    ctx = {"include": [[sel]]}
    opts = {"runOnly": {"type": "tag", "values": ["wcag2a", "wcag2aa", "best-practice"]}}
    prev = drv.timeouts.script
    drv.set_script_timeout(120)
    try:
        res = drv.execute_async_script("const done = arguments[arguments.length - 1];"
                                       f"axe.run({json.dumps(ctx)}, {json.dumps(opts)}).then((r) => done(r), (e) => done({{error: String(e)}}))")
    finally:
        drv.set_script_timeout(prev)
    assert "error" not in res, res
    return [(v["id"], v["impact"], [n["target"] for n in v["nodes"]][:5]) for v in res["violations"]]


@pytest.mark.parametrize("theme", ["light", "dark"])
@pytest.mark.parametrize("name", HOSTS)
def test_the_open_popover_passes_the_contrast_sweep_and_axe(app, name, theme):
    drv = app[0]
    U.reset(drv, 1280, 800)
    drv.execute_script("window.__mace.settings.set('theme', arguments[0])", theme)
    sel, _ = _host(drv, name)
    try:
        C._click(drv, sel)
        H.wait(drv, POP, 60)
        assert drv.execute_script(CONTRAST, ".code-feat") == []
        assert _axe_all(drv, ".code-feat") == []
        _close(drv)
        assert drv.execute_script(CONTRAST, sel.rsplit(" > ", 2)[0]) == []
    finally:
        _done_host(drv, name)
        drv.execute_script("window.__mace.settings.set('theme', 'light')")


LONG = "The deck could not be made: " + "a reason that goes on " * 12 + "and ends here.\nThe second line."
FAIL_RUN = """const msg = arguments[0]; window.__cf2Fetch = window.__cf2Fetch || window.fetch;
  window.fetch = function (u, o) {
    if (String(u && u.url || u).includes('api/setup/run')) return Promise.resolve(new Response(JSON.stringify({error: msg}),
      {status: 400, headers: {'Content-Type': 'application/json'}}));
    return window.__cf2Fetch.call(window, u, o);
  };"""


def test_the_footer_shows_a_long_error_with_an_ellipsis_and_its_whole_text(app):
    """U7-EH-3: an error's first line longer than 160 characters was cut there with no mark and no way to read the rest."""
    drv = app[0]
    U.reset(drv, 1280, 800)
    open_setup(drv, MGO)
    first = LONG.split("\n")[0]
    assert len(first) > 160
    try:
        drv.execute_script(FAIL_RUN, LONG)
        C._click(drv, '#inspector [data-act="preview"]')
        got = H.wait(drv, """const s = document.querySelector('#su-state .bad'); if (!s) return null;
          return {text: s.textContent, title: s.title}""", 60)
        assert got["text"] == first[:159] + "…", got
        assert got["title"] == LONG, got
    finally:
        drv.execute_script("if (window.__cf2Fetch) { window.fetch = window.__cf2Fetch; delete window.__cf2Fetch; }")
