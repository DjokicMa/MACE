"""Setup's deck commands with another code picked (PQ-H1a's guard, replaced by PQ-I's code pane).

Preview Deck, Save, Submit, Batch, Preflight and Copy CLI run CRYSTAL's CLI, so with QE picked in the Code menu
they send nothing: no `setup/run`, `setup/save`, `setup/preflight` or `submit/` request, no deck opened, no file
written and no toast (the code pane's own launch row acts, tests/gui/test_setup_code_switch.py). The guard's
old text is gone. CRYSTAL picked again previews its deck as before."""
import pytest

import guiharness as H
import p4util as U
from test_setup_renderer import open_setup, pick

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
pytest.importorskip("ase")

CRYSTAL_ROUTES = ("/api/setup/run", "/api/setup/save", "/api/setup/preflight", "/api/submit/")
# the six actions panel.js returns early from for another code (preview, save, copyCli, submitDeck, batchFrom,
# preflight), through the shell's commands
COMMANDS = ("calc.preview", "calc.saveJson", "calc.copyCli", "calc.submit", "calc.runHere",
            "calc.preflight")
OLD_GUARD = "inputs are written from the GUI later in MACE 1.1.7"
SEEN = """performance.setResourceTimingBufferSize(100000);
    window.__guardSeen = performance.getEntriesByType('resource').length; return true;"""
CALLS = """const e = performance.getEntriesByType('resource'); return e.slice(window.__guardSeen || 0).map((x) => x.name);"""


def _tree(root):
    return {str(p.relative_to(root)): p.stat().st_mtime_ns for p in root.rglob("*") if p.is_file()}


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    a = U.start_app(tmp_path_factory.mktemp("code_guard"))
    try:
        yield a
    finally:
        U.stop_app(a)


def test_another_code_sends_nothing_to_crystal_s_routes(app):
    drv, base, root = app[0], app[1], app[2]
    U.reset(drv)
    open_setup(drv)
    st, _, codes = U.req(base, "api/setup/codes")
    assert st == 200 and [c["name"] for c in codes["codes"]][:2] == [codes["default"], "qe"], codes
    cif = U.doc(drv)
    before = _tree(root)
    drv.execute_script(SEEN)
    pick(drv, "#su-code-name", "qe")
    H.wait(drv, "return document.querySelectorAll('#inspector .su-form .sf-field').length > 0", 60)
    assert not drv.execute_script("return !!document.querySelector('#inspector .su-foot')")
    drv.execute_script("document.querySelectorAll('#toasts > *').forEach((t) => t.remove())")
    for cmd in COMMANDS:
        drv.execute_script("window.__mace.run(arguments[0])", cmd)
    assert not drv.execute_script("return window.__mace.setup.hasDeck()")
    sent = [u for u in drv.execute_script(CALLS) if any(r in u for r in CRYSTAL_ROUTES)]
    assert sent == [], sent
    assert OLD_GUARD not in drv.execute_script("return document.body.textContent")
    toasts = drv.execute_script("return [...document.querySelectorAll('#toasts > *')].map((t) => t.textContent)")
    assert not [t for t in toasts if OLD_GUARD in t], toasts
    assert U.doc(drv) == cif                # no deck preview opened
    assert _tree(root) == before            # nothing written
    U.no_errors(drv)


def test_crystal_again_previews_its_deck(app):
    drv = app[0]
    U.reset(drv)
    open_setup(drv)
    pick(drv, "#su-code-name", "crystal")
    H.wait(drv, "return !!document.querySelector('#inspector .su-step[aria-label=Structure]')", 30)
    assert not drv.execute_script("return !!document.querySelector('.su-code-launch')")
    drv.execute_script(SEEN)
    drv.execute_script("window.__mace.run('calc.preview')")
    H.wait(drv, "const d = window.__mace.doc(); return !!d && /\\.d12$/.test(d.title || '')", 120)
    assert any("/api/setup/run" in u for u in drv.execute_script(CALLS))
    assert U.doc(drv)["kind"] == "text"
    U.no_errors(drv)


# the page's fetch holds every setup/form answer that has come back until window.__releaseForms() (the late answer
# of a loaded node, held for as long as the case needs: a timer let it in before the reopen on an idle node, so the
# case passed without the guard); __formsHeld counts the answers held, __formsOut the ones let through
HELD_FORM = """window.__realFetch = window.__realFetch || window.fetch; window.__formsHeld = 0; window.__formsOut = 0;
    let open = null; const gate = new Promise((ok) => { open = ok; }); window.__releaseForms = () => open();
    window.fetch = (u, o) => window.__realFetch(u, o).then((r) => {
      if (!String(u).includes('setup/form')) return r;
      window.__formsHeld += 1;
      return gate.then(() => { window.__formsOut += 1; return r; });
    });"""
CODE_DRAFTS = """return Object.keys(localStorage).filter((k) => k.startsWith('mace.gui.setup.') && k.endsWith('.code'));"""


def test_a_closed_document_s_late_form_answer_writes_no_code_draft(app):
    """The Chromium list's red at 7b869328e (test_crystal_again_previews_its_deck, dev-amd20 under load): the first
    case's last pick (QE) asked for QE's form; its answer came after the document was closed and Setup's drafts
    were cleared, and wrote the QE code draft back, so the next Setup of the same file opened on QE and never
    previewed a CRYSTAL deck. An answer for a document that is no longer open writes nothing.
    The sequence is BARRIER-FIX2-P456's P2 (row Q2-2): pick QE, close, and reopen the same file while QE's answer is
    still held; the answer then comes for the closed document and must leave the reopened file's code draft empty
    and its pane CRYSTAL's."""
    drv, base = app[0], app[1]
    st, _, codes = U.req(base, "api/setup/codes")
    assert st == 200 and codes["default"] != "qe", codes
    U.reset(drv)
    open_setup(drv)
    drv.execute_script(HELD_FORM)
    try:
        pick(drv, "#su-code-name", "qe")
        H.wait(drv, "return window.__formsHeld >= 1", 60)          # QE's answer is back and held
        drv.execute_script("window.__mace.closeAll(); Object.keys(localStorage).filter((k) => "
                           "k.startsWith('mace.gui.setup.')).forEach((k) => localStorage.removeItem(k))")
        assert drv.execute_script(CODE_DRAFTS) == []
        U.reset(drv)
        open_setup(drv)                                 # the same file again, its Setup ready
        assert drv.execute_script("return window.__formsOut") == 0, "the held answer came before the reopen"
        drv.execute_script("window.__releaseForms()")
        H.wait(drv, "return window.__formsOut >= 1 && window.__formsOut === window.__formsHeld", 30)
        # 3 s: the closed document's answer has come; a draft written meanwhile ends the look at once
        late = H._poll(lambda: drv.execute_script(CODE_DRAFTS), 3)
        assert late == [], f"a closed document's late form answer wrote its code draft: {late}"
        assert drv.execute_script("return document.querySelector('#su-code-name').value") == codes["default"]
        assert drv.execute_script("const s = window.__mace.setup.state(); return !!s && !s.code")   # CRYSTAL's state
    finally:
        drv.execute_script("if (window.__releaseForms) window.__releaseForms();"
                           " if (window.__realFetch) window.fetch = window.__realFetch")
    U.reset(drv)
    open_setup(drv)                                     # opens on CRYSTAL and reaches its ready state
    assert drv.execute_script("return document.querySelector('#su-code-name').value") != "qe"
    U.no_errors(drv)
