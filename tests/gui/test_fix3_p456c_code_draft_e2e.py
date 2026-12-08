"""Row Q2-1 (BARRIER-FIX2-P456 answer 2; driven at f700e2424 on Firefox and Chromium): a pick in Setup's Code row
carries the previous code's calculation and method, and the first form answer after the pick drops what the new code
does not offer. When the document closed before that answer (fdf576dde drops a closed document's answer), the stored
code draft kept the carried values without the pick's mark, so the same file reopened on them: LAMMPS's MD with UFF
reopened as QE with "QE does not run MD (it runs: SP, OPT)", UFF "(not available)" and the launch row disabled. The
draft keeps the mark, and the reopened pane's first answer drops them as the pane left open does.

QE then LAMMPS (the other direction) carries nothing LAMMPS refuses: QE's calculations here (SP, OPT) are LAMMPS's
too, and QE's functional is a form value, not a carried axis. The structure is the suite's diamond_opt.cif (3D)."""
import pytest

import guiharness as H
import p4util as U
from test_setup_code_switch import CMD, CODE, FORM, app, code_pane, form  # noqa: F401  (app: the module fixture)
from test_setup_renderer import pick

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
pytest.importorskip("ase")

PATH = "diamond_opt.cif"
# the page's fetch holds every setup/form answer that has come back until window.__releaseForms(); __formsHeld counts
# the answers held, __formsOut the ones let through
HELD_FORM = """window.__realFetch = window.__realFetch || window.fetch; window.__formsHeld = 0; window.__formsOut = 0;
    let open = null; const gate = new Promise((ok) => { open = ok; }); window.__releaseForms = () => open();
    window.fetch = (u, o) => window.__realFetch(u, o).then((r) => {
      if (!String(u).includes('setup/form')) return r;
      window.__formsHeld += 1;
      return gate.then(() => { window.__formsOut += 1; return r; });
    });"""
RELEASE = "if (window.__releaseForms) window.__releaseForms(); if (window.__realFetch) window.fetch = window.__realFetch"
CODE_DRAFTS = """const o = {}; Object.keys(localStorage).filter((k) => k.startsWith('mace.gui.setup.') && k.endsWith('.code'))
    .forEach((k) => { o[k] = JSON.parse(localStorage.getItem(k)); }); return o;"""
AXIS = "const c = window.__mace.setup.state().code; return ((c.form.subject || {}).axes || {})[arguments[0]] || []"


def method(drv, name):
    """Pick `name` in the force-field row (the Method axis row of LAMMPS's form) and wait for the next form."""
    drv.execute_script("window.__suOld = window.__mace.setup.state().code.form")
    assert drv.execute_script("""const s = document.querySelector('#inspector .sf-axis[data-axis=method] select');
        if (!s) return false;
        const i = [...s.options].findIndex((o) => o.value === arguments[0] || o.textContent.trim().endsWith(' - ' + arguments[0]));
        if (i < 0) return false;
        s.selectedIndex = i; s.dispatchEvent(new Event('change', {bubbles: true})); return true;""", name), name
    H.wait(drv, "return window.__mace.setup.state().code.form !== window.__suOld", 60)
    return form(drv)


def reopen(drv):
    """The same file again with Setup's drafts kept, as a user reopens it."""
    U.open_doc(drv, PATH)
    drv.execute_script("if (!document.querySelector('#inspector .setup')) window.__mace.run('calc.setup', {open: true})")
    H.wait(drv, "return !!document.querySelector('#inspector .setup')", 30)


def lammps_md_uff(drv):
    """LAMMPS on diamond_opt.cif with MD and UFF, which QE does not run."""
    U.reset(drv)
    code_pane(drv, PATH, code="lammps", calc_type="MD")
    method(drv, "UFF")
    c = drv.execute_script(CODE)
    assert (c["name"], c["calc_type"], c["method"]) == ("lammps", "MD", "UFF"), c


def test_a_reopened_code_draft_drops_what_the_picked_code_does_not_offer(app):
    drv = app[0]
    lammps_md_uff(drv)
    drv.execute_script(HELD_FORM)
    try:
        pick(drv, "#su-code-name", "qe")
        H.wait(drv, "return window.__formsHeld >= 1", 60)          # QE's first answer is back and held
        drv.execute_script("window.__mace.closeAll()")
        reopen(drv)
        assert drv.execute_script("return window.__formsOut") == 0, "the held answer came before the reopen"
        drv.execute_script("window.__releaseForms()")
        f = form(drv)
    finally:
        drv.execute_script(RELEASE)
    c = drv.execute_script(CODE)
    offered = [x["value"] for x in drv.execute_script(AXIS, "calc_type") if x["offered"]]
    # what QE does not offer is gone; QE's own first calculation and the method its form resolves take their place
    assert c["name"] == "qe" and c["calc_type"] in offered and c["calc_type"] != "MD" and c["method"] is None, (c, offered)
    assert f["refusals"] == [] and not drv.execute_script(CMD)["error"], (f["refusals"], drv.execute_script(CMD))
    assert drv.execute_script("return document.querySelector('#su-code-name').value") == "qe"
    drafts = list(drv.execute_script(CODE_DRAFTS).values())
    assert [(d["name"], d["calc_type"], d["method"]) for d in drafts] == [("qe", c["calc_type"], None)], drafts
    U.no_errors(drv)


def test_the_pane_left_open_drops_them_the_same_way(app):
    """The reference: the same pick with the document left open."""
    drv = app[0]
    lammps_md_uff(drv)
    drv.execute_script("window.__suOld = window.__mace.setup.state().code.form")
    pick(drv, "#su-code-name", "qe")
    H.wait(drv, "const c = window.__mace.setup.state().code; return c.name === 'qe' && !!c.form"
                " && c.form !== window.__suOld", 60)
    f = form(drv)
    c = drv.execute_script(CODE)
    offered = [x["value"] for x in drv.execute_script(AXIS, "calc_type") if x["offered"]]
    assert c["calc_type"] in offered and c["calc_type"] != "MD" and c["method"] is None, (c, offered)
    assert f["refusals"] == [], f["refusals"]
    U.no_errors(drv)
