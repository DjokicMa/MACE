"""The renderer draws CRYSTAL's adapted Setup form (UXR2-SF1 row 0): the mace.optionform/1 document of a Setup run
(the pane's own result, ``optionform``) and the modules' forms (elastic/modes, phonopy/info) each go through
schema_form.js's render into a page element with no page error and one row per field. The pane itself still draws
from ``form`` (SF2 mounts the document)."""
import pytest

import guiharness as H
import p4util as U

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
pytest.importorskip("ase")

CIF = "structures/MgO.cif"
SF = "const SF = await import(document.querySelector('script[src*=\"/js/shell.js\"]').src.replace('shell.js', 'setup/schema_form.js'));"
READY = """const m = window.__mace.setup, a = window.__mace.activeDoc(); if (!m || !a) return false;
    const subj = m.subject(); if (!subj || subj.id !== (a.setupFor || a.id)) return false;
    const s = m.state(); return s && s.result && !s.busy && !s.pendingRun"""
# draw one document into a new element: {rows: .sf-field count, fields: the document's, error: a thrown one}
DRAW = "const done = arguments[arguments.length - 1]; (async () => {" + SF + """
    const host = document.createElement('div'); host.id = 'sf1-probe'; document.body.appendChild(host);
    const doc = arguments[0];
    const form = SF.render(host, doc, {}, () => {});
    const out = {rows: host.querySelectorAll('.sf-field').length, fields: doc.fields.length,
                 refused: !!host.querySelector('.sf-refused'), sections: host.querySelectorAll('.sf-sec').length};
    if (form && form.destroy) form.destroy();
    host.remove(); return out; })().then(done, (e) => done({error: String(e && e.stack || e)}));"""


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    a = U.start_app(tmp_path_factory.mktemp("sf1_renderer"))
    try:
        yield a
    finally:
        U.stop_app(a)


def test_the_setup_runs_document_draws_one_row_per_field(app):
    drv = app[0]
    U.reset(drv)
    drv.execute_script("""try { Object.keys(localStorage).filter((k) => k.startsWith('mace.gui.setup.')).forEach((k) => localStorage.removeItem(k)); } catch (e) {}""")
    U.open_doc(drv, CIF)
    drv.execute_script("window.__mace.run('calc.setup', {open: true})")
    H.wait(drv, READY, 120)
    doc = drv.execute_script("return window.__mace.setup.state().result.optionform")
    assert doc and doc["schema"] == "mace.optionform/1" and len(doc["fields"]) > 20, doc
    got = drv.execute_async_script(DRAW, doc)
    # a section with a note and no field (Spin-orbit coupling of an optimization) is drawn too (SF2a)
    held = {f["section"] for f in doc["fields"]}
    assert got == {"rows": len(doc["fields"]), "fields": len(doc["fields"]), "refused": False,
                   "sections": len([s for s in doc["sections"] if s["id"] in held or s.get("note")])}, got
    # the pane draws the form document (SF2a)
    assert drv.execute_script("return !!document.querySelector('#inspector .setup .sf-field')")
    U.no_errors(drv)


def test_the_module_forms_draw_one_row_per_field(app):
    drv, base = app[0], app[1]
    st, _, modes = U.req(base, "api/elastic/modes")
    assert st == 200 and sorted(modes["forms"]) == ["CPHF", "ELASTIC", "EOS", "QHA"], modes.keys()
    st, _, info = U.req(base, "api/phonopy/info")
    assert st == 200 and info["form"]["fields"], info
    for doc in list(modes["forms"].values()) + [info["form"]]:
        got = drv.execute_async_script(DRAW, doc)
        assert got == {"rows": len(doc["fields"]), "fields": len(doc["fields"]), "refused": False, "sections": 1}, \
            (doc["subject"], got)
    U.no_errors(drv)
