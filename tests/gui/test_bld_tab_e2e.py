"""The Build tab (PB-A5b; BUILDER BK87, BK88, BK91, §6.1, §6.2): the bottom panel's tab that shows the build
record of the document in focus or of the material selected in the Database view, row for row as
``record.display_rows`` (the function ``mace build show`` prints), the parent as a link, Rebuild, and the
Save to materials.db and Save as Class dialogs. Checked through the real `mace gui` child process in Firefox
and, when a chromedriver is found, in Chromium; the fake kinds come from tests/gui/bld_tab_fake_kinds.py.

Sources of the expected values (V2): rows from ``mace.builder.record.display_rows`` on the record the
document carries (``doc.meta.provenance.build``) or the database holds (``MaterialDatabase.get_build_record``);
a held build's rows from ``builder/record`` (test_bld_save_api.py pins that answer to ``display_rows``); the
default id from ``mace.builder.store.default_id``; the busy text from ``str(mace.gui.dbwriters.WriterBusy(owner))``
with the owner BK58 names ("Builder " + the kind's title); verdicts from ``record.VERDICTS``; BK37's refusal from
``record.rebuild`` run in this process on the served copy (the path as the record keeps it); the atom bound
from ``mace.gui.editor.MAX_ATOMS``; the budget constant from test_builder_entry_e2e.py (its ``20 * 1024``);
nanotube atoms from the chirality formula (armchair (n, n): 4n per cell, test_bld_dialog_e2e.py); the
grayed and placeholder texts from builder_manifest.js and panelctx.js's rule (``No {thing}: {title} is ...``).
"""
import gzip
import json
import os
import re
import shutil
import threading
from pathlib import Path

import pytest

import guiharness as H
import p4util as U

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
pytest.importorskip("ase")

GUI_DIR = Path(__file__).resolve().parent
STATIC = H.REPO_ROOT / "mace" / "gui" / "static"
KINDS_MODULE = "bld_tab_fake_kinds"
MGO = "structures/MgO.cif"
COPY = "structures/MgO_tabcopy.cif"
TAB = ".bottom-pane.build"


def _chromium_ready_or_skip():
    driver = os.environ.get("MACE_GUI_CHROMEDRIVER") or shutil.which("chromedriver")
    binary = os.environ.get("MACE_GUI_CHROME") or next((shutil.which(n) for n in H.CHROME_NAMES if shutil.which(n)),
                                                      None)
    if not (driver and binary):
        pytest.skip("[needs Chromium] no chromedriver or no Chromium-family browser found "
                    "(set MACE_GUI_CHROMEDRIVER and MACE_GUI_CHROME)")


def _chromium_or_skip():
    _chromium_ready_or_skip()
    return H.chromium()


@pytest.fixture(scope="module", params=["firefox", "chromium"])
def served(request, tmp_path_factory):
    """One served folder, database and server per browser: a save the first browser made (a default id, BK45)
    would otherwise refuse the second browser's save of the same name."""
    if request.param == "chromium":
        _chromium_ready_or_skip()
    tmp = tmp_path_factory.mktemp("bldtab")
    root, xdg = H.examples_copy(tmp), tmp / "xdg"
    shutil.copyfile(root / MGO, root / COPY)
    extra = dict(MACE_GUI_TEST_HOOKS="1", MACE_GUI_NO_WARMUP="1", MACE_GUI_MAX_WORKERS="2",
                 MACE_GUI_TEST_BUILDER_KINDS=KINDS_MODULE, PYTHONPATH=str(GUI_DIR), XDG_DATA_HOME=str(tmp / "xdgdata"),
                 MACE_CONFIG_DIR=str(tmp / "cfg"), MACE_SITE_CONFIG=str(tmp / "site.toml"))
    proc, base, _ = H.start_server(root, xdg, **extra)
    yield {"base": base, "root": root, "proc": proc, "tmp": tmp, "browser": request.param}
    proc.terminate()
    proc.wait(timeout=15)


@pytest.fixture(scope="module")
def browser(served):
    drv = H.firefox() if served["browser"] == "firefox" else _chromium_or_skip()
    try:
        H.load(drv, served["base"])
        yield drv
    finally:
        drv.quit()


CLEAR = "Object.keys(localStorage).filter((k) => k.startsWith('mace.gui.builder.')).forEach((k) => localStorage.removeItem(k))"


@pytest.fixture
def page(browser, served):
    drv = browser
    drv.execute_script(CLEAR)
    drv.execute_script("window.__mace.closeAll(); document.querySelectorAll('dialog[open]').forEach((d) => d.close())")
    U.reset(drv)
    H.wait(drv, "return window.__mace.commands.some((c) => c.id === 'build.nano.tube')", 60)
    return drv


# ---------------------------------------------------------------- helpers

def _post(served, route, body):
    return U.post(served["base"], "api/" + route, body)


def _rows(record_dict):
    from mace.builder import record as R
    from mace.core.structure import BuildRecord
    # as the tab shows them: the parent's fingerprint by its first 12 characters (U-063)
    return [[k, v[:12] + "…" if k == "Parent" and len(v) > 13 else v]
            for k, v in R.display_rows(BuildRecord.from_dict(record_dict))]


def _db_record(served, mid):
    from mace.database.materials import MaterialDatabase
    root = served["root"]
    return MaterialDatabase(str(root / "materials.db"), ase_db_path=str(root / "structures.db")).get_build_record(mid)


def build(drv, kind, fields=None, timeout=90):
    """Build `kind` through its generic dialog (PB-A5a) and wait for the new document."""
    drv.execute_script("window.__mace.run(arguments[0])", f"build.{kind}")
    sel = f"builder-{kind}"
    H.wait(drv, "const d = document.getElementById(arguments[0]); return d && d.open", 20, sel)
    for key, value in (fields or {}).items():
        drv.execute_script("""const d = document.getElementById(arguments[0]), i = d.querySelector('#sf-' + arguments[1].replace(/[^A-Za-z0-9_-]/g, '_'));
            i.value = arguments[2]; i.dispatchEvent(new Event('input', {bubbles: true})); i.dispatchEvent(new Event('change', {bubbles: true}))""",
                           sel, key, str(value))
    H.wait(drv, "const d = document.getElementById(arguments[0]); return d && !d.querySelector('.bld-go').disabled", 60, sel)
    before = len(drv.execute_script("return window.__mace.docs()"))
    drv.execute_script("document.getElementById(arguments[0]).querySelector('.bld-go').click()", sel)
    H.wait(drv, "return window.__mace.docs().length === arguments[0] && !!window.__mace.doc()", timeout, before + 1)
    return drv.execute_script("const d = window.__mace.doc(); return {title: d.title, held: d.held || null, meta: d.meta || null}")


def build_on(drv, kind, timeout=90):
    """A kind on the open structure (the shared frame)."""
    drv.execute_script("window.__mace.run(arguments[0])", f"build.{kind}")
    H.wait(drv, "const f = window.__mace.builderFrame(); return f && f.id === arguments[0] && !f.busy && !f.goDisabled", 30, kind)
    before = len(drv.execute_script("return window.__mace.docs()"))
    drv.execute_script("document.querySelector('dialog.builder-dialog[open] .bld-go').click()")
    H.wait(drv, "return window.__mace.docs().length === arguments[0] && !!window.__mace.doc()", timeout, before + 1)
    return drv.execute_script("const d = window.__mace.doc(); return {title: d.title, held: d.held || null, meta: d.meta || null}")


def show_tab(drv):
    drv.execute_script("document.querySelector('.bottom-tab[data-bottom=\"build\"]').click()")
    H.wait(drv, f"return document.querySelector('{TAB}').classList.contains('active')", 10)


def tab_rows(drv, timeout=60):
    H.wait(drv, f"return document.querySelectorAll('{TAB} .bt-rows tr').length > 0", timeout)
    return drv.execute_script(f"""return [...document.querySelectorAll('{TAB} .bt-rows tr')].map((tr) =>
        [tr.querySelector('th').textContent, tr.querySelector('td').textContent])""")


def tab_button(drv, label):
    """Click a button of the tab's bar as a pointer would (the button takes the focus first)."""
    drv.execute_script(f"const b = [...document.querySelectorAll('{TAB} .bt-bar button')].find((x) => x.textContent === arguments[0]); b.focus(); b.click()", label)


def verdict(drv, timeout=120):
    H.wait(drv, f"return !!document.querySelector('{TAB} .bt-verdict [data-verdict]') || !!document.querySelector('{TAB} .bt-verdict .err')", timeout)
    return drv.execute_script(f"""const b = document.querySelector('{TAB} .bt-verdict');
        const v = b.querySelector('[data-verdict]');
        return {{verdict: v ? v.dataset.verdict : null, refusals: [...b.querySelectorAll('.bt-refusals li')].map((li) => li.textContent),
                 text: b.textContent}}""")


def rebuild(drv):
    drv.execute_script(f"const v = document.querySelector('{TAB} .bt-verdict'); if (v) v.remove()")
    tab_button(drv, "Rebuild")
    return verdict(drv)


def show_in_db(drv, mid, timeout=60):
    """The save toast's Show in Database: the Database view on the material, selected."""
    H.wait(drv, """return [...document.querySelectorAll('#toasts > *')].some((t) => t.textContent.includes('Saved ' + arguments[0] + ' ')
        && [...t.querySelectorAll('.acts button')].some((b) => b.textContent === 'Show in Database'))""", 20, mid)
    drv.execute_script("""const t = [...document.querySelectorAll('#toasts > *')].find((x) => x.textContent.includes('Saved ' + arguments[0] + ' '));
        [...t.querySelectorAll('.acts button')].find((b) => b.textContent === 'Show in Database').click()""", mid)
    H.wait(drv, "const d = window.__mace.doc(); return d && d.kind === 'db' && window.__mace.ctx().selectedMaterial", timeout)
    H.wait(drv, f"return document.querySelector('{TAB} .bt-title') && document.querySelector('{TAB} .bt-title').textContent === 'Build record of ' + arguments[0]", 30, mid)


def save_via_dialog(drv, name):
    tab_button(drv, "Save…")
    H.wait(drv, "const d = document.getElementById('bt-save'); return d && d.open", 10)
    drv.execute_script("const i = document.getElementById('bt-save-name'); i.value = arguments[0]", name)
    drv.execute_script("document.querySelector('#bt-save [data-act=\"go\"]').click()")
    H.wait(drv, "const d = document.getElementById('bt-save'); return !d.open", 60)


# ---------------------------------------------------------------- 1. boot and budget (smoke)

def _budget():
    """The constant of test_builder_entry_e2e.py's budget check (`<= 20 * 1024`), read from its source."""
    src = (GUI_DIR / "test_builder_entry_e2e.py").read_text()
    m = re.search(r"assert own \+ frame \+ css <= (\d+) \* (\d+)", src)
    assert m, "the budget line of test_builder_entry_e2e.py moved"
    return int(m.group(1)) * int(m.group(2))


def _gz(rel):
    return len(gzip.compress((STATIC / rel).read_bytes(), 9))


@pytest.mark.guismoke
def test_boot_loads_no_build_tab_and_the_budget_holds(browser, served):
    drv = browser
    H.load(drv, served["base"])
    H.wait(drv, "return window.__mace.commands.some((c) => c.id === 'build.nano.tube')", 60)
    names = drv.execute_script("return performance.getEntriesByType('resource').map((r) => r.name)")
    assert not [n for n in names if "builder_tab.js" in n], "the Build tab loaded at boot"
    tab, css = _gz("js/lazy/builder_tab.js"), _gz("css/builders.css")
    print(f"BK88 builder_tab.js {tab} + builders.css {css} = {tab + css} <= {_budget()} bytes gzip -9")
    assert tab + css <= _budget()
    util = _gz("js/lazy/builder_util.js")
    for f in ("builder_dialog.js", "supercell_dialog.js", "slab_dialog.js", "defect_dialog.js", "clean_panel.js"):
        assert _gz(f"js/lazy/{f}") + util + css <= _budget(), f
    assert drv.execute_script("return document.querySelectorAll('.bottom-tab[data-bottom=\"build\"]').length") == 1
    U.no_errors(drv)


# ---------------------------------------------------------------- 2. the tab (smoke)

@pytest.mark.guismoke
def test_the_tab_shows_display_rows_of_the_document(page, served):
    drv = page
    doc = build(drv, "nano.tube")
    rec = doc["meta"]["provenance"]["build"]
    show_tab(drv)
    assert tab_rows(drv) == _rows(rec)
    assert drv.execute_script(f"return !document.querySelector('{TAB}').classList.contains('pc-empty')")
    # a structure not made with the Builder: the panel context's placeholder
    U.open_doc(drv, MGO)
    H.wait(drv, f"return document.querySelector('{TAB}').classList.contains('pc-empty')", 10)
    head = drv.execute_script(f"return document.querySelector('{TAB} .pc-ph-t').textContent")
    assert head == "No build record: this is a structure.", head
    sub = drv.execute_script(f"return document.querySelector('{TAB} .pc-ph-s').textContent")
    assert sub == "The Build tab applies to structures made with the Builder, and materials saved from one (select it in the Database view)."
    # back to the tube: its rows again; the Properties tab still opens as before
    drv.execute_script("window.__mace.activate(0)")
    assert tab_rows(drv) == _rows(rec)
    drv.execute_script("document.querySelector('.bottom-tab[data-bottom=\"properties\"]').click()")
    H.wait(drv, "return document.querySelector('.bottom-pane.properties').classList.contains('active')", 10)
    U.no_errors(drv)


# ---------------------------------------------------------------- 3. save (smoke)

@pytest.mark.guismoke
def test_save_dialog_defaults_save_and_the_database_view(page, served):
    from mace.builder import store
    from mace.core.structure import BuildRecord
    drv = page
    doc = build(drv, "nano.tube", {"tube.n": 4})
    rec = doc["meta"]["provenance"]["build"]
    want_id = store.default_id(BuildRecord.from_dict(rec))
    show_tab(drv)
    tab_rows(drv)
    drv.execute_script("window.__dbChanged = []; document.addEventListener('mace-db-changed', (e) => window.__dbChanged.push(e.detail))")
    tab_button(drv, "Save…")
    H.wait(drv, "const d = document.getElementById('bt-save'); return d && d.open", 10)
    got = drv.execute_script("""return {name: document.getElementById('bt-save-name').value, ph: document.getElementById('bt-save-name').placeholder,
        db: document.getElementById('bt-save-db').value, folder: document.getElementById('bt-save-folder').value,
        focus: document.activeElement.id}""")
    assert got == {"name": "", "ph": want_id, "db": "materials.db", "folder": ".", "focus": "bt-save-name"}, got
    # Esc closes it and focus goes back to Save…
    drv.execute_script("document.activeElement.dispatchEvent(new KeyboardEvent('keydown', {key: 'Escape', bubbles: true, cancelable: true}))")
    H.wait(drv, "return !document.getElementById('bt-save').open", 10)
    H.wait(drv, "return document.activeElement && document.activeElement.textContent === 'Save…'", 10)
    # it fits 1024 x 640 with Save in sight
    H.set_viewport(drv, 1024, 640)
    tab_button(drv, "Save…")
    H.wait(drv, "const d = document.getElementById('bt-save'); return d && d.open", 10)
    r = drv.execute_script("const r = document.getElementById('bt-save').getBoundingClientRect(); return [r.left, r.top, r.right, r.bottom, innerWidth, innerHeight]")
    assert r[0] >= 0 and r[1] >= 0 and r[2] <= r[4] and r[3] <= r[5], r
    assert drv.execute_script("const r = document.querySelector('#bt-save [data-act=\"go\"]').getBoundingClientRect(); return r.width > 0 && r.bottom <= innerHeight")
    drv.execute_script("document.querySelector('#bt-save [data-act=\"go\"]').click()")
    H.wait(drv, "return !document.getElementById('bt-save').open", 60)
    H.wait(drv, "return window.__dbChanged.length === 1", 10)
    assert drv.execute_script("return window.__dbChanged[0]") == {"db": "materials.db"}
    assert _db_record(served, want_id).to_dict() == BuildRecord.from_dict(rec).to_dict()          # BK47
    # the toast's Show in Database: the Database view on the material, and the tab shows its record
    show_in_db(drv, want_id)
    assert drv.execute_script(f"return document.querySelector('{TAB}').classList.contains('active')")
    assert tab_rows(drv) == _rows(rec)                                                          # DB <-> GUI parity
    U.no_errors(drv)


# ---------------------------------------------------------------- 4. busy

def test_save_shows_the_409_reason_and_stays_open(page, served):
    from mace.gui import dbwriters
    drv = page
    owner = "Builder Fake finish"                       # BK58: "Builder " + kind.title (bld_fake_kinds)
    build(drv, "nano.tube", {"tube.n": 3})
    show_tab(drv)
    tab_rows(drv)
    tab_button(drv, "Save…")
    H.wait(drv, "const d = document.getElementById('bt-save'); return d && d.open", 10)
    drv.execute_script("document.getElementById('bt-save-name').value = 'tube-busy-gui'")
    held = {}

    def hold():
        held["answer"] = _post(served, "builder/run/test.fakefinish", {"params": {"fakefinish.hold_s": 8}, "db": "materials.db"})
    t = threading.Thread(target=hold)
    t.start()
    try:
        H._poll(lambda: U.req(served["base"], "api/db/stamp?path=materials.db")[2].get("building") == owner, 30)
        drv.execute_script("document.querySelector('#bt-save [data-act=\"go\"]').click()")
        H.wait(drv, "const e = document.querySelector('#bt-save .bld-error'); return e && !e.hidden && e.textContent", 30)
        text = drv.execute_script("return document.querySelector('#bt-save .bld-error').textContent")
        assert text == str(dbwriters.WriterBusy(owner)), text
        assert drv.execute_script("return document.getElementById('bt-save').open")
    finally:
        t.join(60)
    assert held["answer"][0] == 200, held["answer"]
    drv.execute_script("document.getElementById('bt-save').close()")
    U.no_errors(drv)


# ---------------------------------------------------------------- 5. the parent link

def test_the_parent_row_opens_the_source_file(page, served):
    drv = page
    U.open_doc(drv, MGO)
    build_on(drv, "test.dlgsource")
    show_tab(drv)
    rows = dict((k, v) for k, v in tab_rows(drv))
    assert "Parent" in rows, rows
    link = drv.execute_script(f"const b = document.querySelector('{TAB} tr[data-label=\"Parent\"] .bt-link'); return b && b.textContent")
    assert link == rows["Parent"]
    drv.execute_script(f"document.querySelector('{TAB} tr[data-label=\"Parent\"] .bt-link').click()")
    H.wait(drv, "const d = window.__mace.doc(); return d && d.path === arguments[0]", 20, MGO)
    # the nanotube has no parent: no link (a new document opens on the Atoms tab)
    build(drv, "nano.tube", {"tube.n": 2})
    show_tab(drv)
    tab_rows(drv)
    assert not drv.execute_script(f"return !!document.querySelector('{TAB} .bt-link')")
    U.no_errors(drv)


# ---------------------------------------------------------------- 6. rebuild

def test_rebuild_reports_same_and_bk37s_refusal(page, served, monkeypatch):
    from mace.builder import record as R
    from mace.core.structure import BuildRecord
    import test_bld_save_api as A
    drv = page
    assert {"same", "refused"} <= set(R.VERDICTS)
    build(drv, "nano.tube", {"tube.n": 5})
    show_tab(drv)
    tab_rows(drv)
    assert rebuild(drv)["verdict"] == "same"
    save_via_dialog(drv, "tube-tab-rebuild")
    show_in_db(drv, "tube-tab-rebuild")
    tab_rows(drv)
    assert rebuild(drv)["verdict"] == "same"
    # the source fake on a copy of MgO.cif, saved; then the copy changes (BK37)
    U.open_doc(drv, COPY)
    doc = build_on(drv, "test.dlgsource")
    rec = doc["meta"]["provenance"]["build"]
    show_tab(drv)
    tab_rows(drv)
    save_via_dialog(drv, "mgo-tab-copy")
    show_in_db(drv, "mgo-tab-copy")
    tab_rows(drv)
    assert rebuild(drv)["verdict"] == "same"
    root = served["root"]
    with open(root / COPY, "a") as fh:
        fh.write("# changed after the build\n")
    monkeypatch.chdir(root)                       # BK37's own text, with the path as the record keeps it
    want = R.rebuild(BuildRecord.from_dict(rec), registry=A._registry()).refusals[0].reason
    out = rebuild(drv)
    assert out["verdict"] == "refused" and out["refusals"] == [want], out
    assert str(root) not in out["text"]                                           # M16: no absolute path
    U.no_errors(drv)


# ---------------------------------------------------------------- 7. save as class

def test_save_as_class_defaults_writes_and_lists(page, served):
    drv = page
    build(drv, "nano.tube", {"tube.n": 7})
    show_tab(drv)
    tab_rows(drv)
    root = served["root"]
    lib = root / ".mace" / "builder" / "classes"
    have = {p.name for p in lib.glob("*.json")} if lib.is_dir() else set()
    tab_button(drv, "Save as Class…")
    H.wait(drv, "const d = document.getElementById('bt-class'); return d && d.open", 20)
    got = drv.execute_script("""const v = (id) => document.getElementById(id).value;
        return {name: v('bt-class-name'), version: v('bt-class-version'), base: v('bt-class-base'), library: v('bt-class-library'),
                sites: v('bt-class-sites'), mods: v('bt-class-allowed_modifications'), enumerate: v('bt-class-enumerate')}""")
    versions = [int(re.match(r"nano-tube@(\d+)\.json$", n).group(1)) for n in have if re.match(r"nano-tube@(\d+)\.json$", n)]
    want_v = str(max(versions, default=0) + 1)
    assert got == {"name": "nano-tube", "version": want_v, "base": "recipe", "library": "project",
                   "sites": "[]", "mods": "[]", "enumerate": ""}, got
    # Advanced JSON that does not parse: refused in the dialog, before any request
    t0 = H.now_ms(drv)
    drv.execute_script("document.getElementById('bt-class-sites').value = '[1,'; document.querySelector('#bt-class [data-act=\"go\"]').click()")
    H.wait(drv, "const e = document.querySelector('#bt-class .bld-error'); return e && !e.hidden && e.textContent.startsWith('sites: not JSON')", 10)
    assert not H.requests_since(drv, t0, "api/builder/classes")
    drv.execute_script("document.getElementById('bt-class-sites').value = '[]'; document.querySelector('#bt-class [data-act=\"go\"]').click()")
    H.wait(drv, "return !document.getElementById('bt-class').open", 30)
    path = lib / f"nano-tube@{want_v}.json"
    assert path.is_file()
    data = path.read_bytes()
    assert json.loads(data)["base"]["recipe"] == drv.execute_script("return window.__mace.doc().meta.provenance.build.recipe")
    # the listing shows it; the same class again (same version, same content) is no error and leaves the file
    tab_button(drv, "Save as Class…")
    H.wait(drv, "const d = document.getElementById('bt-class'); return d && d.open", 20)
    tags = drv.execute_script("return [...document.querySelectorAll('#bt-class .bt-classes tr td:first-child')].map((t) => t.textContent)")
    assert f"nano-tube@{want_v}" in tags, tags
    assert drv.execute_script("return document.getElementById('bt-class-version').value") == str(int(want_v) + 1)
    drv.execute_script("document.getElementById('bt-class-version').value = arguments[0]; document.querySelector('#bt-class [data-act=\"go\"]').click()", want_v)
    H.wait(drv, "return !document.getElementById('bt-class').open", 30)
    assert path.read_bytes() == data
    U.no_errors(drv)


# ---------------------------------------------------------------- 9. a held build and a reload (M15)

def test_a_held_build_and_a_restored_draft_show_their_rows(page, served):
    from mace.gui import editor
    drv = page
    n, length = 50, 30                                 # armchair (n, n): 4n atoms per cell
    assert 4 * n * length > editor.MAX_ATOMS
    doc = build(drv, "nano.tube", {"tube.n": n, "tube.length": length}, timeout=240)
    assert doc["held"], doc
    show_tab(drv)
    rows = tab_rows(drv)
    st, _, want = _post(served, "builder/record", {"source": {"held": doc["held"]}})
    assert st == 200, want
    assert rows == want["rows"] and want["held"] is True
    assert dict(rows)["Kind"] == "nano.tube"
    # a built tube, reloaded: its draft comes back with its record (M15) and saves while unedited
    drv.execute_script("window.__mace.closeAll()")
    tube = build(drv, "nano.tube", {"tube.n": 6})
    rec = tube["meta"]["provenance"]["build"]
    drv.execute_script("window.__mace.drafts.flush()")
    H.load(drv, served["base"])
    H.wait(drv, "const b = document.getElementById('draft-banner'); return b && !b.hidden", 20)
    drv.execute_script("document.querySelector('#draft-banner [data-v=\"restore\"]').click()")
    H.wait(drv, "const d = window.__mace.doc(); return d && d.meta && d.meta.provenance && d.meta.provenance.build", 30)
    show_tab(drv)
    assert tab_rows(drv) == _rows(rec)
    save_via_dialog(drv, "tube-restored-gui")
    assert _db_record(served, "tube-restored-gui") is not None
    U.no_errors(drv)


# ---------------------------------------------------------------- 10. the Parameters row as built (M17)

def test_the_parameters_row_is_display_rows_as_built(page, served):
    """UX-BLD1 §1.5 (M17): a real kind's parameters one row each, its atoms counted from 1 as the dialog shows
    them (atoms 1 and 2 of MgO.cif are its indices 0 and 1, ``schema._surface``), the record stored 0-based; and
    no Build-tab text names the served folder's absolute path (M16)."""
    drv = page
    U.open_doc(drv, MGO)
    drv.execute_script("window.__mace.editor.select([0, 1], 'replace')")
    H.wait(drv, "return window.__mace.menuReason('build.fragment.remove') === ''", 10)
    drv.execute_script("window.__mace.run('build.fragment.remove')")
    H.wait(drv, "const f = window.__mace.builderFrame(); return f && f.id === 'fragment.remove' && !f.busy && !f.goDisabled", 30)
    drv.execute_script("""const c = document.querySelector('dialog.builder-dialog[open] #sf-remove_clean');
        c.checked = false; c.dispatchEvent(new Event('input', {bubbles: true})); c.dispatchEvent(new Event('change', {bubbles: true}))""")
    H.wait(drv, "const f = window.__mace.builderFrame(); return f && !f.busy && !f.goDisabled", 30)
    drv.execute_script("document.querySelector('dialog.builder-dialog[open] .bld-result [data-r=new]').click()")  # This structure is the default
    before = len(drv.execute_script("return window.__mace.docs()"))
    drv.execute_script("document.querySelector('dialog.builder-dialog[open] .bld-go').click()")
    H.wait(drv, "return window.__mace.docs().length === arguments[0] && !!window.__mace.doc()", 90, before + 1)
    rec = drv.execute_script("return window.__mace.doc().meta.provenance.build")
    show_tab(drv)
    got = tab_rows(drv)
    rows = dict((k, v) for k, v in got)
    assert got == _rows(rec)
    assert rows["Atoms to remove"] == "1, 2" and rows["Cap"] == "Hydrogen" and rows["MACE Clean"] == "No", rows
    assert "Parameters" not in rows
    assert rows["Options"] == "Atoms to remove 1, 2; MACE Clean No", rows
    assert json.loads(rec["recipe"])["params"]["remove.atoms"] == [0, 1]          # stored 0-based (M17)
    text = drv.execute_script(f"return document.querySelector('{TAB}').textContent")
    assert str(served["root"]) not in text and str(served["root"].resolve()) not in text
    U.no_errors(drv)
