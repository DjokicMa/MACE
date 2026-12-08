"""U-059 (EXT2-12): a workflow's own database in the Explorer. A workflow records its steps in
<folder>/.mace_context_<id>/materials.db; the Explorer lists that file under the workflow's name ("<name> (workflow
database)", kind DB), it opens in the Database view titled with that name, and it is read-only in the GUI: Rename,
Move, Move to Trash, Update from Folder… and Extract Again refuse it with one sentence. Nothing else of a dot folder
is listed or opened. The real `mace gui` on a copy of examples/gui with three workflows written as the CLI writes
them (plan file, context database); the browser is MACE_GUI_BROWSER's (Firefox, or Chromium)."""
import hashlib
import json
import sqlite3

import pytest

import guiharness as H
import p4util as U

pytest.importorskip("selenium.webdriver")

WID = "workflow_20261015_100000_ab12"
WID2 = "workflow_20261016_090000_cd34"
WID3 = "workflow_20261017_080000_ef56"
CTX = f"wf/.mace_context_{WID}/materials.db"
READONLY = "diamond chain (workflow database) is the workflow's own record: MACE does not change it here."


def _plan(folder, wid, seq, mats, label=None):
    (folder / "workflow_configs").mkdir(parents=True, exist_ok=True)
    plan = {"workflow_id": wid, "created": "2026-10-15T10:00:00", "mode": "manual_progress", "input_type": "d12",
            "workflow_sequence": list(seq), "label": label,
            "input_files": {"d12": [str(folder / f"{m}.d12") for m in mats], "cif": []},
            "execution_settings": {"auto_progression": True}}
    (folder / "workflow_configs" / f"workflow_plan_{wid[len('workflow_'):]}.json").write_text(json.dumps(plan))


def _db(folder, wid, rows):
    from mace.database.materials import MaterialDatabase
    path = folder / f".mace_context_{wid}" / "materials.db"
    path.parent.mkdir(parents=True, exist_ok=True)
    MaterialDatabase(str(path))
    conn = sqlite3.connect(path)
    with conn:
        for i, r in enumerate(rows):
            conn.execute("INSERT INTO materials (material_id, formula, created_at, updated_at) VALUES (?,?,?,?)",
                         (r["mat"], r["mat"], "2026-10-15T10:00:00", "2026-10-15T10:00:00"))
            conn.execute(
                "INSERT INTO calculations (calc_id, material_id, calc_type, status, created_at, settings_json, "
                "error_type, error_message) VALUES (?,?,?,?,?,?,?,?)",
                (r["id"], r["mat"], r["type"], r["status"], f"2026-10-15T10:{i:02d}:00",
                 json.dumps({"workflow_id": wid}), r.get("etype"), r.get("emsg")))
    conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    conn.close()
    return path


def _md5(p):
    return hashlib.md5(p.read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("wfdb")
    root = H.examples_copy(tmp)
    wf = root / "wf"
    wf.mkdir()
    _plan(wf, WID, ["OPT", "SP"], ["diamond"], label="diamond chain")
    _db(wf, WID, [{"id": "diamond_OPT_1", "mat": "diamond", "type": "OPT", "status": "failed",
                   "etype": "INPUT_ERROR", "emsg": "ERROR **** INPUT **** keyword not recognized"}])
    (root / "materials.db").replace(wf / "materials.db")          # the folder's own database beside the workflow's
    (wf / f".mace_context_{WID}" / "other.txt").write_text("not for the Explorer\n")
    two = root / "two"
    two.mkdir()
    _plan(two, WID2, ["SP"], ["Si"], label="silicon")
    _db(two, WID2, [{"id": "Si_SP_1", "mat": "Si", "type": "SP", "status": "completed"}])
    _plan(two, WID3, ["SP"], ["MgO"])
    _db(two, WID3, [{"id": "MgO_SP_1", "mat": "MgO", "type": "SP", "status": "failed", "etype": "SCF_ERROR"}])
    a = U.start_app(tmp, root=root)
    try:
        yield a
    finally:
        U.stop_app(a)


def _gen(base):
    return U.req(base, "api/info")[2]["root_gen"]


def _files(base):
    return U.req(base, "api/files")[2]["files"]


def test_the_listing_names_each_workflow_database(app):
    base = app[1]
    rows = {f["path"]: f for f in _files(base)}
    e = rows.get(CTX)
    assert e, sorted(p for p in rows if "wf/" in p or "two/" in p)
    assert e["name"] == "diamond chain (workflow database)" and e["kind"] == "db"
    assert e["workflow"] == {"id": WID, "name": "diamond chain", "folder": "wf"}
    assert "wf/materials.db" in rows                                    # both databases of the folder
    # two contexts in one folder: two entries, each by its workflow's name (the id when the plan has no label)
    two = sorted(f["name"] for f in rows.values() if f["path"].startswith("two/.mace_context_"))
    assert two == ["silicon (workflow database)", f"{WID3} (workflow database)"], two
    # nothing else of a dot folder
    assert not [p for p in rows if "/." in p and not p.endswith("/materials.db")]


def test_file_operations_refuse_it(app):
    base, root = app[1], app[2]
    before = _md5(root / CTX)
    gen = _gen(base)
    for route, body in (("api/files/trash", {"paths": [CTX]}), ("api/files/rename", {"path": CTX, "name": "x.db"}),
                        ("api/files/move", {"paths": [CTX], "to": ""})):
        st, _, r = U.post(base, route, {**body, "root_gen": gen})
        assert st == 403 and r["error"] == READONLY, (route, st, r)
    assert _md5(root / CTX) == before and (root / CTX).is_file()


def test_writing_into_it_is_refused(app):
    base, root = app[1], app[2]
    before = _md5(root / CTX)
    gen = _gen(base)
    st, _, r = U.post(base, "api/db/build", {"folder": "wf", "db": CTX, "confirm": True, "root_gen": gen})
    assert st == 403 and r["error"] == READONLY, (st, r)
    st, _, r = U.post(base, "api/db/build/preview", {"folder": "wf", "db": CTX, "root_gen": gen})
    assert st == 403 and r["error"] == READONLY, (st, r)
    st, _, r = U.post(base, "api/properties/extract", {"path": "outputs/Si_sp.out", "db": CTX, "root_gen": gen})
    assert st == 403 and r["error"] == READONLY, (st, r)
    assert _md5(root / CTX) == before


def _crumbs(drv):
    return drv.execute_script("const c = document.querySelector('#db-host .dbx-crumbs'); return c ? c.innerText.replace(/\\s+/g, ' ').trim() : ''")


def test_the_explorer_entry_opens_the_database_view(app):
    drv = app[0]
    U.reset(drv)
    row = H.wait(drv, "return [...document.querySelectorAll('#file-list .file')].find((b) => b.dataset.path === arguments[0]) || null",
                 30, CTX)
    name = drv.execute_script("const n = arguments[0].querySelector('.nm'); return (n || arguments[0]).textContent", row)
    assert "diamond chain (workflow database)" in name, name
    row.click()
    H.wait(drv, "const d = window.__mace.doc(); return d && d.kind === 'db' && d.path === arguments[0]", 30, CTX)
    assert U.doc(drv)["title"] == "diamond chain (workflow database)"
    H.wait(drv, "return /diamond chain \\(workflow database\\)/.test(document.querySelector('#db-host .dbx-crumbs').innerText)", 20)
    # the folder's own materials.db is a document of its own, named by its file
    drv.execute_async_script("window.__mace.open('wf/materials.db').then(() => arguments[0](), () => arguments[0]())")
    H.wait(drv, "return /^materials\\.db/.test(document.querySelector('#db-host .dbx-crumbs').innerText.trim())", 20)
    U.no_errors(drv)


def test_open_workflow_database_on_a_calculation(app):
    """The call the Workflow view uses (f): openWorkflowDatabase(folder, {calcId}) on the failed step's page."""
    drv = app[0]
    U.reset(drv)
    err = drv.execute_async_script("""const done = arguments[0];
      const src = [...document.querySelectorAll('script[type=module]')].map((s) => s.src).find((s) => /\\/js\\/shell\\.js/.test(s))
        || [...performance.getEntriesByType('resource')].map((e) => e.name).find((n) => /\\/js\\/shell\\.js(\\?|$)/.test(n));
      import(src).then((m) => m.openWorkflowDatabase('wf', { calcId: 'diamond_OPT_1' })).then(() => done(null), (e) => done(String(e)));""")
    assert err is None, err
    H.wait(drv, "return /diamond_OPT_1|OPT/.test(document.querySelector('#db-host .dbx-crumbs').innerText) && document.querySelector('#db-host .dbx-view[data-view=calc]:not([hidden])')", 30)
    page = drv.execute_script("return document.querySelector('#db-host .dbx-view[data-view=calc]').innerText")
    assert "Failed" in page, page[:600]
    assert _crumbs(drv).startswith("diamond chain (workflow database)"), _crumbs(drv)
    assert U.doc(drv)["title"] == "diamond chain (workflow database)"
    U.no_errors(drv)


def test_nothing_else_of_the_dot_folder_opens(app):
    drv = app[0]
    U.reset(drv)
    drv.execute_async_script("window.__mace.open(arguments[0]).then(() => arguments[1](), () => arguments[1]())",
                             f"wf/.mace_context_{WID}/other.txt")
    H.wait(drv, "return [...document.querySelectorAll('#toasts > *')].map((t) => t.textContent).find((t) => /other\\.txt/.test(t)) || null", 15)
    assert not drv.execute_script("return window.__mace.docs().some((d) => String(d.path || d.srcPath || '').includes('other.txt'))")
