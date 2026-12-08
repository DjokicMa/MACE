"""The Build tab's routes (PB-A5b; BUILDER §4.4, §6.1, §6.2, BK47-BK49, BK53, BK91) through the real `mace gui`
child process and its pool workers, no browser: ``builder/record`` (the rows of ``record.display_rows``),
``builder/save`` (``store.save`` under the writer lock, 409 on ``WriterBusy``), ``builder/classes`` (GET and
POST), ``builder/rebuild`` (a pool task), and a kind's ``file`` value resolved inside the served folder.

Sources of the expected values (V2): rows from ``mace.builder.record.display_rows`` on the record the server
answered in the same document; ids from ``mace.builder.store.default_id``; refusal texts from
``mace.builder.store`` (``TAKEN_ID``), ``mace.builder.classes`` (``CONFLICT``, ``NAME_TEXT``),
``mace.gui.builder_routes`` (``NO_RECORD``, ``NO_MATERIAL_RECORD``, ``EDITED``, ``OUTSIDE``) and
``record.rebuild`` itself (BK37's text, made in this process with the served-relative path); verdicts from
``record.VERDICTS``; dimensionality labels from ``mace.core.dimensionality.DIM_LABELS``; ``WriterBusy``'s
text from ``mace.gui.dbwriters``; status codes are HTTP semantics (400 refused, 409 busy, 202 a task).
"""
import hashlib
import json
import os
import re
import shutil
import sqlite3
import threading
from pathlib import Path

import pytest

import guiharness as H
import p4util as U

pytest.importorskip("ase")
pytestmark = pytest.mark.gui

GUI_DIR = Path(__file__).resolve().parent
KINDS_MODULE = "bld_tab_fake_kinds"
M2 = [[2, 0, 0], [0, 2, 0], [0, 0, 2]]
MGO = "structures/MgO.cif"
# one build per periodicity (§2 (A) 2): 3D, 2D, 1D, 0D
FOUR = [("cell.supercell", {"source": {"path": MGO}, "params": {"supercell.matrix": M2}}, 3),
        ("cell.slab", {"source": {"path": MGO}, "params": {"slab.hkl": [1, 0, 0], "slab.layers": 2}}, 2),
        ("nano.tube", {"params": {}}, 1),
        ("nano.cluster", {"params": {"cluster.element": ["Cu"], "cluster.shells": 2}}, 0)]


@pytest.fixture(scope="module")
def served(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("bldsave")
    root = H.examples_copy(tmp)
    shutil.copyfile(root / MGO, root / "structures" / "MgO_copy.cif")
    cfg = tmp / "cfg"
    extra = dict(MACE_GUI_NO_WARMUP="1", MACE_GUI_MAX_WORKERS="2", XDG_DATA_HOME=str(tmp / "xdgdata"),
                 MACE_GUI_TEST_HOOKS="1", MACE_GUI_TEST_BUILDER_KINDS=KINDS_MODULE, PYTHONPATH=str(GUI_DIR),
                 MACE_CONFIG_DIR=str(cfg), MACE_SITE_CONFIG=str(tmp / "site.toml"))
    proc, base, _ = H.start_server(root, tmp / "xdg", **extra)
    yield {"base": base, "root": root, "cfg": cfg, "tmp": tmp}
    proc.terminate()
    proc.wait(timeout=15)


def _post(base, route, body):
    return U.post(base, "api/" + route, body)


def _done(base, st, r, timeout=120):
    """A route's answer: at once (200), or its task's result after a 202."""
    if st == 200:
        return r
    assert st == 202, (st, r)
    tid = r["task"]["id"]
    seen = {}

    def look():
        st2, _, r2 = U.req(base, f"api/tasks/{tid}/result")
        seen["last"] = (st2, r2)
        return r2 if st2 == 200 else None
    out = H._poll(look, timeout)
    assert out, seen.get("last")
    return out


def _build(base, kind, body):
    """A document built through builder/run: its source as the page sends it, and its record."""
    st, _, r = _post(base, f"builder/run/{kind}", body)
    r = _done(base, st, r)
    if "session" in r:
        return {"session": r["session"]["session"], "rev": r["session"]["rev"]}, r["session"]["doc_meta"]["provenance"]["build"]
    return {"held": r["held"]}, None


def _rows(record_dict):
    from mace.builder import record as R
    from mace.core.structure import BuildRecord
    return [list(x) for x in R.display_rows(BuildRecord.from_dict(record_dict))]


def _registry():
    """The routes' registry in this process: the default kinds plus the fake ones (as builder_routes.registry)."""
    import importlib
    import mace.builder as B
    mod = importlib.import_module(KINDS_MODULE)
    d = B.default_registry()
    return B.Registry(d.kinds(include_hidden=True) + tuple(mod.KINDS), {**d.setup_hooks(), **dict(mod.SETUP)})


def _count(db):
    con = sqlite3.connect(Path(db).as_uri() + "?mode=ro", uri=True)
    try:
        return con.execute("SELECT COUNT(*) FROM materials").fetchone()[0]
    finally:
        con.close()


def _db_record(root, mid):
    from mace.database.materials import MaterialDatabase
    db = root / "materials.db"
    return MaterialDatabase(str(db), ase_db_path=str(root / "structures.db")).get_build_record(mid)


# --- 1. record ---------------------------------------------------------------------------------------

def test_record_rows_are_display_rows(served):
    from mace.gui import builder_routes as BR
    base = served["base"]
    src, rec = _build(base, "nano.tube", {"params": {}})
    st, _, r = _post(base, "builder/record", {"source": src})
    assert st == 200, r
    assert r["rows"] == _rows(rec)
    from mace.builder import store
    from mace.core.structure import BuildRecord
    assert r["default_id"] == store.default_id(BuildRecord.from_dict(rec))
    assert r["parent"] is None and r["saved_as"] is None
    assert "materials.db" in r["databases"] and r["folder"] == ""
    st, _, r = _post(base, "builder/record", {"source": {"path": MGO}})
    assert st == 400 and r["error"] == BR.NO_RECORD, r
    st, _, r = _post(base, "builder/record", {"db": "materials.db", "material_id": "no-such-material"})
    assert st == 400 and r["error"] == BR.NO_MATERIAL_RECORD.format(id="no-such-material"), r


# --- 2. save --------------------------------------------------------------------------------------------

def test_save_writes_the_record_and_refuses_what_it_must(served):
    from mace.builder import store
    from mace.core.structure import BuildRecord
    from mace.gui import builder_routes as BR
    base, root = served["base"], served["root"]
    src, rec = _build(base, "nano.tube", {"params": {"tube.n": 5}})
    want = store.default_id(BuildRecord.from_dict(rec))
    body = {"source": src, "db": "materials.db", "folder": "structures"}
    st, _, r = _post(base, "builder/save", body)
    assert st == 200, r
    assert r["material_id"] == want and r["db"] == "materials.db"
    assert (root / r["path"]).is_file() and (root / r["sidecar"]).is_file()
    assert r["path"].startswith("structures/")
    assert _db_record(root, want).to_dict() == BuildRecord.from_dict(rec).to_dict()      # BK47's parity
    st, _, m = _post(base, "builder/record", {"db": "materials.db", "material_id": want})
    assert st == 200 and m["rows"] == _rows(rec) and m["saved_as"] == want, m
    st, _, again = _post(base, "builder/save", body)
    assert st == 400 and again["error"] == store.TAKEN_ID.format(token=want, e=want), again
    # folder and db confined (the §14 PB-A3 row's check, moved here; BK49)
    (root / ".hidden").mkdir(exist_ok=True)
    for bad in ("../elsewhere", ".hidden", "no/such/folder", "structures/MgO.cif"):
        st, _, r = _post(base, "builder/save", {**body, "folder": bad, "name": "tube-other"})
        assert st == 400, (bad, st, r)
        assert str(root) not in json.dumps(r)
    for bad in ("../x.db", "notthere.db", "structures/MgO.cif"):
        st, _, r = _post(base, "builder/save", {**body, "db": bad, "name": "tube-other"})
        assert st == 400, (bad, st, r)
    # an edited structure (one atom moved through the editor API) is refused (§1.5)
    src2, _ = _build(base, "nano.tube", {"params": {"tube.n": 4}})
    st, _, e = _post(base, "edit/op", {"session": src2["session"], "base_rev": src2["rev"], "op": "move",
                                       "args": {"indices": [0], "frac_delta": [0.0, 0.0, 0.01]}})
    assert st == 200, e
    st, _, r = _post(base, "builder/save", {"source": {"session": src2["session"]}, "db": "materials.db"})
    assert st == 400 and r["error"] == BR.EDITED, r


def test_a_restored_draft_saves_only_when_unedited(served):
    """M15 keeps a restored draft's record, and its undo history is empty: it saves only while its structure is
    the build's within ``record.EXACT_TOL`` (orchestrator, W20 open point 3); an edited-then-reloaded draft is
    refused like any edited structure."""
    from mace.builder.record import EXACT_TOL
    from mace.gui import builder_routes as BR
    base = served["base"]
    st, _, r = _post(base, "builder/run/nano.tube", {"params": {"tube.n": 7}})
    doc = _done(base, st, r)["session"]

    def restore(frac, name):
        body = {k: doc[k] for k in ("cell", "numbers", "pbc", "origin", "vacuum_vectors") if k in doc}
        st, _, s = _post(base, "edit/from_structure", {**body, "frac": frac, "name": name, "meta": doc["doc_meta"]})
        assert st == 200, s
        assert s["doc_meta"]["provenance"]["build"] == doc["doc_meta"]["provenance"]["build"]   # M15
        return {"session": s["session"]}
    same = restore(doc["frac"], "tube_restored")
    st, _, r = _post(base, "builder/save", {"source": same, "db": "materials.db", "name": "tube-restored"})
    assert st == 200, r
    moved = [list(p) for p in doc["frac"]]
    moved[0][2] += 100 * EXACT_TOL                      # one atom moved before the reload
    edited = restore(moved, "tube_edited")
    st, _, r = _post(base, "builder/save", {"source": edited, "db": "materials.db", "name": "tube-edited"})
    assert st == 400 and r["error"] == BR.EDITED, r


@pytest.mark.parametrize("kind, body, periodicity", FOUR, ids=[k for k, _, _ in FOUR])
def test_one_unedited_build_per_periodicity_saves(served, kind, body, periodicity):
    from mace.core.dimensionality import DIM_LABELS
    from mace.core.structure import BuildRecord
    base, root = served["base"], served["root"]
    src, rec = _build(base, kind, body)
    st, _, r = _post(base, "builder/save", {"source": src, "db": "materials.db", "name": f"four-{periodicity}d"})
    assert st == 200, r
    assert _db_record(root, r["material_id"]).to_dict() == BuildRecord.from_dict(rec).to_dict()
    con = sqlite3.connect((root / "materials.db").as_uri() + "?mode=ro", uri=True)
    try:
        dim = con.execute("SELECT dimensionality FROM materials WHERE material_id = ?", (r["material_id"],)).fetchone()[0]
    finally:
        con.close()
    assert dim == DIM_LABELS[periodicity]


# --- 3. 409 ---------------------------------------------------------------------------------------------

def test_save_is_409_while_the_writer_is_held(served):
    from mace.gui import dbwriters
    base, root = served["base"], served["root"]
    owner = "Builder Fake finish"                       # BK58: "Builder " + kind.title (bld_fake_kinds)
    src, _ = _build(base, "nano.tube", {"params": {"tube.n": 3}})
    held = {}

    def hold():
        held["answer"] = _post(base, "builder/run/test.fakefinish", {"params": {"fakefinish.hold_s": 6},
                                                                     "db": "materials.db"})
    before_rows, before_files = _count(root / "materials.db"), sorted(os.listdir(root / "structures"))
    t = threading.Thread(target=hold)
    t.start()
    try:
        H._poll(lambda: U.req(base, "api/db/stamp?path=materials.db")[2].get("building") == owner, 30)
        st, _, busy = _post(base, "builder/save", {"source": src, "db": "materials.db", "folder": "structures",
                                                   "name": "tube-busy"})
        assert st == 409, busy
        assert busy["error"] == str(dbwriters.WriterBusy(owner))
        assert _count(root / "materials.db") == before_rows
        assert sorted(os.listdir(root / "structures")) == before_files
    finally:
        t.join(60)
    assert held["answer"][0] == 200, held["answer"]


# --- 4. classes -----------------------------------------------------------------------------------------

def test_classes_list_and_save(served):
    from mace.builder import classes as C
    base, root, cfg = served["base"], served["root"], served["cfg"]
    doc = {"name": "tube-class", "version": 1, "base": {"recipe": json.dumps({"kind": "nano.tube", "params": {}})}, "notes": "a"}
    st, _, r = _post(base, "builder/classes", {"class": doc})
    assert st == 200, r
    path = root / ".mace" / "builder" / "classes" / "tube-class@1.json"
    assert path.is_file() and r["tag"] == "tube-class@1" and r["library"] == "project"
    data = path.read_bytes()
    st, _, r = _post(base, "builder/classes", {"class": doc})
    assert st == 200 and path.read_bytes() == data, r
    st, _, r = _post(base, "builder/classes", {"class": {**doc, "notes": "b"}})
    assert st == 400 and r["error"] == C.CONFLICT.format(name="tube-class", version=1), r
    st, _, r = _post(base, "builder/classes", {"class": {**doc, "name": "bad name!"}})
    assert st == 400 and r["error"] == C.NAME_TEXT, r
    st, _, r = _post(base, "builder/classes", {"class": {**doc, "name": "user-class"}, "library": "user"})
    assert st == 200, r
    assert (cfg / "builder" / "classes" / "user-class@1.json").is_file()
    st, _, r = U.req(base, "api/builder/classes?db=materials.db")
    assert st == 200, r
    got = {c["tag"]: c["source"] for c in r["classes"]}
    assert got["tube-class@1"] == "project" and got["user-class@1"] == "user"
    assert str(served["tmp"]) not in json.dumps(r)


def test_class_post_never_writes_through_a_link(tmp_path):
    root = H.examples_copy(tmp_path)
    outside = tmp_path / "outside"
    outside.mkdir()
    os.symlink(outside, root / ".mace")
    proc, base, _ = H.start_server(root, tmp_path / "xdg", MACE_GUI_NO_WARMUP="1", MACE_CONFIG_DIR=str(tmp_path / "cfg"),
                                   MACE_SITE_CONFIG=str(tmp_path / "site.toml"))
    try:
        doc = {"name": "linked", "version": 1, "base": {"recipe": json.dumps({"kind": "nano.tube"})}}
        st, _, r = _post(base, "builder/classes", {"class": doc})
        assert st in (400, 403), (st, r)
        assert list(outside.iterdir()) == []
    finally:
        proc.terminate()
        proc.wait(timeout=15)


# --- 5. rebuild -----------------------------------------------------------------------------------------

def _rebuilt(base, body):
    st, _, r = _post(base, "builder/rebuild", {**body, "wait": 0})
    return _done(base, st, r)


def test_rebuild_verdicts_and_served_relative_refusals(served, monkeypatch):
    from mace.builder import record as R
    from mace.core.structure import BuildRecord
    from mace.gui import builder_routes as BR
    base, root = served["base"], served["root"]
    assert "same" in R.VERDICTS and "refused" in R.VERDICTS
    src, rec = _build(base, "nano.tube", {"params": {}})
    assert _rebuilt(base, {"source": src})["verdict"] == "same"
    st, _, s = _post(base, "builder/save", {"source": src, "db": "materials.db", "name": "tube-rebuilt"})
    assert st == 200, s
    assert _rebuilt(base, {"db": "materials.db", "material_id": "tube-rebuilt"})["verdict"] == "same"
    # the source fake on a copied CIF, saved; then the copy changes (BK37)
    copy = "structures/MgO_copy.cif"
    src, rec = _build(base, "test.dlgsource", {"source": {"path": copy}, "params": {}})
    st, _, s = _post(base, "builder/save", {"source": src, "db": "materials.db", "name": "mgo-copy"})
    assert st == 200, s
    assert _rebuilt(base, {"db": "materials.db", "material_id": "mgo-copy"})["verdict"] == "same"
    with open(root / copy, "a") as fh:
        fh.write("# changed after the build\n")
    monkeypatch.chdir(root)                       # BK37's own text, with the path as the record keeps it
    want = R.rebuild(BuildRecord.from_dict(rec), registry=_registry()).refusals[0].reason
    for body in ({"source": src}, {"db": "materials.db", "material_id": "mgo-copy"}):
        out = _rebuilt(base, body)
        assert out["verdict"] == "refused" and out["refusals"] == [want], out
        assert str(root) not in json.dumps(out)                    # M16: no absolute path
    # an input outside the served folder (a record written elsewhere)
    from mace.builder import store
    outside = dict(json.loads(rec["recipe"]))
    outside["inputs"] = [{"path": "../outside.cif", "sha256": "0" * 64}]
    from mace.core.identity import canonical_json
    bad = BuildRecord.from_dict({**rec, "recipe": canonical_json(outside)})
    from mace.core.structure import Structure
    res = store.save(Structure.from_dict(_h2_dict()), bad, name="outside-input", db=root / "materials.db",
                     folder=root / "structures")
    assert res.material_id == "outside-input", res.refusals
    st, _, r = _post(base, "builder/rebuild", {"db": "materials.db", "material_id": "outside-input", "wait": 0})
    assert st == 400 and r["error"] == BR.OUTSIDE.format(path="../outside.cif"), r


def _h2_dict():
    import bld_fake_kinds
    return bld_fake_kinds._h2().to_dict()


# --- 7. every handle branch has a route-security row ------------------------------------------------------

def test_every_builder_route_has_a_route_security_row():
    import test_p5_route_security as P5
    src = (H.REPO_ROOT / "mace" / "gui" / "builder_routes.py").read_text()
    body = src[src.index("def handle("):src.index("def _refused(")]
    exact = set(re.findall(r'sub == "([^"]+)"', body))
    prefix = set(re.findall(r'sub\.startswith\("([^"]+)"\)', body))
    assert {"record", "rebuild", "save", "classes"} <= exact
    rows = {(m, r) for m, r, *_ in P5.P5_ROUTES}
    for name in exact:
        methods = set(re.findall(r'method == "(GET|POST)" and sub == "%s"' % re.escape(name), body))
        for m in methods:
            assert (m, "builder/" + name) in rows, (m, name)
    for name in prefix:
        assert any(r.startswith("builder/" + name) for _, r in rows), name


# --- 9. a file value --------------------------------------------------------------------------------------

def test_a_file_value_is_resolved_inside_the_served_folder(served):
    from mace.gui import builder_routes as BR
    base, root = served["base"], served["root"]
    st, _, f = _post(base, "builder/form/test.dlgfile", {"values": {"dlgfile.input": MGO}})
    assert st == 200, f
    assert str(root) not in json.dumps(f)
    st, _, r = _post(base, "builder/run/test.dlgfile", {"params": {"dlgfile.input": MGO}})
    r = _done(base, st, r)
    params = json.loads(r["session"]["doc_meta"]["provenance"]["build"]["recipe"])["params"]
    assert params["dlgfile.input"] == {"path": MGO, "sha256": hashlib.sha256((root / MGO).read_bytes()).hexdigest()}
    for bad in ("../outside.cif", "/etc/passwd"):
        st, _, r = _post(base, "builder/run/test.dlgfile", {"params": {"dlgfile.input": bad}})
        assert st == 400 and r["error"] == BR.OUTSIDE.format(path=bad), (bad, r)
