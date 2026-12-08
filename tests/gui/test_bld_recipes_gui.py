"""The Builder recipes of the example suite in the GUI (C10; BUILDER BK47-BK49, BK66, BK91; DB <-> GUI parity):
the real `mace gui` child on a suite folder whose Builder section is generated here by
``examples/gui/build_recipes.py`` (tests/test_bld_recipes_e2e.py's fixture: the recipes this interpreter can
build, and the manifest), and on a hydrated copy of the committed suite.

- ``POST builder/record`` on every shipped structure file, every report's record and one candidate per job gives
  the rows of ``record.display_rows``, the function ``mace build show`` prints (case 10);
- ``POST builder/rebuild`` on one file per shape and replay class gives the verdict ``mace build rebuild`` gives,
  and ``POST builder/save`` of a structure and of a candidate into a temporary ``materials.db``, then ``POST
  builder/record {db, material_id}`` lists the saved record (case 11);
- in Firefox and Chromium, the Explorer lists every top folder of the manifest's files in the folder
  (``builder/``; on the committed suite also the archetype folders); one structure file of each periodicity opens with its structure drawn and
  the Build tab's rows; no console error (case 12).

Sources of the expected values (V2): rows from ``mace.builder.record.display_rows`` on the record read in this
process (the sidecar, or for a candidate ``mace.builder.jobs.candidate_record``); verdicts from the CLI run in this
process on the same file (``mace build rebuild <file> --root <recipe folder>``); the replay classes from the
registry; status codes are HTTP semantics (200 answered, 202 a task, 400 refused). Product defects found here are
strict xfails that name the defect.
"""
import importlib.util
import os
import sys
from pathlib import Path

import pytest

import guiharness as H
import p4util as U

pytestmark = pytest.mark.gui
pytest.importorskip("ase")

TESTS = Path(__file__).resolve().parents[1]
if str(TESTS) not in sys.path:
    sys.path.insert(0, str(TESTS))
_spec = importlib.util.spec_from_file_location("_bld_recipes_e2e", TESTS / "test_bld_recipes_e2e.py")
E = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(E)
GEN, ES = E.GEN, E.ES
TAB = ".bottom-pane.build"



@pytest.fixture(scope="module", params=["generated", "committed"])
def served(request, tmp_path_factory):
    tmp = tmp_path_factory.mktemp("bldrecipes")
    if request.param == "generated":
        suite = E._generated(tmp_path_factory)
    else:
        if not E.COMMITTED_RECIPES:
            pytest.xfail(E.EMPTY)
        root = ES.copy_suite(tmp / "suite", hydrated=True)
        suite = E.Suite("committed", root, ES.load_manifest(root), {}, tmp)
    data = str(tmp / "xdgdata")
    if any(x["record"].get("environment") for rid, x in suite.rows.items() if rid not in suite.left):
        data = os.environ.get("XDG_DATA_HOME") or str(Path.home() / ".local" / "share")
    proc, base, _ = H.start_server(suite.root, tmp / "xdg", MACE_GUI_NO_WARMUP="1", MACE_GUI_MAX_WORKERS="2",
                                   XDG_DATA_HOME=data, MACE_CONFIG_DIR=str(tmp / "cfg"),
                                   MACE_SITE_CONFIG=str(tmp / "site.toml"))
    yield {"base": base, "suite": suite, "tmp": tmp}
    proc.terminate()
    proc.wait(timeout=15)


def _post(served, route, body):
    return U.post(served["base"], "api/" + route, body)


def _done(served, st, r, timeout=300):
    if st == 200:
        return r
    assert st == 202, (st, r)
    tid = r["task"]["id"]
    seen = {}

    def look():
        st2, _, r2 = U.req(served["base"], f"api/tasks/{tid}/result")
        seen["last"] = (st2, r2)
        return r2 if st2 == 200 else None
    out = H._poll(look, timeout)
    assert out, seen.get("last")
    return out


def _rows(rec):
    from mace.builder import record
    return [list(x) for x in record.display_rows(rec)]


def _built(suite):
    """(recipe id, step index, recipe record, folder, served-relative folder) of every step of the built recipes."""
    out = []
    for rid, x in suite.rows.items():
        if rid in suite.left:
            continue
        for i, _ in enumerate(x["record"]["kinds"]):
            out.append((rid, i, x["record"], suite.root / x["folder"], x["folder"]))
    return out


# ------------------------------- 12. the browser (first: a file a Builder route read first must still open with
# its record, the case at the end)

def _chromium_or_skip():
    import shutil
    driver = os.environ.get("MACE_GUI_CHROMEDRIVER") or shutil.which("chromedriver")
    binary = os.environ.get("MACE_GUI_CHROME") or next((shutil.which(n) for n in H.CHROME_NAMES if shutil.which(n)),
                                                      None)
    if not (driver and binary):
        pytest.skip("[needs Chromium] no chromedriver or no Chromium-family browser found "
                    "(set MACE_GUI_CHROMEDRIVER and MACE_GUI_CHROME)")
    return H.chromium()


@pytest.fixture(params=["firefox", "chromium"])
def browser(request, served):
    pytest.importorskip("selenium.webdriver")
    drv = H.firefox() if request.param == "firefox" else _chromium_or_skip()
    try:
        H.load(drv, served["base"])
        yield drv
    finally:
        drv.quit()


def _one_per_periodicity(suite):
    reg = E._reg()
    out = {}
    for rid, i, rec, folder, rel in _built(suite):
        if GEN.shape_of(reg.get(rec["kinds"][i])) != "structure" or i != len(rec["kinds"]) - 1:
            continue
        out.setdefault(rec["dimensionality"], (rid, rec, folder, rel, rec["steps"][i]))
    return out


def test_the_explorer_lists_builder_and_each_periodicity_opens_with_its_rows(served, browser):
    drv = browser
    s = served["suite"]
    folders = sorted({f["path"].split("/")[0] for f in s.manifest["files"]
                      if "/" in f["path"] and (s.root / (f.get("stored") or f["path"])).is_file()})
    assert s.manifest["sections"]["builder"]["folder"] in folders
    H.wait(drv, "return document.querySelectorAll('#file-list .folder').length > 0", 60)
    shown = drv.execute_script("return [...document.querySelectorAll('#file-list .folder')].map((f) => f.dataset.dir)")
    for name in folders:                     # a folder row, or the row of a folder inside it
        assert any(d == name or d.startswith(name + "/") for d in shown), (name, shown)
    picks = _one_per_periodicity(s)
    assert picks, "no structure recipe was built here"
    for dim, (rid, rec, folder, rel, name) in sorted(picks.items()):
        _open_with_rows(drv, rid, dim, folder, rel, name)
    print(f"[recipes-gui] opened {len(picks)} periodicities: {sorted(picks)}")
    U.no_errors(drv)


def _open_with_rows(drv, rid, dim, folder, rel, name):
    """Open the file, show the Build tab: its rows are the record's and the structure is drawn."""
    U.open_doc(drv, f"{rel}/{name}")
    drv.execute_script(f"if (!document.querySelector('{TAB}').classList.contains('active')) "
                       "document.querySelector('.bottom-tab[data-bottom=\"build\"]').click()")
    H.wait(drv, f"return document.querySelector('{TAB}').classList.contains('active')", 10)
    H.wait(drv, f"return document.querySelectorAll('{TAB} .bt-rows tr').length > 0 || "
                f"!!document.querySelector('{TAB} .bt-msg.err') || document.querySelector('{TAB}').classList.contains('pc-empty')",
           60)
    err = drv.execute_script(f"const m = document.querySelector('{TAB} .bt-msg.err'); return m && m.textContent")
    assert not err, (rid, dim, name, err)
    empty = drv.execute_script(f"const p = document.querySelector('{TAB}'); return p.classList.contains('pc-empty') && p.innerText")
    assert not empty, (rid, dim, name, empty)
    rows = drv.execute_script(f"""return [...document.querySelectorAll('{TAB} .bt-rows tr')].map((tr) =>
        [tr.querySelector('th').textContent, tr.querySelector('td').textContent])""")
    # as the Build tab shows them: the parent's fingerprint by its first 12 characters (U-063)
    want = [[k, v[:12] + "…" if k == "Parent" and len(v) > 13 else v] for k, v in _rows(E._record_of(folder, name))]
    assert rows == want, (rid, dim, rows)
    assert drv.execute_script("return window.__mace.viewport.displayed()") > 0


# ------------------------------------------------------------------------------------------- 10. record rows

def test_builder_record_gives_the_rows_mace_build_show_prints(served):
    """Every structure step's file (a report's record and a candidate: the two cases below)."""
    reg = E._reg()
    s = served["suite"]
    checked = 0
    for rid, i, rec, folder, rel in _built(s):
        if GEN.shape_of(reg.get(rec["kinds"][i])) != "structure":
            continue
        t = rec["steps"][i]
        st, _, r = _post(served, "builder/record", {"source": {"path": f"{rel}/{t}"}})
        assert st == 200 and r["rows"] == _rows(E._record_of(folder, t)), (rid, t, st, r)
        checked += 1
    if not checked:
        pytest.skip("no structure recipe was built here")
    print(f"[recipes-gui] {checked} structure records shown")


def test_a_reports_record_is_shown(served):
    reg = E._reg()
    s = served["suite"]
    found = [(rid, i, rec, folder, rel) for rid, i, rec, folder, rel in _built(s)
             if GEN.shape_of(reg.get(rec["kinds"][i])) == "report"]
    if not found:
        pytest.skip("no report recipe was built here")
    rid, i, rec, folder, rel = found[0]
    t = E._targets(rec, i, folder)[0][0]
    st, _, r = _post(served, "builder/record", {"source": {"path": f"{rel}/{t}"}})
    assert st == 200 and r["rows"] == _rows(E._record_of(folder, t)), (st, r)


def test_a_candidates_record_is_shown(served):
    reg = E._reg()
    s = served["suite"]
    found = [(rid, i, rec, folder, rel) for rid, i, rec, folder, rel in _built(s)
             if GEN.shape_of(reg.get(rec["kinds"][i])) == "job"]
    if not found:
        pytest.skip("no job recipe was built here")
    rid, i, rec, folder, rel = found[0]
    t = E._targets(rec, i, folder)[0][0]
    st, _, r = _post(served, "builder/record", {"source": {"path": f"{rel}/{t}"}})
    assert st == 200 and r["rows"] == _rows(E._record_of(folder, t)), (st, r)
    from mace.database.materials import MaterialDatabase
    (s.root / "saved").mkdir(exist_ok=True)
    MaterialDatabase(str(s.root / "saved" / "materials.db"))
    st, _, r = _post(served, "builder/save", {"source": {"path": f"{rel}/{t}"}, "db": "saved/materials.db",
                                              "folder": "saved", "name": f"recipe-{rid}-candidate"})
    assert st == 200, (st, r)


# --------------------------------------------------------------------------------------- 11. rebuild and save

def _structure_reps(suite, inputs):
    """One structure step per replay class among the built recipes, with (``inputs`` True) or without inputs."""
    reg = E._reg()
    seen, out = set(), []
    for rid, i, rec, folder, rel in _built(suite):
        kind = reg.get(rec["kinds"][i])
        has = bool(rec["inputs"]) or i > 0
        if GEN.shape_of(kind) != "structure" or has != inputs or kind.replay in seen:
            continue
        seen.add(kind.replay)
        out.append((rid, i, rec, folder, rel, kind))
    return out


def test_gui_rebuild_gives_the_cli_verdict_for_a_recipe_without_inputs(served):
    s = served["suite"]
    reps = _structure_reps(s, inputs=False)
    if not reps:
        pytest.skip("no recipe without inputs was built here")
    for rid, i, rec, folder, rel, kind in reps:
        t = rec["steps"][i]
        st, _, r = _post(served, "builder/rebuild", {"source": {"path": f"{rel}/{t}"}, "wait": 0})
        got = _done(served, st, r)
        cli = s.rebuild(rid, t)
        assert got["verdict"] == E._verdict(cli) and got["exit"] == cli.returncode, (rid, got, cli.stdout)
        assert got["verdict"] in E.EXPECTED[kind.replay] or E._drift(kind, E._record_of(folder, t)), got


def test_gui_rebuild_gives_the_cli_verdict_for_a_recipe_with_inputs(served):
    s = served["suite"]
    reps = _structure_reps(s, inputs=True)
    if not reps:
        pytest.skip("no recipe with inputs was built here")
    bad = []
    for rid, i, rec, folder, rel, kind in reps:
        t = rec["steps"][i]
        st, _, r = _post(served, "builder/rebuild", {"source": {"path": f"{rel}/{t}"}, "wait": 0})
        got = _done(served, st, r)
        cli = s.rebuild(rid, t)
        if got["verdict"] != E._verdict(cli):
            bad.append((rid, t, got["verdict"], got["refusals"], E._verdict(cli)))
    assert bad == []


def test_gui_save_lists_the_saved_record(served):
    """The first structure without inputs saved into a temporary materials.db inside the served folder (a
    candidate: the case above); ``builder/record {db, material_id}`` gives the record's rows."""
    reg = E._reg()
    s = served["suite"]
    picks = [(rid, i, rec, folder, rel) for rid, i, rec, folder, rel in _built(s)
             if GEN.shape_of(reg.get(rec["kinds"][i])) == "structure" and not rec["inputs"] and i == 0][:1]
    if not picks:
        pytest.skip("no structure recipe was built here")
    from mace.database.materials import MaterialDatabase
    (s.root / "saved").mkdir(exist_ok=True)
    MaterialDatabase(str(s.root / "saved" / "materials.db"))
    for rid, i, rec, folder, rel in picks:
        t = E._targets(rec, i, folder)[0][0]
        want = E._record_of(folder, t)
        body = {"source": {"path": f"{rel}/{t}"}, "db": "saved/materials.db", "folder": "saved",
                "name": f"recipe-{rid}"}
        st, _, r = _post(served, "builder/save", body)
        assert st == 200, (rid, t, st, r)
        st, _, m = _post(served, "builder/record", {"db": "saved/materials.db", "material_id": r["material_id"]})
        assert st == 200 and m["rows"] == _rows(want), (rid, st, m)


# ------------------------------------------------------------------------------- the defect the order avoided

def test_a_file_a_route_read_first_still_opens_with_its_record(served):
    """After builder/record read a structure file no browser opened yet, opening it in Firefox shows its Build tab
    rows."""
    reg = E._reg()
    s = served["suite"]
    opened = {(v[0], v[4]) for v in _one_per_periodicity(s).values()}
    picks = [(rid, rec, folder, rel, rec["steps"][i]) for rid, i, rec, folder, rel in _built(s)
             if GEN.shape_of(reg.get(rec["kinds"][i])) == "structure" and (rid, rec["steps"][i]) not in opened]
    if not picks:
        pytest.skip("every structure file built here was opened by the browser case")
    rid, rec, folder, rel, name = picks[0]
    st, _, r = _post(served, "builder/record", {"source": {"path": f"{rel}/{name}"}})
    assert st == 200
    pytest.importorskip("selenium.webdriver")
    drv = H.firefox()
    try:
        H.load(drv, served["base"])
        _open_with_rows(drv, rid, rec["dimensionality"], folder, rel, name)
    finally:
        drv.quit()
