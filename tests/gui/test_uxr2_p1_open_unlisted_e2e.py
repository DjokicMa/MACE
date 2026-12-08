"""U-192, U-450 (G1-04, G1b-03, G3-07): opening a file the Explorer does not list. The Explorer keeps its four folder
levels (round 228); a refusal says which of three things it is (below the listed depth, with File › Open Folder…;
does not exist; a kind MACE does not open, .xz with its unpack command); a path the page hands out (a workflow
step's output, input deck and job script) opens at any depth through the server's file?path= check; an open while
the listing is on its way waits for it; the same refusal twice is one toast. The real `mace gui` on a copy of
examples/gui with a workflow two folders below the served one; MACE_GUI_BROWSER's browser."""
import shutil

import pytest

import guiharness as H
import p4util as U

pytest.importorskip("selenium.webdriver")
from test_workflow_api import TEST_DATA, WID, _db, _plan  # noqa: E402

DEEP = "deep/l2/l3/l4/l5/MgO_l5.cif"
BELOW = "MgO_l5.cif is below the four folder levels the Explorer lists. Open that folder with File › Open Folder…"
STEP = f"wf/perov/workflow_outputs/{WID}/step_001_OPT/A"


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    src = TEST_DATA / "OPT" / "1_dia_opt_rev1.out"
    if not src.exists():
        pytest.skip("test/ data corpus not present")
    tmp = tmp_path_factory.mktemp("unlisted")
    root = H.examples_copy(tmp)
    (root / DEEP).parent.mkdir(parents=True)
    shutil.copy(root / "structures" / "MgO.cif", root / DEEP)
    (root / "notes").mkdir()
    (root / "notes" / "README.md").write_text("# notes\n")
    (root / "notes" / "ELASINFO.DAT").write_text("ELASTIC\n")
    (root / "notes" / "Si_sp.out.xz").write_bytes(b"\xfd7zXZ\x00\x00")
    wf = root / "wf" / "perov"
    run = root / STEP
    run.mkdir(parents=True)
    shutil.copy(src, run / "A.out")
    shutil.copy(src.with_suffix(".d12"), run / "A.d12")
    (run / "A.sh").write_text("#!/bin/bash\n#SBATCH --ntasks=32\n")
    _plan(wf, WID, ["OPT", "SP"], ["A"], label="perovskites")
    _db(wf, WID, [{"id": "a1", "mat": "A", "type": "OPT", "status": "completed", "completed": "2026-10-15T10:30:00",
                   "input": str(run / "A.d12")}])
    a = U.start_app(tmp, root=root, MACE_SITE_CONFIG="none")
    try:
        yield a
    finally:
        U.stop_app(a)


def test_the_file_route(app):
    base = app[1]
    st, _, r = U.req(base, "api/file?path=" + DEEP)
    assert st == 200 and r["kind"] == "cif" and r["listed"] is False and r["name"] == "MgO_l5.cif", (st, r)
    st, _, r = U.req(base, "api/file?path=structures/MgO.cif")
    assert st == 200 and r["listed"] is True, r
    for path, status, words in (("notes/README.md", 400, "MACE does not open .md files"),
                                ("notes/ELASINFO.DAT", 400, "MACE does not open ELASINFO.DAT files"),
                                ("notes/Si_sp.out.xz", 400, "Unpack it first: xz -d Si_sp.out.xz"),
                                ("nope/a.cif", 404, "nope/a.cif does not exist")):
        st, _, r = U.req(base, "api/file?path=" + path)
        assert st == status and r["error"] == words, (path, st, r)


def _open(drv, path):
    return drv.execute_async_script("window.__mace.open(arguments[0]).then((d) => arguments[1](d ? d.kind : null), "
                                    "(e) => arguments[1]('ERR ' + e.message))", path)


def _toasts(drv):
    return drv.execute_script("return [...document.querySelectorAll('#toasts .toast2')].map((t) => t.querySelector('.msg').textContent)")


def test_the_three_refusals(app):
    drv = app[0]
    U.reset(drv)
    for path, words in ((DEEP, BELOW), ("notes/README.md", "MACE does not open .md files"),
                        ("notes/ELASINFO.DAT", "MACE does not open ELASINFO.DAT files"),
                        ("notes/Si_sp.out.xz", "Unpack it first: xz -d Si_sp.out.xz"),
                        ("nope/a.cif", "nope/a.cif does not exist")):
        _open(drv, path)
        H.wait(drv, "return [...document.querySelectorAll('#toasts .toast2 .msg')].some((m) => m.textContent.includes(arguments[0]))", 15, words)
    assert not [t for t in _toasts(drv) if "is not in the served folder" in t], _toasts(drv)


def test_the_same_refusal_twice_is_one_toast(app):
    drv = app[0]
    U.reset(drv)
    _open(drv, DEEP)
    _open(drv, DEEP)
    H.wait(drv, "return [...document.querySelectorAll('#toasts .toast2 .count')].some((c) => c.textContent === '×2')", 15)
    assert [t for t in _toasts(drv) if BELOW in t] == [BELOW], _toasts(drv)


def test_an_open_while_the_listing_is_on_its_way(app):
    drv = app[0]
    U.reset(drv)
    got = drv.execute_async_script("""const done = arguments[0];
      window.MACE.state.files = [];
      window.MACE.loadFiles();
      window.__mace.open('structures/NaCl.cif').then((d) => done(d ? d.kind : null), (e) => done('ERR ' + e.message));""")
    assert got == "structure", got
    U.no_errors(drv)


def test_a_workflow_two_folders_down(app):
    drv = app[0]
    U.reset(drv)
    drv.execute_script("window.__mace.run('view.workflows')")
    H.wait(drv, "return document.querySelector(\".wfv-node[data-mid='A'][data-step='OPT_1']\")", 30)
    drv.execute_script("document.querySelector(\".wfv-node[data-mid='A'][data-step='OPT_1']\").click()")
    H.wait(drv, "return document.querySelector(\".wfv-node-detail [data-open][data-kind='script']\")", 20)
    drv.execute_script("document.querySelector(\".wfv-node-detail [data-open][data-kind='script']\").click()")
    H.wait(drv, "return window.__mace.docs().some((d) => d.kind === 'text' && d.title === 'A.sh')", 30)
    drv.execute_script("window.__mace.run('view.workflows')")
    H.wait(drv, "return document.querySelector(\".wfv-node-detail [data-open][data-kind='out']\")", 20)
    drv.execute_script("document.querySelector(\".wfv-node-detail [data-open][data-kind='out']\").click()")
    kind = H.wait(drv, "const d = window.__mace.docs().find((d) => d.path && d.path.endsWith('/A.out')); return d ? d.kind : null", 60)
    assert kind != "text", kind
    assert not [t for t in _toasts(drv) if "not in the served folder" in t or "below the four" in t], _toasts(drv)
