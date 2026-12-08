"""FIX-P3e: the MLIP pre-screen's GUI route saves its survivors as the CLI and MCP do (FIX-P3 ledger F3-32: the served
folder's materials.db unless the request names one; Save survivors: No saves nothing), an acknowledged academic
model's rows carry the license tag (F3-31) and an unacknowledged one is refused (F3-02), through the real
`mace gui` child process and its pool workers; the dialog draws the Save survivors row in Firefox and Chromium.

The stub models of ``tests/test_bld_screen.py`` stand in for an ML environment: this module is also the server's
test kinds module (``MACE_GUI_TEST_BUILDER_KINDS``, honored with ``MACE_GUI_TEST_HOOKS=1``), so the server and each
pool worker that imports it installs the stubs (``STUBS_ENV``) and adds no kind.

Sources of the expected values (V2): the row count is the stub job's candidate set, made by construction
(``test_bld_screen._sets``); the tag "(academic license)" is the acknowledgment statement's
(``mace.utils.license_ack.ACADEMIC_STATEMENT``) and the date the ``ACADEMIC.json`` this file writes; the refusal's
reason and hint are the stub's ``NEEDS_ACK``; the row's label is the kind's spec (``mace.builder.kinds.screen``).
"""
import json
import os
import shutil
import sqlite3
import sys
from pathlib import Path

GUI_DIR = Path(__file__).resolve().parent
TESTS = GUI_DIR.parent
#: set in the server's environment: install the stub models when the server or a pool worker imports this module
STUBS_ENV = "MACE_FIX_P3E_STUBS"
KINDS = ()                                           # the test kinds module adds no kind
if str(TESTS) not in sys.path:
    sys.path.insert(0, str(TESTS))
if os.environ.get(STUBS_ENV) == "1":
    import test_bld_screen as _T
    _T._install_stubs(setattr)

import pytest  # noqa: E402

import guiharness as H  # noqa: E402
import p4util as U  # noqa: E402

pytestmark = pytest.mark.gui
pytest.importorskip("ase")
MODULE = Path(__file__).stem


def _extra(tmp):
    return dict(MACE_GUI_TEST_HOOKS="1", MACE_GUI_NO_WARMUP="1", MACE_GUI_MAX_WORKERS="2",
                MACE_GUI_TEST_BUILDER_KINDS=MODULE, PYTHONPATH=os.pathsep.join([str(GUI_DIR), str(TESTS)]),
                **{STUBS_ENV: "1"}, MACE_GUI_GPU="none", MACE_MLIP_DIR=str(tmp / "mlip"),
                XDG_DATA_HOME=str(tmp / "xdgdata"))


def _serve(tmp, root):
    import test_bld_screen as T
    T._job(root, 3)                                   # root/job3: the stub job (job.json, index.jsonl, candidates)
    proc, base, _ = H.start_server(root, tmp / "xdg", **_extra(tmp))
    return proc, base


@pytest.fixture(scope="module")
def served(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("fixp3e")
    root = H.examples_copy(tmp)
    assert (root / "materials.db").is_file()
    proc, base = _serve(tmp, root)
    yield {"base": base, "root": root, "tmp": tmp}
    proc.terminate()
    proc.wait(timeout=15)


@pytest.fixture(scope="module")
def served_empty(tmp_path_factory):
    """A served folder with no database: the GUI makes materials.db as `mace build run` makes ./materials.db."""
    tmp = tmp_path_factory.mktemp("fixp3e_nodb")
    root = tmp / "root"
    root.mkdir()
    proc, base = _serve(tmp, root)
    yield {"base": base, "root": root, "tmp": tmp}
    proc.terminate()
    proc.wait(timeout=15)


def _done(base, st, r, timeout=300):
    if st == 200:
        return r
    assert st == 202, (st, r)
    tid = r["task"]["id"]

    def look():
        st2, _, r2 = U.req(base, f"api/tasks/{tid}/result")
        if st2 == 409:                                # still running
            return None
        return {"_status": st2, **(r2 if isinstance(r2, dict) else {"_body": r2})}
    out = H._poll(look, timeout)
    assert out, tid
    return out


def _run(base, params, **body):
    st, _, r = U.post(base, "api/builder/run/screen.mlip", {"params": {"screen.job": "job3/job.json", **params},
                                                             **body})
    return st, r


def _calcs(db):
    """The pre-screen rows (none in a database made before the columns a save adds: the example's own one)."""
    if not Path(db).is_file():
        return []
    with sqlite3.connect(str(db)) as con:
        cols = {r[1] for r in con.execute("PRAGMA table_info(calculations)")}
        if "code" not in cols:
            return []
        return con.execute("SELECT calc_id, code, settings_json FROM calculations WHERE code = 'mlip' "
                           "ORDER BY calc_id").fetchall()


def _n():
    import test_bld_screen as T
    return len(T._sets()[3])


def _tag():
    import re
    from mace.utils import license_ack
    return re.search(r'"(\(academic license\))"', license_ack.ACADEMIC_STATEMENT).group(1)


def test_the_route_saves_into_the_served_database_by_default(served):
    base, db = served["base"], served["root"] / "materials.db"
    before = _calcs(db)
    st, r = _run(base, {})
    out = _done(base, st, r)
    assert "on_finish" in out, out
    assert out["on_finish"]["db"] is not None, out["on_finish"]
    assert Path(out["on_finish"]["db"]).resolve() == db.resolve()
    rows = _calcs(db)
    assert len(rows) - len(before) == _n()
    assert len(out["on_finish"]["saved"]) == _n()


def test_save_survivors_off_saves_nothing(served):
    base, db = served["base"], served["root"] / "materials.db"
    before = _calcs(db)
    st, r = _run(base, {"screen.save": False, "screen.step": "SP"})
    out = _done(base, st, r)
    assert out.get("_status", 200) == 200, out
    fin = out["on_finish"]
    assert fin["saved"] == [] and fin["db"] is None and "index.jsonl" in fin["note"]
    assert _calcs(db) == before


def test_a_served_folder_without_a_database_gets_one_as_on_the_cli(served_empty):
    base, root = served_empty["base"], served_empty["root"]
    assert not (root / "materials.db").exists()
    st, r = _run(base, {})
    out = _done(base, st, r)
    assert "on_finish" in out, out
    assert len(_calcs(root / "materials.db")) == _n()


def test_an_academic_model_is_refused_unacknowledged_and_tagged_acknowledged(served):
    import test_bld_screen as T
    base, db, tmp = served["base"], served["root"] / "materials.db", served["tmp"]
    st, r = _run(base, {"screen.model": T.ACAD["id"]})
    if st == 202:
        r = _done(base, st, r)
        st = r.get("_status", 200)
    assert st == 400, (st, r)
    assert T.NEEDS_ACK["hint"] in json.dumps(r)
    T._ack(tmp)                                       # tmp/mlip/stub-acad/ACADEMIC.json, the server's MACE_MLIP_DIR
    before = {c for c, _, _ in _calcs(db)}
    st, r = _run(base, {"screen.model": T.ACAD["id"], "screen.step": "SP"})
    out = _done(base, st, r)
    assert "on_finish" in out, out
    new = [json.loads(s) for c, _, s in _calcs(db) if c not in before]
    assert len(new) == _n()
    for s in new:
        assert (s["license_tag"], s["acknowledged"]) == (_tag(), f"{T.ACAD['id']} 2026-01-01T00:00:00Z")


# ---------------------------------------------------------------- the dialog's row, in both browsers

def _chromium_or_skip():
    driver = os.environ.get("MACE_GUI_CHROMEDRIVER") or shutil.which("chromedriver")
    binary = os.environ.get("MACE_GUI_CHROME") or next((shutil.which(n) for n in H.CHROME_NAMES if shutil.which(n)),
                                                      None)
    if not (driver and binary):
        pytest.skip("[needs Chromium] no chromedriver or no Chromium-family browser found "
                    "(set MACE_GUI_CHROMEDRIVER and MACE_GUI_CHROME)")
    return H.chromium()


@pytest.fixture(scope="module", params=["firefox", "chromium"])
def browser(request, served):
    drv = H.firefox() if request.param == "firefox" else _chromium_or_skip()
    try:
        H.load(drv, served["base"])
        drv.browser_name_for_shots = request.param
        yield drv
    finally:
        drv.quit()


DLG = "document.getElementById('builder-screen.mlip')"


def _open(drv):
    drv.execute_script("window.__mace.run('build.screen.mlip')")
    H.wait(drv, f"const d = {DLG}; return d && d.open && !!d.querySelector('#sf-screen_save')", 30)


def test_the_dialog_draws_the_save_survivors_row(browser, served):
    from mace.builder.kinds import screen as SK
    label = next((s.label for k in SK.KINDS if k.id == "screen.mlip" for s in k.params if s.key == "screen.save"), None)
    drv = browser
    for theme in ("light", "dark"):
        for w, h in ((1280, 800), (1920, 1080)):
            U.reset(drv, w, h)
            drv.execute_script("window.__mace.settings.set('theme', arguments[0])", theme)
            H.wait(drv, "return window.__mace.commands.some((c) => c.id === 'build.screen.mlip')", 60)
            _open(drv)
            row = drv.execute_script(f"""const i = {DLG}.querySelector('#sf-screen_save'), f = i.closest('.sf-field');
                return {{checked: i.checked, text: f ? f.innerText : ''}}""")
            assert row["checked"] is True, row
            assert label and label in row["text"], (label, row)
            U.shot(drv, f"dlg_screen_mlip_{w}x{h}_{theme}_{drv.browser_name_for_shots}")
            drv.execute_script(f"{DLG}.close()")
    U.no_errors(drv)


def test_the_manifest_names_no_academic_model_unasked(served):
    import test_bld_screen as T
    st, _, man = U.req(served["base"], "api/builder/manifest")
    assert st == 200, man
    assert T.ACAD["id"] not in json.dumps(man)                # the form route lists it only with show_academic
    k = next(k for k in man["kinds"] if k["id"] == "screen.mlip")
    assert any(c["value"] == T.STUB["id"] for f in k["form"]["fields"] if f.get("key") == "screen.model"
               for c in f["choices"])
