"""Pages that read a file a database names without a start of their own (``mace.utils.recorded_files``): a gallery's band
+ DOS figure, the runtime estimate of the Submit dialog, and a workflow's TAU step and its poll."""
import json
import lzma
import shutil
import sqlite3
import subprocess
import sys

import pytest

import guiharness as H
import recorded_reads as R
import submit_util as SU
from helpers import copy_database, mace_env
from mace.database import names_join
from mace.database.materials import MaterialDatabase
from mace.utils import recorded_files

DIAMOND = H.REPO_ROOT / "examples" / "suite" / "2-dense-3d" / "diamond"


@pytest.fixture
def srv(tmp_path):
    s = SU.Served(tmp_path, {"sacct": {}}, MACE_SITE_CONFIG="none")
    yield s
    s.stop()


def _unpack(src, dst):
    dst.write_bytes(lzma.decompress(src.read_bytes()))


def _finished(db, rows, **cols):
    with sqlite3.connect(db) as c:
        for calc, out in rows:
            c.execute("UPDATE calculations SET status = 'completed', output_file = ? WHERE calc_id = ?", (str(out), calc))
            for k, v in cols.items():
                c.execute(f"UPDATE calculations SET {k} = ? WHERE calc_id = ?", (v, calc))
    c.close()


@pytest.mark.parametrize("where, drawn", [("runs", True), ("../outside", False), (".hidden", False)])
def test_a_gallery_draws_no_dos_from_a_refused_folder(srv, where, drawn):
    """The DOS a database pairs with a band file by their common parent: drawn from the open folder only, on the page
    and in the exported figure (``mace plotting --gallery``)."""
    band, dos = srv.root / "band", srv.root / where
    for d in (band, dos):
        d.mkdir()
    _unpack(DIAMOND / "BAND/diamond_band.BAND.DAT.xz", band / "diamond_band.BAND.DAT")
    _unpack(DIAMOND / "BAND/diamond_band.out.xz", band / "diamond_band.out")
    db = srv.root / "materials.db"
    m = MaterialDatabase(str(db))
    m.create_material("m1", "C2")
    sp, b, d = (m.create_calculation("m1", t, input_file=str(f), work_dir=str(f.parent)) for t, f in
                (("SP", srv.root / "sp.d12"), ("BAND", band / "diamond_band.d3"), ("DOSS", dos / "other_doss.d3")))
    _finished(db, [(b, band / "diamond_band.out"), (d, dos / "other_doss.out")], prerequisite_calc_id=sp)
    path = "band/diamond_band.BAND.DAT"

    def answers():
        st, _, pane = srv.req(f"api/gallery/pane?kind=bandos&path={path}")
        assert st == 200, pane
        st, _, fig = srv.req("api/gallery/export", {"kind": "bandos", "paths": [path], "cols": 1, "format": "svg"})
        assert st == 200, fig
        return json.dumps(pane), fig["size"] if "size" in fig else fig["task"]["result"]["size"]
    without = answers()
    _unpack(DIAMOND / "DOSS/diamond_doss.DOSS.DAT.xz", dos / "other_doss.DOSS.DAT")
    _unpack(DIAMOND / "DOSS/diamond_doss.out.xz", dos / "other_doss.out")
    (band / "diamond_band.BAND.DAT").touch()             # drawn anew, not the figure kept from the first time
    now = answers()
    assert (now[0] != without[0], now[1] != without[1]) == (drawn, drawn)


@pytest.mark.parametrize("where, used", [("runs", 6), ("../outside", 0), (".hidden", 0)])
def test_a_runtime_estimate_uses_no_run_of_a_refused_folder(srv, where, used):
    runs = srv.root / where
    runs.mkdir()
    deck = "dummy\nCRYSTAL\n0 0 0\n225\n4.2\n1\n12 0 0 0\nEND\nDFT\nPBE\nENDDFT\nEND\n"
    (srv.root / "a.d12").write_text(deck)
    db = srv.root / "materials.db"
    m = MaterialDatabase(str(db))
    m.create_material("m1", "MgO")
    rows = []
    for i in range(6):
        f = runs / f"x{i}.d12"
        f.write_text(deck)
        f.with_suffix(".sh").write_text("#SBATCH --ntasks=4\n")
        f.with_suffix(".out").write_text(" N. OF ATOMS PER CELL   2\n NUMBER OF AO   1234\n NUMBER OF K POINTS IN THE IBZ   29\n"
                                         " TOTAL ENERGY(DFT)(AU)( 12) -1.0\n"
                                         f" TTTTTTTTTTTTTTTTTTTT END   TELAPSE   50{i}.00 TCPU 400.00\n")
        rows.append((m.create_calculation("m1", "SP", input_file=str(f), work_dir=str(runs)), f.with_suffix(".out")))
    _finished(db, rows)
    st, _, got = srv.req("api/cluster/estimate", {"deck_rel": "a.d12", "cores": 4})
    assert st == 200, got
    assert (got["n"], got["history"]["records"]) == (used, used)


def test_a_tau_step_reads_no_summary_of_a_refused_folder(tmp_path):
    from mace.workflow import status, tau_step
    for name in ("open", "outside"):
        (tmp_path / name).mkdir()
        (tmp_path / name / tau_step.SUMMARY).write_text(json.dumps({"used_fs": 1, "computed_fs": 1, "axis": "x",
                                                                    "carrier": "electrons", "reason": "dummy"}))
    with recorded_files.only(recorded_files.InFolder(tmp_path / "open")):
        got = {name: status._tau_node([{"calc_id": "c", "status": "submitted", "work_dir": str(tmp_path / name)}], None)
               for name in ("open", "outside")}
    assert (got["open"]["state"], "tau" in got["outside"]) == ("completed", False)
    assert status._tau_node([{"calc_id": "c", "status": "submitted", "work_dir": str(tmp_path / "outside")}],
                            None)["state"] == "completed"           # the command line reads it


def test_the_poll_of_the_workflows_has_the_open_folders_rule(isolated_dir, monkeypatch):
    from mace.gui import workflow
    seen = []
    monkeypatch.setattr(workflow, "workflow_folders", lambda root: [root])
    monkeypatch.setattr(workflow.wf_status, "plan_files", lambda folder: {"w1": None})
    monkeypatch.setattr(workflow.wf_status, "workflow_status", lambda *a, **k: seen.append(
        [recorded_files.may_open(p) for p in (isolated_dir / "x.out", isolated_dir.parent / "x.out")]))
    workflow.WorkflowWatcher(lambda: isolated_dir, lambda *a: None, lambda: []).check(force=True)
    assert seen == [[True, False]]


def test_an_earlier_batch_naming_a_deck_elsewhere_is_not_read(tmp_path):
    """A batch.json's decks are the served folder's: the state of a run elsewhere is not shown."""
    from mace.gui import batch
    root = tmp_path / "proj"
    (root / "batch_1").mkdir(parents=True)
    (root / ".private").mkdir()
    ended = " EEEEEEEEEE TERMINATION  DATE 01 01 2026 TIME 00:00:00.0\n"
    for d in (tmp_path / "far", root / "batch_1" / "near", root / ".private" / "x"):
        d.with_suffix(".d12").write_text("x\n")
        d.with_suffix(".out").write_text(ended)
    decks = {"a": "batch_1/near.d12", "b": str(tmp_path / "far.d12"), "c": "../far.d12", "d": ".private/x.d12"}
    (root / "batch_1" / "batch.json").write_text(json.dumps({"calc": "SP", "parents": decks}))
    got = batch.earlier_batches(root, root)
    assert list(got) == ["a"] and got["a"][0]["state"] != "missing", got


def test_a_run_filed_as_a_second_material_says_so_in_the_answer(tmp_path):
    """Diamond's optimization lies outside the open folder and the database holds none of its values: its new SP run
    becomes a material of its own, and the extraction's and the build's answers say why and what to do. The same
    extraction in a terminal joins the run."""
    R.unpack(DIAMOND / "OPT", tmp_path / "far")
    env = mace_env(tmp_path, USER="tester")
    env.pop("PYTHONPATH", None)

    def analyze(root, *args):
        r = subprocess.run([sys.executable, str(H.REPO_ROOT / "mace_cli"), "--no-banner", "analyze", "--extract-properties", *args,
                            "--db-path", "materials.db", "--register"], cwd=str(root), env=env, capture_output=True, text=True,
                           timeout=300, stdin=subprocess.DEVNULL)
        assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
        return r.stdout + r.stderr

    def materials(root):
        return sorted(m for m, in R.sql(root / "materials.db", "SELECT DISTINCT material_id FROM calculations"))
    made = tmp_path / "made"
    made.mkdir()
    analyze(made, str(tmp_path / "far"))
    for table in ("properties", "property_arrays"):
        R.sql(made / "materials.db", f"DELETE FROM {table}")
    shell = tmp_path / "shell"
    for root in (shell, tmp_path / "proj"):
        R.unpack(DIAMOND / "SP", root / "run")
        copy_database(made / "materials.db", root / "materials.db")
    analyze(shell, "--output-file", "run/diamond_sp.out", "--register-output-only")
    assert materials(shell) == ["diamond"]
    want = ("run/diamond_sp.d12 could not be compared with the material diamond, whose runs lie outside the folder that MACE has "
            "open: recorded as diamond_run (to keep one material, add a run with mace in a terminal, or open the folder that "
            "holds all runs first)")
    run = tmp_path / "proj" / "run" / "diamond_sp.d12"          # a submission's own question has the same words
    with recorded_files.only(recorded_files.InFolder(tmp_path / "proj")):
        join = names_join.material_for(MaterialDatabase(str(tmp_path / "proj" / "materials.db")), "diamond", run)
    assert join.line == f"Note: {want}".replace("run/diamond_sp.d12", str(run)), join
    srv = SU.Served(tmp_path, {"sacct": {}}, MACE_SITE_CONFIG="none")
    try:
        for route, body in (("properties/extract", {"path": "run/diamond_sp.out", "db": "materials.db"}),
                            ("db/build", {"folder": "run", "db": "materials.db", "confirm": True, "register": True})):
            copy_database(made / "materials.db", srv.root / "materials.db")
            gen = srv.req("api/info")[2]["root_gen"]
            st, doc = srv.task_result(srv.req(f"api/{route}", {**body, "root_gen": gen, "wait": 0}))
            assert st == 200 and doc["notes"] == [want], (route, doc)
            assert materials(srv.root) == ["diamond", "diamond_run"]
    finally:
        srv.stop()
