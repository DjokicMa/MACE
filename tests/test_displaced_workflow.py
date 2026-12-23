"""A displaced supercell's single point is no step of a workflow (``mace.core.displaced_rows.steps``).

The commands are the real ones (the folder build, ``mace workflow --execute`` and ``mace submit --progress-plan``, the
job's completion callback) with a fake SLURM. The files are the example suite's phonopy run of diamond: the optimized
cell ``diamond_ph_opt`` and its displaced 16-atom cell ``..._disp-001``, as phonopy numbers it. The jobs that must
follow are the plan's own: OPT, then SP, then BAND and DOSS from that SP.
"""
import json
import lzma
import shutil
import sqlite3
from pathlib import Path

import pytest

from array_helpers import rows
from conftest import REPO_ROOT
from fake_slurm import FakeSlurm
from test_array_default_path_golden import _env, _mace
from test_select_rule import Db, mkdb
from test_workflow_archive_on_completion import WID, _context_with
from test_workflow_tau_e2e import _finish, _ok

SRC = REPO_ROOT / "tests/data/phonopy/diamond_ph"
DISP = "diamond_ph_opt_ph222_B3LYP-D3_optimized_disp-001"


def _output(stem):
    return lzma.decompress((SRC / f"{stem}.out.xz").read_bytes())


def put_set(folder):
    """A finished displacement set: its input, geometry, output and wavefunction, and phonopy's and MACE's records."""
    folder.mkdir(parents=True)
    for name in ("phonopy_disp.yaml", "mace_phonopy.json"):
        shutil.copy(SRC / name, folder)
    for ext in (".d12", ".ext"):
        shutil.copy(SRC / (DISP + ext), folder)
    (folder / f"{DISP}.out").write_bytes(_output(DISP))
    (folder / f"{DISP}.f9").write_bytes(b"wavefunction")


class Flow:
    """A workflow of one input in ``root``, launched; its rows and the end of its jobs."""

    def __init__(self, tmp_path, *, shared, before=False, deck="diamond_ph_opt", seq=("OPT", "SP", "BAND", "DOSS")):
        self.fake = FakeSlurm(tmp_path)
        self.env = _env(tmp_path, self.fake)
        self.env.update(XDG_CACHE_HOME=str(tmp_path / "cache"), MACE_SITE_CONFIG="none")
        self.root = root = tmp_path / "wf"
        root.mkdir()
        if before:
            put_set(root / "PHONOPY")
            self.build()
        for ext in (".d12", ".ext"):
            if (SRC / (deck + ext)).is_file():
                shutil.copy(SRC / (deck + ext), root)
        (root / "spec.json").write_text(json.dumps({
            "version": 1, "label": "d", "inputs": {"type": "d12", "files": [f"{deck}.d12"]}, "sequence": list(seq)}))
        w = json.loads(_ok(self.mace("workflow", "--spec", "spec.json", "--write-plan", "--json")).stdout)
        self.wid, plan = w["workflow_id"], Path(w["plan_file"])
        self.db = root / f".mace_context_{self.wid}" / "materials.db"
        if shared:                      # the planner's advanced option "shared"
            plan.write_text(json.dumps(dict(json.loads(plan.read_text()), isolation_mode="shared")))
            self.db = root / "materials.db"
        _ok(self.mace(*(("workflow", "--execute", str(plan)) if shared else w["launch"][1:])))

    def mace(self, *args):
        return _mace(self.root, self.env, *args)

    def build(self):
        _ok(self.mace("analyze", "--extract-properties", "PHONOPY", "--db-path", "materials.db", "--register"))

    def rows(self, calc_type, sample=False):
        return [r for r in rows(self.db).values()
                if r["calc_type"] == calc_type and (Path(r["input_file"]).stem == DISP) == sample]

    def end(self, row, stem=DISP):
        """The job of ``row`` ends with the output of ``stem`` and a wavefunction."""
        out, f9 = self.root.parent / "end.out", self.root.parent / "end.f9"
        out.write_bytes(_output(stem))
        f9.write_bytes(b"wavefunction")
        return _finish(self.env, self.fake, self.db, row, out, extra=[(f9, ".f9")])

    def end_opt(self):
        (opt,) = self.rows("OPT")
        return self.end(opt, "diamond_ph_opt")

    def goes_on(self):
        """The planned SP is the one the workflow submitted, and BAND and DOSS start when it ends, from it."""
        (sp,) = self.rows("SP")
        assert sp["status"] == "submitted" and not self.rows("BAND") and not self.rows("DOSS")
        nodes = self.status()
        assert [n["state"] for n in nodes] == ["completed", "queued", "planned", "planned"], nodes
        self.end(sp)
        for t in ("BAND", "DOSS"):
            (r,) = self.rows(t)
            assert r["prerequisite_calc_id"] == sp["calc_id"] and r["status"] == "submitted", r
        (sample,) = self.rows("SP", sample=True)
        assert "workflow_processed" not in (sample["settings_json"] or ""), sample

    def status(self):
        doc = json.loads(_ok(self.mace("workflow", "--status", self.wid, "--json")).stdout)
        (m,) = doc["materials"]                 # the set is not a second structure of the workflow
        return m["nodes"]


def test_a_set_in_the_database_does_not_stand_for_the_planned_sp(tmp_path):
    """The set is in the folder's materials.db before the workflow starts there."""
    f = Flow(tmp_path, shared=True, before=True)
    assert [r["status"] for r in f.rows("SP", sample=True)] == ["completed"]
    f.end_opt()
    f.goes_on()


def test_no_step_starts_from_a_set_read_while_the_sp_runs(tmp_path):
    """The set is built into the shared database, and the next callback reads it."""
    f = Flow(tmp_path, shared=True)
    f.end_opt()
    put_set(f.root / "PHONOPY")
    f.build()
    f.end_opt()                                     # any job's callback goes over the whole database
    f.goes_on()


def test_no_step_starts_from_a_set_in_the_workflows_output_folder(tmp_path):
    """A set moved beside its optimization: the callback's scan puts it into the workflow's own database."""
    f = Flow(tmp_path, shared=False)
    f.end_opt()
    put_set(Path(f.rows("OPT")[0]["work_dir"]) / DISP[:-len("_disp-001")])
    f.end_opt()
    f.goes_on()


def test_a_workflow_started_on_a_displaced_input_goes_on(tmp_path):
    f = Flow(tmp_path, shared=False, deck=DISP, seq=("SP", "BAND"))
    (sp,) = [r for r in rows(f.db).values() if r["calc_type"] == "SP"]
    f.end(sp)
    (band,) = f.rows("BAND")
    assert band["prerequisite_calc_id"] == sp["calc_id"] and [n["state"] for n in f.status()] == ["completed", "queued"]


def test_the_fermi_energy_of_a_step_is_not_a_displaced_cells(tmp_path, monkeypatch):
    """The optimization stores no Fermi energy: a DOSS or TRANSPORT started from it reads none, never the set's."""
    from mace.codes.crystal.properties import fermi_level
    from mace.workflow.engine import WorkflowEngine
    f = Flow(tmp_path, shared=True, before=True, seq=("OPT", "DOSS"))
    f.end_opt()
    (opt,) = f.rows("OPT")
    (sample,) = f.rows("SP", sample=True)
    assert fermi_level.workflow_fermi(sample["output_file"], []).fermi.known          # the set's output has one
    got, real = [], fermi_level.workflow_fermi

    class Stop(Exception):
        pass

    def read(run, parents):
        got.append((list(parents), real(run, parents)))
        if len(got) == 2:
            raise Stop
        return got[-1][1]
    monkeypatch.setattr(fermi_level, "workflow_fermi", read)
    monkeypatch.setenv("MACE_WORKFLOW_ID", f.wid)                                     # as in the job's callback
    monkeypatch.chdir(f.root)
    try:
        WorkflowEngine(str(f.db), str(f.root)).generate_d3_calculation_new(opt["calc_id"], "DOSS")
    except Stop:
        pass
    assert got and all(sample["output_file"] not in parents and not w.fermi.known for parents, w in got), got


def test_the_progress_table_and_the_next_type(tmp_path):
    from mace.database.analysis.missing_data import MissingDataAnalyzer
    from mace.database.analysis.workflow_progress import WorkflowProgress
    from mace.database.materials import MaterialDatabase
    from mace.workflow.engine import WorkflowEngine
    db = Db(mkdb(tmp_path))
    for mid, stem, want in (("set", DISP, "SP"), ("own", "own_sp", "BAND")):
        db.material(mid)
        for t, s in (("OPT", f"{mid}_opt"), ("SP", stem)):
            db.run(mid, f"{mid}_{t}", t, {})
            db.conn.execute("UPDATE calculations SET output_file = ? WHERE calc_id = ?", (f"/w/{s}.out", f"{mid}_{t}"))
    db.close()
    mdb = MaterialDatabase(str(db.path))
    assert {m: mdb.get_next_calculation_in_workflow(m) for m in ("set", "own")} == {"set": "SP", "own": "BAND"}
    got = WorkflowProgress(mdb).track_progress(custom_sequence=["OPT", "SP", "BAND", "DOSS"])["materials"]
    assert {m: d["completed_steps"] for m, d in got.items()} == {"set": 1, "own": 2}
    by = MissingDataAnalyzer(mdb).analyze_missing_data()["missing_by_material"]
    assert {m: d["completed_calculations"] for m, d in by.items()} == {"set": ["OPT"], "own": ["OPT", "SP"]}
    engine = WorkflowEngine(str(db.path), str(tmp_path))
    assert engine.get_workflow_status("set")["pending_workflow_steps"][0] == "SP"


def test_a_set_does_not_keep_a_finished_workflow_from_being_archived(tmp_path, monkeypatch):
    from mace.workflow.engine import WorkflowEngine
    for k in ("MACE_WORKFLOW_ID", "MACE_CONTEXT_DIR", "MACE_ISOLATION_MODE"):
        monkeypatch.delenv(k, raising=False)
    root, context = _context_with(tmp_path, [("OPT", "completed"), ("SP", "completed"), ("SP", "completed")])
    with sqlite3.connect(str(context / "materials.db")) as conn:
        last = conn.execute("SELECT max(calc_id) FROM calculations WHERE calc_type = 'SP'").fetchone()[0]
        conn.execute("UPDATE calculations SET settings_json = ?, output_file = ? WHERE calc_id = ?",
                     (json.dumps({"workflow_id": WID}), f"/w/{DISP}.out", last))
    monkeypatch.chdir(root)
    engine = WorkflowEngine(str(context / "materials.db"), str(root))
    assert engine.finish_workflow_if_done(context / "materials.db") is not None
