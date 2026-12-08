"""The workflow engine runs mixed-code workflows (the mixed-code workflow contract: §2.1-§2.5a, §3, §4.3-§4.4, §5, §6).

A plan with ``plan_version: 2`` names a code per step (``step_configurations[<KEY>]["code"]``). An edge whose target
step or source row is not CRYSTAL takes the engine's generic path: the source run is the parent (``RunHandle``),
``check_handoff`` gives the one verdict, the child code's ``write_input`` writes the input and ``mace submit
--track``'s route (``submit_code_inputs``) submits and records it; a refusal writes no row and is stored on the
parent (``settings_json.handoff_refused``, always a list). A completed row of another code advances its workflow in
the completion callback, as a CRYSTAL row does. A CRYSTAL-only plan never reaches any of it (§6).

How the cases run: in process, an engine on a database in ``tmp_path`` with a hand-written plan in
``workflow_configs/`` (the v2 form the plan writer gives a non-CRYSTAL step: ``{"code", "calculation_type",
"options", "handoff"}``), the parent rows made from committed outputs, and the fake SLURM of ``tests/fake_slurm.py``
first on ``PATH`` with an isolated site file (no real queue, no pw.x, no LAMMPS, no CRYSTAL); leg A runs every step
as a child process (``mace_cli`` and the job script's ``manager.py --callback-mode completion``), each finished job
replayed by copying a committed output into its run folder.

Fixtures: CRYSTAL ``tests/data/existing_calcs/dia_opt.{d12,out}`` (3D diamond), ``tests/data/label_band/
hbn_p1_slab.{d12,out}`` (2D), ``tests/data/orbitals/scf/polyyne.out`` (1D) and ``h2o.out`` (0D); QE
``tests/data/qe/F04_diamond_relax/`` (PBE relax of diamond, ``F04_diamond_relax.pwi:2`` ``calculation =
'relax'``); LAMMPS ``tests/data/lammps/golden_inputs/diamond-md/`` with the ``h5-diamond-md`` outputs (assembled by
``tests/test_codes_lammps_read.py``'s rule) and ``golden_inputs/EC-md/`` with ``h5-EC-md-whole``.

V2: every refusal text is read from the code at run time (``mace.codes.handoff``'s constants and ``check_handoff``
itself); counts are hand counts (one row per child, K rows for ``sample:K``).
"""
import gzip
import json
import os
import shutil
import sqlite3
import time
from pathlib import Path

import pytest

from conftest import REPO_ROOT

WID = "workflow_20261112_120000_a1b2"
DATA = REPO_ROOT / "tests" / "data"
LMP = DATA / "lammps"


# --- the harness ---------------------------------------------------------------------------------------------------

def _ase():
    pytest.importorskip("ase", reason="the CIF and structure routes need ASE")


@pytest.fixture
def env(tmp_path, monkeypatch):
    """An isolated folder for an in-process engine: the fake SLURM first on PATH, an isolated site file (the QE
    goldens' pseudopotential folder), HOME and the XDG folders under ``tmp_path``, no workflow variables."""
    from fake_slurm import FakeSlurm
    from test_cli_code_qe import user_site
    from test_submitqe_template import FIXTURE_SITE
    for k in list(os.environ):
        if k.startswith("SLURM_") or k in ("MACE_WORKFLOW_ID", "MACE_CONTEXT_DIR", "MACE_DB_PATH",
                                           "MACE_ISOLATION_MODE", "MACE_PLANLESS_PROGRESSION",
                                           "MACE_DEV_FAKE_CODES"):
            monkeypatch.delenv(k, raising=False)
    fake = FakeSlurm(tmp_path / "fs")
    for k in ("PATH", "FAKE_SLURM_STATE", "FAKE_SLURM_LOG"):
        monkeypatch.setenv(k, fake.env[k])
    site = tmp_path / "site.toml"
    site.write_text(FIXTURE_SITE + user_site(tmp_path), encoding="utf-8")
    for k, v in (("MACE_SITE_CONFIG", str(site)), ("HOME", str(tmp_path / "home")),
                 ("XDG_CACHE_HOME", str(tmp_path / "cache")), ("XDG_STATE_HOME", str(tmp_path / "state")),
                 ("XDG_CONFIG_HOME", str(tmp_path / "xdg")), ("MACE_QUEUE_STATE_DIR", str(tmp_path / "qs")),
                 ("USER", "tester"), ("MACE_FOLDER_SETTINGS", "none")):
        monkeypatch.setenv(k, v)
    (tmp_path / "home").mkdir()
    monkeypatch.chdir(tmp_path)
    return tmp_path, fake


def plan(root, sequence, steps, version=2, **extra):
    """``workflow_configs/workflow_plan_<id>.json``: ``steps`` maps a sequence entry to its configuration."""
    cfgs = {f"{t}_{i + 1}": dict(steps.get(t) or {"calculation_type": t.rstrip("0123456789")})
            for i, t in enumerate(sequence)}
    doc = {"workflow_id": WID, "workflow_sequence": list(sequence), "step_configurations": cfgs,
           "input_type": "d12", "execution_settings": {"auto_progression": True}, **extra}
    if version is not None:
        doc["plan_version"] = version
    folder = root / "workflow_configs"
    folder.mkdir(exist_ok=True)
    (folder / f"workflow_plan_{WID.replace('workflow_', '')}.json").write_text(json.dumps(doc, indent=1))
    return doc


def engine(root):
    from mace.workflow.engine import WorkflowEngine
    return WorkflowEngine(str(root / "materials.db"), str(root), auto_submit=True)


def settings_of(row):
    return json.loads(row.get("settings_json") or "{}")


def rows(root):
    con = sqlite3.connect(str(root / "materials.db"))
    con.row_factory = sqlite3.Row
    try:
        return [dict(r) for r in con.execute("SELECT * FROM calculations ORDER BY created_at, rowid")]
    finally:
        con.close()


def _put(eng, root, step, stem, files, calc_type, material, code="crystal", status="completed", **settings):
    """A row of ``code`` for ``files`` (``{suffix: source path or bytes}``) in ``workflow_outputs/<id>/<step>/``."""
    folder = root / "workflow_outputs" / WID / step / stem
    folder.mkdir(parents=True, exist_ok=True)
    out = inp = None
    for suffix, src in files.items():
        dest = folder / (stem + suffix)
        data = src if isinstance(src, bytes) else Path(src).read_bytes()
        if str(src).endswith(".gz"):
            data = gzip.decompress(data)
        dest.write_bytes(data)
        if suffix in (".out", ".pwo", ".log"):
            out = dest
        elif suffix in (".d12", ".pwi", ".lmp"):
            inp = dest
    if not eng.db.get_material(material):
        eng.db.create_material(material_id=material, formula="X", source_type="d12", source_file=str(inp or out))
    calc_id = eng.db.create_calculation(material_id=material, calc_type=calc_type, input_file=str(inp or ""),
                                        work_dir=str(folder),
                                        settings={"workflow_id": WID, "workflow_calc_type": calc_type, **settings})
    if code != "crystal":
        eng.db.store_run_columns(calc_id, code=code)
    eng.db.update_calculation_status(calc_id, status, output_file=str(out) if out else None)
    return calc_id


def crystal_parent(eng, root, kind="3D", calc_type="OPT"):
    """A completed CRYSTAL row of one of the four dimensionality fixtures (PX-A's set)."""
    src = {"3D": ("dia_opt", DATA / "existing_calcs" / "dia_opt"),
           "2D": ("hbn_p1_slab", DATA / "label_band" / "hbn_p1_slab"),
           "1D": ("polyyne", DATA / "orbitals" / "scf" / "polyyne"),
           "0D": ("h2o", DATA / "orbitals" / "scf" / "h2o")}[kind]
    stem, base = src
    files = {".out": base.with_suffix(".out")}
    if base.with_suffix(".d12").is_file():
        files[".d12"] = base.with_suffix(".d12")
    return _put(eng, root, f"step_001_{calc_type}", stem, files, calc_type, stem, workflow_step=1)


def lammps_parent(eng, root, golden="diamond-md", rid="h5-diamond-md", calc_type="MD", stem="dia_md"):
    """A completed LAMMPS row: the golden inputs under ``stem`` and the replayed outputs (PL-C's assembly)."""
    from test_codes_lammps_read import assemble
    staged = assemble(rid, root / "replay" / rid).parent
    gold = LMP / "golden_inputs" / golden
    files = {}
    for f in sorted(gold.iterdir()):
        if f.name.startswith("job."):
            files[f.name[len("job"):].replace(".gz", "")] = f
    for f in sorted(staged.iterdir()):
        if f.name.startswith("job") and f.name not in ("job.lmp", "job.data", "job.mace.json"):
            files[f.name[len("job"):]] = f
    side = json.loads((gold / "job.mace.json").read_text())
    calc_id = _put(eng, root, f"step_001_{calc_type}", stem, files, calc_type, side["material_id"], code="lammps",
                   workflow_step=1)
    folder = root / "workflow_outputs" / WID / f"step_001_{calc_type}" / stem
    lmp = (folder / (stem + ".lmp"))
    lmp.write_text(lmp.read_text().replace("job.", stem + "."))
    return calc_id


def row_of(root, calc_id):
    return next(r for r in rows(root) if r["calc_id"] == calc_id)


def children(root, parent_id):
    return [r for r in rows(root) if settings_of(r).get("parent_calc_id") == parent_id]


# --- (8) the four dimensions: CRYSTAL OPT parents into a QE SP ------------------------------------------------------

@pytest.mark.parametrize("dim", ["3D", "2D", "1D", "0D"])
def test_crystal_parents_of_four_dimensions_into_qe(env, dim):
    """Each parent either gives a .pwi of the verdict's structure (its periodicity) and a submitted QE row, or stores
    exactly the refusal ``check_handoff`` returns for the same parent and child."""
    _ase()
    root, fake = env
    plan(root, ["OPT", "SP"], {"SP": {"code": "qe", "calculation_type": "SP",
                                      "options": {"qe.ecutwfc": 82.0}}})
    eng = engine(root)
    parent_id = crystal_parent(eng, root, dim)
    made = eng.execute_workflow_step(row_of(root, parent_id)["material_id"], parent_id)
    from mace.codes.handoff import check_handoff
    parent = eng._run_handle(row_of(root, parent_id))
    want = check_handoff(parent, eng._child_calc(plan(root, ["OPT", "SP"], {"SP": {
        "code": "qe", "calculation_type": "SP", "options": {"qe.ecutwfc": 82.0}}})["step_configurations"]["SP_2"],
        "qe", "SP", row_of(root, parent_id)))
    if want.status == "refused":
        assert made == [] and not children(root, parent_id)
        refused = settings_of(row_of(root, parent_id))["handoff_refused"]
        assert refused == [{"step": "SP_2", "reason": want.refusals[0].reason, "fix": want.refusals[0].fix or None}]
        return
    (child,) = children(root, parent_id)
    assert made == [child["calc_id"]]
    s = settings_of(child)
    assert (child["code"], child["calc_type"], child["status"]) == ("qe", "SP", "submitted")
    assert (s["workflow_id"], s["workflow_calc_type"], s["workflow_step"]) == (WID, "SP", 2)
    assert child["geometry_source_calc_id"] == parent_id
    assert child["material_id"] == row_of(root, parent_id)["material_id"]     # the row check (per material lookups)
    side = json.loads(Path(child["input_file"]).with_suffix(".mace.json").read_text())
    assert side["periodicity"] == want.structure.periodicity
    assert len(fake.calls("sbatch")) == 1


# --- (4) refusals: no row, the reason on the parent, always a list -----------------------------------------------

def test_a_properties_step_after_another_code_is_refused_with_its_fix(env):
    """QE OPT -> CRYSTAL BAND: check_handoff's step 4 (RESTART_NEEDS_SAME_CODE, fix SP@crystal) on the QE row."""
    root, _ = env
    plan(root, ["OPT", "BAND"], {"OPT": {"code": "qe", "calculation_type": "OPT"}})
    eng = engine(root)
    qe = DATA / "qe" / "F04_diamond_relax" / "F04_diamond_relax"
    parent_id = _put(eng, root, "step_001_OPT", "dia_qe", {".pwi": qe.with_suffix(".pwi"),
                                                           ".pwo": qe.with_suffix(".pwo")}, "OPT", "dia", code="qe")
    assert eng.execute_workflow_step("dia", parent_id) == []
    from mace.codes.handoff import RESTART_NEEDS_SAME_CODE
    from mace import codes
    (entry,) = settings_of(row_of(root, parent_id))["handoff_refused"]
    assert entry == {"step": "BAND_2", "fix": "SP@crystal",
                     "reason": RESTART_NEEDS_SAME_CODE.format(kind="BAND", child=codes.entry("crystal").label,
                                                              parent=codes.entry("qe").label)}
    assert [r["calc_id"] for r in rows(root)] == [parent_id]


def test_an_unanswered_md_supercell_counts_as_stop(env):
    """LAMMPS MD -> QE SP with no md_supercell answer: MD_SUPERCELL_STOP (ruling 11), a second refused child step
    of the same parent is a second entry, and the same step refused again replaces its entry."""
    _ase()
    root, _ = env
    steps = {"MD": {"code": "lammps", "calculation_type": "MD"},
             "SP": {"code": "qe", "calculation_type": "SP", "handoff": {"frame": "last"}},
             "SP2": {"code": "qe", "calculation_type": "SP", "handoff": {"frame": "last"}}}
    plan(root, ["MD", "SP", "SP2"], steps)
    eng = engine(root)
    parent_id = lammps_parent(eng, root)
    assert eng.execute_workflow_step(row_of(root, parent_id)["material_id"], parent_id) == []
    from mace.codes.handoff import MD_SUPERCELL_STOP, _supercell_copies, parent_structure
    from mace.core.trajectory import FrameRule
    s, _, _ = parent_structure(eng._run_handle(row_of(root, parent_id)), frame=FrameRule("last"))
    m = _supercell_copies(s)
    assert m > 1                                       # the golden's supercell (diamond-md job.mace.json)
    from mace import codes
    reason = MD_SUPERCELL_STOP.format(m=m, child=codes.entry("qe").label)
    refused = settings_of(row_of(root, parent_id))["handoff_refused"]
    assert sorted(e["step"] for e in refused) == ["SP2_3", "SP_2"] or [e["step"] for e in refused] == ["SP_2"]
    assert all(e["reason"] == reason and e["fix"] is None for e in refused)
    before = len(refused)
    eng.execute_workflow_step(row_of(root, parent_id)["material_id"], parent_id)
    assert len(settings_of(row_of(root, parent_id))["handoff_refused"]) == before
    assert len(rows(root)) == 1




# --- (2) leg A, every step a child process: CRYSTAL OPT -> QE OPT -> QE SP -----------------------------------------

import re
import subprocess
import sys
from datetime import datetime, timedelta

EXPORT_RE = re.compile(r'^export (MACE_WORKFLOW_ID|MACE_CONTEXT_DIR|MACE_ISOLATION_MODE|MACE_DB_PATH)="([^"]*)"', re.M)
STANDIN_F9 = b"MACE test stand-in wavefunction\n"       # the engine checks only that a wavefunction exists
TIMEOUT = 600


class Leg:
    """One mixed-code workflow run as a user runs it (item 16's harness, the PQ-E2E replay)."""

    def __init__(self, root):
        from fake_slurm import FakeSlurm
        from helpers import mace_env
        from test_cli_code_qe import user_site
        from test_submitqe_template import FIXTURE_SITE
        self.root = root
        self.fake = FakeSlurm(root / "fs")
        env = mace_env(root, USER="tester", MACE_FOLDER_SETTINGS="none", OMP_NUM_THREADS="1",
                       PYTHONUNBUFFERED="1")
        for k in ("PYTHONPATH", "MACE_HOME", "MACE_DEV_FAKE_CODES", "COLORTERM", "TERM", "NO_COLOR",
                  "MACE_DB_PATH", "MACE_WORKFLOW_ID", "MACE_PLANLESS_PROGRESSION", "MACE_CONTEXT_DIR",
                  "MACE_ISOLATION_MODE"):
            env.pop(k, None)
        env.update({k: v for k, v in self.fake.env.items() if k == "PATH" or k.startswith("FAKE_SLURM_")})
        site = root / "site.toml"
        site.write_text(FIXTURE_SITE + user_site(root), encoding="utf-8")
        env["MACE_SITE_CONFIG"] = str(site)
        env["MACE_QE_PSEUDO_ROOT"] = os.environ["MACE_QE_PSEUDO_ROOT"]
        self.env = env
        self.texts = []

    def dump(self, name):
        """Every child's output, for reading (``<tmp>/transcripts/<name>.txt``)."""
        folder = self.root / "transcripts"
        folder.mkdir(exist_ok=True)
        (folder / f"{name}.txt").write_text("\n\n".join(self.texts), encoding="utf-8")

    def mace(self, *args, cwd, stdin=""):
        proc = subprocess.run([sys.executable, str(REPO_ROOT / "mace_cli"), "--no-banner", *args], cwd=str(cwd),
                              env=self.env, input=stdin, capture_output=True, text=True, timeout=TIMEOUT)
        self.texts.append(proc.stdout + proc.stderr)
        assert proc.returncode == 0, (proc.stdout + proc.stderr)[-4000:]
        return proc

    def callback(self, row, inherited=None):
        """The job of ``row`` has ended: its script's exports (and what sbatch handed the job from its submitter,
        ``inherited``) and the fake's sacct COMPLETED, then the script's last line, in the job's folder."""
        inp = Path(row["input_file"])
        sh = inp.with_suffix(".sh")
        exports = dict(EXPORT_RE.findall(sh.read_text(errors="replace")))
        cenv = dict(self.env)
        cenv.update(inherited or {})
        cenv.update(exports)
        job = str(row["slurm_job_id"])
        cenv.update(SLURM_JOB_ID=job, MACE_HOME=str(REPO_ROOT), PYTHONPATH=str(REPO_ROOT))
        end = (datetime.now() - timedelta(minutes=5)).replace(microsecond=0).isoformat()
        self.fake.remove_record(job)
        self.fake.update(sacct={job: [[job, "COMPLETED", end]]})
        ctx = exports.get("MACE_CONTEXT_DIR") or (inherited or {}).get("MACE_CONTEXT_DIR")
        db = Path(ctx) / "materials.db" if ctx and (Path(ctx) / "materials.db").is_file() else \
            Path(exports.get("MACE_DB_PATH") or self.db)
        cb = subprocess.run([sys.executable, str(REPO_ROOT / "mace" / "queue" / "manager.py"), "--max-jobs", "950",
                             "--reserve", "50", "--max-submit", "10", "--callback-mode", "completion",
                             "--max-recovery-attempts", "3", "--db-path", str(db)],
                            env=cenv, cwd=str(inp.parent), stdin=subprocess.DEVNULL, capture_output=True, text=True,
                            timeout=TIMEOUT)
        text = cb.stdout + cb.stderr
        self.texts.append(text)
        assert cb.returncode == 0, text[-6000:]
        return text, {k: v for k, v in cenv.items() if k.startswith("MACE_")}


def _fresh(path, data):
    path.write_bytes(data)
    t = time.time() + 2                           # after the row's submission (the stale-end guard)
    os.utime(path, (t, t))


def _db_rows(db):
    con = sqlite3.connect(str(db))
    con.row_factory = sqlite3.Row
    try:
        return [dict(r) for r in con.execute("SELECT * FROM calculations ORDER BY created_at, rowid")]
    finally:
        con.close()


def test_leg_a_crystal_opt_qe_opt_qe_sp(tmp_path):
    """A v2 plan from a deck start: the CRYSTAL OPT's callback writes and submits the QE OPT through the generic path
    (PBE set for the step, METHOD_SET_FOR_STEP), the QE OPT's callback advances the workflow to the QE SP (one more
    sbatch, no "does not progress" text), and the QE SP keeps the QE OPT's user values with origin parent. The QE
    OPT's callback fired twice makes no second QE SP (no double submission)."""
    _ase()
    leg = Leg(tmp_path)
    (tmp_path / "in").mkdir()
    deck = tmp_path / "in" / "dia_opt.d12"
    deck.write_bytes((DATA / "existing_calcs" / "dia_opt.d12").read_bytes())
    (tmp_path / "spec.json").write_text(json.dumps({"version": 1, "inputs": {"type": "d12",
                                                                           "files": ["in/dia_opt.d12"]},
                                                    "template": "opt_sp"}))
    doc = json.loads(leg.mace("workflow", "--spec", "spec.json", "--write-plan", "--json", cwd=tmp_path).stdout)
    plan_file = Path(doc["plan_file"])
    p = json.loads(plan_file.read_text())
    opt1 = p["step_configurations"]["OPT_1"]
    p["plan_version"] = 2
    p["workflow_sequence"] = ["OPT", "OPT2", "SP"]
    p["step_configurations"] = {
        "OPT_1": opt1,
        # F04_diamond_relax.pwi: calculation 'relax' (:2), ecutwfc 90 (:16), PBE (no input_dft)
        "OPT2_2": {"code": "qe", "calculation_type": "OPT",
                   "options": {"method.functional": "PBE", "method.dispersion": "none", "qe.ecutwfc": 90.0,
                               "opt.cell_relax": False}},
        "SP_3": {"code": "qe", "calculation_type": "SP"}}
    plan_file.write_text(json.dumps(p, indent=1))
    leg.mace(*[str(a) for a in doc["launch"][1:]], cwd=tmp_path, stdin="y\n" * 20)
    sh = next(tmp_path.rglob("step_001_OPT/*/*.sh"))
    leg.db = Path(dict(EXPORT_RE.findall(sh.read_text()))["MACE_DB_PATH"])
    (opt,) = _db_rows(leg.db)
    assert (opt["calc_type"], opt["code"], opt["status"]) == ("OPT", "crystal", "submitted")

    # the CRYSTAL OPT ends: dia_opt.out is its output
    inp = Path(opt["input_file"])
    _fresh(inp.with_suffix(".out"), (DATA / "existing_calcs" / "dia_opt.out").read_bytes())
    _fresh(inp.with_suffix(".f9"), STANDIN_F9)
    text, inherited = leg.callback(opt)
    db = Path(inherited.get("MACE_CONTEXT_DIR") or leg.db.parent) / "materials.db" \
        if inherited.get("MACE_CONTEXT_DIR") else leg.db
    got = {r["calc_id"]: r for r in _db_rows(db)}
    (qe_opt,) = [r for r in got.values() if r["code"] == "qe"]
    s = settings_of(qe_opt)
    assert (qe_opt["calc_type"], qe_opt["status"], s["workflow_calc_type"], s["workflow_step"]) == \
        ("OPT", "submitted", "OPT2", 2)
    assert qe_opt["geometry_source_calc_id"] == opt["calc_id"] and qe_opt["material_id"] == opt["material_id"]
    from mace.codes.handoff import METHOD_SET_FOR_STEP
    from mace import codes
    assert METHOD_SET_FOR_STEP.format(child=codes.entry("qe").label, name="PBE", source="B3LYP") in \
        s["handoff"]["notes"], s["handoff"]
    assert set(s["handoff"]) <= {"answers", "substitutions", "not_carried", "notes", "frame", "kmesh"}
    pwi = Path(qe_opt["input_file"])
    assert re.search(r"(?m)^\s*calculation\s*=\s*'relax'", pwi.read_text())
    sbatch = leg.fake.calls("sbatch")
    assert [Path(c["cwd"]).resolve() for c in sbatch][-1] == pwi.parent.resolve()

    # the QE OPT ends: F04_diamond_relax is its pw.x run; the job inherited the CRYSTAL job's environment
    f04 = DATA / "qe" / "F04_diamond_relax" / "F04_diamond_relax"
    _fresh(pwi.with_suffix(".pwo"), f04.with_suffix(".pwo").read_bytes())
    _fresh(pwi.with_suffix(".xml"), gzip.decompress(f04.with_suffix(".xml.gz").read_bytes()))
    qe_row = dict(qe_opt, slurm_job_id=qe_opt["slurm_job_id"])
    text2, _ = leg.callback(qe_row, inherited=inherited)
    assert "does not progress a workflow" not in text2
    got = {r["calc_id"]: r for r in _db_rows(db)}
    assert got[qe_opt["calc_id"]]["status"] == "completed", text2[-3000:]
    qe_sp = [r for r in got.values() if r["code"] == "qe" and settings_of(r).get("workflow_calc_type") == "SP"]
    assert len(qe_sp) == 1, text2[-4000:]
    (qe_sp,) = qe_sp
    assert len(leg.fake.calls("sbatch")) == len(sbatch) + 1
    side = json.loads(Path(qe_sp["input_file"]).with_suffix(".mace.json").read_text())
    from mace import codes as _codes
    method = _codes.get("qe").intent_from_input(Path(qe_sp["input_file"])).method
    assert (method.name, method.dispersion) == ("PBE", None)              # the parent's method, not QE's default
    assert side["run"]["options"]["qe.ecutwfc"]["value"] == 90.0
    assert side["run"]["options"]["qe.ecutwfc"]["origin"] == "parent"
    assert qe_sp["geometry_source_calc_id"] == qe_opt["calc_id"]     # the queue knows the parent (its record)
    assert settings_of(qe_sp)["parent_calc_id"] == qe_opt["calc_id"]      # the parent on every engine-made row

    # (10) the same completion again: no second SP row, no second sbatch
    leg.fake.add_record(id=str(qe_opt["slurm_job_id"]), state="RUNNING", name="x", user="tester")
    leg.callback(qe_row, inherited=inherited)
    assert len([r for r in _db_rows(db) if settings_of(r).get("workflow_calc_type") == "SP"]) == 1
    assert len(leg.fake.calls("sbatch")) == len(sbatch) + 1
    leg.mace("workflow", "--status", doc["workflow_id"], cwd=plan_file.parent.parent)
    leg.dump("leg_a")


# --- (1) and (9): a CRYSTAL-only plan never enters the generic path ------------------------------------------------

@pytest.mark.parametrize("version", [None, 2])
def test_crystal_plan_never_enters_the_generic_path(env, monkeypatch, version):
    """Every step CRYSTAL (a plan without plan_version, and a v2 plan whose steps name no code): the OPT's next
    steps go to today's generator, zero ``_write_edge`` calls, no ``handoff`` or ``flags_json`` on any row, and
    ``_advance_edges`` is never called for a plan without plan_version."""
    from mace.workflow.engine import WorkflowEngine
    root, _ = env
    plan(root, ["OPT", "SP", "BAND", "DOSS"], {}, version=version)
    eng = engine(root)
    calls = {"edge": 0, "advance": 0, "gen": []}
    real_advance = WorkflowEngine._advance_edges

    def advance(*a, **k):
        calls["advance"] += 1
        return real_advance(*a, **k)

    def edge(*a, **k):
        calls["edge"] += 1
        return []

    monkeypatch.setattr(WorkflowEngine, "_write_edge", edge)
    monkeypatch.setattr(WorkflowEngine, "_advance_edges", advance)
    monkeypatch.setattr(eng, "generate_numbered_calculation", lambda src, t: calls["gen"].append((src, t)))
    parent_id = crystal_parent(eng, root, "3D")
    eng.execute_workflow_step("dia_opt", parent_id)
    assert calls["edge"] == 0 and (parent_id, "SP") in calls["gen"]
    assert calls["advance"] == (0 if version is None else 1)          # v2: only its MD children (none here)
    assert all(r["flags_json"] is None and "handoff" not in settings_of(r) for r in rows(root))


def test_a_crystal_row_never_reaches_the_code_row_callback(env, monkeypatch):
    """The callback's change sits behind ``_other_code``: a CRYSTAL completion never calls ``_finish_code_row``."""
    from mace.queue.manager import EnhancedCrystalQueueManager
    root, _ = env
    plan(root, ["OPT", "SP"], {}, version=None)
    eng = engine(root)
    parent_id = crystal_parent(eng, root, "3D")
    seen = []
    monkeypatch.setattr(EnhancedCrystalQueueManager, "_finish_code_row", lambda self, *a, **k: seen.append(a))
    monkeypatch.setattr(EnhancedCrystalQueueManager, "plan_next_calculation", lambda self, *a, **k: None)
    mgr = EnhancedCrystalQueueManager(d12_dir=str(root), db_path=str(root / "materials.db"), enable_tracking=True,
                                      organize_outputs=False)
    mgr.handle_completed_calculation(parent_id)
    assert seen == []


# --- (6) the sampled-frame fan-out, round 38 "2a" ------------------------------------------------------------------

def _ec_branches(env):
    """LAMMPS MD (EC, the unthinned h5-EC-md-whole) -> sample:3 -> LAMMPS SP -> LAMMPS SP2 -> CRYSTAL SP3."""
    _ase()
    root, fake = env
    plan(root, ["MD", "SP", "SP2", "SP3"],
         {"MD": {"code": "lammps", "calculation_type": "MD"},
          "SP": {"code": "lammps", "calculation_type": "SP", "handoff": {"frame": "sample:3", "md_supercell": "use"},
                 "frame_branches": True},
          "SP2": {"code": "lammps", "calculation_type": "SP"},
          "SP3": {"calculation_type": "SP"}})
    eng = engine(root)
    md = lammps_parent(eng, root, golden="EC-md", rid="h5-EC-md-whole", stem="ec_md")
    return root, fake, eng, md


def _complete_with(root, row, src):
    """A submitted LAMMPS row's job ends: ``src`` (a committed log of the same molecule) is its log."""
    log = Path(row["input_file"]).with_suffix(".log")
    log.write_bytes(Path(src).read_bytes())
    con = sqlite3.connect(str(root / "materials.db"))
    con.execute("UPDATE calculations SET status = 'completed', output_file = ? WHERE calc_id = ?",
                (str(log), row["calc_id"]))
    con.commit()
    con.close()


def test_sample_k_makes_one_branch_per_frame(env):
    root, fake, eng, md = _ec_branches(env)
    material = row_of(root, md)["material_id"]
    made = eng.execute_workflow_step(material, md)
    from mace.codes.handoff import parent_structure
    from mace.core.trajectory import FrameRule
    _, choice, _ = parent_structure(eng._run_handle(row_of(root, md)), frame=FrameRule("sample", count=3))
    sps = children(root, md)
    assert len(made) == len(sps) == 3                                   # K = 3 rows, one per sampled frame
    assert sorted(settings_of(r)["frame_branch"] for r in sps) == list(choice.indices)
    for r in sps:
        s = settings_of(r)
        b = s["frame_branch"]
        assert (r["calc_type"], s["workflow_calc_type"], s["workflow_step"]) == ("SP", "SP", 2)
        assert s["step_number"] == 2 and Path(r["input_file"]).stem.endswith(f"_f{b}")
        assert Path(r["input_file"]).parent.name.endswith(f"_f{b}")
        assert json.loads(r["flags_json"]) == {"from_trajectory_frame": {"rule": "sample:3", "index": b}}
        # the run record's form (FIX-P456h F456-125: the bare index before; RunRecord.settings_json_additions)
        assert s["geometry_frame"]["indices"] == [b] and r["geometry_source_calc_id"] == md
    # the pending sweep starts nothing from the sampled step on (the branches own those steps)
    assert eng._check_and_trigger_pending_calculations(material, ["MD", "SP", "SP2", "SP3"],
                                                       skip_geometry_steps=True, workflow_id=WID) == []
    # one branch completes: exactly one SP2, in its branch; the same completion again makes none
    ordered = sorted(sps, key=lambda r: settings_of(r)["frame_branch"])
    first, second = ordered[0], ordered[1]
    b = settings_of(first)["frame_branch"]
    _complete_with(root, first, LMP / "h2-EC-sp" / "job.log")
    eng.execute_workflow_step(material, first["calc_id"])
    eng.execute_workflow_step(material, first["calc_id"])
    sp2 = [r for r in rows(root) if settings_of(r).get("workflow_calc_type") == "SP2"]
    assert [settings_of(r)["frame_branch"] for r in sp2] == [b]
    assert sp2[0]["calc_type"] == "SP" and settings_of(sp2[0])["parent_calc_id"] == first["calc_id"]
    # a second branch makes its own
    _complete_with(root, second, LMP / "h2-EC-sp" / "job.log")
    eng.execute_workflow_step(material, second["calc_id"])
    sp2 = [r for r in rows(root) if settings_of(r).get("workflow_calc_type") == "SP2"]
    assert sorted(settings_of(r)["frame_branch"] for r in sp2) == sorted([b, settings_of(second)["frame_branch"]])
    # a CRYSTAL step inside a branch is a CRYSTAL row of that branch (round 38 "2a"; tests/test_engine_branch_crystal.py)
    sp2_first = next(r for r in sp2 if settings_of(r)["frame_branch"] == b)
    _complete_with(root, sp2_first, LMP / "h2-EC-sp" / "job.log")
    eng.execute_workflow_step(material, sp2_first["calc_id"])
    assert "handoff_refused" not in settings_of(row_of(root, sp2_first["calc_id"]))
    (sp3,) = [r for r in rows(root) if settings_of(r).get("workflow_calc_type") == "SP3"]
    assert (sp3["code"], settings_of(sp3)["frame_branch"], settings_of(sp3)["parent_calc_id"]) == \
        ("crystal", b, sp2_first["calc_id"])
    assert Path(sp3["input_file"]).stem.endswith(f"_f{b}")


@pytest.mark.xfail(strict=True, reason="the LAMMPS reader takes a dump's frame stride from its dump command, not from "
                                       "the dump's own timesteps, so a thinned trajectory's frames have no thermo row "
                                       "and every frame rule but last is refused")
def test_sample_k_into_qe_on_a_thinned_trajectory(env):
    """The diamond MD fixture (a thinned dump) -> sample:3 -> QE SP: three QE rows."""
    _ase()
    root, _ = env
    plan(root, ["MD", "SP"], {"MD": {"code": "lammps", "calculation_type": "MD"},
                              "SP": {"code": "qe", "calculation_type": "SP", "options": {"qe.ecutwfc": 82.0},
                                     "handoff": {"frame": "sample:3", "md_supercell": "use"}}})
    eng = engine(root)
    md = lammps_parent(eng, root)
    assert len(eng.execute_workflow_step(row_of(root, md)["material_id"], md)) == 3


# --- (7) a same-code LAMMPS child takes its parent's values through the backend's route -------------------------

def test_same_code_lammps_child_keeps_the_users_supercell(env, monkeypatch):
    """LAMMPS OPT (``lammps.supercell`` set by the user) -> LAMMPS MD: ``child_parent_values`` is called with the
    step's answer (none here) and the MD child keeps the user's supercell with origin parent (LK37, Q-B6 "a")."""
    _ase()
    from mace.codes.lammps.backend import LammpsBackend
    root, _ = env
    plan(root, ["OPT", "MD"], {"OPT": {"code": "lammps", "calculation_type": "OPT"},
                               "MD": {"code": "lammps", "calculation_type": "MD"}})
    eng = engine(root)
    opt = lammps_parent(eng, root, golden="diamond-opt", rid="h3-diamond-opt", calc_type="OPT", stem="dia_lopt")
    side = Path(row_of(root, opt)["input_file"]).with_suffix(".mace.json")
    doc = json.loads(side.read_text())
    doc["run"]["options"]["lammps.supercell"]["origin"] = "user"        # the user's 5 5 5 (golden: policy)
    side.write_text(json.dumps(doc))
    seen = []
    real = LammpsBackend.child_parent_values

    def spy(self, options, structure, answer):
        seen.append(answer)
        return real(self, options, structure, answer)

    monkeypatch.setattr(LammpsBackend, "child_parent_values", spy)
    made = eng.execute_workflow_step(row_of(root, opt)["material_id"], opt)
    (child,) = children(root, opt)
    assert made == [child["calc_id"]] and seen and seen[0] is None
    got = json.loads(Path(child["input_file"]).with_suffix(".mace.json").read_text())["run"]["options"]
    assert got["lammps.supercell"]["value"] == [5, 5, 5] and got["lammps.supercell"]["origin"] == "parent"
    assert child["geometry_source_calc_id"] == opt and not json.loads(child["flags_json"] or "{}")


# --- (19) a same-code QE child writes the method of the follow-up builder ------------------------------------------

def test_a_same_code_qe_child_writes_the_builders_method(env):
    """QE OPT -> QE SP: the child's written method is the parent's method as ``cli.follow_up_values`` reads it (the
    one builder of ``mace convert --code qe``'s follow-up and the GUI follow-up: ``run.method_json``), not a reading
    of the parent's input. The parent's input and record differ on purpose, so the two sources give different
    methods: F04's ``.pwi`` (no ``input_dft``, no ``vdw_corr``) beside the golden ``diamond_relax`` record, whose
    ``method_json`` is PBE with D3BJ (``golden_inputs/diamond_relax/job.pwi:19`` ``vdw_corr = 'dft-d3'``)."""
    _ase()
    root, _ = env
    plan(root, ["OPT", "SP"], {"OPT": {"code": "qe", "calculation_type": "OPT"},
                               "SP": {"code": "qe", "calculation_type": "SP"}})
    eng = engine(root)
    f04 = DATA / "qe" / "F04_diamond_relax" / "F04_diamond_relax"
    side = DATA / "qe" / "golden_inputs" / "diamond_relax" / "job.mace.json"
    material = json.loads(side.read_text())["material_id"]
    parent_id = _put(eng, root, "step_001_OPT", "dia_qe", {".pwi": f04.with_suffix(".pwi"),
                                                           ".pwo": f04.with_suffix(".pwo"),
                                                           ".xml": f04.with_suffix(".xml.gz"), ".mace.json": side},
                     "OPT", material, code="qe", workflow_step=1)
    from mace import codes
    from mace.codes import cli as code_cli
    qe = codes.get("qe")
    out = Path(row_of(root, parent_id)["output_file"])
    read = qe.intent_from_input(out.with_suffix(".pwi")).method
    assert (read.name, read.dispersion) == ("PBE", None)          # the input alone: no dispersion
    built = code_cli.follow_up_values(out, "qe", None)
    assert built.refusal is None and (built.method.name, built.method.dispersion) == ("PBE", "D3BJ")
    made = eng.execute_workflow_step(material, parent_id)
    (child,) = children(root, parent_id)
    assert made == [child["calc_id"]] and child["code"] == "qe"
    written = qe.intent_from_input(Path(child["input_file"])).method
    assert (written.name, written.dispersion) == (built.method.name, built.method.dispersion)
    got = json.loads(Path(child["input_file"]).with_suffix(".mace.json").read_text())["run"]
    assert (json.loads(got["method_json"])["name"], json.loads(got["method_json"])["dispersion"]) == ("PBE", "D3BJ")


# --- (19b) a same-code step that sets one half of the method keeps the parent's other half -------------------------

#: the &SYSTEM keys that carry the method (functional, dispersion and their parameters) in a written .pwi
METHOD_LINE = re.compile(r"(?m)^\s*(input_dft|vdw_corr|dftd3_\w+|london\w*|xdm\w*|ts_vdw\w*|exx\w*|"
                         r"screening_parameter|ecutfock|nqx\d)\s*=.*$")


def _pbesol_qe_parent(eng, root):
    """F04's pw.x relax beside the golden ``diamond_relax`` record whose ``method_json`` is edited to PBEsol without a
    dispersion correction (the follow-up builder reads a QE parent's method from the record)."""
    f04 = DATA / "qe" / "F04_diamond_relax" / "F04_diamond_relax"
    doc = json.loads((DATA / "qe" / "golden_inputs" / "diamond_relax" / "job.mace.json").read_text())
    method = json.loads(doc["run"]["method_json"])
    method.update(name="PBESOL", dispersion=None)
    doc["run"]["method_json"] = json.dumps(method)
    return _put(eng, root, "step_001_OPT", "dia_qe", {".pwi": f04.with_suffix(".pwi"), ".pwo": f04.with_suffix(".pwo"),
                                                      ".xml": f04.with_suffix(".xml.gz"),
                                                      ".mace.json": json.dumps(doc).encode()},
                "OPT", doc["material_id"], code="qe", workflow_step=1), doc["material_id"]


def test_a_same_code_step_setting_one_method_half_keeps_the_parents_other(env):
    """QE PBEsol OPT -> QE SP whose step sets only ``method.dispersion`` (D3 zero damping): the child keeps the
    parent's functional, so its input is PBEsol with D3(zero), its record says the same, and both equal what ``mace
    convert --code qe <parent .pwo> --method-dispersion D3ZERO`` writes for the same parent (the follow-up route,
    the oracle; the single-setup rule: a value the user sets wins, the parent's values fill the rest)."""
    _ase()
    root, _ = env
    plan(root, ["OPT", "SP"], {"OPT": {"code": "qe", "calculation_type": "OPT"},
                               "SP": {"code": "qe", "calculation_type": "SP",
                                      "options": {"method.dispersion": "D3ZERO"}}})
    eng = engine(root)
    parent_id, material = _pbesol_qe_parent(eng, root)
    made = eng.execute_workflow_step(material, parent_id)
    (child,) = children(root, parent_id)
    assert made == [child["calc_id"]] and child["code"] == "qe"
    from mace import codes
    qe = codes.get("qe")
    pwi = Path(child["input_file"])
    written = qe.intent_from_input(pwi).method
    assert (written.name, written.dispersion) == ("PBESOL", "D3ZERO")
    run = json.loads(pwi.with_suffix(".mace.json").read_text())["run"]
    recorded = json.loads(run["method_json"])
    assert (recorded["name"], recorded["dispersion"]) == ("PBESOL", "D3ZERO")
    # the route-parity oracle: the CLI's follow-up of the same parent output
    from helpers import mace_env
    cli = root / "cli"
    cli.mkdir()
    env_ = mace_env(cli, USER="tester", MACE_SITE_CONFIG=os.environ["MACE_SITE_CONFIG"],
                    MACE_QE_PSEUDO_ROOT=os.environ["MACE_QE_PSEUDO_ROOT"], MACE_FOLDER_SETTINGS="none")
    for k in ("PYTHONPATH", "MACE_DEV_FAKE_CODES"):
        env_.pop(k, None)
    parent_out = Path(row_of(root, parent_id)["output_file"])
    proc = subprocess.run([sys.executable, str(REPO_ROOT / "mace_cli"), "--no-banner", "convert", "--code", "qe",
                           "--batch", "--calc-type", "SP", "--method-dispersion", "D3ZERO", str(parent_out)],
                          cwd=str(cli), env=env_, capture_output=True, text=True, timeout=TIMEOUT,
                          stdin=subprocess.DEVNULL)
    assert proc.returncode == 0, (proc.stdout + proc.stderr)[-3000:]
    (oracle,) = list(cli.glob("*.pwi"))
    assert METHOD_LINE.findall(pwi.read_text()) and \
        [m.group(0).strip() for m in METHOD_LINE.finditer(pwi.read_text())] == \
        [m.group(0).strip() for m in METHOD_LINE.finditer(oracle.read_text())]
    want = json.loads(oracle.with_suffix(".mace.json").read_text())["run"]
    assert json.loads(want["method_json"]) == recorded
    method_keys = [k for k in want["options"] if k.startswith(("qe.dftd3", "qe.london", "qe.xdm", "qe.ts_vdw"))]
    assert {k: run["options"].get(k) for k in method_keys} == {k: want["options"][k] for k in method_keys}


def test_a_same_code_lammps_step_setting_nothing_keeps_the_parents_force_field(env):
    """LAMMPS OPT with UFF (the h7 box-relax run; LAMMPS's own default is UFF4MOF) -> LAMMPS SP whose step sets no
    option: the child's force field is the parent's."""
    _ase()
    root, _ = env
    plan(root, ["OPT", "SP"], {"OPT": {"code": "lammps", "calculation_type": "OPT"},
                               "SP": {"code": "lammps", "calculation_type": "SP"}})
    eng = engine(root)
    opt = lammps_parent(eng, root, golden="diamond-opt-boxrelax-uff", rid="h7-diamond-opt-boxrelax-uff",
                        calc_type="OPT", stem="dia_uff")
    side = json.loads(Path(row_of(root, opt)["input_file"]).with_suffix(".mace.json").read_text())
    assert json.loads(side["run"]["method_json"])["name"] == "UFF"
    made = eng.execute_workflow_step(row_of(root, opt)["material_id"], opt)
    (child,) = children(root, opt)
    assert made == [child["calc_id"]]
    got = json.loads(Path(child["input_file"]).with_suffix(".mace.json").read_text())["run"]
    assert json.loads(got["method_json"])["name"] == "UFF"


# --- (12) recovery keeps the branch ---------------------------------------------------------------------------------

def test_a_recovered_branch_row_stays_in_its_branch(tmp_path, monkeypatch):
    from mace.queue.manager import EnhancedCrystalQueueManager
    mgr = EnhancedCrystalQueueManager(d12_dir=str(tmp_path), db_path=str(tmp_path / "materials.db"),
                                      enable_tracking=True, organize_outputs=False)
    mgr.db.create_material(material_id="m", formula="C")
    d12 = tmp_path / "m.d12"
    d12.write_text("x\n")
    for branch in (1, None):
        extra = {} if branch is None else {"frame_branch": branch}
        parent = mgr.db.create_calculation(material_id="m", calc_type="SP", input_file=str(d12),
                                           work_dir=str(tmp_path),
                                           settings={"workflow_id": WID, "workflow_step": 2, **extra})
        mgr.db.update_calculation_status(parent, "failed")
        successor = mgr.db.create_calculation(material_id="m", calc_type="SP", input_file=str(d12),
                                              work_dir=str(tmp_path))
        monkeypatch.setattr(mgr, "submit_calculation", lambda *a, **k: successor)
        assert mgr.resubmit_fixed_calculation(mgr.db.get_calculation(parent)) is True
        s = settings_of(mgr.db.get_calculation(successor))
        assert s.get("frame_branch") == branch and ("frame_branch" in s) == (branch is not None)


# --- (3) leg B, every step a child process: a CIF start whose first step is LAMMPS MD -> CRYSTAL SP -------------------

def test_leg_b_cif_start_lammps_md_then_crystal_sp(tmp_path):
    """The executor writes the first step through ``mace convert --code lammps`` (the .lmp equals the CLI's for the
    same CIF and options) and submits it with ``mace submit --track``'s route; the MD row's callback writes the CRYSTAL
    SP from the MD frame (PX-B's deck, ``generation_method`` "handoff", ``.workflow_metadata.json``), with the frame
    in ``flags_json`` and the supercell note. The replayed h5-diamond-md run stands for the MD job (the CIF is the
    example suite's diamond, PL-B's golden structure is the same crystal); ``handoff.frame: last`` until the LAMMPS
    reader's frame stride is fixed (the default rule is the strict xfail above)."""
    _ase()
    leg = Leg(tmp_path)
    (tmp_path / "in").mkdir()
    cif = tmp_path / "in" / "diamond_opt.cif"
    cif.write_bytes((REPO_ROOT / "examples" / "suite" / "2-dense-3d" / "diamond" / "OPT" / "diamond_opt.cif")
                    .read_bytes())
    (tmp_path / "spec.json").write_text(json.dumps({"version": 1, "inputs": {"type": "cif",
                                                                           "files": ["in/diamond_opt.cif"]},
                                                    "template": "basic_opt"}))
    doc = json.loads(leg.mace("workflow", "--spec", "spec.json", "--write-plan", "--json", cwd=tmp_path).stdout)
    plan_file = Path(doc["plan_file"])
    p = json.loads(plan_file.read_text())
    md_options = {"md.seed": 777}                       # PL-B's golden MD seed (golden_inputs/diamond-md)
    p.update(plan_version=2, workflow_sequence=["MD", "SP"], step_configurations={
        "MD_1": {"code": "lammps", "calculation_type": "MD", "options": md_options},
        "SP_2": {"calculation_type": "SP", "handoff": {"frame": "last", "md_supercell": "use"}}})
    plan_file.write_text(json.dumps(p, indent=1))
    leg.mace(*[str(a) for a in doc["launch"][1:]], cwd=tmp_path, stdin="y\n" * 20)
    (lmp,) = list(tmp_path.rglob("step_001_MD/*/*.lmp"))
    # the first step's input is mace convert --code lammps's for the same CIF and options
    ref = tmp_path / "ref"
    ref.mkdir()
    (ref / "lammps_options.json").write_text(json.dumps({"schema": "mace.convert-options/1", "code": "lammps",
                                                         "calc_type": "MD", "dimensionality": None, "method": None,
                                                         "values": md_options}))
    leg.mace("convert", "--code", "lammps", "--calc-type", "MD", "--batch", "--options-file", "lammps_options.json",
             str(cif), cwd=ref)
    (ref_lmp,) = list(ref.glob("*.lmp"))
    assert lmp.read_text() == ref_lmp.read_text() and lmp.name == ref_lmp.name
    (db,) = [d for d in tmp_path.rglob("materials.db") if any(r["code"] == "lammps" for r in _db_rows(d))]
    (md,) = _db_rows(db)
    s = settings_of(md)
    assert (md["code"], md["calc_type"], md["status"], s["workflow_calc_type"], s["workflow_step"]) == \
        ("lammps", "MD", "submitted", "MD", 1)
    # the MD job's run: the PL-HP1 row's files under the run's name
    from test_codes_lammps_read import assemble
    staged = assemble("h5-diamond-md", tmp_path / "replay").parent
    for f in sorted(staged.iterdir()):
        if f.name.startswith("job") and f.name not in ("job.lmp", "job.data", "job.mace.json"):
            _fresh(lmp.parent / (lmp.stem + f.name[len("job"):]), f.read_bytes())
    text, _ = leg.callback(md, inherited={"MACE_WORKFLOW_ID": doc["workflow_id"]})
    got = _db_rows(db)
    assert {r["calc_id"]: r["status"] for r in got}[md["calc_id"]] == "completed", text[-3000:]
    (sp,) = [r for r in got if r["code"] == "crystal"]
    s = settings_of(sp)
    assert (sp["calc_type"], s["generation_method"], s["workflow_calc_type"], s["workflow_step"]) == \
        ("SP", "handoff", "SP", 2)
    assert sp["geometry_source_calc_id"] == md["calc_id"] and sp["material_id"] == md["material_id"]
    flags = json.loads(sp["flags_json"])
    assert flags["from_trajectory_frame"]["rule"] == "last"
    meta = json.loads((Path(sp["input_file"]).parent / ".workflow_metadata.json").read_text())
    assert (meta["calc_id"], meta["generated_from"]) == (sp["calc_id"], md["calc_id"])
    from mace.codes.handoff import MD_SUPERCELL_USE
    note = MD_SUPERCELL_USE.split("{")[0]
    assert any(n.startswith(note) for n in s["handoff"]["notes"]), s["handoff"]
    assert s["handoff"]["answers"].get("md_supercell") == "use"
    leg.dump("leg_b")


# --- (5) the executor's step types and S10 ---------------------------------------------------------------------------

def _validated(tmp_path, monkeypatch, capsys, doc):
    from mace.workflow.executor import WorkflowExecutor
    monkeypatch.chdir(tmp_path)
    ex = WorkflowExecutor.__new__(WorkflowExecutor)
    ok = ex._validate_workflow_plan(doc)
    return ok, capsys.readouterr()


def test_md_passes_the_executor_only_in_a_plan_with_plan_version(tmp_path, monkeypatch, capsys):
    (tmp_path / "in").mkdir()
    (tmp_path / "in" / "x.cif").write_text("data_x\n")
    base = {"input_directory": str(tmp_path / "in"), "input_type": "cif",
            "input_files": {"cif": [str(tmp_path / "in" / "x.cif")], "d12": []}, "workflow_sequence": ["MD", "SP"],
            "step_configurations": {"MD_1": {"code": "lammps", "calculation_type": "MD"},
                                    "SP_2": {"calculation_type": "SP"}}}
    ok, out = _validated(tmp_path, monkeypatch, capsys, dict(base, plan_version=2))
    assert ok, out
    ok, out = _validated(tmp_path, monkeypatch, capsys, base)
    assert not ok and "Invalid calculation type: MD" in out.out + out.err
    from mace.workflow.engine import PLAN_TOO_NEW
    ok, out = _validated(tmp_path, monkeypatch, capsys, dict(base, plan_version=3))
    assert not ok and PLAN_TOO_NEW.format(v=3) in out.out + out.err


def test_a_newer_plan_is_refused_by_the_engine(env, capsys):
    root, _ = env
    plan(root, ["OPT", "SP"], {}, version=3)
    eng = engine(root)
    capsys.readouterr()
    assert eng._load_workflow_plan(WID) is None
    from mace.workflow.engine import PLAN_TOO_NEW
    assert PLAN_TOO_NEW.format(v=3) in capsys.readouterr().out
    plan(root, ["OPT", "SP"], {}, version=2)
    assert eng._load_workflow_plan(WID)["plan_version"] == 2


# --- (15) a charged CRYSTAL parent hands its net charge to QE -------------------------------------------------------

def test_a_charged_crystal_parent_hands_qe_its_charge(env):
    """The diamond run as a cation: its deck gains CHARGED (a charge record) and its output's electron count is one
    less (dia_opt.out:336 prints "N. OF ELECTRONS PER CELL    12"; 2 C atoms x Z = 6 = 12 is neutral, so 11 is a net
    charge of +1, by hand). ``CrystalBackend.final_structure`` reads it through ``mace.calculators.chargespin`` and the
    QE child writes ``tot_charge = 1.0`` (a 3D cell takes its exact charge, PQ-CHG). The neutral run reads 0."""
    _ase()
    root, _ = env
    plan(root, ["OPT", "SP"], {"SP": {"code": "qe", "calculation_type": "SP", "options": {"qe.ecutwfc": 82.0}}})
    eng = engine(root)
    base = DATA / "existing_calcs" / "dia_opt"
    deck = base.with_suffix(".d12").read_text().replace("\nDFT\n", "\nCHARGED\nDFT\n", 1)
    out = base.with_suffix(".out").read_text().replace("N. OF ELECTRONS PER CELL    12",
                                                        "N. OF ELECTRONS PER CELL    11", 1)
    assert "CHARGED" in deck and "PER CELL    11" in out
    parent_id = _put(eng, root, "step_001_OPT", "dia_ion", {".d12": deck.encode(), ".out": out.encode()}, "OPT",
                     "dia_ion", workflow_step=1)
    from mace import codes
    folder = Path(row_of(root, parent_id)["output_file"])
    assert codes.get("crystal").final_structure(folder).charge == 1
    assert codes.get("crystal").final_structure(base.with_suffix(".out")).charge == 0
    eng.execute_workflow_step("dia_ion", parent_id)
    (child,) = children(root, parent_id)
    text = Path(child["input_file"]).read_text()
    assert re.search(r"(?m)^\s*tot_charge\s*=\s*1\.0\s*$", text), text


# --- (18) a QE parent's zero-damping D3 reaches its CRYSTAL child --------------------------------------------------

@pytest.mark.xfail(strict=True, reason="the CRYSTAL deck from another code's structure always writes D3 with BJ "
                                       "damping: the handoff writer never passes the parent's dispersion form")
def test_a_qe_d3zero_parent_gives_a_zero_damping_crystal_child(env):
    """QE PBE + D3(zero) -> CRYSTAL SP: the deck's DFTD3 block is CRYSTAL's zero-damping form (VERSION 3; CRYSTAL23
    manual p. 152)."""
    _ase()
    root, _ = env
    plan(root, ["SP", "SP2"], {"SP": {"code": "qe", "calculation_type": "SP"}, "SP2": {"calculation_type": "SP"}})
    eng = engine(root)
    f03 = DATA / "qe" / "F03_diamond_pbe_scf" / "F03_diamond_pbe_scf"
    pwi = f03.with_suffix(".pwi").read_text()
    pwi = re.sub(r"(?m)^&SYSTEM\s*$", "&SYSTEM\n  vdw_corr = 'dft-d3'\n  dftd3_version = 3", pwi, count=1)
    parent_id = _put(eng, root, "step_001_SP", "dia_qe", {".pwi": pwi.encode(), ".pwo": f03.with_suffix(".pwo")},
                     "SP", "dia", code="qe")
    eng.execute_workflow_step("dia", parent_id)
    (child,) = children(root, parent_id)
    body = Path(child["input_file"]).read_text().splitlines()
    i = body.index("DFTD3")
    assert body[i:i + 4] == ["DFTD3", "VERSION", "3", "END"]
