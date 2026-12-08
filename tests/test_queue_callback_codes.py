"""The job's completion callback for every registered code (PQ-H2; contracts/QE.md Q12, Q17, QC13;
contracts/CODES.md §4 ``output_for``/``classify``; CORE §10.1 ``code_of``, ``OUTCOME_TO_DB_STATUS``).

A row whose ``code_of(row)`` is not the default code goes through its backend: the output by
``output_for``, the verdict by ``classify`` (SLURM's out-of-memory and time-limit verdict first), the store
path (``store_run``), the file records of the input's own ``<stem>.*`` files, and no recovery. CRYSTAL rows
keep every line they had.

The callback runs as the job script runs it: ``mace/queue/manager.py --callback-mode completion`` in a child
(``tests/array_helpers.py:callback``) with the fake SLURM of ``tests/fake_slurm.py`` first on PATH. The child
sees ``qe`` through its permanent registry entry; the dev fakes only through ``MACE_DEV_FAKE_CODES=1`` in the
child's environment (never this process's: ``tests/conftest.py`` pops it). Fixtures are copies in ``tmp_path``
of committed files: PQ-B's golden ``diamond_sp`` input and sidecar, and PQ-H0's pw.x outputs, whose
``tests/data/qe/MANIFEST.json`` rows give each class. Texts MACE prints are compared with what the code gives
in this process at run time, never copied.
"""
import contextlib
import io
import json
import lzma
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

import pytest

from array_helpers import callback, rows, task_env
from conftest import REPO_ROOT
from fake_code import dev_fakes  # noqa: F401 (a fixture)
from fake_slurm import FakeSlurm
from test_local_run_qe import UPF, _module_in_login_shell, box  # noqa: F401 (box: a fixture)

from mace import codes
from mace.core.refusal import RefusedError

# the output names of the two derived definitions of mace/properties/defs/magnetic_order.py (UXR2 wave 4,
# MAG-g): a spin-polarized run stores some of them beside the code's own keys (test_mag_g_extract.py)
MAG_DERIVED = {"magnetic_total_moment_mub", "magnetic_absolute_moment_mub", "magnetic_site_moments",
                "magnetic_max_site_moment_mub", "magnetic_state_reached", "magnetic_order_intended",
                "magnetic_ordering_id", "magnetic_order_kept", "magnetic_order_details",
                "magnetic_space_group_without_moments", "magnetic_energy_vs_fm_mev"}

pytestmark = pytest.mark.xdist_group("queue_callback_codes")

QE_DATA = REPO_ROOT / "tests" / "data" / "qe"
MANIFEST = json.loads((QE_DATA / "MANIFEST.json").read_text())["fixtures"]
GOLDEN = QE_DATA / "golden_inputs" / "diamond_sp"          # a MACE-written input and sidecar (PQ-B)
F03 = QE_DATA / "F03_diamond_pbe_scf" / "F03_diamond_pbe_scf.pwo"
F13A = QE_DATA / "F13a_scf_maxstep" / "F13a_scf_maxstep.pwo"
F27 = QE_DATA / "F27_handwritten_default_outdir"
SUITE = REPO_ROOT / "examples" / "suite"
DIAMOND_SP = SUITE / "2-dense-3d" / "diamond" / "SP"
SI_UPF = UPF.replace('element="C"', 'element="Si"')        # F27's ATOMIC_SPECIES: Si 28.085000 Si_std.upf
TIMEOUT = 300


def classes(fixture):
    """The classes PQ-H0 recorded for ``fixture`` (tests/data/qe/MANIFEST.json, V2)."""
    return MANIFEST[fixture]["classes"]


@pytest.fixture(autouse=True)
def _qe_registered():
    """``qe`` is a permanent registry entry from W16 on: this file fails, never skips, without it."""
    codes.get("qe")


# --- helpers -------------------------------------------------------------------------------------

def _env(root, fake):
    """The fake SLURM's environment, a private HOME and XDG folders; no dev switch, no color variables."""
    env = dict(fake.env)
    for name in ("home", "xdg", "cache", "state"):
        (root / name).mkdir(parents=True, exist_ok=True)
    env.update(HOME=str(root / "home"), XDG_CONFIG_HOME=str(root / "xdg"), XDG_CACHE_HOME=str(root / "cache"),
               XDG_STATE_HOME=str(root / "state"), USER="tester")
    for k in ("PYTHONPATH", "MACE_HOME", "COLORTERM", "TERM", "NO_COLOR", "MACE_DEV_FAKE_CODES"):
        env.pop(k, None)
    return env


def manager(db, work):
    """The queue manager in this process, as ``mace run --track`` builds it."""
    from mace.queue.manager import EnhancedCrystalQueueManager
    with contextlib.redirect_stdout(io.StringIO()):
        m = EnhancedCrystalQueueManager(d12_dir=str(work), enable_tracking=True, organize_outputs=False,
                                        enable_error_recovery=False, db_path=str(db))
    m.auto_submit_followups = False
    return m


def qe_job(work, name="job"):
    """PQ-B's golden diamond_sp input, sidecar and checksum file as ``work/<name>.*``."""
    work.mkdir(parents=True, exist_ok=True)
    for suffix in (".pwi", ".mace.json", ".pseudo.sha256"):
        shutil.copyfile(GOLDEN / ("job" + suffix), work / (name + suffix))
    return work / (name + ".pwi")


def fresh(path, src=None, text=None):
    """Write ``path`` (a copy of ``src`` or ``text``) with an mtime after the row's submission."""
    if src is not None:
        shutil.copyfile(src, path)
    else:
        path.write_text(text)
    t = time.time() + 2
    os.utime(path, (t, t))
    return path


def submitted_qe(tmp_path, job_id="5001", name="job"):
    """A QE row registered as `mace submit --track` would: ``register_run`` with a job id."""
    work = tmp_path / "qe"
    inp = qe_job(work, name)
    db = tmp_path / "materials.db"
    m = manager(db, work)
    calc_id = m.register_run(inp, work_dir=work, slurm_job_id=job_id, status="submitted")
    return work, inp, db, calc_id


def run_callback(tmp_path, db, work, sacct=None, extra_env=None, end="2026-11-04T12:00:00"):
    fake = FakeSlurm(tmp_path / "fs")
    if sacct:
        fake.update(sacct={job: [[job, state, end]] for job, state in sacct.items()})
    env = _env(tmp_path, fake)
    cb = callback(env, work, db, mode="completion", extra_env=dict(extra_env or {}, MACE_DB_PATH=str(db)),
                  timeout=TIMEOUT)
    text = cb.stdout + cb.stderr
    assert cb.returncode == 0, text[-6000:]
    assert "Traceback" not in text, text[-6000:]
    return fake, text


def row_of(db, calc_id):
    return rows(db)[calc_id]


def property_names(db, calc_id):
    with sqlite3.connect(str(db)) as conn:
        names = [r[0] for r in conn.execute("SELECT property_name FROM properties WHERE calc_id = ?", (calc_id,))]
        names += [r[0] for r in conn.execute("SELECT property_name FROM property_blobs WHERE calc_id = ?",
                                             (calc_id,))]
    return sorted(set(names) - MAG_DERIVED)     # the derived rows: test_mag_g_extract.py


def file_names(db, calc_id):
    with sqlite3.connect(str(db)) as conn:
        return sorted(r[0] for r in conn.execute("SELECT file_name FROM files WHERE calc_id = ?", (calc_id,)))


def extracted_names(out, material_id, calc_id):
    """The keys PQ-C's reader gives ``out`` a value for (the store keeps exactly these)."""
    from mace.codes.qe import read
    return sorted(k for k, v in read.extract(Path(out), material_id, calc_id).items() if v is not None)


# --- (1) output_for ------------------------------------------------------------------------------

def test_output_for_of_every_code():
    crystal = codes.get("crystal")
    decks = sorted(SUITE.rglob("*.d12")) + sorted(SUITE.rglob("*.d3"))
    assert len(decks) > 20
    for deck in decks:
        # V2: the path _own_output builds for a CRYSTAL row, work_dir / f"{stem}.out" (manager.py)
        assert crystal.output_for(deck) == deck.parent / (deck.stem + ".out"), deck
    assert crystal.output_for(Path("x.d12")) == crystal.output_for(Path("x.d3")) == Path("x.out")
    # V2: QEBackend.output_for, the input with the suffix .pwo (mace/codes/qe/backend.py)
    assert codes.get("qe").output_for(Path("job.pwi")) == Path("job.pwo")
    import test_backend_crystal_parity as parity
    assert "output_for" not in parity.STUBS


# --- (2) a completed QE row ----------------------------------------------------------------------

def test_a_completed_qe_row_is_stored_through_its_code(tmp_path):
    work, inp, db, calc_id = submitted_qe(tmp_path)
    row = row_of(db, calc_id)
    sidecar = json.loads((work / "job.mace.json").read_text())
    assert row["status"] == "submitted" and row["slurm_job_id"] == "5001" and row["code"] == "qe"
    assert row["material_id"] == sidecar["material_id"]
    out = fresh(work / "job.pwo", F03)
    fake, text = run_callback(tmp_path, db, work, sacct={"5001": "COMPLETED"})
    row = row_of(db, calc_id)
    assert row["status"] == "completed", text[-4000:]
    assert row["output_file"] == str(out) and row["code"] == "qe"
    # V2: F03_diamond_pbe_scf.pwo line 2, "     Program PWSCF v.7.4.1 starts on 30Oct2026 at 14:43:10"
    assert row["code_version"] == "7.4.1"
    assert row["method_json"] == sidecar["run"]["method_json"]
    assert row["error_type"] is None
    want = extracted_names(out, row["material_id"], calc_id)
    assert want and property_names(db, calc_id) == want
    try:
        import ase  # noqa: F401
    except ImportError:
        assert "ASE is not installed" in text, text[-3000:]
    else:
        assert (work / "job.final.cif").is_file() and (work / "job.final.extxyz").is_file()
    assert file_names(db, calc_id) == sorted(p.name for p in work.glob("job.*"))
    assert fake.calls("sbatch") == []
    assert "Handling completed calculation" not in text        # CRYSTAL's handler never ran


# --- (3) a failed QE row -------------------------------------------------------------------------

def test_a_failed_qe_row_keeps_its_class_and_is_recovered(tmp_path):
    # QL-J: the failed SCF is recovered through QE's table (Q13 :407, mixing_beta 0.3 once) and resubmitted with
    # the job script `mace submit --nosubmit job.pwi` wrote beside it; the parent keeps its class, its records
    # follow the files renamed .prev1
    from datetime import datetime, timedelta
    from test_codes_qe_recovery import render_job_sh
    work, inp, db, calc_id = submitted_qe(tmp_path)
    (work / "job.sh").write_text(render_job_sh(tmp_path / "r", sorted(GOLDEN.iterdir()), "job.pwi")[0])
    fresh(work / "job.pwo", F13A)
    end = (datetime.now() - timedelta(minutes=5)).replace(microsecond=0).isoformat()
    fake, text = run_callback(tmp_path, db, work, sacct={"5001": "COMPLETED"}, end=end)
    row = row_of(db, calc_id)
    assert row["status"] == "resubmitted", text[-4000:]
    assert row["error_type"] == classes("F13a_scf_maxstep")[0] == "SCF_NOT_CONVERGED"
    assert property_names(db, calc_id) == []
    assert len(fake.calls("sbatch")) == 1
    assert "recovered: mixing_beta 0.7 -> 0.3; resubmitted as job" in text
    assert re.search(r"(?m)^\s*mixing_beta = 0\.3$", (work / "job.pwi").read_text())
    # the golden input's electron_maxstep (diamond_sp job.pwi "300", UX-2's scf tier) is never touched (X9)
    assert "electron_maxstep = 300" in (work / "job.pwi").read_text()
    # a failed row is a complete record too (REV-W17 nit 24): its own files, now job.pwi.prev1 and job.pwo.prev1, and
    # the version its output prints (V2: F13a_scf_maxstep.pwo line 2, "     Program PWSCF v.7.4.1 starts on ...")
    names = file_names(db, calc_id)
    assert "job.pwo.prev1" in names and "job.pwi.prev1" in names and row["output_file"].endswith("job.pwo.prev1")
    assert row["code_version"] == "7.4.1"
    (new,) = [r for r in rows(db).values() if r["calc_id"] != calc_id]
    settings = json.loads(new["settings_json"])
    assert new["status"] == "submitted" and new["code"] == "qe" and settings["parent_calc_id"] == calc_id
    assert settings["qe"]["recovery"][-1]["mixing_beta"] == [0.7, 0.3]


def test_a_failed_qe_row_recorded_without_the_lock_keeps_its_files(tmp_path, capsys):
    work, inp, db, calc_id = submitted_qe(tmp_path, job_id="4242_0")
    fresh(work / "job.pwo", F13A)
    m = manager(db, work)
    m._classify_own_code_row(row_of(db, calc_id))
    text = capsys.readouterr().out
    row = row_of(db, calc_id)
    assert (row["status"], row["error_type"]) == ("failed", "SCF_NOT_CONVERGED"), text
    assert "(recorded without the lock)" in text
    # REV-W17 nit 24; V2: F13a_scf_maxstep.pwo line 2 (v.7.4.1)
    assert file_names(db, calc_id) == sorted(p.name for p in work.glob("job.*"))
    assert row["code_version"] == "7.4.1"


# --- (4) SLURM's verdict first -------------------------------------------------------------------

def _cut_before_job_done():
    """F03 cut before its SCF converges (no "convergence has been achieved", no "JOB DONE.")."""
    lines = F03.read_text().splitlines(keepends=True)
    cut = next(i for i, l in enumerate(lines) if "convergence has been achieved" in l)
    return "".join(lines[:cut - 5])


@pytest.mark.parametrize("state,cls", [
    ("OUT_OF_MEMORY", "MEMORY"),          # V2: contracts/QE.md Q12 row MEMORY, "SLURM state OUT_OF_MEMORY"
    ("TIMEOUT", "WALLTIME_HARD"),         # V2: contracts/QE.md Q12 row WALLTIME_HARD, "SLURM TIMEOUT"
    ("FAILED", "UNKNOWN_END"),            # ended, output unclassified (PQ-H2 §1.3, the recorded deviation)
])
def test_slurm_state_comes_first(tmp_path, state, cls):
    work, inp, db, calc_id = submitted_qe(tmp_path)
    out = fresh(work / "job.pwo", text=_cut_before_job_done())
    assert codes.get("qe").classify(out) == ("unknown", None)     # the cut output alone gives no verdict
    fake, text = run_callback(tmp_path, db, work, sacct={"5001": state})
    row = row_of(db, calc_id)
    assert (row["status"], row["error_type"]) == ("failed", cls), text[-4000:]
    assert row["slurm_state"] == state
    if cls == "UNKNOWN_END":
        last = [l for l in out.read_text().splitlines() if l.strip()][-1].strip()
        assert last in row["error_message"]
    assert property_names(db, calc_id) == [] and fake.calls("sbatch") == []


def test_the_job_logs_time_limit_line_is_walltime_hard(tmp_path):
    """QE.md Q12 WALLTIME_HARD: "SLURM TIMEOUT (or the job log's time-limit line)" (REV-W17 finding 7): a job
    sacct calls CANCELLED whose -o log says it was canceled for its time limit, read as CRYSTAL reads it
    (``_walltime_kill_evidence``, the ``*-<jobid>.o`` log)."""
    work, inp, db, calc_id = submitted_qe(tmp_path)
    fresh(work / "job.pwo", text=_cut_before_job_done())
    # the line SLURM writes to the job's own -o log (tests/test_opt_timeout_restart.py, measured on HPCC)
    (work / "job-5001.o").write_text("[2026-11-04T12:53:46.235] error: *** JOB 5001 ON amr-026 CANCELLED AT "
                                     "2026-11-04T12:53:46 DUE TO TIME LIMIT ***\n")
    fake, text = run_callback(tmp_path, db, work, sacct={"5001": "CANCELLED"})
    row = row_of(db, calc_id)
    assert (row["status"], row["error_type"]) == ("failed", "WALLTIME_HARD"), text[-4000:]
    assert row["error_message"] == "job-5001.o: CANCELLED DUE TO TIME LIMIT"
    assert row["slurm_state"] == "CANCELLED"
    assert property_names(db, calc_id) == [] and fake.calls("sbatch") == []
    # without the log line the same job stays UNKNOWN_END (PQ-H2 §1.3)
    work2, inp2, db2, calc2 = submitted_qe(tmp_path / "nolog")
    fresh(work2 / "job.pwo", text=_cut_before_job_done())
    run_callback(tmp_path / "nolog", db2, work2, sacct={"5001": "CANCELLED"})
    assert row_of(db2, calc2)["error_type"] == "UNKNOWN_END"


# --- (5) no output -------------------------------------------------------------------------------

def test_no_output_and_an_ended_job(tmp_path):
    work, inp, db, calc_id = submitted_qe(tmp_path)
    fake, text = run_callback(tmp_path, db, work, sacct={"5001": "FAILED"})
    row = row_of(db, calc_id)
    assert (row["status"], row["error_type"]) == ("failed", "no_output"), text[-4000:]
    assert row["error_message"] == f"Job 5001 left the queue (FAILED) without writing job.pwo in {work}"
    assert fake.calls("sbatch") == []


# --- (6) a hand-written input without a sidecar, and refused stores ------------------------------

def _f27(work, upf=True):
    work.mkdir(parents=True, exist_ok=True)
    name = F27.name
    for suffix in (".pwi", ".pwo"):
        shutil.copyfile(F27 / (name + suffix), work / (name + suffix))
    hours_ago = time.time() - 3 * 3600
    os.utime(work / (name + ".pwo"), (hours_ago, hours_ago))     # finished long before it is recorded
    if upf:
        (work / "pseudo").mkdir()
        (work / "pseudo" / "Si_std.upf").write_text(SI_UPF)      # F27: pseudo_dir = './pseudo'
    return work / (name + ".pwi")


def test_a_hand_written_run_is_ingested(tmp_path, capsys):
    from mace.codes.qe import foreign
    from mace.core.identity import material_id_from_file
    work = tmp_path / "hand"
    inp = _f27(work)
    db = tmp_path / "materials.db"
    m = manager(db, work)
    calc_id = m.ingest_finished(inp)
    text = capsys.readouterr().out
    side = json.loads(inp.with_suffix(".mace.json").read_text())
    assert side["run"]["qe"]["foreign_input"] is True and inp.with_suffix(".pseudo.sha256").is_file()
    row = row_of(db, calc_id)
    assert row["status"] == "completed", text
    assert row["submitted_at"] is None and row["code"] == "qe"
    assert json.loads(row["flags_json"]).get("hand_written") is True
    assert row["material_id"] == side["material_id"] == material_id_from_file(str(inp))
    assert side["material_id_note"] == foreign.MATERIAL_ID_NOTE
    out = inp.with_suffix(".pwo")
    want = extracted_names(out, row["material_id"], calc_id)
    assert want and property_names(db, calc_id) == want


def test_a_hand_written_input_without_its_pseudopotential_is_refused(tmp_path):
    from mace.codes.qe import foreign
    work = tmp_path / "hand"
    inp = _f27(work, upf=False)
    with pytest.raises(ValueError) as expected:
        foreign.ensure_sidecar(inp, write=False)
    db = tmp_path / "materials.db"
    m = manager(db, work)
    with pytest.raises(RefusedError) as info:
        m.ingest_finished(inp)
    assert str(info.value) == str(expected.value)
    assert rows(db) == {}
    with sqlite3.connect(str(db)) as conn:
        assert conn.execute("SELECT count(*) FROM materials").fetchone() == (0,)
    assert not inp.with_suffix(".mace.json").exists()


@pytest.mark.parametrize("how", ["no sidecar", "another material"])
def test_a_refused_store_records_the_verdict_and_no_property(tmp_path, how):
    work, inp, db, calc_id = submitted_qe(tmp_path)
    side = work / "job.mace.json"
    if how == "no sidecar":
        side.unlink()
    else:
        data = json.loads(side.read_text())
        data["material_id"] = "structure-000000000000"
        side.write_text(json.dumps(data))
    out = fresh(work / "job.pwo", F03)
    fake, text = run_callback(tmp_path, db, work, sacct={"5001": "COMPLETED"})
    row = row_of(db, calc_id)
    assert row["status"] == "completed", text[-4000:]
    from mace.database.materials import MaterialDatabase
    with pytest.raises(RefusedError) as refused:
        codes.get("qe").store_run(MaterialDatabase(str(db)), out, material_id=row["material_id"], calc_id=calc_id)
    assert f"not stored: {refused.value}" in text, text[-4000:]
    assert property_names(db, calc_id) == []
    assert fake.calls("sbatch") == []


# --- (7) a job array task, row-scoped, without the queue lock ------------------------------------

QUEUE_LOCK = """
import sys, time
sys.path.insert(0, sys.argv[3])
from mace.queue.queue_lock_manager import QueueLockManager
from pathlib import Path
m = QueueLockManager(lock_dir=Path(sys.argv[1]))
assert m.acquire_lock('queue_state', 10)
print('held', flush=True)
time.sleep(float(sys.argv[2]))
m.release_lock('queue_state')
"""


def test_an_array_task_row_completes_without_the_lock(tmp_path):
    work, inp, db, calc_id = submitted_qe(tmp_path, job_id="4242_0")
    fresh(work / "job.pwo", F03)
    holder = subprocess.Popen([sys.executable, "-c", QUEUE_LOCK, str(db.parent / ".queue_locks"), "60",
                               str(REPO_ROOT)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                              env=dict(os.environ, PYTHONPATH=str(REPO_ROOT)))
    try:
        assert holder.stdout.readline().strip() == "held", holder.stderr.read()
        fake, text = run_callback(tmp_path, db, work,
                                  extra_env=dict(task_env("4242", 0, 9100), MACE_ARRAY_LOCK_SCALE="0.01"))
    finally:
        holder.kill()
        holder.wait()
    assert "recording this task's own result without it" in text, text[-4000:]
    row = row_of(db, calc_id)
    assert row["status"] == "completed", text[-4000:]
    assert property_names(db, calc_id) == extracted_names(work / "job.pwo", row["material_id"], calc_id)
    assert fake.calls("sbatch") == []


# --- (8) the shape of another code: the dev fake MD code -----------------------------------------

def _fake_md_row(tmp_path, b, db, job_id="5001"):
    from mace.codes.devfakes import fake_md
    from mace.core.calculation import CalculationSpec
    from mace.core.dynamics import MDIntent
    from mace.core.methods import MethodDescriptor
    from mace.core.structure import Structure
    from mace.database.materials import MaterialDatabase
    work = tmp_path / "md"
    work.mkdir()
    cell = [[3.57, 0.0, 0.0], [0.0, 3.57, 0.0], [0.0, 0.0, 3.57]]
    s = Structure.from_cell([6, 6], [[0.0, 0.0, 0.0], [0.89, 0.89, 0.89]], cell, pbc=(True, True, False))
    calc = CalculationSpec(method=MethodDescriptor("forcefield", "UFF"), calc_type="MD", code="fake_md",
                           md=MDIntent(steps=100, stride=1, timestep_fs=0.5), settings={})
    (deck,) = [p for p in b.write_input(calc, work, structure=s, parent=None, job_name="job")]
    mdb = MaterialDatabase(str(db))
    calc_id = mdb.create_calculation(material_id="fake-md-material", calc_type="MD", input_file=str(deck),
                                     work_dir=str(work))
    mdb.store_run_columns(calc_id, code="fake_md")
    mdb.update_calculation_status(calc_id, "submitted", slurm_job_id=job_id)
    out = fake_md.run_fake(deck)
    t = time.time() + 2
    os.utime(out, (t, t))
    return work, deck, out, calc_id


def test_a_fake_md_row_gets_its_own_verdict_and_no_store(tmp_path, dev_fakes):
    b = dev_fakes["fake_md"]
    db = tmp_path / "materials.db"
    work, deck, out, calc_id = _fake_md_row(tmp_path, b, db)
    assert b.classify(out) == ("completed", None)
    label = codes.entry("fake_md").label
    fake, text = run_callback(tmp_path, db, work, sacct={"5001": "COMPLETED"}, extra_env={"MACE_DEV_FAKE_CODES": "1"})
    row = row_of(db, calc_id)
    assert row["status"] == "completed" and row["output_file"] == str(out), text[-4000:]
    assert f"no store path for {label} runs yet: the result is recorded, its properties are not" in text
    assert property_names(db, calc_id) == [] and fake.calls("sbatch") == []
    # registration refuses a fake (G6): the refusal submission and storage give
    m = manager(db, work)
    before = rows(db)
    with pytest.raises(RefusedError) as info:
        m.register_run(deck)
    assert [r.reason for r in info.value.refusals] == [codes.submission_refusal("fake_md").reason]
    assert rows(db) == before


def test_a_backend_member_not_built_yet_leaves_the_row(tmp_path, dev_fakes, monkeypatch, capsys):
    b = dev_fakes["fake_md"]
    db = tmp_path / "materials.db"
    work, deck, out, calc_id = _fake_md_row(tmp_path, b, db)

    def classify(self, out):
        raise NotImplementedError("classify: PL-C, MACE 1.1.7")     # as a backend's _later raises it

    monkeypatch.setattr(type(b), "classify", classify)
    m = manager(db, work)
    capsys.readouterr()
    m.finish_run(calc_id)
    text = capsys.readouterr().out
    assert row_of(db, calc_id)["status"] == "submitted"
    label = codes.entry("fake_md").label
    assert (f"this MACE cannot read {label} runs here: classify: PL-C, MACE 1.1.7; the row is left for a "
            "later callback") in text, text


# --- (9) CRYSTAL unchanged -----------------------------------------------------------------------

def crystal_sp_callback(root, tree=REPO_ROOT):
    """The suite's diamond SP: a submitted CRYSTAL row (created by the 1.1.6 path, no code column written),
    its output placed, sacct COMPLETED, the callback of ``tree``. Returns (normalized stdout, row, file
    records, property count). The PQ-H2 hand-off runs it on the base tree as well and compares."""
    from mace.database.materials import MaterialDatabase
    work = root / "sp"
    work.mkdir(parents=True)
    deck = work / "diamond_sp.d12"
    shutil.copyfile(DIAMOND_SP / "diamond_sp.d12", deck)
    db = root / "materials.db"
    mdb = MaterialDatabase(str(db))
    mdb.create_material("diamond", "C2")
    calc_id = mdb.create_calculation(material_id="diamond", calc_type="SP", input_file=str(deck),
                                     work_dir=str(work))
    mdb.update_calculation_status(calc_id, "submitted", slurm_job_id="5001")
    out = work / "diamond_sp.out"
    out.write_bytes(lzma.decompress((DIAMOND_SP / "diamond_sp.out.xz").read_bytes()))
    fake = FakeSlurm(root / "fs")
    fake.update(sacct={"5001": [["5001", "COMPLETED", "2026-11-04T12:00:00"]]})
    env = _env(root, fake)
    env.update(PYTHONPATH=str(tree), MACE_HOME=str(tree), MACE_DB_PATH=str(db))
    cb = subprocess.run([sys.executable, str(tree / "mace" / "queue" / "manager.py"), "--callback-mode",
                         "completion", "--db-path", str(db)], cwd=str(work), env=env, capture_output=True,
                        text=True, timeout=TIMEOUT)
    assert cb.returncode == 0, cb.stdout[-4000:] + cb.stderr[-3000:]
    text = (cb.stdout + cb.stderr).replace(calc_id, "<CALC>").replace(str(root), "<ROOT>")
    text = re.sub(r"\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}:\d{2}(\.\d+)?", "<TIME>", text)
    row = {k: v for k, v in row_of(db, calc_id).items() if not k.endswith("_at")}
    row = json.loads(json.dumps(row).replace(calc_id, "<CALC>").replace(str(root), "<ROOT>"))
    return text, row, file_names(db, calc_id), len(property_names(db, calc_id)), fake.calls("sbatch")


def test_a_crystal_row_is_recorded_as_before(tmp_path):
    from mace.core.run import DEFAULT_CODE, code_of
    text, row, files, n_props, sbatch = crystal_sp_callback(tmp_path)
    assert row["status"] == "completed" and code_of(row) == DEFAULT_CODE, text[-4000:]
    assert "Handling completed calculation: <CALC>" in text and n_props > 0
    assert "diamond_sp.out" in files and sbatch == []
    for new_line in ("cannot read", "no store path", "not stored:", "no automatic recovery"):
        assert new_line not in text


def test_the_callback_imports_no_qe_module():
    code = ("import json, sys\nimport mace.queue.manager\n"
            "print(json.dumps(sorted(m for m in sys.modules if m.startswith('mace.codes.qe'))))")
    env = {k: v for k, v in os.environ.items() if k not in ("MACE_DEV_FAKE_CODES",)}
    env["PYTHONPATH"] = str(REPO_ROOT)
    r = subprocess.run([sys.executable, "-c", code], cwd=str(REPO_ROOT), env=env, capture_output=True, text=True,
                       timeout=120)
    assert r.returncode == 0, r.stderr[-3000:]
    assert json.loads(r.stdout.strip().splitlines()[-1]) == []


# --- (10) mace run --track of a QE input ---------------------------------------------------------

needs_no_module = pytest.mark.skipif(
    _module_in_login_shell(), reason="a login shell here has `module`: the job script would load the real QE")


def _tracked(box, stub_pwo):
    import hashlib
    for name in ("job.pwi", "job.mace.json"):
        shutil.copyfile(GOLDEN / name, box.work / name)
    (box.work / "pseudo").mkdir()
    (box.work / "pseudo" / "C_std.upf").write_text(UPF)
    (box.work / "job.pseudo.sha256").write_text(f"{hashlib.sha256(UPF.encode()).hexdigest()}  C_std.upf\n")
    r = box.run("--track", "job.pwi", "--timeout", "10m", "-n", "2", STUB_PWO=str(stub_pwo))
    assert r.returncode in (0, 1), r.text
    (row,) = rows(box.work / "materials.db").values()
    return r, row


@needs_no_module
def test_track_of_a_qe_input_stores_its_own_properties(box):
    from mace.codes.qe import runtime
    r, row = _tracked(box, F03)
    assert r.returncode == 0, r.text
    sidecar = json.loads((box.work / "job.mace.json").read_text())
    assert row["status"] == "completed" and row["code"] == "qe", r.text
    assert row["material_id"] == sidecar["material_id"]
    db = box.work / "materials.db"
    assert property_names(db, row["calc_id"]) == extracted_names(box.work / "job.pwo", row["material_id"],
                                                                 row["calc_id"])
    with sqlite3.connect(str(db)) as conn:
        (mid, formula, meta), = conn.execute("SELECT material_id, formula, metadata_json FROM materials").fetchall()
    assert (mid, formula, json.loads(meta)) == runtime.material_record(box.work / "job.pwi")
    settings = json.loads(row["settings_json"])
    assert settings["run_mode"] == "local" and settings["ranks"] == 2 and settings["pid"] and settings["host"]


@needs_no_module
def test_track_of_a_failed_qe_run_stores_its_class(box, tmp_path, monkeypatch):
    from mace.submission import local_run
    r, row = _tracked(box, F13A)
    assert row["status"] == "failed", r.text
    assert row["error_type"] == classes("F13a_scf_maxstep")[0] == "SCF_NOT_CONVERGED"
    db = box.work / "materials.db"
    assert property_names(db, row["calc_id"]) == []
    # no recovery sweep takes it: the completion callback leaves it as it is and submits nothing
    fake, text = run_callback(tmp_path / "cb", db, box.work)
    assert row_of(db, row["calc_id"]) == row and fake.calls("sbatch") == []
    # the lost-run sweep still reads the row's run_mode, host and pid
    settings = json.loads(row["settings_json"])
    gone = subprocess.Popen([sys.executable, "-c", "pass"])
    gone.wait()
    settings["pid"] = gone.pid
    with sqlite3.connect(str(db)) as conn:
        conn.execute("UPDATE calculations SET status = 'running', settings_json = ? WHERE calc_id = ?",
                     (json.dumps(settings), row["calc_id"]))
    monkeypatch.chdir(box.work)
    with contextlib.redirect_stdout(io.StringIO()):
        local_run.Tracker(settings["host"])
    after = row_of(db, row["calc_id"])
    assert (after["status"], after["error_type"]) == ("failed", "local_lost")


# --- (11) the callback's run record: the columns a folder build of the same outputs writes (REV-P2-A finding 3) ---

def _suite_diamond(root):
    """The suite's diamond SP and BAND in ``root/SP`` and ``root/BAND``, every ``.xz`` file unpacked."""
    for kind in ("SP", "BAND"):
        src, dest = SUITE / "2-dense-3d" / "diamond" / kind, root / kind
        dest.mkdir(parents=True)
        for p in sorted(src.iterdir()):
            if p.suffix == ".xz":
                (dest / p.stem).write_bytes(lzma.decompress(p.read_bytes()))
            else:
                shutil.copyfile(p, dest / p.name)
    return root


def _record(db):
    """{calc_type: the run-record columns} and the material's symmetry, with the BAND row's parent by its type."""
    with sqlite3.connect(str(db)) as conn:
        conn.row_factory = sqlite3.Row
        calcs = {r["calc_id"]: dict(r) for r in conn.execute("SELECT * FROM calculations")}
        (meta,) = [json.loads(r[0] or "{}") for r in conn.execute(
            "SELECT metadata_json FROM materials WHERE material_id = 'diamond'")]
    out = {}
    for r in calcs.values():
        flags = json.loads(r["flags_json"] or "{}")
        parent = calcs.get(r["prerequisite_calc_id"] or "")
        out[r["calc_type"]] = {"code_version": r["code_version"], "method_json": r["method_json"],
                               "method_fingerprint": r["method_fingerprint"], "lineage": flags.get("lineage"),
                               "method_source": flags.get("method_source"),
                               "parent": parent["calc_type"] if parent else None}
    return out, meta.get("symmetry")


def test_the_callback_writes_the_run_record_a_folder_build_writes(tmp_path):
    """The suite's diamond SP, then its BAND, completed through ``handle_completed_calculation`` (the queue
    callback's CRYSTAL path), against ``mace analyze --extract-properties DIR --register`` of the same outputs: the
    code version, the method and its fingerprint, the BAND's inferred parent and flags, and the material's group
    are the same; the queue's submission time is kept."""
    from mace.database.materials import MaterialDatabase
    cb = _suite_diamond(tmp_path / "cb")
    db = tmp_path / "cb.db"
    mdb = MaterialDatabase(str(db))
    mdb.create_material("diamond", "C2")
    m = manager(db, cb)
    submitted = {}
    for kind, inp, out in (("SP", "diamond_sp.d12", "diamond_sp.out"), ("BAND", "diamond_band.d3", "diamond_band.out")):
        calc_id = mdb.create_calculation(material_id="diamond", calc_type=kind, input_file=str(cb / kind / inp),
                                         work_dir=str(cb / kind))
        mdb.update_calculation_status(calc_id, "submitted", slurm_job_id=str(5001 + len(submitted)))
        submitted[kind] = row_of(db, calc_id)["submitted_at"]
        mdb.update_calculation_status(calc_id, "completed", output_file=str(cb / kind / out))
        with contextlib.redirect_stdout(io.StringIO()):
            m.handle_completed_calculation(calc_id)
    _suite_diamond(tmp_path / "cli")
    env = {k: v for k, v in os.environ.items() if k not in ("COLORTERM", "TERM", "NO_COLOR", "MACE_HOME", "PYTHONPATH")}
    env.update(MACE_SITE_CONFIG="none", MACE_FOLDER_SETTINGS="none", MPLBACKEND="Agg")
    p = subprocess.run([sys.executable, str(REPO_ROOT / "mace_cli"), "--no-banner", "analyze", "--extract-properties",
                        "cli", "--db-path", "cli.db", "--register"], cwd=str(tmp_path), env=env,
                       capture_output=True, text=True, timeout=900)
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    got, got_sym = _record(db)
    want, want_sym = _record(tmp_path / "cli.db")
    for kind in ("SP", "BAND"):
        assert want[kind]["code_version"] and want[kind]["method_json"] and want[kind]["method_fingerprint"], want
        assert got[kind] == want[kind], (kind, got[kind], want[kind])
    assert got["BAND"]["parent"] == "SP" and got["BAND"]["lineage"] == "inferred"
    assert want_sym and got_sym == want_sym
    assert {k: row["submitted_at"] for k, row in
            ((r["calc_type"], r) for r in rows(db).values())} == submitted        # the queue's times are kept
