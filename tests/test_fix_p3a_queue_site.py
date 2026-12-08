"""FIX-P3a: the run's node and CPU model, `--exclude-amd20` for QE and LAMMPS jobs, and `mace site set`'s empty value
(FIX-P3 ledger rows F3-92, F3-135, F3-90, F3-44; Marcus, round 112: "yeah do the 3 things makes sense", items 2 and 3
as ruled: "Check that each QE/LAMMPS run records its node and CPU model" and "Check that the QE and LAMMPS job scripts
honor `mace submit --exclude` as CRYSTAL's do").

1. F3-92, F3-135: a completion stores the node list under ``settings_json.host`` and the CPU model of the node that
   ran the job under ``settings_json.cpu_model``: the in-job callback of a QE and a LAMMPS job (SLURM's
   ``SLURM_JOB_NODELIST``; the CPU model read on that node, here this machine's ``/proc/cpuinfo``), a local
   ``mace run --track`` of a QE input and of a CRYSTAL deck (the host it ran on). A completion recorded by another
   job's sweep (not the node that ran the job) stores neither: nothing is guessed.
2. F3-90: under ``[crystal] node_features`` (CRYSTAL's key) ``mace submit --nosubmit --exclude-amd20`` of a QE and a
   LAMMPS input writes the AMD20 node-name exclusion it writes without the key and says so in the words of that
   route; a CRYSTAL deck keeps the node-type constraint and its line.
3. F3-44: ``mace site set paths.scratch_fallback ""`` answers "Now: none".

V2: the expected CPU model is read by the test from ``/proc/cpuinfo``'s own ``model name`` line; the AMD20 node list
is the fake SLURM's node table of ``tests/listed_fix_w12_amd20.py`` (amr-000, amr-001, nvf-000), its exclusion string
``AMD20``; the console words are the route without the site key's, read from that route's own run here.
"""
import json
import os
import re
import shutil
import socket
import sqlite3
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

import listed_fix_w12_amd20 as A
from array_helpers import callback
from conftest import REPO_ROOT
from fake_slurm import FakeSlurm
from test_array_default_path_golden import _env as submit_env
from test_local_run_qe import box  # noqa: F401 (a fixture)
from test_queue_callback_codes import F03, _env, fresh, manager, submitted_qe
from test_submit_code_inputs import golden_pwi, lammps_input
from test_submitqe_template import FIXTURE_SITE

LMP = REPO_ROOT / "tests" / "data" / "lammps"
FEATURES = "amd22|amd24|intel18|intel21"          # tests/test_fix_w12_amd20.py: MSU HPCC's CPU node types
SUITE_SP = REPO_ROOT / "examples" / "suite" / "2-dense-3d" / "diamond" / "SP" / "diamond_sp.d12"
TIMEOUT = 300


def cpu_model():
    """This machine's CPU model as its own /proc/cpuinfo names it (None where it names none)."""
    try:
        for line in Path("/proc/cpuinfo").read_text(errors="replace").splitlines():
            key, _, value = line.partition(":")
            if key.strip() == "model name" and value.strip():
                return value.strip()
    except OSError:
        pass
    return None


def settings(db, calc_id):
    with sqlite3.connect(str(db)) as conn:
        return json.loads(conn.execute("SELECT settings_json FROM calculations WHERE calc_id = ?",
                                       (calc_id,)).fetchone()[0] or "{}")


def _callback(tmp_path, db, work, extra_env=None, sacct=None):
    fake = FakeSlurm(tmp_path / "fs")
    if sacct:
        fake.update(sacct={job: [[job, state, "2026-11-04T12:00:00"]] for job, state in sacct.items()})
    env = _env(tmp_path, fake)
    cb = callback(env, work, db, mode="completion", extra_env=dict(extra_env or {}, MACE_DB_PATH=str(db)),
                  timeout=TIMEOUT)
    text = cb.stdout + cb.stderr
    assert cb.returncode == 0 and "Traceback" not in text, text[-6000:]
    return text


def _want(host):
    want = {"host": host}
    if cpu_model() is not None:
        want["cpu_model"] = cpu_model()
    return want


# --- 1: F3-92, F3-135 -------------------------------------------------------------------------------------------------

def test_the_in_job_callback_of_a_qe_job_stores_its_node_and_cpu_model(tmp_path):
    work, inp, db, calc_id = submitted_qe(tmp_path, job_id="5001")
    fresh(work / "job.pwo", F03)
    text = _callback(tmp_path, db, work, extra_env={"SLURM_JOB_ID": "5001", "SLURM_JOB_NODELIST": "agg-011"})
    s = settings(db, calc_id)
    assert {k: s.get(k) for k in ("host", "cpu_model") if k in s} == _want("agg-011"), text[-3000:]


def test_the_in_job_callback_of_a_lammps_job_stores_its_node_and_cpu_model(tmp_path):
    work = tmp_path / "lmp"
    inp = lammps_input(work, "job")
    db = tmp_path / "materials.db"
    calc_id = manager(db, work).register_run(inp, work_dir=work, slurm_job_id="5002", status="submitted")
    fresh(work / "job.log", LMP / "h2-EC-sp" / "job.log")
    text = _callback(tmp_path, db, work, extra_env={"SLURM_JOB_ID": "5002", "SLURM_JOB_NODELIST": "acm-[037-038]"})
    s = settings(db, calc_id)
    assert {k: s.get(k) for k in ("host", "cpu_model") if k in s} == _want("acm-[037-038]"), text[-3000:]


def test_a_completion_another_jobs_sweep_records_stores_no_node(tmp_path):
    """Guard (green at M_P3): the sweep runs on another node; what it would read there is not this job's."""
    work, inp, db, calc_id = submitted_qe(tmp_path, job_id="5001")
    fresh(work / "job.pwo", F03)
    _callback(tmp_path, db, work, sacct={"5001": "COMPLETED"},
              extra_env={"SLURM_JOB_ID": "7777", "SLURM_JOB_NODELIST": "nvl-001"})
    s = settings(db, calc_id)
    assert "host" not in s and "cpu_model" not in s, s


def test_a_local_qe_run_stores_its_host_and_cpu_model(box):
    box.handwritten()
    r = box.run("--track", "job.pwi", "--timeout", "10m", "-n", "2")
    assert r.returncode == 0, r.text
    with sqlite3.connect(str(box.work / "materials.db")) as conn:
        (calc_id, status), = conn.execute("SELECT calc_id, status FROM calculations").fetchall()
    assert status == "completed"
    s = settings(box.work / "materials.db", calc_id)
    assert s["run_mode"] == "local"
    assert {k: s.get(k) for k in ("host", "cpu_model") if k in s} == _want(socket.gethostname())


def test_a_local_crystal_run_records_its_cpu_model_beside_its_host(tmp_path, monkeypatch):
    from mace.submission import local_run
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MACE_SITE_CONFIG", "none")
    deck = tmp_path / "diamond_sp.d12"
    shutil.copyfile(SUITE_SP, deck)
    tracker = local_run.Tracker(socket.gethostname())
    calc_id = tracker.start(local_run.Deck(deck), SimpleNamespace(cores=1))
    s = settings(tmp_path / "materials.db", calc_id)
    assert {k: s.get(k) for k in ("host", "cpu_model") if k in s} == _want(socket.gethostname())


# --- 2: F3-90 ---------------------------------------------------------------------------------------------------------

def _submit(tmp_path, target, features, cwd):
    fake = FakeSlurm(tmp_path / "fs", {"nodes": A.NODES})
    env = submit_env(tmp_path, fake)                        # MSU HPCC's host name (its exclusion choices apply)
    site = tmp_path / "site.toml"
    site.write_text(FIXTURE_SITE + (f'[crystal]\nnode_features = "{features}"\n' if features else ""),
                    encoding="utf-8")
    env["MACE_SITE_CONFIG"] = str(site)
    env["MACE_QE_PSEUDO_ROOT"] = os.environ["MACE_QE_PSEUDO_ROOT"]
    p = subprocess.run([sys.executable, str(REPO_ROOT / "mace_cli"), "--no-banner", "submit", "--nosubmit",
                        "--exclude-amd20", str(target)], cwd=str(cwd), env=env, input="", capture_output=True,
                       text=True, timeout=600)
    return p, p.stdout + p.stderr


def _directives(script):
    text = script.read_text()
    return (re.findall(r"(?m)^#SBATCH --exclude=(\S+)$", text), re.findall(r"(?m)^#SBATCH --constraint=(\S+)$", text))


@pytest.mark.parametrize("code", ["qe", "lammps"])
def test_exclude_amd20_applies_to_another_codes_job_under_the_site_key(tmp_path, code):
    def make(root):
        return golden_pwi(root / "w") if code == "qe" else lammps_input(root / "w", "job")
    plain_root, keyed_root = tmp_path / "plain", tmp_path / "keyed"
    # the route without the site key: its exclusion and its words
    inp = make(plain_root)
    p, plain = _submit(plain_root, inp.name, None, inp.parent)
    assert p.returncode == 0, plain[-3000:]
    assert _directives(inp.with_suffix(".sh")) == ([A.AMD20], [])
    words = [f"Excluding the AMD20 nodes (--exclude={A.AMD20})."]
    assert all(w in plain for w in words), plain[-3000:]
    # under [crystal] node_features: the same exclusion and the same words; nothing of CRYSTAL's node types
    inp = make(keyed_root)
    p, keyed = _submit(keyed_root, inp.name, FEATURES, inp.parent)
    assert p.returncode == 0, keyed[-3000:]
    assert _directives(inp.with_suffix(".sh")) == ([A.AMD20], []), keyed[-3000:]
    assert all(w in keyed for w in words), keyed[-3000:]
    assert "Keeping CRYSTAL jobs" not in keyed and A.TIP not in keyed


def test_a_crystal_deck_keeps_its_node_types_under_the_site_key(tmp_path):
    """Guard (green at M_P3): the CRYSTAL route's script and line, byte for byte as before."""
    d = tmp_path / "w"
    d.mkdir()
    shutil.copyfile(SUITE_SP, d / "diamond_sp.d12")
    p, out = _submit(tmp_path, "diamond_sp.d12", FEATURES, d)
    assert p.returncode == 0, out[-3000:]
    assert _directives(d / "diamond_sp.sh") == ([], [FEATURES])
    assert f"Keeping CRYSTAL jobs to the node types of [crystal] node_features: {FEATURES}" in out
    assert "Excluding the AMD20 nodes" not in out


# --- 3: F3-44 ---------------------------------------------------------------------------------------------------------

def test_an_empty_scratch_fallback_answers_none(tmp_path):
    from test_site_jobscript import _env as site_env
    env = site_env(tmp_path)
    p = subprocess.run([sys.executable, str(REPO_ROOT / "mace_cli"), "--no-banner", "site", "set",
                        "paths.scratch_fallback", ""], cwd=str(tmp_path), env=env, capture_output=True, text=True,
                       timeout=120)
    assert p.returncode == 0, p.stdout + p.stderr
    now = [ln for ln in p.stdout.splitlines() if ln.startswith("Now:")]
    assert [" ".join(ln.split()) for ln in now] == ["Now: none (site.toml)"], p.stdout


# --- 4: F3-91 (granted 2026-11-16: the sweep asks SLURM's accounting state of an UNKNOWN_END row) ----------
# V2: job 21175696 (QE_DIM_HPCC.md row "D2 (1st)"), `sacct -j 21175696 -n -P -o JobID,State,ExitCode` on HPCC,
# 2026-11-16: "21175696|OUT_OF_MEMORY|0:125", "21175696.batch|OUT_OF_MEMORY|0:125", "21175696.extern|COMPLETED|0:0".

def _cut_pwo():
    """F03 cut before its SCF converges: an output that gives no verdict (pw.x killed mid-run)."""
    lines = F03.read_text().splitlines(keepends=True)
    cut = next(i for i, ln in enumerate(lines) if "convergence has been achieved" in ln)
    return "".join(lines[:cut - 5])


def _row(db, calc_id):
    with sqlite3.connect(str(db)) as conn:
        conn.row_factory = sqlite3.Row
        return dict(conn.execute("SELECT * FROM calculations WHERE calc_id = ?", (calc_id,)).fetchone())


def _sweep(tmp_path, fake, db, work, job="7777"):
    """A completion callback of another job (on another node): the sweep of the folder's rows."""
    env = _env(tmp_path, fake)
    cb = callback(env, work, db, mode="completion",
                  extra_env={"MACE_DB_PATH": str(db), "SLURM_JOB_ID": job, "SLURM_JOB_NODELIST": "nvl-001"},
                  timeout=TIMEOUT)
    text = cb.stdout + cb.stderr
    assert cb.returncode == 0 and "Traceback" not in text, text[-6000:]
    return text


def _unknown_end(tmp_path):
    """A QE job whose own callback ran while SLURM still had the job running: the row is UNKNOWN_END."""
    work, inp, db, calc_id = submitted_qe(tmp_path, job_id="5001")
    fresh(work / "job.pwo", text=_cut_pwo())
    fake = FakeSlurm(tmp_path / "fs")
    fake.update(records=[{"id": "5001", "state": "RUNNING", "name": "job"}])
    _sweep(tmp_path, fake, db, work, job="5001")
    row = _row(db, calc_id)
    assert (row["status"], row["error_type"]) == ("failed", "UNKNOWN_END"), row
    return work, db, calc_id, fake


def test_a_row_left_unknown_end_is_memory_once_slurm_says_out_of_memory(tmp_path):
    work, db, calc_id, fake = _unknown_end(tmp_path)
    fake.update(records=[], sacct={"5001": [["5001", "OUT_OF_MEMORY", "2026-11-16T05:00:00"]]})
    text = _sweep(tmp_path, fake, db, work)
    row = _row(db, calc_id)
    assert (row["status"], row["error_type"], row["slurm_state"]) == ("failed", "MEMORY", "OUT_OF_MEMORY"), text[-3000:]
    assert "OUT_OF_MEMORY" in row["error_message"]
    assert json.loads(row["settings_json"])["accounting_state"] == "OUT_OF_MEMORY"


def test_another_end_state_is_recorded_and_the_row_is_asked_once(tmp_path):
    work, db, calc_id, fake = _unknown_end(tmp_path)
    fake.update(records=[], sacct={"5001": [["5001", "FAILED", "2026-11-16T05:00:00"]]})
    _sweep(tmp_path, fake, db, work)
    row = _row(db, calc_id)
    assert (row["status"], row["error_type"]) == ("failed", "UNKNOWN_END")
    assert json.loads(row["settings_json"])["accounting_state"] == "FAILED"
    asked = [c for c in fake.calls("sacct") if "5001" in " ".join(c["argv"])]
    _sweep(tmp_path, fake, db, work)
    assert [c for c in fake.calls("sacct") if "5001" in " ".join(c["argv"])] == asked     # never asked again


@pytest.mark.parametrize("how", ["fail", "slow", "running"])
def test_no_answer_leaves_the_row_exactly_as_it_is(tmp_path, how):
    """Guard (green at M_P3): sacct failing, slower than the manager's 30 s timeout, or the job still running in
    SLURM's accounting."""
    work, db, calc_id, fake = _unknown_end(tmp_path)
    before = _row(db, calc_id)
    if how == "fail":
        fake.update(records=[], fail={"sacct": "sacct: error: slurmdbd not responding"})
    elif how == "slow":
        fake.update(records=[], delay={"sacct": 45}, sacct={"5001": [["5001", "OUT_OF_MEMORY", "2026-11-16T05:00:00"]]})
    else:
        fake.update(records=[], sacct={"5001": [["5001", "RUNNING", "Unknown"]]})
    _sweep(tmp_path, fake, db, work)
    assert _row(db, calc_id) == before


def _asked(fake, *jobs):
    """The job ids of the fake scheduler's sacct calls that name one of ``jobs``, in call order."""
    return [j for c in fake.calls("sacct") for j in jobs if j in c["argv"]]


def test_no_answer_ends_the_question_for_this_sweep(tmp_path):
    """Three UNKNOWN_END rows and an accounting tool that fails: the sweep asks once, not once per row (each
    unanswered question can take the manager's 30 s timeout), and every row stays as it is."""
    work, db, calc_id, fake = _unknown_end(tmp_path)
    with sqlite3.connect(str(db)) as conn:
        cols = [r[1] for r in conn.execute("PRAGMA table_info(calculations)")]
        first = dict(zip(cols, conn.execute("SELECT * FROM calculations WHERE calc_id = ?", (calc_id,)).fetchone()))
        for job in ("5002", "5003"):
            twin = dict(first, calc_id=f"{calc_id}_{job}", slurm_job_id=job)
            conn.execute(f"INSERT INTO calculations ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})",
                         [twin[c] for c in cols])
    ids = [calc_id, f"{calc_id}_5002", f"{calc_id}_5003"]
    before = [_row(db, c) for c in ids]
    assert [(r["error_type"], r["slurm_job_id"]) for r in before] == [("UNKNOWN_END", j) for j in ("5001", "5002", "5003")]
    fake.update(records=[], fail={"sacct": "sacct: error: slurmdbd not responding"})
    asked = len(_asked(fake, "5001", "5002", "5003"))
    _sweep(tmp_path, fake, db, work)
    assert len(_asked(fake, "5001", "5002", "5003")) - asked == 1
    assert [_row(db, c) for c in ids] == before


def test_an_empty_answer_is_not_kept_and_the_row_is_asked_again(tmp_path):
    """SLURM's accounting has no record of the job yet (sacct prints nothing and exits 0): nothing is stored, the
    next sweep asks again, and the state it then gives is the one recorded. OUT_OF_MEMORY is sacct's State value
    of job 21175696, quoted above."""
    work, db, calc_id, fake = _unknown_end(tmp_path)
    before = _row(db, calc_id)
    fake.update(records=[], sacct={})
    for n in (1, 2):
        _sweep(tmp_path, fake, db, work)
        assert _row(db, calc_id) == before
        assert "accounting_state" not in json.loads(_row(db, calc_id)["settings_json"])
        assert _asked(fake, "5001") == ["5001"] * n
    fake.update(sacct={"5001": [["5001", "OUT_OF_MEMORY", "2026-11-16T05:00:00"]]})
    _sweep(tmp_path, fake, db, work)
    row = _row(db, calc_id)
    assert (row["error_type"], row["slurm_state"]) == ("MEMORY", "OUT_OF_MEMORY")
    assert json.loads(row["settings_json"])["accounting_state"] == "OUT_OF_MEMORY"


# --- 5: F3-45 (granted 2026-11-16) --------------------------------------------------------------------------

def _named_default(text):
    """The comment lines of a job script that name the built-in fallback directory (site.DEFAULT_SCRATCH_FALLBACK,
    the templates' "#   1. ... resolved" item)."""
    from mace.submission import site
    return [ln for ln in text.split("\n") if ln.startswith("#") and site.DEFAULT_SCRATCH_FALLBACK in ln]


@pytest.mark.parametrize("setting", ["/work/$USER", ""])
def test_a_script_with_another_fallback_names_no_default_directory(tmp_path, setting):
    from test_array_default_path_golden import SP_D12
    from test_site_jobscript import _deck, _env as site_env, _mace, _toml
    _toml(tmp_path, "[paths]\nscratch_fallback = " + json.dumps(setting) + "\n")
    d = tmp_path / "decks"
    _deck(d, "m.d12", SP_D12)
    p = _mace(d, site_env(tmp_path), "submit", "--nosubmit", "m.d12")
    assert p.returncode == 0, p.stdout + p.stderr
    assert _named_default((d / "m.sh").read_text()) == []


@pytest.mark.parametrize("template, code", [("submitqe.sh", "qe"), ("submitlammps.sh", "lammps"),
                                            ("submit_prop.sh", None)])
def test_every_template_drops_the_item_with_the_guard(template, code):
    from mace.submission import site
    sub = REPO_ROOT / "mace" / "submission"
    text = site.expand_prelude((sub / template).read_text(), generator=sub / template)
    assert len(_named_default(text)) == 1                                 # the item is there by default
    for value in ("/work/$USER", ""):
        s = site.Site()
        s.scratch_fallback = value
        kw = {"code": code} if code else {}
        new = site.customize_generator_text(text, "scf" if code else "prop", s, None, **kw)[0]
        # FIX2-P456c (F456-134; 5.3 (a)): with "" the items after the built-in one are numbered from 1
        assert _named_default(new) == [] and f"#   {2 if value else 1}. .mace_scratch under the submit directory" in new
    s = site.Site()
    kw = {"code": code} if code else {}
    assert site.customize_generator_text(text, "scf" if code else "prop", s, None, **kw)[0].count(
        site.DEFAULT_SCRATCH_FALLBACK + " resolved") == 1                 # no setting: unchanged


# --- 6: the local run's CPU model on a --track takeover (granted 2026-11-16) ----------------------------------

def test_track_takeover_drops_the_local_runs_cpu_model(tmp_path):
    """A stale ``mace run --track`` row (this host, its process gone) taken over by ``mace submit --track``: the old
    run's cpu_model goes with its host, pid and ranks (the job's own callback records the node that runs it)."""
    import subprocess as sp
    from test_submit_code_inputs import _local_row, _mace, _rows, env_for
    fake = FakeSlurm(tmp_path)
    env = env_for(tmp_path, fake)
    inp = golden_pwi(tmp_path / "w")
    gone = sp.Popen([sys.executable, "-c", "pass"])
    gone.wait()
    calc_id = _local_row(inp, socket.gethostname(), gone.pid)
    with sqlite3.connect(str(inp.parent / "materials.db")) as conn:          # as Tracker.start now records it
        s = json.loads(conn.execute("SELECT settings_json FROM calculations WHERE calc_id = ?",
                                    (calc_id,)).fetchone()[0])
        s["cpu_model"] = "the local machine's CPU"
        conn.execute("UPDATE calculations SET settings_json = ? WHERE calc_id = ?", (json.dumps(s), calc_id))
    proc = _mace(tmp_path, env, "submit", "--track", "job.pwi", cwd=inp.parent)
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-3000:]
    (row,) = _rows(inp.parent / "materials.db")
    settings = json.loads(row["settings_json"])
    assert row["status"] == "submitted" and settings["keep"] == 1
    assert not {"run_mode", "host", "pid", "ranks", "cpu_model"} & set(settings), settings


# --- 7: CRYSTAL sbatch completions (granted 2026-11-16: one shared path, every code) -----------------------

def test_the_in_job_callback_of_a_crystal_job_stores_its_node_and_cpu_model(tmp_path):
    """The suite's diamond SP as a submitted CRYSTAL row (as test_queue_callback_codes.crystal_sp_callback writes it),
    its output placed, and its own job's completion callback."""
    import lzma
    from mace.database.materials import MaterialDatabase
    sp = REPO_ROOT / "examples" / "suite" / "2-dense-3d" / "diamond" / "SP"
    work = tmp_path / "sp"
    work.mkdir()
    shutil.copyfile(sp / "diamond_sp.d12", work / "diamond_sp.d12")
    db = tmp_path / "materials.db"
    mdb = MaterialDatabase(str(db))
    mdb.create_material("diamond", "C2")
    calc_id = mdb.create_calculation(material_id="diamond", calc_type="SP", input_file=str(work / "diamond_sp.d12"),
                                     work_dir=str(work))
    mdb.update_calculation_status(calc_id, "submitted", slurm_job_id="5003")
    fresh(work / "diamond_sp.out", text=lzma.decompress((sp / "diamond_sp.out.xz").read_bytes()).decode())
    text = _callback(tmp_path, db, work, extra_env={"SLURM_JOB_ID": "5003", "SLURM_JOB_NODELIST": "skl-[001-002]"})
    row = _row(db, calc_id)
    s = json.loads(row["settings_json"] or "{}")
    assert row["status"] == "completed", text[-3000:]
    assert {k: s.get(k) for k in ("host", "cpu_model") if k in s} == _want("skl-[001-002]"), text[-3000:]
