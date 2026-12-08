"""``mace submit`` of another code's input (QL-H1b §1.4; QE.md Q18 `:618`, QC13; LAMMPS.md LK6 `:127`; CODES §6 G6).

Every case runs ``mace_cli`` as a subprocess (``cwd=`` set) with the logging fake SLURM of ``tests/fake_slurm.py`` first on
``PATH`` (the pattern of ``tests/test_array_default_path_golden.py``) and an isolated site file. Discovery is by content
(``codes.for_input``), never by suffix alone; CRYSTAL's ``.d12``/``.d3`` route is unchanged (case 7 and golden item 4).

V2: the refusal texts are read from the code (``codes.submission_refusal``, PQ-E's ``foreign`` texts) or from §1.4 of
the brief ("<option> is not available for <label> inputs yet: submit each input with mace submit <file>"; "<n> QE
input(s) not submitted: submit them by name or from a folder of their own").
"""
import json
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from fake_slurm import FakeSlurm
from helpers import REPO_ROOT
from test_array_default_path_golden import MACE_CLI, SP_D12, _env, _mace, _norm
from test_startup_imports import parse_importtime
from test_submitqe_template import FIXTURE_SITE

QE_DATA = REPO_ROOT / "tests" / "data" / "qe"
GOLDEN = QE_DATA / "golden_inputs" / "diamond_sp"
F27 = QE_DATA / "F27_handwritten_default_outdir"
UPF = '<UPF version="2.0.1">\n<PP_HEADER element="Si" pseudo_type="NC" z_valence="4.0"/>\n</UPF>\n'
SUITE = REPO_ROOT / "examples" / "suite" / "2-dense-3d" / "diamond"
LMP_GOLDEN = REPO_ROOT / "tests" / "data" / "lammps" / "golden_inputs" / "EC-sp"     # PL-B: job.lmp/.data/.mace.json


def env_for(tmp_path, fake, site_text=FIXTURE_SITE):
    env = _env(tmp_path, fake)
    site = tmp_path / "site.toml"
    site.write_text(site_text, encoding="utf-8")
    env["MACE_SITE_CONFIG"] = str(site)
    import os
    env["MACE_QE_PSEUDO_ROOT"] = os.environ["MACE_QE_PSEUDO_ROOT"]
    return env


def golden_pwi(folder, name="job"):
    folder.mkdir(parents=True, exist_ok=True)
    for p in GOLDEN.iterdir():
        shutil.copy(p, folder / p.name.replace("job", name, 1))
    return folder / (name + ".pwi")


def f27(folder, upf=True):
    folder.mkdir(parents=True, exist_ok=True)
    inp = folder / (F27.name + ".pwi")
    shutil.copy(F27 / inp.name, inp)
    if upf:
        (folder / "pseudo").mkdir()
        (folder / "pseudo" / "Si_std.upf").write_text(UPF)          # F27: pseudo_dir = './pseudo'
    return inp


def test_nosubmit_writes_the_job_script(tmp_path):
    """(1): ``job.sh`` from ``submitqe.sh`` with the fixture site's values (srun, no purge); no sbatch call."""
    fake = FakeSlurm(tmp_path)
    inp = golden_pwi(tmp_path / "w")
    proc = _mace(tmp_path, env_for(tmp_path, fake), "submit", "--nosubmit", "job.pwi", cwd=inp.parent)
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-3000:]
    script = (inp.parent / "job.sh").read_text()
    lines = [ln.strip() for ln in script.splitlines()]
    assert "srun" in script and "module purge" not in lines and "pw.x" in script     # the fixture site: purge = false
    assert "Wrote job.sh" in proc.stdout
    assert fake.calls("sbatch") == []


def test_submit_calls_sbatch_once(tmp_path):
    fake = FakeSlurm(tmp_path)
    inp = golden_pwi(tmp_path / "w")
    proc = _mace(tmp_path, env_for(tmp_path, fake), "submit", "job.pwi", cwd=inp.parent)
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-3000:]
    calls = fake.calls("sbatch")
    assert len(calls) == 1
    job_id = str(fake.records()[0]["id"])
    assert job_id in proc.stdout


def test_a_hand_written_input(tmp_path):
    """(3, QC13): F27 without sidecars gets both (``foreign_input`` true) and is submitted; without its UPF, PQ-E's
    refusal, exit 2, nothing written."""
    fake = FakeSlurm(tmp_path)
    env = env_for(tmp_path, fake)
    inp = f27(tmp_path / "hand")
    proc = _mace(tmp_path, env, "submit", inp.name, cwd=inp.parent)
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-3000:]
    side = json.loads(inp.with_suffix(".mace.json").read_text())
    assert side["run"]["qe"]["foreign_input"] is True and inp.with_suffix(".pseudo.sha256").is_file()
    assert len(fake.calls("sbatch")) == 1
    bare = f27(tmp_path / "bare", upf=False)
    from mace.codes.qe import foreign
    with pytest.raises(ValueError) as exc:
        foreign.ensure_sidecar(bare, write=False)
    refused = _mace(tmp_path, env, "submit", bare.name, cwd=bare.parent)
    assert refused.returncode == 2 and str(exc.value) in refused.stderr
    assert sorted(p.name for p in bare.parent.iterdir()) == [bare.name]


def test_folders(tmp_path):
    """(4): a folder of ``.pwi`` files submits each; a folder with ``.d12`` decks and a ``.pwi`` submits the decks
    exactly as without the ``.pwi`` and names the other one."""
    fake = FakeSlurm(tmp_path)
    env = env_for(tmp_path, fake)
    qe = tmp_path / "qe"
    golden_pwi(qe, "a")
    golden_pwi(qe, "b")
    proc = _mace(tmp_path, env, "submit", "--nosubmit", "qe", cwd=tmp_path)
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-3000:]
    assert (qe / "a.sh").is_file() and (qe / "b.sh").is_file()
    plain, mixed = tmp_path / "zqdeck1", tmp_path / "zqdeck2"
    for d in (plain, mixed):
        d.mkdir()
        (d / "x.d12").write_text(SP_D12)
    golden_pwi(mixed, "c")
    one = _mace(tmp_path, env, "submit", "--nosubmit", "zqdeck1", cwd=tmp_path, stdin="y\n")
    two = _mace(tmp_path, env, "submit", "--nosubmit", "zqdeck2", cwd=tmp_path, stdin="y\n")
    assert one.returncode == two.returncode == 0, two.stderr[-3000:]
    assert _norm((plain / "x.sh").read_text(), tmp_path).replace("zqdeck1", "D") == \
        _norm((mixed / "x.sh").read_text(), tmp_path).replace("zqdeck2", "D")
    assert "1 QE input(s) not submitted: submit them by name or from a folder of their own" in two.stdout
    assert not (mixed / "c.sh").exists()


def test_track_registers_the_run(tmp_path):
    """(5): ``--track`` records the row through ``register_run``: code qe, the sidecar's material id, submitted, the
    job id; a failed sbatch records no row."""
    fake = FakeSlurm(tmp_path)
    env = env_for(tmp_path, fake)
    inp = golden_pwi(tmp_path / "w")
    db = inp.parent / "materials.db"           # the tracked route's database, as for decks: ./materials.db
    proc = _mace(tmp_path, env, "submit", "--track", "job.pwi", cwd=inp.parent)
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-3000:]
    side = json.loads(inp.with_suffix(".mace.json").read_text())
    rows = _rows(db)
    assert len(rows) == 1
    row = rows[0]
    assert (row["code"], row["material_id"], row["status"]) == ("qe", side["material_id"], "submitted")
    assert str(row["slurm_job_id"]) == str(fake.records()[0]["id"])
    assert 'export MACE_DB_PATH="%s"' % db.resolve() in (inp.parent / "job.sh").read_text()


def _rows(db):
    with sqlite3.connect(str(db)) as conn:
        conn.row_factory = sqlite3.Row
        return [dict(r) for r in conn.execute("SELECT * FROM calculations")]


def _local_row(inp, host, pid):
    """A ``mace run --track`` row of ``inp`` left 'running' (the Tracker's settings), in ``inp``'s folder."""
    import os
    from mace.queue.manager import EnhancedCrystalQueueManager
    here = os.getcwd()
    os.chdir(inp.parent)
    try:
        manager = EnhancedCrystalQueueManager(d12_dir=str(inp.parent), enable_tracking=True, organize_outputs=False,
                                              enable_error_recovery=False, db_path=str(inp.parent / "materials.db"))
        return manager.register_run(inp, work_dir=inp.parent, status="running",
                                    settings={"run_mode": "local", "host": host, "pid": pid, "ranks": 4, "keep": 1})
    finally:
        os.chdir(here)


def test_track_takes_over_a_stale_local_row(tmp_path):
    """REV-W17 nit 23: a ``mace run`` row of this host whose process is gone is taken over: status submitted, the
    new job id, the old pid/host/ranks dropped and the other settings kept."""
    import socket
    import subprocess
    import sys
    fake = FakeSlurm(tmp_path)
    env = env_for(tmp_path, fake)
    inp = golden_pwi(tmp_path / "w")
    gone = subprocess.Popen([sys.executable, "-c", "pass"])
    gone.wait()
    calc_id = _local_row(inp, socket.gethostname(), gone.pid)
    proc = _mace(tmp_path, env, "submit", "--track", "job.pwi", cwd=inp.parent)
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-3000:]
    rows = _rows(inp.parent / "materials.db")
    assert [r["calc_id"] for r in rows] == [calc_id]
    assert rows[0]["status"] == "submitted" and str(rows[0]["slurm_job_id"]) == str(fake.records()[0]["id"])
    settings = json.loads(rows[0]["settings_json"])
    assert not {"run_mode", "host", "pid", "ranks"} & set(settings) and settings["keep"] == 1


def test_track_refuses_a_local_row_of_another_host(tmp_path):
    """REV-W17 nit 23: a ``mace run`` row of another host is refused (exit 2), nothing submitted or changed."""
    fake = FakeSlurm(tmp_path)
    env = env_for(tmp_path, fake)
    inp = golden_pwi(tmp_path / "w")
    calc_id = _local_row(inp, "another-host.example", 4242)
    proc = _mace(tmp_path, env, "submit", "--track", "job.pwi", cwd=inp.parent)
    assert proc.returncode == 2
    assert "job.pwi is recorded as a mace run on another-host.example (pid 4242, %s)" % calc_id in proc.stderr
    assert fake.calls("sbatch") == [] and not (inp.parent / "job.sh").exists()
    rows = _rows(inp.parent / "materials.db")
    assert [(r["calc_id"], r["status"]) for r in rows] == [(calc_id, "running")]


def test_track_reads_the_row_register_run_takes(tmp_path):
    """REV-W18 finding 14 (a): the row checked is the one ``register_run`` takes over (the newest non-final row,
    ``ORDER BY created_at DESC``), not the first in status order: an older 'pending' row must not hide a newer
    'running' mace run of another host, which is refused (exit 2) with nothing submitted. (c): a local row with no
    host is refused without "on None"."""
    import os
    from mace.queue.manager import EnhancedCrystalQueueManager
    fake = FakeSlurm(tmp_path)
    env = env_for(tmp_path, fake)
    inp = golden_pwi(tmp_path / "w")
    db = inp.parent / "materials.db"
    here = os.getcwd()
    os.chdir(inp.parent)
    try:
        manager = EnhancedCrystalQueueManager(d12_dir=str(inp.parent), enable_tracking=True, organize_outputs=False,
                                              enable_error_recovery=False, db_path=str(db))
        older = manager.register_run(inp, work_dir=inp.parent, status="pending")
    finally:
        os.chdir(here)
    with sqlite3.connect(str(db)) as conn:
        conn.execute("UPDATE calculations SET status = 'completed' WHERE calc_id = ?", (older,))
    newer = _local_row(inp, "another-host.example", 4242)
    with sqlite3.connect(str(db)) as conn:
        conn.execute("UPDATE calculations SET status = 'pending', created_at = '2000-01-01 00:00:00' "
                     "WHERE calc_id = ?", (older,))
    assert newer != older
    proc = _mace(tmp_path, env, "submit", "--track", "job.pwi", cwd=inp.parent)
    assert proc.returncode == 2, proc.stdout[-2000:] + proc.stderr[-3000:]
    assert "job.pwi is recorded as a mace run on another-host.example (pid 4242, %s)" % newer in proc.stderr
    assert fake.calls("sbatch") == [] and not (inp.parent / "job.sh").exists()
    with sqlite3.connect(str(db)) as conn:
        conn.execute("DELETE FROM calculations")
    nohost = _local_row(inp, None, 4243)
    proc = _mace(tmp_path, env, "submit", "--track", "job.pwi", cwd=inp.parent)
    assert proc.returncode == 2, proc.stdout[-2000:] + proc.stderr[-3000:]
    assert "job.pwi is recorded as a mace run on an unrecorded host (pid 4243, %s)" % nohost in proc.stderr
    assert "None" not in proc.stderr and fake.calls("sbatch") == []


def test_track_refuses_a_row_whose_job_is_still_queued(tmp_path):
    """REV-W18 finding 14 (b): a second tracked submit of an input whose first SLURM job is still queued is refused
    (exit 2), naming the job and the calc id, so two jobs never run in one folder; once the job has left the queue
    the row is taken over, saying so."""
    fake = FakeSlurm(tmp_path)
    env = env_for(tmp_path, fake)
    inp = golden_pwi(tmp_path / "w")
    first = _mace(tmp_path, env, "submit", "--track", "job.pwi", cwd=inp.parent)
    assert first.returncode == 0, first.stdout[-2000:] + first.stderr[-3000:]
    [row] = _rows(inp.parent / "materials.db")
    job_id = str(row["slurm_job_id"])
    again = _mace(tmp_path, env, "submit", "--track", "job.pwi", cwd=inp.parent)
    assert again.returncode == 2, again.stdout[-2000:] + again.stderr[-3000:]
    assert ("job.pwi is recorded as SLURM job %s (%s), still in the queue: let it end, or scancel it, before "
            "submitting it again" % (job_id, row["calc_id"])) in again.stderr
    assert len(fake.calls("sbatch")) == 1
    fake.remove_record(job_id)
    later = _mace(tmp_path, env, "submit", "--track", "job.pwi", cwd=inp.parent)
    assert later.returncode == 0, later.stdout[-2000:] + later.stderr[-3000:]
    assert "taking over %s" % row["calc_id"] in later.stdout
    [taken] = _rows(inp.parent / "materials.db")
    assert taken["calc_id"] == row["calc_id"] and str(taken["slurm_job_id"]) != job_id
    assert len(fake.calls("sbatch")) == 2


def test_track_held_by_the_queue_budget(tmp_path):
    """REV-W18 finding 15: a tracked input the queue budget holds is reported as such (not "Failed to submit"),
    exit 1, and no row is written for a job that was never submitted."""
    fake = FakeSlurm(tmp_path)
    fake.add_record(id="4000", state="RUNNING", user="tester", name="other")
    env = env_for(tmp_path, fake, site_text=FIXTURE_SITE + "[queue]\nbudget = 1\n")
    inp = golden_pwi(tmp_path / "w")
    proc = _mace(tmp_path, env, "submit", "--track", "job.pwi", cwd=inp.parent)
    assert proc.returncode == 1, proc.stdout[-2000:] + proc.stderr[-3000:]
    assert "Not submitted: job.sh: the queue budget has no slot for it now (" in proc.stdout
    assert "submit it again when slots free up, or without --track to use the reserve" in proc.stdout
    assert "Failed to submit" not in proc.stdout
    assert fake.calls("sbatch") == [] and _rows(inp.parent / "materials.db") == []


@pytest.mark.parametrize("option", [["-i"], ["--array"], ["--progress"]], ids=["i", "array", "progress"])
def test_refused_options(tmp_path, option):
    fake = FakeSlurm(tmp_path)
    inp = golden_pwi(tmp_path / "w")
    proc = _mace(tmp_path, env_for(tmp_path, fake), "submit", *option, "job.pwi", cwd=inp.parent)
    assert proc.returncode == 2
    assert ("%s is not available for QE inputs yet: submit each input with mace submit <file>" % option[0]
            in proc.stderr)
    assert fake.calls("sbatch") == []


def test_crystal_unchanged(tmp_path):
    """(7): ``mace submit --nosubmit`` of a suite ``.d12`` and ``.d3`` gives today's scripts and stdout (the $BASE
    capture of step 0 is ``crystal_submit_capture.py``'s; here: the suffix route is still taken, no code consulted)."""
    fake = FakeSlurm(tmp_path)
    env = env_for(tmp_path, fake, site_text="")
    work = tmp_path / "w"
    work.mkdir()
    shutil.copy(SUITE / "SP" / "diamond_sp.d12", work / "diamond_sp.d12")
    proc = _mace(tmp_path, env, "submit", "--nosubmit", "w/diamond_sp.d12", cwd=tmp_path)
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert (work / "diamond_sp.sh").is_file()
    assert "QE" not in proc.stdout and "LAMMPS" not in proc.stdout
    other = tmp_path / "x.txt"
    other.write_text("nothing a code reads\n")
    bad = _mace(tmp_path, env, "submit", "--nosubmit", "x.txt", cwd=tmp_path)
    assert bad.returncode != 0 and "is not a D12 or D3 file" in (bad.stdout + bad.stderr)
    # REV-W18 finding 2: a CRYSTAL deck under another suffix stays off the other codes' route (CRYSTAL claims
    # decks by content, mace/codes/crystal/read.py:141): the base's refusal, exit 1, nothing written
    shutil.copy(SUITE / "SP" / "diamond_sp.d12", tmp_path / "deck.inp")
    inp = _mace(tmp_path, env, "submit", "--nosubmit", "deck.inp", cwd=tmp_path)
    assert inp.returncode == 1, inp.stdout[-2000:] + inp.stderr[-2000:]
    assert "deck.inp is not a D12 or D3 file" in inp.stdout + inp.stderr
    assert "CRYSTAL SP" not in inp.stdout and not (tmp_path / "deck.sh").exists()


def _imported(tmp_path, env, target, cwd):
    """The modules ``mace submit --nosubmit <target>`` imports (``-X importtime``), and the run."""
    proc = subprocess.run([sys.executable, "-X", "importtime", str(MACE_CLI), "--no-banner", "submit", "--nosubmit",
                           target], cwd=str(cwd), env=env, input="y\n", capture_output=True, text=True, timeout=600)
    return {name for name, _ in parse_importtime(proc.stderr)}, proc


def test_a_deck_folder_loads_no_code(tmp_path):
    """REV-W18 finding 1 (and finding 20's "no code consulted"): a folder of decks takes CRYSTAL's suffix route
    without loading a code package, numpy or CRYSTALOptToD3 (numpy's MKL init would export MKL_THREADING_LAYER into
    the job); next to a QE input, only QE is loaded to name it."""
    fake = FakeSlurm(tmp_path)
    env = env_for(tmp_path, fake, site_text="")
    decks = tmp_path / "decks"
    decks.mkdir()
    (decks / "x.d12").write_text(SP_D12)
    names, proc = _imported(tmp_path, env, "decks", tmp_path)
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-3000:]
    assert (decks / "x.sh").is_file()
    assert not {"numpy", "CRYSTALOptToD3", "mace.codes.crystal.capabilities"} & names
    assert not [n for n in names if n.startswith(("mace.codes.qe", "mace.codes.lammps"))]
    golden_pwi(decks, "c")
    names, proc = _imported(tmp_path, env, "decks", tmp_path)
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-3000:]
    assert "1 QE input(s) not submitted: submit them by name or from a folder of their own" in proc.stdout
    assert not {"numpy", "CRYSTALOptToD3", "mace.codes.crystal.capabilities"} & names


def test_a_qe_input_loads_no_crystal(tmp_path):
    """REV-W18 finding 1 (optional half): ``mace submit job.pwi`` routes by QE's own claim, so CRYSTAL's code
    package (and numpy with it) is never loaded."""
    fake = FakeSlurm(tmp_path)
    inp = golden_pwi(tmp_path / "w")
    names, proc = _imported(tmp_path, env_for(tmp_path, fake), "job.pwi", inp.parent)
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-3000:]
    assert (inp.parent / "job.sh").is_file()
    assert not {"numpy", "CRYSTALOptToD3", "mace.codes.crystal.capabilities"} & names


def lammps_input(folder, name="l"):
    folder.mkdir(parents=True, exist_ok=True)
    for p in LMP_GOLDEN.iterdir():
        shutil.copy(p, folder / p.name.replace("job", name, 1))
    return folder / (name + ".lmp")


def test_a_refusal_names_every_code(tmp_path):
    """REV-W18 finding 35: a folder of QE and LAMMPS inputs is refused in words that name both codes, not the
    first input's alone."""
    fake = FakeSlurm(tmp_path)
    both = tmp_path / "both"
    golden_pwi(both, "a")
    lammps_input(both, "b")
    proc = _mace(tmp_path, env_for(tmp_path, fake), "submit", "-i", "both", cwd=tmp_path)
    assert proc.returncode == 2, proc.stdout[-2000:] + proc.stderr[-3000:]
    assert "-i is not available for QE and LAMMPS inputs yet: submit each input with mace submit <file>" in \
        proc.stderr
    assert fake.calls("sbatch") == []


def test_track_applies_the_node_exclusion_without_the_deck_warning(tmp_path):
    """REV-W18 finding 13: a tracked QE submit writes the node exclusion into its job script, so the warning that
    tracked decks ignore it is not printed."""
    fake = FakeSlurm(tmp_path)
    inp = golden_pwi(tmp_path / "w")
    proc = _mace(tmp_path, env_for(tmp_path, fake), "submit", "--track", "--exclude-nodes", "node-[042-050]",
                 "job.pwi", cwd=inp.parent)
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-3000:]
    assert "not applied to --track" not in proc.stdout + proc.stderr
    assert "#SBATCH --exclude=node-[042-050]" in (inp.parent / "job.sh").read_text().splitlines()
    assert len(fake.calls("sbatch")) == 1


def test_track_of_a_mixed_folder_submits_only_the_decks(tmp_path):
    """REV-W18 finding 20: ``mace submit --track`` of a folder with a deck and a QE input submits and records the
    deck only and names the QE input; no job script is written for it."""
    fake = FakeSlurm(tmp_path)
    env = env_for(tmp_path, fake, site_text="")
    mixed = tmp_path / "zmixed"
    mixed.mkdir()
    (mixed / "x.d12").write_text(SP_D12)
    golden_pwi(mixed, "c")
    proc = _mace(tmp_path, env, "submit", "--track", "zmixed", cwd=tmp_path, stdin="y\n")
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-3000:]
    assert "1 QE input(s) not submitted: submit them by name or from a folder of their own" in proc.stdout
    assert not (mixed / "c.sh").exists()
    assert len(fake.calls("sbatch")) == 1
    rows = _rows(tmp_path / "materials.db")
    assert [(Path(r["input_file"]).name, r["code"] or "crystal") for r in rows] == [("x.d12", "crystal")]


def test_convert_help_other_codes_block_fits_80_columns(tmp_path):
    """REV-W18 finding 33 (`mace_cli` QL-H1b, in FIX-W18b's file set): under COLUMNS=80 the "Other codes" block of
    ``mace convert --help`` is wrapped like the argparse help above it (it was 94 columns wide). Since UXR2-s the
    block is the ``--code`` option's own help, wrapped by argparse."""
    import os
    env = dict(os.environ, COLUMNS="80")
    env.pop("PYTHONPATH", None)
    proc = subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", "convert", "--help"], cwd=str(tmp_path),
                          env=env, capture_output=True, text=True, timeout=600)
    assert proc.returncode == 0, proc.stderr[-2000:]
    lines = proc.stdout.splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith("  --code {"))
    block = lines[start:lines.index("", start)]
    assert "mace convert --code NAME --help" in " ".join(" ".join(block).split()), block
    assert max(len(line) for line in block) <= 80, block
