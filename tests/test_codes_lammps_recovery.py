"""LAMMPS's recovery table (contracts/LAMMPS.md LK31; QL-J, W20).

Handler level, in this process. A hard walltime kill is staged as the job template leaves it
(``mace/submission/submitlammps.sh``: the run directory ``$scratch/$JOB/run-<id>`` holding what the run wrote, the
record ``.<job>.scratch`` in the run folder naming it, no copy-back): ``tmp_path/scratch/lammps/job/run-5001`` with
PL-HP1's real path dump (``tests/data/lammps/<id>/job.lammpstrj[.gz]``), the run folder holding PL-B's golden
``job.lmp``, ``job.data`` and ``job.mace.json`` (``golden_inputs/<id>``). The classes of the never-retried rows come
from PL-C's ``EXPECTED`` (tests/test_codes_lammps_classify.py), imported, not typed here.
"""
import gzip
import json
import shutil
from pathlib import Path

import pytest

from conftest import REPO_ROOT

from mace import codes
from mace.core.run import Outcome, RunFacts, RunHandle

DATA = REPO_ROOT / "tests" / "data" / "lammps"
GOLDEN = DATA / "golden_inputs"
WALLTIME_STOP = "raise the walltime (mace submit --walltime) and resubmit"        # LK31 :400


def _text(path):
    return gzip.decompress(path.read_bytes()).decode() if path.suffix == ".gz" else path.read_text()


def golden_files(golden, work):
    """PL-B's golden ``job.lmp``, ``job.data`` (``job.data.gz`` gunzipped here: SOD) and ``job.mace.json``, or a
    MANIFEST row's own (h7-hBN-opt-boxrelax keeps its input)."""
    folder = GOLDEN / golden if (GOLDEN / golden).is_dir() else DATA / golden
    for name in ("job.lmp", "job.data", "job.mace.json"):
        src = folder / name
        if not src.is_file():
            src = src.with_name(name + ".gz")
        (work / name).write_text(_text(src))


def staged(tmp_path, rid, golden):
    """The run folder (golden input) and the killed run's directory with the row's dump in it."""
    work = tmp_path / "work"
    work.mkdir()
    golden_files(golden, work)
    run_dir = tmp_path / "scratch" / "lammps" / "job" / "run-5001"
    run_dir.mkdir(parents=True)
    dump = next((p for p in (DATA / rid).iterdir() if p.name.startswith("job.lammpstrj")), None)
    if dump is not None:
        (run_dir / "job.lammpstrj").write_text(_text(dump))
    (run_dir / "job.log").write_text("LAMMPS (2 Aug 2023 - Update 2)\n")
    (run_dir / "job.screen").write_text("")
    (work / ".job.scratch").write_text(str(run_dir) + "\n")
    return work, run_dir


def run(work, cls="WALLTIME_HARD", attempt=1):
    h = codes.get("lammps").recovery_handlers()[cls]
    return h(RunHandle(material_id="m", code="lammps", work_dir=str(work), job_name="job"),
             RunFacts(outcome=Outcome.STOPPED, error_class=cls), attempt, options={})


def data_lines(text):
    return text.split("\n")


# --- (1) OPT WALLTIME_HARD restarts once from the last path frame -------------------------------------------------

@pytest.mark.parametrize("rid,golden", [("h3-hBN-opt", "hBN-opt"), ("h3-SOD-opt", "SOD-opt"),
                                        ("h3-EC-opt", "EC-opt"), ("h3-polyacetylene-opt", "polyacetylene-opt"),
                                        ("h7-hBN-opt-boxrelax", "h7-hBN-opt-boxrelax")])
def test_a_killed_minimization_restarts_from_its_last_frame(tmp_path, rid, golden):
    from mace.codes.lammps import read
    work, run_dir = staged(tmp_path, rid, golden)
    old_data, old_lmp = (work / "job.data").read_text(), (work / "job.lmp").read_bytes()
    frame = read.dump_frames((run_dir / "job.lammpstrj").read_text())[-1]
    pbc = read.Frame(json.loads((work / "job.mace.json").read_text())).pbc
    got = run(work)
    assert got.stop is None and got.input == work / "job.lmp" and got.remove == (run_dir,)
    assert (work / "job.lmp").read_bytes() == old_lmp                  # LK31: the same .lmp reads the new data
    new = (work / "job.data").read_text()
    old_l, new_l = data_lines(old_data), data_lines(new)
    assert len(old_l) == len(new_l)
    atoms_at = old_l.index("Atoms # full")
    axes = (("xlo", "xhi"), ("ylo", "yhi"), ("zlo", "zhi"))
    for i, (a, b) in enumerate(zip(old_l, new_l)):
        t = a.split()
        if len(t) == 4 and tuple(t[2:]) in axes:
            axis = axes.index(tuple(t[2:]))
            if not pbc[axis]:
                assert b == a                                            # a non-periodic axis keeps its lo hi
            else:
                lo, hi = t[2:]
                assert [float(x) for x in b.split()[:2]] == pytest.approx([frame["box"][lo], frame["box"][hi]])
        elif atoms_at < i and a.strip() and not a[0].isalpha() and i < atoms_at + 2 + len(frame["atoms"]):
            w, f = b.split(), frame["atoms"][int(t[0])]
            assert w[:4] == t[:4] and w[4:] == [f["x"], f["y"], f["z"], f["ix"], f["iy"], f["iz"]]
        elif len(t) != 6 or t[3:] != ["xy", "xz", "yz"]:
            assert b == a, (i, a, b)                                   # every other line byte-identical
    for suffix in (".lmp", ".data", ".log", ".screen", ".lammpstrj"):
        assert (work / ("job" + suffix + ".prev1")).is_file(), suffix
    assert codes.get("lammps").input_structure(work / "job.lmp") is not None
    record = json.loads((work / "job.mace.json").read_text())["run"]["lammps"]["recovery"]
    assert record[-1]["timestep"] == frame["timestep"] and record[-1]["prev"] == 1


def test_hbn_frame_box_by_hand(tmp_path):
    # h3-hBN-opt/job.lammpstrj.gz frame 2 (ITEM: TIMESTEP at line 60): BOX BOUNDS xy xz yz pp pp mm
    #   -6.26 12.52 -6.26 / 0 10.842638055381199 0 / -14.5 14.5 0; Howto_triclinic:
    #   xlo = -6.26 - min(0, -6.26, 0, -6.26) = 0, xhi = 12.52 - max(0, -6.26, 0, -6.26) = 12.52,
    #   ylo = 0 - min(0, 0) = 0, yhi = 10.842638055381199; z is non-periodic: the golden "-14.5 14.5 zlo zhi" kept
    work, _ = staged(tmp_path, "h3-hBN-opt", "hBN-opt")
    assert run(work).stop is None
    text = (work / "job.data").read_text()
    assert "\n0 12.52 xlo xhi\n0 10.8426380553812 ylo yhi\n-14.5 14.5 zlo zhi\n-6.26 0 0 xy xz yz\n" in text


def test_the_cap_is_one_and_the_run_directory_is_the_dispatchers(tmp_path):
    from mace.recovery import code_recovery
    work, run_dir = staged(tmp_path, "h3-hBN-opt", "hBN-opt")
    h = codes.get("lammps").recovery_handlers()["WALLTIME_HARD"]
    assert h.cap == 1                                                   # LK31 :399 "once"
    got = run(work)
    assert run_dir.is_dir()                                             # a handler never deletes
    code_recovery._remove(got.remove[0], work)
    assert not run_dir.exists() and not run_dir.parent.exists() and (tmp_path / "scratch" / "lammps").is_dir()


def test_an_incomplete_last_frame_is_dropped(tmp_path):
    from mace.codes.lammps import read
    work, run_dir = staged(tmp_path, "h3-hBN-opt", "hBN-opt")
    dump = run_dir / "job.lammpstrj"
    lines = dump.read_text().splitlines()
    dump.write_text("\n".join(lines[:-5]))                       # a documented copy cut inside its last frame
    assert len(read.dump_frames(dump.read_text())) == 1
    assert run(work).change["timestep"] == read.dump_frames(dump.read_text())[0]["timestep"]


# --- (2) the scratch record ---------------------------------------------------------------------------------------

def test_no_scratch_uses_the_run_folders_dump(tmp_path):
    from mace.submission.local_run import NO_SCRATCH_LINE
    work, run_dir = staged(tmp_path, "h3-hBN-opt", "hBN-opt")
    shutil.copyfile(run_dir / "job.lammpstrj", work / "job.lammpstrj")
    (work / "job.sh").write_text("#!/bin/bash\n%s\n" % NO_SCRATCH_LINE)
    got = run(work)
    assert got.stop is None and got.remove == () and run_dir.is_dir()


@pytest.mark.parametrize("record", ["{work}", "{work}/job.data", "{scratch}/lammps/other/run-1"])
def test_a_record_that_names_no_run_directory_removes_nothing(tmp_path, record):
    work, run_dir = staged(tmp_path, "h3-hBN-opt", "hBN-opt")
    shutil.copyfile(run_dir / "job.lammpstrj", work / "job.lammpstrj")
    (work / ".job.scratch").write_text(record.format(work=work, scratch=tmp_path / "scratch"))
    got = run(work)
    assert got.stop is None and got.remove == () and got.change.get("notes")


# --- (3) SP and MD ask for more walltime; (4) never retried --------------------------------------------------------

@pytest.mark.parametrize("rid,golden,cut_at", [
    # H9: MD killed by the time limit, its log truncated mid-row (PL_HP1_REPORT.md §2 H9); its own job.lmp and
    # sidecar, the data file golden SOD-md's (MANIFEST input_data_not_kept sha256)
    ("h9-SOD-md-200k-kill20", "SOD-md", None),
    # h2-SOD-sp/job.log cut before its "Loop time of" line (a documented copy: an SP killed before it ended)
    ("h2-SOD-sp", "SOD-sp", "Loop time of"),
])
def test_md_and_sp_stop_with_the_walltime_text(tmp_path, rid, golden, cut_at):
    work, run_dir = staged(tmp_path, rid, golden)
    if rid.startswith("h9"):
        for name in ("job.lmp", "job.mace.json"):
            shutil.copyfile(DATA / rid / name, work / name)
    log = _text(DATA / rid / "job.log")
    if cut_at:
        log = log[:log.index(cut_at)]
    (run_dir / "job.log").write_text(log)
    if (DATA / rid / "job.screen").is_file():
        shutil.copyfile(DATA / rid / "job.screen", run_dir / "job.screen")
    snap = lambda d: {p.name: p.read_bytes() for p in d.iterdir()}
    before, before_run = snap(work), snap(run_dir)
    assert run(work).stop == WALLTIME_STOP                               # LK31 :400
    assert snap(work) == before and snap(run_dir) == before_run


def test_the_box_relaxation_restarts_from_its_changed_box(tmp_path):
    # h7-hBN-opt-boxrelax: its own input (job.data.gz) and path dump; the last frame's box is not the input's
    from mace.codes.lammps import read
    work, run_dir = staged(tmp_path, "h7-hBN-opt-boxrelax", "h7-hBN-opt-boxrelax")
    old = (work / "job.data").read_text()
    frame = read.dump_frames((run_dir / "job.lammpstrj").read_text())[-1]
    assert run(work).stop is None
    xline = lambda text: next(l for l in text.splitlines() if l.endswith("xlo xhi"))
    assert xline(old) != xline((work / "job.data").read_text())
    assert float(xline((work / "job.data").read_text()).split()[1]) == pytest.approx(frame["box"]["xhi"])


def test_scratch_here_is_an_ordinary_scratch_folder(tmp_path):
    # `mace submit --scratch here` (round 42 "c, --no-scratch"): the folder <work>/here, so the record names
    # <work>/here/job/run-5001 (submitlammps.sh: MACE_RUN="$scratch/$JOB/run-${SLURM_JOB_ID:-local-$$}")
    from test_codes_qe_recovery import render_job_sh
    from mace.recovery import code_recovery
    work, old_run = staged(tmp_path, "h3-hBN-opt", "hBN-opt")
    text, rendered = render_job_sh(tmp_path / "r", sorted(p for p in work.iterdir() if p.name.startswith("job.")),
                                   "job.lmp", "--scratch", "here")
    assert str(rendered / "here") in text
    run_dir = work / "here" / "job" / "run-5001"
    run_dir.parent.mkdir(parents=True)
    old_run.rename(run_dir)
    (work / ".job.scratch").write_text(str(run_dir) + "\n")
    got = run(work)
    assert got.stop is None and got.remove == (run_dir,)
    code_recovery._remove(run_dir, work)
    assert not run_dir.exists() and not run_dir.parent.exists() and (work / "here").is_dir()


def test_other_classes_are_never_retried():
    from test_codes_lammps_classify import EXPECTED
    table = codes.get("lammps").recovery_handlers()
    for cls in [c for _, c in EXPECTED.values() if c] + ["MEMORY", "UNKNOWN_END", "no_output", "LOST_ATOMS"]:
        if cls not in ("COMPLETED", "MIN_CONVERGED"):
            assert cls not in table, cls


# --- (5) restart_artifacts ---------------------------------------------------------------------------------------------

def test_restart_artifacts(tmp_path):
    lammps = codes.get("lammps")
    for p in (DATA / "h3-EC-opt").iterdir():
        name = p.name[:-3] if p.suffix == ".gz" else p.name
        (tmp_path / name).write_text(_text(p))
    arts = lammps.restart_artifacts(RunHandle(material_id="m", code="lammps", work_dir=str(tmp_path), job_name="job"))
    assert [(a.kind, Path(a.path).name) for a in arts] == [("structure", "job_final.data"),
                                                           ("trajectory", "job.lammpstrj"), ("log", "job.log")]


@pytest.mark.parametrize("rid", sorted(
    __import__("test_codes_lammps_read").ROWS[r]["id"] for r in __import__("test_codes_lammps_read").ROWS
    if __import__("test_codes_lammps_classify").EXPECTED[__import__("test_codes_lammps_read").ROWS[r]
                                                          ["observed_class"]][1]
    in ("INPUT_ERROR", "BOND_MISSING", "CRASHED", "MIN_MAXITER")))
def test_a_never_retried_row_changes_nothing(tmp_path, rid):
    # every MANIFEST row whose class through PL-C's EXPECTED is a stop (LK31 :401), assembled by PL-C's helper
    from test_codes_lammps_classify import EXPECTED
    from test_codes_lammps_read import ROWS, assemble
    from mace.recovery import code_recovery
    work = assemble(rid, tmp_path / "w").parent
    cls = EXPECTED[ROWS[rid]["observed_class"]][1]
    before = {p.name: p.read_bytes() for p in work.iterdir()}
    engine = type("E", (), {"code_overrides": {}})()
    h, cap, options, n, stop = code_recovery.decide(engine, {"code": "lammps", "error_type": cls, "calc_id": "c"})
    assert h is None and stop
    assert {p.name: p.read_bytes() for p in work.iterdir()} == before


# --- (6), (7) through the job callback and mace recover (fake SLURM; tests/test_codes_qe_recovery.py's helpers) --

def lammps_row(tmp_path, golden, rid):
    """A LAMMPS row registered as `mace submit --track` registers it (job 5001), its job script as
    `mace submit --nosubmit job.lmp` writes it, the killed run's directory staged (``staged``)."""
    from test_codes_qe_recovery import render_job_sh
    from test_queue_callback_codes import manager
    work, run_dir = staged(tmp_path, rid, golden)
    (work / "job.sh").write_text(render_job_sh(tmp_path / "r", sorted(p for p in work.iterdir()
                                                                       if p.name.startswith("job.")), "job.lmp")[0])
    db = tmp_path / "materials.db"
    m = manager(db, work)
    calc_id = m.register_run(work / "job.lmp", work_dir=work, slurm_job_id="5001", status="submitted")
    (work / "job-5001.o").write_text(__import__("test_codes_qe_recovery").TIME_LIMIT_LOG)
    return work, run_dir, db, calc_id


def test_a_minimization_killed_at_the_time_limit_is_resubmitted_through_the_callback(tmp_path):
    from test_codes_qe_recovery import assert_recovered, callback_run
    work, run_dir, db, calc_id = lammps_row(tmp_path, "hBN-opt", "h3-hBN-opt")
    fake, text = callback_run(tmp_path, db, work, "TIMEOUT")
    assert_recovered(fake, text, db, work, calc_id, "WALLTIME_HARD", code="lammps", out=None)
    assert not run_dir.exists() and (work / "job.lammpstrj.prev1").is_file() and (work / "job.data.prev1").is_file()


def test_an_md_killed_at_the_time_limit_is_not_resubmitted(tmp_path):
    from test_codes_qe_recovery import callback_run, db_rows
    work, run_dir, db, calc_id = lammps_row(tmp_path, "SOD-md", "h9-SOD-md-200k-kill20")
    fake, text = callback_run(tmp_path, db, work, "TIMEOUT")
    row = db_rows(db)[calc_id]
    assert (row["status"], row["error_type"]) == ("failed", "WALLTIME_HARD"), text[-4000:]
    assert fake.calls("sbatch") == [] and WALLTIME_STOP in text and run_dir.is_dir()


def test_mace_recover_previews_the_run_directory_as_deleted_and_keeps_it(tmp_path):
    from fake_slurm import FakeSlurm
    from test_codes_qe_recovery import callback_run, recover_cli
    work, run_dir, db, calc_id = lammps_row(tmp_path, "hBN-opt", "h3-hBN-opt")
    callback_run(tmp_path, db, work, "TIMEOUT", args=("--disable-error-recovery",))
    fake = FakeSlurm(tmp_path / "fs1")
    doc = json.loads(recover_cli(tmp_path, work, fake, "--dry-run", "--json"))
    (entry,) = doc["entries"]
    assert entry["handler"] == "lammps_frame_restart" and entry["state"] == "ready", entry
    deleted = [c["path"] for c in entry["preview"]["changes"] if c["kind"] == "deleted"]
    assert deleted == [str(run_dir)] and run_dir.is_dir() and not (work / "job.data.prev1").exists()
    notes = {Path(c["path"]).name: c["diff"] for c in entry["preview"]["changes"]}
    assert "renamed" in notes["job.data.prev1"] and "run directory" in notes["job.lammpstrj.prev1"]
    assert fake.calls("sbatch") == []
