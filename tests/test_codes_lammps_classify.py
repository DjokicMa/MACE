"""PL-C (W19): the LAMMPS classifier over PL-HP1's real outputs (LAMMPS.md L11 LK30, LC6).

Each class with a PL-HP1 fixture is asserted on it, through an explicit map of the MANIFEST row's
``observed_class`` (brief §1.9); the classes PL-HP1 could not produce are tested on a copy of a real fixture
edited by one documented line (the line and its source in the docstring) and are "not on a real output" for
PL-HPCC. Run folders are assembled as ``tests/test_codes_lammps_read.py`` does (MANIFEST rows, golden inputs).
"""
import gzip
import hashlib
import json
import shutil

import pytest

from test_codes_lammps_read import DATA, GOLDEN as GOLDEN_INPUTS, ROWS, TRAILER, WITH_LOG, assemble
from test_local_run_lammps import GOLDEN as EC_SP, LMP, _exe, box  # noqa: F401  (box is a fixture)
from test_local_run_qe import _module_in_login_shell
from test_queue_callback_codes import fresh, manager, row_of, run_callback

from mace import codes
from mace.codes.lammps import classify, read

# observed class (MANIFEST.json, PL-HP1) -> what classify returns (brief §1.9)
EXPECTED = {"COMPLETED": ("completed", "COMPLETED"), "MIN_CONVERGED": ("completed", "MIN_CONVERGED"),
            "MIN_MAXITER": ("failed", "MIN_MAXITER"), "INPUT_ERROR": ("failed", "INPUT_ERROR"),
            "BOND_MISSING": ("failed", "BOND_MISSING"), "CRASHED": ("failed", "CRASHED"),
            # a killed run: the callback's WALLTIME_HARD (SLURM TIMEOUT or the job log), never classify's
            "WALLTIME_HARD": ("unknown", None)}


def _edit(path, old, new):
    text = path.read_text()
    assert text.count(old) == 1, (path, old)
    path.write_text(text.replace(old, new))


# --- (1) each class on its fixture -------------------------------------------------------------------------------

@pytest.mark.parametrize("rid", WITH_LOG)
def test_each_row_gets_the_class_it_showed(tmp_path, rid):
    out = assemble(rid, tmp_path / rid)
    assert classify.classify(out) == EXPECTED[ROWS[rid]["observed_class"]], rid


def test_every_observed_class_is_mapped():
    assert {ROWS[r]["observed_class"] for r in ROWS} <= set(EXPECTED)
    data = gzip.decompress((GOLDEN_INPUTS / "SOD-md" / "job.data.gz").read_bytes())
    assert hashlib.sha256(data).hexdigest() == ROWS["h9-SOD-md-200k-kill20"]["input_data_not_kept"]["sha256"]


def test_rank_one_error_is_found_in_the_screen_output(tmp_path):
    # h8-EC-md-dt20fs-np2/job.screen: "ERROR on proc 1: Bond atoms 1 8 missing on proc 1 at step 2
    # (src/ntopo_bond_all.cpp:59)"; its job.log is the banner line only (31 B, PL_HP1_REPORT.md §2 H8)
    out = assemble("h8-EC-md-dt20fs-np2", tmp_path / "np2")
    assert out.read_text() == "LAMMPS (2 Aug 2023 - Update 2)\n"
    assert classify.classify(out) == ("failed", "BOND_MISSING")
    (out.parent / "job.screen").unlink()
    assert classify.classify(out) == ("unknown", None)


@pytest.mark.parametrize("rid,signal", [("h8-missing-bond-atom", "11"), ("h10-SOD-sp-gpu", "6")])
def test_crashed_from_the_launchers_signal_line(tmp_path, rid, signal):
    # MANIFEST end_lines: "mpirun noticed that process rank 0 with PID 0 on node dev-amd20 exited on signal 11
    # (Segmentation fault)." (h8-missing-bond-atom/job.screen:61) and "... exited on signal 6 (Aborted)." (h10)
    out = assemble(rid, tmp_path / rid)
    assert "exited on signal %s" % signal in (out.parent / "job.screen").read_text()
    assert classify.classify(out) == ("failed", "CRASHED")


def test_a_killed_run_is_unknown_with_or_without_a_job_log(tmp_path):
    # h9-SOD-md-200k-kill20/job.log ends mid-row with no Total wall time and no ERROR (PL_HP1_REPORT.md §2 H9)
    out = assemble("h9-SOD-md-200k-kill20", tmp_path / "h9")
    assert classify.classify(out) == ("unknown", None)
    (out.parent / "job-5001.o").write_text("starting job 5001\n")
    assert classify.classify(out) == ("unknown", None)


def test_the_template_trailer_classifies_as_its_source(tmp_path):
    for rid in ("h3-EC-opt", "h8-unknown-pair", "h9-SOD-md-200k-kill20"):
        out = assemble(rid, tmp_path / rid)
        with open(out, "a", encoding="utf-8") as fh:
            fh.write("\n" + TRAILER)                     # submitlammps.sh's copy-back line after the log
        assert classify.classify(out) == EXPECTED[ROWS[rid]["observed_class"]], rid


# --- (2) the classes without a real output (documented one-line copies) ------------------------------------------

def test_memory_by_text(tmp_path):
    """Edit: h8-EC-md-dt20fs-np2/job.screen's ERROR line replaced by ``ERROR on proc 1: Failed to allocate
    1048576 bytes for array atom:x (src/memory.cpp:65)`` (doc Errors_messages "Failed to allocate %ld bytes for
    array %s"; error->one in memory.cpp:65). Not on a real output (PL-HPCC)."""
    out = assemble("h8-EC-md-dt20fs-np2", tmp_path / "m")
    _edit(out.parent / "job.screen",
          "ERROR on proc 1: Bond atoms 1 8 missing on proc 1 at step 2 (src/ntopo_bond_all.cpp:59)",
          "ERROR on proc 1: Failed to allocate 1048576 bytes for array atom:x (src/memory.cpp:65)")
    assert classify.classify(out) == ("failed", "MEMORY")


def test_lost_atoms(tmp_path):
    """Edit: the same line replaced by ``ERROR: Lost atoms: original 10 current 9 (src/thermo.cpp:488)`` (doc
    Errors_messages "Lost atoms: original %ld current %ld"; error->all in thermo.cpp:488). Not on a real output:
    PL-HP1's 20 fs run lost bond partners first (PL_HP1_REPORT.md §2 "Not run")."""
    out = assemble("h8-EC-md-dt20fs-np2", tmp_path / "l")
    _edit(out.parent / "job.screen",
          "ERROR on proc 1: Bond atoms 1 8 missing on proc 1 at step 2 (src/ntopo_bond_all.cpp:59)",
          "ERROR: Lost atoms: original 10 current 9 (src/thermo.cpp:488)")
    assert classify.classify(out) == ("failed", "LOST_ATOMS")


def test_min_stopped(tmp_path):
    """Edit: h4-diamond-rattled-maxiter3/job.log "  Stopping criterion = max iterations" -> "  Stopping criterion
    = energy tolerance" (Min::stopstrings, src/min.cpp:1059); fmax_atom 0.434 eV/Å (PL_HP1_REPORT.md §2 H4) is
    above ftol 0.02 (its job.lmp minimize line). Not on a real output."""
    out = assemble("h4-diamond-rattled-maxiter3", tmp_path / "s")
    _edit(out, "  Stopping criterion = max iterations", "  Stopping criterion = energy tolerance")
    got = classify.analyze(read.Run(out))
    assert (got["outcome"], got["error_class"]) == ("failed", "MIN_STOPPED")
    assert got["ftol"] == 0.02 and got["fmax_atom"] > 0.4


@pytest.mark.parametrize("criterion", ["linesearch alpha is zero", "quadratic factors are zero"])
def test_min_linesearch(tmp_path, criterion):
    """Edit: h3-EC-opt/job.log "  Stopping criterion = force tolerance" -> the criterion (src/min.cpp:1062,
    :1064; printed with two leading spaces, h3-diamond-opt/job.log:84). fmax_atom 5.67e-3 eV/Å
    (PL_HP1_REPORT.md §5) is below ftol 0.02 (EC-opt/job.lmp:46): completed with the flag. A second edit of the
    copy's job.lmp minimize line to ftol 0.001 makes it failed. Not on a real output (report §4 L11)."""
    out = assemble("h3-EC-opt", tmp_path / "ls")
    _edit(out, "  Stopping criterion = force tolerance", "  Stopping criterion = " + criterion)
    assert classify.classify(out) == ("completed", "MIN_LINESEARCH")
    assert read.facts(out).raw["flags"]["min_linesearch"] is True
    _edit(out.parent / "job.lmp", "minimize        0 0.02 500 5000", "minimize        0 0.001 500 5000")
    assert classify.classify(out) == ("failed", "MIN_LINESEARCH")


def test_forces_are_zero_is_converged(tmp_path):
    """Edit: h3-EC-opt/job.log's criterion -> ``forces are zero`` (src/min.cpp:1063): LK30's ``MIN_CONVERGED`` row
    (``force tolerance`` or ``forces are zero``) comes before ``MIN_LINESEARCH``. Not on a real output."""
    out = assemble("h3-EC-opt", tmp_path / "fz")
    _edit(out, "  Stopping criterion = force tolerance", "  Stopping criterion = forces are zero")
    assert classify.classify(out) == ("completed", "MIN_CONVERGED")


# --- (3) flags ---------------------------------------------------------------------------------------------------

def test_box_relax_unconverged(tmp_path):
    # h7-diamond-boxrelax-maxiter10/job.log:190 "MACE box relax: max deviation 211195.830512948 bar", above the
    # threshold of its job.lmp:31 'if "${mace_dev} > 500"' (500 bar = 0.5 kbar, B5 "c")
    f = read.facts(assemble("h7-diamond-boxrelax-maxiter10", tmp_path / "u"))
    assert f.raw["flags"]["box_relax_unconverged"] == {"max_dev_kbar": 211195.830512948 / 1000.0}
    assert f.raw["box_relax_max_dev_bar"] == 211195.830512948
    # h7-hBN-opt-boxrelax/job.log:142: 0.706116578208213 bar, below 500: no flag
    f = read.facts(assemble("h7-hBN-opt-boxrelax", tmp_path / "c"))
    assert "box_relax_unconverged" not in f.raw["flags"]
    assert f.raw["box_relax_max_dev_bar"] == 0.706116578208213


def test_a_box_relaxation_with_the_cell_unconverged_is_not_converged(tmp_path):
    """REV-W19 finding 5. h7-diamond-boxrelax-maxiter10/job.log:158 "  Stopping criterion = max iterations" and
    :190 "MACE box relax: max deviation 211195.830512948 bar" (above its job.lmp's 500 bar), with h3-diamond-opt's
    job_final.lammpstrj borrowed (the same 250-atom diamond cell; its atomic forces are zero by symmetry,
    PL_HP1_REPORT.md §2 H3, fmax 1.96e-12 eV/Å as read): the atoms are converged, the cell is not, so the run did
    not converge. The other two paths that read the forces (a linesearch criterion, any other criterion) are checked
    on edits of :158."""
    out = assemble("h7-diamond-boxrelax-maxiter10", tmp_path / "u")
    shutil.copy(assemble("h3-diamond-opt", tmp_path / "z").parent / "job_final.lammpstrj", out.parent)
    got = classify.analyze(read.Run(out))
    assert got["fmax_atom"] <= got["ftol"] and got["flags"]["box_relax_unconverged"]["max_dev_kbar"] > 200
    assert (got["outcome"], got["error_class"]) == ("failed", "MIN_MAXITER")
    text = out.read_text()                      # the last criterion (:158) is the one read; :96 is the first minimize
    for criterion, cls in (("linesearch alpha is zero", "MIN_LINESEARCH"), ("energy tolerance", "MIN_STOPPED")):
        head, _, tail = text.rpartition("  Stopping criterion = max iterations")
        out.write_text(head + "  Stopping criterion = " + criterion + tail)
        assert classify.classify(out) == ("failed", cls)


def test_extent_warning_flags_sp_and_opt_only(tmp_path):
    # h4-diamond-rattled-maxiter3/job.log:75 "WARNING: Bond/angle/dihedral extent > half of periodic box length
    # (src/domain.cpp:936)" (OPT, stretch 1.0); h5-diamond-md/job.log:92 and polyacetylene MD print it routinely
    f = read.facts(assemble("h4-diamond-rattled-maxiter3", tmp_path / "o"))
    assert f.raw["flags"]["box_extent_warning"] is True
    for rid in ("h5-diamond-md", "h5-polyacetylene-md"):
        f = read.facts(assemble(rid, tmp_path / rid))
        assert "box_extent_warning" not in f.raw["flags"]
        assert any(w.startswith(classify.EXTENT_WARNING) for w in f.raw["flags"]["lammps_warnings"])


@pytest.mark.parametrize("rid", [r for r in WITH_LOG if ROWS[r]["observed_class"] in ("COMPLETED", "MIN_CONVERGED",
                                                                                       "MIN_MAXITER")])
def test_warnings_unique_and_capped(tmp_path, rid):
    f = read.facts(assemble(rid, tmp_path / rid))
    warnings = f.raw["warnings"]
    assert len(warnings) == len(set(warnings)) <= read.MAX_WARNINGS
    assert f.raw["flags"].get("lammps_warnings", []) == warnings
    periodic = json.loads((tmp_path / rid / "job.mace.json").read_text())["periodicity"] > 0
    # "WARNING: Inconsistent image flags (src/domain.cpp:815)" at the setup of every periodic run
    # (PL_HP1_REPORT.md §4 L10; h3-diamond-opt/job.log:74): listed, no flag of its own
    assert ("Inconsistent image flags (src/domain.cpp:815)" in warnings) == periodic
    assert not any("image" in k for k in f.raw["flags"])


# --- (4) first match, (5) no record ------------------------------------------------------------------------------

def test_an_error_line_wins_over_total_wall_time(tmp_path):
    """Edit: h2-EC-sp/job.log gains ``ERROR: Unrecognized pair style 'x' (src/force.cpp:271)`` before its
    ``Total wall time:`` line (the text form of h8-unknown-pair/job.log)."""
    out = assemble("h2-EC-sp", tmp_path / "e")
    _edit(out, "Total wall time: 0:00:00", "ERROR: Unrecognized pair style 'x' (src/force.cpp:271)\n"
                                            "Total wall time: 0:00:00")
    assert classify.classify(out) == ("failed", "INPUT_ERROR")


def test_no_record_or_no_log_is_unknown(tmp_path):
    out = assemble("h2-EC-sp", tmp_path / "e")
    (out.parent / "job.mace.json").unlink()
    assert classify.classify(out) == ("unknown", None)
    assert classify.classify(tmp_path / "missing" / "job.log") == ("unknown", None)
    other = assemble("h2-EC-sp", tmp_path / "x")
    other.write_text("MACE: cannot copy job.log: not running LAMMPS\n")     # submitlammps.sh's failed-copy note
    assert classify.classify(other) == ("unknown", None)


@pytest.mark.parametrize("edit", ["no supercell", "no lammps key", "atom count"])
def test_a_record_that_disagrees_is_unknown(tmp_path, edit):
    """REV-W19 finding 11 (LK30: never an exception). h3-diamond-opt's record (golden diamond-opt/job.mace.json,
    ``supercell`` 5 5 5, ``multiplicity`` 125, ``n_input_atoms`` 2: 250 atoms, as its job_final.lammpstrj) edited:
    the ``supercell`` key removed, ``lammps`` emptied, or ``n_input_atoms`` 3 (375 atoms, not the file's 250)."""
    out = assemble("h3-diamond-opt", tmp_path / "r")
    side = out.parent / "job.mace.json"
    record = json.loads(side.read_text(encoding="utf-8"))
    if edit == "no supercell":
        del record["lammps"]["supercell"]
    elif edit == "no lammps key":
        record["lammps"] = {"n_input_atoms": 2}
    else:
        record["lammps"]["n_input_atoms"] = 3
    side.write_text(json.dumps(record), encoding="utf-8")
    assert classify.classify(out) == ("unknown", None)


# --- (6) through the real paths ----------------------------------------------------------------------------------

pytestmark_login = pytest.mark.skipif(
    _module_in_login_shell(), reason="a login shell here has `module`: the job script would load the real LAMMPS")


@pytestmark_login
def test_mace_run_reports_a_failed_class(box):
    """``mace_cli run job.lmp`` with PL-E's stubs, the stub lmp printing h8-unknown-pair's real log."""
    _exe(box.root / "stubs" / "lmp", LMP.replace("@HP1_LOG@", str(DATA / "h8-unknown-pair" / "job.log")))
    box.work.mkdir(parents=True, exist_ok=True)
    for name in ("job.lmp", "job.data", "job.mace.json"):
        shutil.copyfile(EC_SP / name, box.work / name)
    r = box.run("job.lmp", "--timeout", "10m", "-n", "1")
    assert r.returncode != 0, r.text
    assert "the run did not finish (INPUT_ERROR)" in r.text and "not classified" not in r.text


def _lammps_row(tmp_path, rid, job_id="5001", data_from=None):
    """A LAMMPS row registered as ``mace submit --track`` would, then the fixture's outputs written after it."""
    staged = assemble(rid, tmp_path / "staged").parent
    if data_from is not None:
        (staged / "job.data").write_bytes(gzip.decompress((data_from / "job.data.gz").read_bytes()))
    work = tmp_path / "lmp"
    work.mkdir()
    for name in ("job.lmp", "job.data", "job.mace.json"):
        shutil.copyfile(staged / name, work / name)
    db = tmp_path / "materials.db"
    m = manager(db, work)
    calc_id = m.register_run(work / "job.lmp", work_dir=work, slurm_job_id=job_id, status="submitted")
    for p in sorted(staged.iterdir()):
        if p.name not in ("job.lmp", "job.data", "job.mace.json"):
            fresh(work / p.name, src=p)
    return work, db, calc_id


def test_callback_records_a_completed_lammps_row(tmp_path):
    work, db, calc_id = _lammps_row(tmp_path, "h3-EC-opt")
    fake, text = run_callback(tmp_path, db, work, sacct={"5001": "COMPLETED"})
    row = row_of(db, calc_id)
    assert row["status"] == "completed", text[-4000:]
    assert fake.calls("sbatch") == []


def test_callback_records_a_failed_class_and_the_version(tmp_path):
    work, db, calc_id = _lammps_row(tmp_path, "h8-unknown-pair")
    fake, text = run_callback(tmp_path, db, work, sacct={"5001": "FAILED"})
    row = row_of(db, calc_id)
    assert (row["status"], row["error_type"]) == ("failed", "INPUT_ERROR"), text[-4000:]
    # the banner, h8-unknown-pair/job.log:1 "LAMMPS (2 Aug 2023 - Update 2)" (_code_failed_records)
    assert row["code_version"] == "2Aug2023_update2"


@pytest.mark.parametrize("state,job_log,cls", [
    ("TIMEOUT", None, "WALLTIME_HARD"),                 # SLURM TIMEOUT (manager._walltime_kill_evidence)
    # the line SLURM writes to the job's -o log; manager._walltime_kill_evidence reads "DUE TO TIME LIMIT"
    ("CANCELLED", "[2026-11-04T12:53:46.235] error: *** JOB 5001 ON amr-026 CANCELLED AT 2026-11-04T12:53:46 "
                  "DUE TO TIME LIMIT ***\n", "WALLTIME_HARD"),
    ("CANCELLED", None, "UNKNOWN_END"),
])
def test_callback_turns_a_killed_run_into_its_class(tmp_path, state, job_log, cls):
    """H9's truncated log is ``unknown`` for classify; the callback's evidence decides (not on a real job log:
    PL-HPCC)."""
    # H9 kept no job.data; its MANIFEST input_data_not_kept sha256 f57119cf... is golden SOD-md's job.data
    work, db, calc_id = _lammps_row(tmp_path, "h9-SOD-md-200k-kill20", data_from=GOLDEN_INPUTS / "SOD-md")
    if job_log:
        (work / "job-5001.o").write_text(job_log)
    fake, text = run_callback(tmp_path, db, work, sacct={"5001": state})
    row = row_of(db, calc_id)
    assert (row["status"], row["error_type"]) == ("failed", cls), text[-4000:]
    assert row["code_version"] == "2Aug2023_update2"


def test_claims_output_keeps_to_the_log(tmp_path):
    """LK6/LC6 (CRT-W19b M8): ``<name>.screen`` starts with the same banner (h2-EC-sp/job.screen:1) but is never
    claimed; ``<name>.log`` is."""
    lammps = codes.get("lammps")
    out = assemble("h2-EC-sp", tmp_path / "e")
    screen = out.parent / "job.screen"
    assert screen.read_bytes().startswith(b"LAMMPS (2 Aug 2023 - Update 2)")
    assert lammps.claims_output(screen, screen.read_bytes()[:65536]) is False
    assert lammps.claims_output(out, out.read_bytes()[:65536]) is True
