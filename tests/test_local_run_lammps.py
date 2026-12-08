"""`mace run <name>.lmp` (contracts/LAMMPS.md LK6, LC6, LC7, LK38 RF1, PLX-30; PL-E): through `mace_cli`
subprocesses with stub `module`, `mpirun` and `lmp` executables on PATH (the box of tests/test_local_run_qe.py),
the stub lmp writing PL-HP1's real log of the same golden input (`tests/data/lammps/h2-EC-sp/job.log`, the
HPCC dev-node run of `golden_inputs/EC-sp`) and the final data file, and printing its banner to the launcher's
output (LC6).

The `mace_cli` children see `lammps` through its permanent registry entry (PL-B; CRT-W16b N3). PL-C's classifier
(W19) gives the run its class (LK30).
"""
import json
import shutil
import sqlite3

import pytest

from conftest import REPO_ROOT
from test_local_run_qe import _exe, _module_in_login_shell, box  # noqa: F401  (box is a fixture)
from test_mace_run_cli import DECK

from mace.submission import local_run

GOLDEN = REPO_ROOT / "tests" / "data" / "lammps" / "golden_inputs" / "EC-sp"   # PL-B: EC SP, UFF4MOF, 0D
HP1_LOG = REPO_ROOT / "tests" / "data" / "lammps" / "h2-EC-sp" / "job.log"       # PL-HP1's run of that input

LMP = r"""#!/bin/bash
echo "lmp $* in $PWD CUDA=${CUDA_VISIBLE_DEVICES-unset}" >> "$STUB_LOG"
log=log.lammps; inp=""
while [ $# -gt 0 ]; do case "$1" in -log) log=$2; shift ;; -in) inp=$2; shift ;; esac; shift; done
[ -f "$inp" ] && [ -f "${inp%.lmp}.data" ] || { echo "ERROR: Cannot open input script $inp"; exit 1; }
cp "@HP1_LOG@" "$log"
echo "LAMMPS (2 Aug 2023 - Update 2)"
echo "final" > "${inp%.lmp}_final.data"
"""

pytestmark = pytest.mark.skipif(
    _module_in_login_shell(), reason="a login shell here has `module`: the job script would load the real LAMMPS")


@pytest.fixture
def lbox(box):
    _exe(box.root / "stubs" / "lmp", LMP.replace("@HP1_LOG@", str(HP1_LOG)))

    def mace_written(where=None):
        where = where or box.work
        where.mkdir(parents=True, exist_ok=True)
        for name in ("job.lmp", "job.data", "job.mace.json"):
            shutil.copyfile(GOLDEN / name, where / name)
        return where / "job.lmp"

    box.mace_written = mace_written
    return box


def test_a_mace_written_input_runs_in_scratch_and_is_copied_back(lbox):
    lbox.mace_written()
    r = lbox.run("job.lmp", "--timeout", "10m", "-n", "2")
    assert r.returncode == 0, r.text
    assert "completed in " in r.text and "not classified" not in r.text      # PL-C: COMPLETED (LK30)
    assert "mace run: 1 completed" in r.text
    script = (lbox.work / ".mace_local" / "job.sh").read_text().split("\n")
    assert "export scratch=$SCRATCH/lammps" in script                     # submitlammps.sh
    stub = lbox.stub_log()
    assert "mpirun -n 2 lmp -in job.lmp -log job.log" in stub
    assert f"in {lbox.scratch}/lammps/job/run-local-" in stub              # LC7: the run directory in scratch
    log = (lbox.work / "job.log").read_text()
    assert log.startswith("LAMMPS (2 Aug 2023") and "Total wall time: 0:00:00" in log   # h2-EC-sp/job.log
    assert "MACE: " in log.splitlines()[-1] and " files in " in log.splitlines()[-1]
    assert (lbox.work / "job.screen").read_text().startswith("LAMMPS (2 Aug 2023")      # LC6
    assert (lbox.work / "job_final.data").read_text() == "final\n"
    assert not (lbox.scratch / "lammps" / "job").exists()                  # removed by its explicit path
    record = (lbox.work / ".job.scratch").read_text().strip()
    assert record.startswith(f"{lbox.scratch}/lammps/job/run-local-")
    assert (lbox.work / "job.mace.json").read_bytes() == (GOLDEN / "job.mace.json").read_bytes()


def test_without_its_run_record_the_input_is_refused_with_rf1(lbox):
    """LK6 (contracts/LAMMPS.md:127) and RF1 (LK38 :522): a LAMMPS input without <name>.mace.json is refused
    before anything is generated; exit 2, nothing written."""
    lbox.mace_written()
    (lbox.work / "job.mace.json").unlink()
    before = sorted(p.name for p in lbox.work.iterdir())
    for args in (("job.lmp",), ("job.lmp", "--dry-run")):
        r = lbox.run(*args)
        assert r.returncode == local_run.EXIT_REFUSED == 2, r.text
        assert ("job.lmp: this LAMMPS input was not written by MACE (no job.mace.json): write it with "
                "mace convert --code lammps") in r.text
        assert "Traceback" not in r.text
        assert sorted(p.name for p in lbox.work.iterdir()) == before
    assert "lmp" not in lbox.stub_log() and "mpirun" not in lbox.stub_log()


def test_dry_run_reaches_the_lammps_path(lbox):
    """REV-W17 finding 6: `mace run job.lmp --dry-run` prints the plan (no traceback); a folder still runs only
    its .d12/.d3 decks (README §6.1 Q6), a named .lmp beside a .d12 runs with it."""
    lbox.mace_written()
    (lbox.work / "x.d12").write_text(DECK)
    ebroot = lbox.root / "ebroot"          # a CRYSTAL here for the .d12's node check (tests/test_mace_run_cli.py)
    (ebroot / "bin").mkdir(parents=True)
    for name in ("Pcrystal", "Pproperties"):
        _exe(ebroot / "bin" / name, "#!/bin/bash\nexit 0\n")
    r = lbox.run("job.lmp", "--dry-run")
    assert r.returncode == 0, r.text
    assert "job.lmp  (SP)" in r.text and "scratch $SCRATCH/lammps/job" in r.text
    assert "Traceback" not in r.text and not (lbox.work / ".mace_local").exists()
    r = lbox.run(".", "--dry-run", EBROOTCRYSTAL=str(ebroot))
    assert r.returncode == 0, r.text
    assert "x.d12" in r.text and "job.lmp" not in r.text
    r = lbox.run("x.d12", "job.lmp", "--dry-run", EBROOTCRYSTAL=str(ebroot))
    assert r.returncode == 0, r.text
    assert "x.d12" in r.text and "job.lmp  (SP)" in r.text


def test_scratch_dir_puts_the_chosen_directory_first(lbox):
    lbox.mace_written()
    chosen = lbox.root / "chosen"
    chosen.mkdir()
    r = lbox.run("job.lmp", "--timeout", "10m", "-n", "1", "--scratch", str(chosen))
    assert r.returncode == 0, r.text
    script = (lbox.work / ".mace_local" / "job.sh").read_text().split("\n")
    assert local_run.scratch_line(str(chosen)) in script
    assert '  if grep -q "Total wall time:" "$DIR/$JOB.log" 2>/dev/null; then' in script
    assert f"in {chosen}/lammps/job/run-local-" in lbox.stub_log()
    assert "removed" in (lbox.work / "job.log").read_text()


def test_no_scratch_runs_in_the_input_folder(lbox):
    """LC7, B7 as amended (forty-second round, `--no-scratch`): LAMMPS runs in the input's folder with no copy
    (REV-W18 finding 21 (5)): the inputs survive, no .job.scratch is written and no $SCRATCH/lammps/job is made
    (the scratch guard and the run directory are skipped), the in-place script turns the branch on and its removals
    of "$MACE_RUN" sit in the other branch only."""
    lbox.mace_written()
    r = lbox.run("job.lmp", "--timeout", "10m", "-n", "1", "--no-scratch")
    assert r.returncode == 0, r.text
    assert f"in {lbox.work} " in lbox.stub_log()
    for name in ("job.lmp", "job.data", "job.mace.json"):
        assert (lbox.work / name).read_bytes() == (GOLDEN / name).read_bytes()
    assert (lbox.work / "job.log").read_text().startswith("LAMMPS (2 Aug 2023")
    assert "MACE: " not in (lbox.work / "job.log").read_text()          # no copy-back count line in place
    assert (lbox.work / "job_final.data").read_text() == "final\n"
    assert not (lbox.work / ".job.scratch").exists() and not (lbox.work / ".mace_run_start").exists()
    assert not (lbox.scratch / "lammps" / "job").exists()
    script = (lbox.work / ".mace_local" / "job.sh").read_text().split("\n")
    anchor = script.index(local_run.NO_SCRATCH_ANCHOR)
    assert script[anchor + 1] == local_run.NO_SCRATCH_LINE and script.count(local_run.NO_SCRATCH_LINE) == 1
    assert not any(l.startswith("MACE_SCRATCH_CHOSEN=") for l in script)
    branch = script.index('if [ -n "$MACE_NO_SCRATCH" ]; then')
    assert script[branch + 1:branch + 3] == ["MACE_RUN=$DIR", "else"]


def test_no_scratch_dry_run_names_the_input_folder(lbox):
    """REV-W18 finding 21: the plan of an in-place run names the input's folder."""
    lbox.mace_written()
    r = lbox.run("job.lmp", "--dry-run", "--no-scratch")
    assert r.returncode == 0, r.text
    assert f"scratch {lbox.work} (the input's folder: --no-scratch)" in r.text
    assert not (lbox.work / ".mace_local").exists()


CP_FAILS_ON_DATA = r"""#!/bin/bash
# a cp that cannot read a .data file into a directory (the staging copy of submitlammps.sh)
case "${@: -1}" in */) for a in "$@"; do case "$a" in *.data) echo "cp: cannot open '$a': stub" >&2; exit 1 ;; esac; done ;; esac
exec /bin/cp "$@"
"""
LMP_NO_LOG = r"""#!/bin/bash
echo "lmp $* in $PWD" >> "$STUB_LOG"
echo "ERROR: Unknown command: stub (src/input.cpp:314)"
exit 1
"""


def test_a_staging_failure_leaves_the_log_alone(lbox):
    """REV-W18 finding 24: when the input cannot be copied to the run directory LAMMPS never runs, so MACE's line
    goes to job.screen (the launcher output), never into job.log: an earlier run's log stays as it was, and the
    run is reported failed, not completed."""
    lbox.mace_written()
    earlier = "LAMMPS (2 Aug 2023 - Update 2)\nTotal wall time: 0:00:02\n"
    (lbox.work / "job.log").write_text(earlier)
    _exe(lbox.root / "stubs" / "cp", CP_FAILS_ON_DATA)
    r = lbox.run("job.lmp", "--timeout", "10m", "-n", "1")
    assert r.returncode != 0, r.text
    assert "FAILED" in r.text and "no .log written" in r.text and "completed" not in r.text.split("mace run:")[-1]
    assert (lbox.work / "job.log").read_text() == earlier
    screen = (lbox.work / "job.screen").read_text()
    assert screen.startswith("MACE: cannot copy job.lmp and job.data to ") and "not running LAMMPS" in screen
    assert "lmp" not in lbox.stub_log()


def test_the_scratch_fallback_note_goes_where_lammps_wrote(lbox):
    """REV-W18 finding 24: with $SCRATCH empty the guard falls back to $DIR/.mace_scratch; the note saying so is
    appended to job.log when LAMMPS wrote one in this run, else to job.screen (no job.log is made for it). The
    site tries no fallback directory ([paths] scratch_fallback = ""), so the machine's /mnt/scratch/$USER (the
    built-in fallback, which a login shell finds for the real user on MSU HPCC) does not decide where it runs."""
    lbox.mace_written()
    site = lbox.root / "site.toml"
    site.write_text('[paths]\nscratch_fallback = ""\n')
    r = lbox.run("job.lmp", "--timeout", "10m", "-n", "1", SCRATCH="", MACE_SITE_CONFIG=str(site))
    assert r.returncode == 0, r.text
    assert "scratch: LAMMPS ran in " in (lbox.work / "job.log").read_text()
    for name in ("job.log", "job.screen"):
        (lbox.work / name).unlink()
    _exe(lbox.root / "stubs" / "lmp", LMP_NO_LOG)
    r = lbox.run("job.lmp", "--timeout", "10m", "-n", "1", SCRATCH="", MACE_SITE_CONFIG=str(site))
    assert r.returncode != 0, r.text
    assert not (lbox.work / "job.log").exists()
    screen = (lbox.work / "job.screen").read_text()
    assert "ERROR: Unknown command: stub" in screen and "(LAMMPS wrote no job.log)" in screen
    assert f"scratch: LAMMPS ran in {lbox.work}/.mace_scratch/lammps/job instead of /lammps/job" in screen


def test_gpu_job_uses_the_device_of_the_site_setting(lbox):
    """Decision 48 (default 0, 1 on Marcus's workstation only), K5: [resources.lammps.SP] gpus = 1 gives the GPU
    variant; under mace run CUDA_VISIBLE_DEVICES is [lammps] gpu_device (here 1); the flags -k on g 1 -sf kk."""
    lbox.mace_written()
    site = lbox.root / "site.toml"
    site.write_text("[lammps]\ngpu_device = 1\n[resources.lammps.SP]\ngpus = 1\n")
    r = lbox.run("job.lmp", "--timeout", "10m", "-n", "1", MACE_SITE_CONFIG=str(site))
    assert r.returncode == 0, r.text
    assert "lmp -k on g 1 -sf kk -in job.lmp -log job.log in " in lbox.stub_log()
    assert "CUDA=1" in lbox.stub_log()
    script = (lbox.work / ".mace_local" / "job.sh").read_text().split("\n")
    assert "module load LAMMPS/2Aug2023_update2-foss-2023a-kokkos-CUDA-12.1.1" in script


def test_track_records_the_run_record_material(lbox):
    """--track: PQ-H2's register_run takes the row from runtime.material_record (the differential: the row
    equals material_record(inp)); EC's input cell is C3H4O3 (ethylene carbonate; the data file's 10 atoms, types
    C_3 C_R O_R H_ by the type map, multiplicity 1); PL-C's classify gives the stub's PL-HP1 log COMPLETED, so the
    callback records the row completed (OUTCOME_TO_DB_STATUS), with no store path for LAMMPS runs yet (PL-G)."""
    from mace.codes.lammps import runtime
    inp = lbox.mace_written()
    r = lbox.run("--track", "job.lmp", "--timeout", "10m", "-n", "1")
    assert r.returncode == 0, r.text
    assert "cannot read LAMMPS runs here" not in r.text
    material_id, formula, metadata = runtime.material_record(inp)
    assert (material_id, formula, metadata) == ("EC", "C3H4O3", {"code": "lammps", "periodicity": 0,
                                                 "cell_formula": "C3H4O3"})
    db = sqlite3.connect(str(lbox.work / "materials.db"))
    try:
        rows = db.execute("select material_id, formula, source_type, metadata_json from materials").fetchall()
        assert [(m, f, s, json.loads(j)) for m, f, s, j in rows] == [(material_id, formula, "lmp", metadata)]
        assert db.execute("select material_id, calc_type, code, status from calculations").fetchall() == \
            [("EC", "SP", "lammps", "completed")]
    finally:
        db.close()


def test_material_record_refuses_without_a_run_record(tmp_path):
    from mace.codes.lammps import runtime
    for name in ("job.lmp", "job.data"):
        shutil.copyfile(GOLDEN / name, tmp_path / name)
    with pytest.raises(runtime.ForeignInputError, match="no job.mace.json"):
        runtime.material_record(tmp_path / "job.lmp")
    with pytest.raises(ValueError):
        runtime.foreign_inputs(tmp_path / "job.lmp")
