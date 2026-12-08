"""The Explorer's, the Properties tab's and the frame player's readers: a file another code claims is that code's run
(never a job log), the Explorer's details list is the server's, the frames come from where the code's capability record
says, one frame-label function, a run no code claims shows its recorded row, the Undo note only for a job's files.

Fixtures: the h4 LAMMPS run ``tests/data/lammps/h4-diamond-rattled-maxiter3/job.log`` (its first line is LAMMPS's
banner), ``examples/gui/outputs/Si_sp.out`` (a CRYSTAL23 SCF), and the QE job script template
``mace/submission/submitqe.sh`` (the one line it writes into the .pwo when the checksums fail before pw.x starts)."""
import re
import sqlite3
from pathlib import Path

import pytest

from conftest import REPO_ROOT

LAMMPS_LOG = REPO_ROOT / "tests" / "data" / "lammps" / "h4-diamond-rattled-maxiter3" / "job.log"
CRYSTAL_OUT = REPO_ROOT / "examples" / "gui" / "outputs" / "Si_sp.out"
SUBMITQE = REPO_ROOT / "mace" / "submission" / "submitqe.sh"


# --- a code's output is that code's run, never a job log --------------------------------------------------------------

def test_a_lammps_job_log_is_lammps_s_run_not_a_job_log(tmp_path):
    from mace.gui import filekind
    assert LAMMPS_LOG.read_text(encoding="utf-8").startswith("LAMMPS (")
    info = filekind.refine(LAMMPS_LOG)
    assert info["role"] == "text", info
    # the job-log rules still apply to a file no code claims; CRYSTAL's roles do not change
    slurm = tmp_path / "slurm-17.log"
    slurm.write_text("SLURM_JOB_ID=17\nnode dev-amd20\nfinished\n", encoding="utf-8")
    assert filekind.refine(slurm)["role"] == "joblog"
    plain = tmp_path / "job.log"
    plain.write_text("submit directory: \n/home/user/run\n", encoding="utf-8")
    assert filekind.refine(plain)["role"] == "joblog"
    info = filekind.refine(CRYSTAL_OUT)
    assert info["role"] == "crystal_out" and info["calc"] == "SP", info


def test_the_file_details_name_the_lammps_log_s_code():
    from mace.gui import builders
    got = builders.file_details(paths=[str(LAMMPS_LOG)])[str(LAMMPS_LOG)]
    assert got["code"] == "lammps" and got["kind"] != "joblog", got


# --- the Explorer hashes every kind the details reader serves ---------------------------------------------------------

def test_the_explorer_s_detail_kinds_are_the_server_s():
    from mace.gui import server
    app = (REPO_ROOT / "mace" / "gui" / "static" / "app.js").read_text(encoding="utf-8")
    m = re.search(r"^const DETAIL_KINDS = \[([^\]]*)\];$", app, re.M)
    assert m, "app.js has no DETAIL_KINDS list"
    assert tuple(re.findall(r'"([a-z0-9]+)"', m.group(1))) == tuple(server.DETAIL_KINDS)
    sig = re.search(r"^function detailsSig\(files\) \{\n(.*?)^\}", app, re.M | re.S)
    assert sig and "DETAIL_KINDS.includes(f.kind)" in sig.group(1), sig and sig.group(1)


# --- where a code's frames come from, by its capability record --------------------------------------------------------

def test_the_frame_source_is_a_capability_of_each_code():
    from mace import codes
    assert codes.get("qe").capabilities.trajectory_source == "output"
    assert codes.get("lammps").capabilities.trajectory_source == "dump"
    assert codes.get(codes.code_or_default(None)).capabilities.trajectory_source is None


# --- one stride-aware frame label -------------------------------------------------------------------------------------

def test_one_frame_label_for_every_stride():
    from mace.gui import animexport
    assert [animexport.frame_label(k, 13) for k in (0, 1, 12)] == ["Frame 1 of 13", "Frame 2 of 13", "Frame 13 of 13"]
    assert [animexport.frame_label(k, 13, 6) for k in (0, 1, 2)] == ["Frame 1 of 13", "Frame 7 of 13", "Frame 13 of 13"]
    assert animexport.frame_label(1, 6, 2, "Step") == "Step 3 of 6"


def test_the_frame_player_and_mace_animate_label_alike(tmp_path):
    ase_io = pytest.importorskip("ase.io")
    from ase import Atoms
    from mace.gui import animexport, properties_routes
    traj = tmp_path / "run_traj.extxyz"
    ase_io.write(str(traj), [Atoms("H2", positions=[(0, 0, 0), (0, 0, 0.7 + 0.01 * k)]) for k in range(13)],
                 format="extxyz")
    doc, _ = properties_routes._ase_frames(traj, 6)
    assert [f["label"] for f in doc["frames"]] == ["Frame 1 of 13", "Frame 7 of 13", "Frame 13 of 13"]
    assert [f["label"] for f in animexport.frames_from_path(traj, every=6, source="ase")["frames"]] == \
        [f["label"] for f in doc["frames"]]


# --- a run no code claims shows its recorded row ----------------------------------------------------------------------

class _Root:
    """The served folder as the GUI routes read it (``mace.gui.server.GuiState``'s path rules)."""

    def __init__(self, root):
        self.root = Path(root).resolve()

    def resolve(self, rel, must_exist=True):
        from mace.gui.server import GuiState
        return GuiState.resolve(self, rel, must_exist)

    def rel(self, path):
        return Path(path).resolve().relative_to(self.root).as_posix()

    def note_names(self, *names):
        pass


def _marker_line(src: str) -> str:
    """The line submitqe.sh writes into <job>.pwo when the pseudopotential checksums fail (its own echo)."""
    m = re.search(r'echo "(MACE: pseudopotential checksum mismatch in \$MACE_PSEUDO_SRC: not running pw\.x)" > '
                  r'"\$DIR/\$JOB\.pwo"', SUBMITQE.read_text(encoding="utf-8"))
    assert m, "submitqe.sh no longer writes the checksum line"
    return m.group(1).replace("$MACE_PSEUDO_SRC", src)


def test_a_pseudo_changed_pwo_shows_its_failed_row(tmp_path):
    from mace import codes
    from mace.codes.qe import recovery
    from mace.database.materials import MaterialDatabase
    from mace.gui import properties_routes
    root = tmp_path / "root"
    run = root / "chk"
    run.mkdir(parents=True)
    pwo = run / "diamond_dft_qe_sp_PBE.pwo"
    pwo.write_text(_marker_line(str(run / "upf")) + "\n", encoding="utf-8")
    assert codes.for_output(pwo).name == codes.code_or_default(None)        # no code claims the file by content
    (run / "notes.cif").write_text("data_x\n", encoding="utf-8")
    db = MaterialDatabase(str(run / "materials.db"), str(run / "structures.db"))
    db.create_material("diamond", "C", dimensionality="CRYSTAL")
    cid = db.create_calculation("diamond", "SP", input_file=str(pwo.with_suffix(".pwi")), work_dir=str(run))
    reason = recovery.STOPS["PSEUDO_CHANGED"]
    db.update_calculation_status(cid, "failed", output_file=str(pwo), error_type="PSEUDO_CHANGED",
                                 error_message=reason)
    st = _Root(root)
    view = properties_routes.run_view(st, pwo)
    assert view["state"] == "db" and view["run"] == "chk/diamond_dft_qe_sp_PBE.pwo", view
    c = view["calc"]
    assert (c["calc_id"], c["status"], c["error_type"], c["error_message"]) == (cid, "failed", "PSEUDO_CHANGED", reason)
    # only the recorded output: another file of the folder is no run, although the folder holds one calculation
    assert properties_routes.run_view(st, run / "notes.cif")["state"] == "no-run"
    con = sqlite3.connect(str(run / "materials.db"))
    try:
        assert con.execute("SELECT count(*) FROM calculations").fetchone()[0] == 1
    finally:
        con.close()


# --- the Undo note only when the items hold a job's files -------------------------------------------------------------

class _NoJobs:
    """A served folder where no job list can be read (no scheduler, no MACE queue): ``jobs`` is None."""

    def __init__(self, root):
        self.root = Path(root).resolve()
        self.jobs = None


def test_the_running_jobs_note_only_for_a_job_s_files(tmp_path):
    from mace.gui import file_routes
    root = tmp_path / "root"
    (root / "work").mkdir(parents=True)
    plain = root / "work" / "Si.cif"
    plain.write_text("data_Si\n", encoding="utf-8")
    st = _NoJobs(root)
    assert file_routes._check_free(st, [(plain, "work/Si.cif")]) is None
    folder = root / "jobs" / "run1"
    folder.mkdir(parents=True)
    (folder / "notes.txt").write_text("x\n", encoding="utf-8")
    assert file_routes._check_free(st, [(folder, "jobs/run1")]) is None
    for name in ("run1.sh", "run1.d12", "run1.pwi", "run1.lmp", "run1.mace.json", "materials.db"):
        (folder / name).write_text("x\n", encoding="utf-8")
        assert file_routes._check_free(st, [(folder, "jobs/run1")]) == file_routes.NO_JOBS_NOTE, name
        assert file_routes._check_free(st, [(folder / name, "jobs/run1/" + name)]) == file_routes.NO_JOBS_NOTE, name
        (folder / name).unlink()
