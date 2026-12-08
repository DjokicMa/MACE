"""What `mace run` and the folder build print about the record of a run (FIX-P456c: DBV-SPEC §12.1 WO-4 (3); the
input viewer's D6 line, DBV-SPEC §12.4 item 3).

An untracked `mace run` whose run did not complete is in no database until a folder build records it (round 145,
"5 it was a mace run"): its report ends with "Not recorded in materials.db. Record it: Update from Folder… (mace
analyze --extract-properties . --register), or run with --track."; a tracked run, or one that completed, does not
print it. A MACE-written input that was edited by hand gets D6's line ("<input>: hand-edited (changed after MACE wrote
it); stored with the settings its text gives") from `mace run` before the run and from the build at ingest: D6's
functions return it, these two callers print it. Through `mace_cli` with the stub binaries of
tests/test_local_run_qe.py; the build on the real pw.x run tests/data/qe/hpcc/d_sp."""
import shutil
import subprocess
import sys

from helpers import REPO_ROOT, mace_env
from test_input_hand_edit import QE_HPCC, QE_LINE, edit_qe, unpack, with_hashes
from test_local_run_qe import F13A, GOLDEN, UPF, box  # noqa: F401 (box: fixture)
from test_local_run_qe import pytestmark as stubs_only    # its skip: a login shell with `module` loads the real QE

from mace.submission import local_run

LINE = ("      Not recorded in materials.db. Record it: Update from Folder… (mace analyze --extract-properties . "
        "--register).")


@stubs_only
def test_an_untracked_failed_run_says_it_is_not_recorded(box):
    box.handwritten()
    r = box.run("job.pwi", "--no-track", "--timeout", "10m", "-n", "2", STUB_PWO=str(F13A))
    assert r.returncode == local_run.EXIT_FAILED, r.text
    lines = r.text.splitlines()
    at = next(i for i, ln in enumerate(lines) if "FAILED" in ln and "SCF_NOT_CONVERGED" in ln)
    assert LINE in lines[at:], r.text
    assert not (box.work / "materials.db").exists()


@stubs_only
def test_a_tracked_or_completed_run_does_not_say_it(box):
    box.handwritten()
    r = box.run("job.pwi", "--timeout", "10m", "-n", "2")
    assert r.returncode == 0, r.text
    assert "Not recorded in materials.db" not in r.text
    r = box.run("job.pwi", "--timeout", "10m", "-n", "2", "--track", STUB_PWO=str(F13A))
    assert r.returncode == local_run.EXIT_FAILED, r.text
    assert "Not recorded in materials.db" not in r.text


@stubs_only
def test_mace_run_prints_the_hand_edited_line(box):
    for name in ("job.pwi", "job.mace.json"):
        shutil.copyfile(GOLDEN / name, box.work / name)
    (box.work / "pseudo").mkdir()
    (box.work / "pseudo" / "C_std.upf").write_text(UPF)
    with_hashes(box.work / "job.mace.json", {"job.pwi": "main"})
    edit_qe(box.work / "job.pwi")
    r = box.run("job.pwi", "--timeout", "10m", "-n", "2")
    lines = r.text.splitlines()
    assert "mace run: " + QE_LINE.format("job.pwi") in lines, r.text
    # before the run's report
    assert lines.index("mace run: " + QE_LINE.format("job.pwi")) < next(
        i for i, ln in enumerate(lines) if ln.startswith("[1/1] job.pwi"))


def test_the_folder_build_prints_the_hand_edited_line(tmp_path):
    folder = unpack(QE_HPCC / "d_sp", tmp_path / "d_sp")
    pwi = next(folder.glob("*.pwi"))
    with_hashes(pwi.with_suffix(".mace.json"), {pwi.name: "main"})
    edit_qe(pwi, functional="PBESOL")
    env = mace_env(tmp_path, USER="tester", OMP_NUM_THREADS="1")
    env.pop("PYTHONPATH", None)
    r = subprocess.run([sys.executable, str(REPO_ROOT / "mace_cli"), "--no-banner", "analyze", "--extract-properties",
                        str(folder), "--db-path", str(folder / "materials.db"), "--register"], cwd=str(folder),
                       env=env, capture_output=True, text=True, timeout=600, stdin=subprocess.DEVNULL)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    assert "   " + QE_LINE.format(pwi.name) in r.stdout.splitlines(), r.stdout[-3000:]
