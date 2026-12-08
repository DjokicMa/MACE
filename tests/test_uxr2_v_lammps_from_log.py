"""A LAMMPS run with no run record is recorded by a folder build from its input and data file (U-300, LAMMPS).

tests/data/lammps/h8-unknown-pair is a real LAMMPS 2Aug2023 run that stopped at an unknown pair style: its
job.lmp, job.log and job.screen, with no job.mace.json and no data file. With the data file it read (the EC
single point's job.data, tests/data/lammps/golden_inputs/EC-sp) a build records the failed run: its material from
the input (the MACE header's name, the elements of the Masses comments, the periodicity of `boundary`). Nothing is
written into the folder, so `mace run` and `mace submit` refuse the input after the build as before it. Without
the data file the build says what is missing; a run that ended is not recorded as failed. Through `mace_cli`."""
import os
import shutil
import sqlite3
import subprocess
import sys

from conftest import REPO_ROOT
from test_uxr2_v_registration import _env

MACE_CLI = REPO_ROOT / "mace_cli"
LMP = REPO_ROOT / "tests" / "data" / "lammps"
DB_FILES = ("materials.db", "structures.db", ".materials.db")


def _cli(folder, tmp_path, *args):
    return subprocess.run([sys.executable, str(MACE_CLI), *args], cwd=str(folder), env=_env(tmp_path),
                          capture_output=True, text=True, timeout=600, stdin=subprocess.DEVNULL)


def _build(folder, tmp_path):
    r = _cli(folder, tmp_path, "analyze", "--extract-properties", ".", "--db-path", "materials.db", "--register")
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    return r.stdout


def _folder(where, *extra):
    where.mkdir()
    for p in (LMP / "h8-unknown-pair").iterdir():
        shutil.copyfile(p, where / p.name)
    for name in extra:
        shutil.copyfile(LMP / "golden_inputs" / "EC-sp" / name, where / name)
    os.utime(where / "job.log", (1e9, 1e9))          # an old log: not a run still going
    return where


def _files(folder):
    return {p.name: p.read_bytes() for p in folder.iterdir() if p.is_file()}


def _rows(db):
    with sqlite3.connect(f"file:{db}?mode=ro", uri=True) as conn:
        return (conn.execute("SELECT material_id, formula, dimensionality, space_group FROM materials").fetchall(),
                conn.execute("SELECT calc_type, status, error_type FROM calculations").fetchall())


def _refusals(folder, tmp_path):
    run = _cli(folder, tmp_path, "run", "-n", "1", "job.lmp")
    sub = _cli(folder, tmp_path, "submit", "--nosubmit", "job.lmp")
    return (run.returncode, run.stdout, run.stderr), (sub.returncode, sub.stdout, sub.stderr)


def test_recorded_from_the_input_and_nothing_written(tmp_path):
    f = _folder(tmp_path / "h8", "job.data")
    before = _files(f)
    refused = _refusals(f, tmp_path)
    assert refused[0][0] == 2 and "job.mace.json" in refused[0][2], refused
    assert refused[1][0] == 2, refused
    assert _files(f) == before
    out = _build(f, tmp_path)
    # (LAMMPS's classifier reads a log through its record: without one the log gives no verdict, and the
    # stored message ends with the log's last line, the refused pair style)
    assert "LAMMPS run recorded as failed (UNKNOWN_END)" in out and "lj/charmm/coul/charmmx" in out, out[-2000:]
    assert _rows(f / "materials.db") == ([("job", "C3H4O3", "MOLECULE", None)], [("SP", "failed", "UNKNOWN_END")])
    after = _files(f)
    assert {k: v for k, v in after.items() if k in before} == before
    assert all(k.startswith(DB_FILES) for k in after if k not in before), sorted(after)
    assert _refusals(f, tmp_path) == refused


def test_without_its_data_file(tmp_path):
    f = _folder(tmp_path / "h8")
    out = _build(f, tmp_path)
    assert "Skipping: job.log: not recorded: its data file job.data is not in this folder" in out, out[-2000:]
    assert _rows(f / "materials.db") == ([], [])


def test_a_type_without_its_element(tmp_path):
    f = _folder(tmp_path / "h8", "job.data")
    data = f / "job.data"
    data.write_text(data.read_text().replace("1 12.011 # C_3", "1 12.011"))
    out = _build(f, tmp_path)
    assert ('Skipping: job.data: atom type 1 has no element in its Masses comment (write it as "1 <mass> # '
            '<element>")') in out, out[-2000:]
    assert _rows(f / "materials.db") == ([], [])


def test_a_run_with_its_record_is_read_as_before(tmp_path):
    f = _folder(tmp_path / "h8", "job.data", "job.mace.json")
    before = _files(f)
    _build(f, tmp_path)
    assert _rows(f / "materials.db") == ([("EC", "C3H4O3", "MOLECULE", None)], [("SP", "failed", "INPUT_ERROR")])
    assert {k: v for k, v in _files(f).items() if k in before} == before


def test_a_run_that_ended_is_not_recorded_as_failed(tmp_path):
    from test_codes_lammps_read import assemble
    f = assemble("h2-EC-sp", tmp_path / "h2").parent
    (f / "job.mace.json").unlink()
    os.utime(f / "job.log", (1e9, 1e9))
    out = _build(f, tmp_path)
    assert ("Skipping: job.log: not recorded: the run ended, and its results cannot be read without its run "
            "record job.mace.json") in out, out[-2000:]
    assert _rows(f / "materials.db") == ([], [])
