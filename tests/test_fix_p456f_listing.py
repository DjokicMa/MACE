"""LIV-SPEC §D D5 (FIX-P456f part f1): the Explorer's listing (GuiState.list_files) holds a LAMMPS data file beside
its input, the name LAMMPS's reader reads (``mace/codes/lammps/read.py``: ``inp.with_suffix(".data")``); a ``.data``
with no ``.lmp`` of its stem stays hidden, and every name listed before keeps its kind
(``tests/test_filekind_codes.py::test_kinds_by_name``). The run is the recorded LAMMPS run
``tests/data/lammps/h2-ph3-85`` (job.lmp reads ``read_data job.data``, its own line)."""
import shutil
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data" / "lammps" / "h2-ph3-85"


def _listing(root):
    from mace.gui import server
    return {f["path"]: f["kind"] for f in server.GuiState(root, "t").list_files()["files"]}


def test_the_recorded_run_reads_its_data_file_by_that_name():
    text = (DATA / "job.lmp").read_text(encoding="utf-8")
    assert any(line.split()[:2] == ["read_data", "job.data"] for line in text.splitlines()), text[:400]


def test_a_data_file_beside_its_input_is_listed(tmp_path):
    run = tmp_path / "run"
    shutil.copytree(DATA, run)
    (tmp_path / "lone.data").write_text("not a LAMMPS input's data\n")
    (run / "other.data").write_text("a data file of another stem\n")
    # a CRYSTAL folder: a .data that is no LAMMPS input's, beside a deck and CRYSTAL's own data files
    cry = tmp_path / "crystal"
    cry.mkdir()
    for n in ("job.d12", "job.data", "FREQINFO.DAT", "job.out"):
        (cry / n).write_text("x\n")
    # written by hand: the run's five files with their kinds (the folder's own names), the data file beside job.lmp
    # included; lone.data, run/other.data and crystal/job.data not listed; the CRYSTAL kinds as before
    assert _listing(tmp_path) == {
        "crystal/FREQINFO.DAT": "crystaldata", "crystal/job.d12": "d12", "crystal/job.out": "out",
        "run/job.data": "data", "run/job.lmp": "lmp", "run/job.log": "log", "run/job.mace.json": "json",
        "run/job_final.lammpstrj": "trj"}


def test_the_kind_by_name_is_unchanged():
    from mace.gui import filekind
    assert filekind.kind_by_name("job.data") == ""
