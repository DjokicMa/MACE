"""An output with several job logs of its own takes the job id of the log whose job wrote it: the log whose
completion callback is the first at or after the end the output prints. Only when no log says so does the file
name rule decide (the highest job id, or the newest log when an array task's log is among them), because job ids
of two clusters or submit trees are not ordered.

Through `mace analyze --extract-properties --register` as a subprocess; the stored ``slurm_job_id`` is read back
with sqlite. Sources of the expected values (V2): the real outputs and logs of the corpus (test/), read by eye:
test/OPT/1LiFSI-3EMS-conf1_..._optimized.out prints "TERMINATION  DATE 03 12 2025 TIME 18:39:21.7"; its log
-65094136.o prints "=== Queue Manager Callback (completion) - 2025-12-03 18:39:25.647628 ===" and -65093223.o
"... 2025-12-03 18:28:08.842084 ===", before the output's "STARTING  DATE 03 12 2025 TIME 18:35:21.7"."""
import shutil
import sqlite3
from pathlib import Path

import pytest

from test_value_parity_routes import cli

REPO = Path(__file__).resolve().parent.parent
OPT = REPO / "test" / "OPT"
STEM = "1LiFSI-3EMS-conf1_MOLECULE_OPT_symm_HSESOL3C_SOLDEF2MSVP_opt_HSESOL3C_optimized"


@pytest.fixture(autouse=True)
def _corpus():
    if not (OPT / f"{STEM}.out").is_file():
        pytest.skip("[needs the corpus] test/OPT is not here")
    pytest.importorskip("ase", reason="the build reads a deck's structure with ase")


def _stored(tmp_path, logs):
    run = tmp_path / "run"
    run.mkdir()
    for ext in (".out", ".d12"):
        shutil.copyfile(OPT / f"{STEM}{ext}", run / f"{STEM}{ext}")
    for src, name in logs.items():
        shutil.copyfile(OPT / f"{STEM}-{src}.o", run / f"{STEM}-{name}.o")
    db = tmp_path / "materials.db"
    cli(tmp_path, "analyze", "--extract-properties", run, "--register", "--db-path", db)
    with sqlite3.connect(str(db)) as conn:
        return [r[0] for r in conn.execute("SELECT slurm_job_id FROM calculations")]


def test_the_log_whose_job_wrote_the_output_names_its_job(tmp_path):
    assert _stored(tmp_path, {"65094136": "65094136", "65093223": "65093223"}) == ["65094136"]


def test_a_higher_id_of_an_earlier_job_does_not_win(tmp_path):
    # the earlier job's log under an id higher than the job that wrote the output (another submit tree's)
    assert _stored(tmp_path, {"65094136": "65094136", "65093223": "99999999"}) == ["65094136"]
