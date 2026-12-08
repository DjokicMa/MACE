"""A tracked run that did not complete keeps its partial output on its row (U-301).

`mace run --track`'s `Tracker.finish` stores `output_file` whenever the run wrote its output: a Quantum ESPRESSO
run that failed (the stub pw.x printing tests/data/qe F13a, an SCF that did not converge) and a CRYSTAL run
stopped at its timeout after writing part of its output. The path is the one the route stores for a run that
ended normally (the input's folder, as `mace run` names it)."""
import sqlite3

from test_local_run_qe import F13A, box  # noqa: F401 (box: fixture)
from test_uxr2_v_track_not_recorded import RunBox, pytestmark  # noqa: F401 (the stub-only skip)

import pytest

# a CRYSTAL binary that writes the start of its output, then runs on past the timeout
SLOW = r"""#!/bin/bash
echo "$(basename "$0") in $PWD" >> "$STUB_LOG"
cat > /dev/null
echo " EEEEEEEEEE STARTING  DATE 26 11 2026"
echo " CRYSTAL23 stub: started, then stopped by the timeout"
sleep 60
"""


def _row(db):
    with sqlite3.connect(f"file:{db}?mode=ro", uri=True) as conn:
        return conn.execute("SELECT status, error_type, output_file FROM calculations").fetchall()


def test_a_failed_qe_run_keeps_its_output(box):
    box.handwritten()
    r = box.run("job.pwi", "--timeout", "10m", "-n", "2", "--track", STUB_PWO=str(F13A))
    assert r.returncode == 1, r.text
    ((status, error_type, output_file),) = _row(box.work / "materials.db")
    assert status == "failed", error_type
    assert output_file == str(box.work / "job.pwo"), output_file
    assert (box.work / "job.pwo").is_file()


@pytest.fixture
def slowbox(tmp_path):
    b = RunBox(tmp_path)
    for name in ("Pcrystal", "Pproperties", "crystal", "properties"):
        (tmp_path / "ebroot" / "bin" / name).write_text(SLOW)
    return b


def test_a_crystal_run_stopped_at_its_timeout_keeps_its_output(slowbox):
    slowbox.deck()
    rc, out, err = slowbox.run("--track", "-n", "1", "--timeout", "5s", "dia.d12")
    assert rc == 124, out + err
    ((status, error_type, output_file),) = _row(slowbox.work / "materials.db")
    assert (status, error_type) == ("failed", "local_timeout")
    assert output_file == str(slowbox.work / "dia.out"), output_file
