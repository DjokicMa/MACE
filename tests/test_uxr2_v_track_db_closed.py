"""`mace run --track` when `materials.db` cannot be opened (U-298, site 2; round 238): the inputs run.

1.1.6 and the base refused with exit status 2 and ran nothing ("mace run: --track: cannot open materials.db:
..."). Now one line says so at the start ("mace run: materials.db cannot be opened: <reason>. The inputs run;
recording is tried again when each one ends."), every input runs as without --track, and when an input ends its
run is recorded if the database opens then (the row carries the run's real start time and its output);
otherwise the input's "not recorded" lines are printed (U-298, site 1). The exit status is the run's own.
Through `mace_cli`, with the stub CRYSTAL of tests/test_uxr2_v_track_not_recorded.py; the database cannot be
opened because `materials.db` is a file that is not a database."""
import time
from datetime import datetime

import pytest

from test_uxr2_v_track_not_recorded import ADVICE, STUB, RunBox, calcs, seed_db
from test_uxr2_v_track_not_recorded import pytestmark  # noqa: F401 (the stub-only skip)

# the stub waits only in the job named by STUB_WAIT_JOB
WAIT_STUB = STUB.replace('if [ -n "$STUB_WAIT_FOR" ]; then',
                         'if [ -n "$STUB_WAIT_FOR" ] && [ "$(basename "$PWD")" = "$STUB_WAIT_JOB" ]; then')
NOT_A_DB = "materials.db is not a MACE materials database"
START = (f"mace run: materials.db cannot be opened: {NOT_A_DB}. The inputs run; recording is tried again when "
         "each one ends.")


@pytest.fixture
def cbox(tmp_path):
    b = RunBox(tmp_path)
    for name in ("Pcrystal", "Pproperties", "crystal", "properties"):
        (tmp_path / "ebroot" / "bin" / name).write_text(WAIT_STUB)
    (b.work / "materials.db").write_text("not a database\n")
    return b


def _said(err):
    """stderr's lines without the import's warning of an install without ASE, nor the line about a materials.db
    that this test wrote (mace/queue/trust.py)"""
    return [ln for ln in err.splitlines() if not ln.startswith(("Warning: ASE not available", "MACE does not continue"))]


def _wait(path, seconds=120):
    end = time.monotonic() + seconds
    while not path.exists():
        assert time.monotonic() < end, f"{path} never appeared"
        time.sleep(0.1)


def test_the_inputs_run_and_say_they_are_not_recorded(cbox):
    cbox.deck()
    rc, out, err = cbox.run("--track", "-n", "1", "--timeout", "2m", "dia.d12")
    assert rc == 1, out + err                              # the stub's failure: no refusal (1.1.6: 2)
    assert len(cbox.binary_runs()) == 1
    lines = _said(err)
    assert lines[0] == START, err
    assert f"mace run: dia.d12 is not recorded in materials.db: {NOT_A_DB}." in lines, err
    assert f"Not recorded in materials.db: dia.d12 ({NOT_A_DB}).{ADVICE}" in out.splitlines(), out
    assert "cannot open materials.db" not in err
    (cbox.work / "materials.db").unlink()                  # the database put right, the advised command records it
    cbox.build()
    assert [(m, s) for m, s, _, _ in calcs(cbox.work / "materials.db")] == [("dia", "failed")]


def test_a_database_that_opens_by_the_end_records_the_run(cbox):
    cbox.deck()
    gate = cbox.root / "gate"
    p = cbox.popen("--track", "-n", "1", "--timeout", "2m", "dia.d12", STUB_WAIT_FOR=str(gate), STUB_WAIT_JOB="dia")
    _wait(gate.with_name("gate.started"))
    fixed_at = datetime.now().isoformat()
    (cbox.work / "materials.db").unlink()
    seed_db(cbox.work / "materials.db")
    gate.touch()
    out, err = p.communicate(timeout=300)
    assert p.returncode == 1, out + err
    assert _said(err)[0] == START, err
    assert "not recorded" not in (out + err).lower(), out + err
    rows = [r for r in calcs(cbox.work / "materials.db")]
    assert len(rows) == 1, rows
    material, status, output_file, started_at = rows[0]
    assert (material, status) == ("dia", "failed")
    assert output_file and output_file.endswith("dia.out")
    assert started_at < fixed_at                            # the run's real start, not the time it was recorded


def test_two_inputs_the_database_opening_for_the_second(cbox):
    cbox.deck("a.d12")
    cbox.deck("b.d12")
    gate = cbox.root / "gate"
    p = cbox.popen("--track", "-n", "1", "--timeout", "2m", "a.d12", "b.d12", STUB_WAIT_FOR=str(gate),
                   STUB_WAIT_JOB="b")
    _wait(gate.with_name("gate.started"))
    (cbox.work / "materials.db").unlink()
    seed_db(cbox.work / "materials.db")
    gate.touch()
    out, err = p.communicate(timeout=300)
    assert p.returncode == 1, out + err
    assert len(cbox.binary_runs()) == 2
    assert [ln for ln in err.splitlines() if "is not recorded in materials.db" in ln] == \
        [f"mace run: a.d12 is not recorded in materials.db: {NOT_A_DB}."], err
    assert [ln for ln in out.splitlines() if ln.startswith("Not recorded in materials.db")] == \
        [f"Not recorded in materials.db: a.d12 ({NOT_A_DB}).{ADVICE}"], out
    assert [(m, s) for m, s, _, _ in calcs(cbox.work / "materials.db")] == [("b", "failed")]
