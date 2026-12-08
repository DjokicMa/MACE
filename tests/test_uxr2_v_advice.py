"""The advice after an untracked run that did not complete (U-299).

`mace run --no-track` tells the user to build the folder only when a folder build would record the run
now: its output exists and the build's own classification (`db_build.classify`, read without creating a
database) does not skip it. Otherwise it says "Not recorded in materials.db. Run it with --track to record
it." The advice line creates no `materials.db`; the advised command then records the run. Through `mace_cli`
with the stub CRYSTAL of tests/test_uxr2_v_track_not_recorded.py."""
from test_mace_run_record_line import LINE
from test_uxr2_v_track_not_recorded import RunBox, calcs, pytestmark  # noqa: F401 (the stub-only skip)

import pytest

OTHER = "      Not recorded in materials.db. Run it with --track to record it."


@pytest.fixture
def rbox(tmp_path):
    return RunBox(tmp_path)


def test_a_failed_run_a_build_records_gets_the_advice(rbox):
    rbox.deck()
    rc, out, err = rbox.run("--no-track", "-n", "1", "--timeout", "2m", "dia.d12")
    assert rc == 1, out + err
    assert LINE in out.splitlines(), out
    assert OTHER not in out.splitlines()
    assert not (rbox.work / "materials.db").exists()           # the advice line made no database
    rbox.build()
    assert [(m, s) for m, s, _, _ in calcs(rbox.work / "materials.db")] == [("dia", "failed")]


def test_a_run_that_wrote_no_output_gets_the_other_sentence(rbox, tmp_path):
    rbox.deck()
    empty = tmp_path / "empty.out"
    empty.write_text("")
    rc, out, err = rbox.run("--no-track", "-n", "1", "--timeout", "2m", "dia.d12", STUB_OUT=str(empty))
    assert rc == 1, out + err
    assert OTHER in out.splitlines(), out
    assert LINE not in out.splitlines()
    assert not (rbox.work / "materials.db").exists()
