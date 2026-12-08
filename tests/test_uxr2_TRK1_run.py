"""`mace run` records by default (UXR2-TRK1; round 227 item 1, round 238 item 3): one code path for the default
and a typed --track, --no-track records nothing, a workflow's folder runs unrecorded with one line (a typed
--track there is refused as before), and a phonopy displacement set is not recorded (round 253).

Through `mace_cli` with v's stub CRYSTAL (tests/test_uxr2_v_track_not_recorded.py): its run fails with a real
CRYSTAL output (box_not_neutral_serial.out). v's three cases of a database that cannot be opened
(tests/test_uxr2_v_track_db_closed.py) pass for a plain `mace run` too: the same lines, the same rows."""
import json
import sqlite3

import pytest

import test_uxr2_v_track_db_closed as v
from test_uxr2_v_track_db_closed import cbox  # noqa: F401 (a fixture)
from test_uxr2_v_track_not_recorded import RunBox, calcs
from test_uxr2_v_track_not_recorded import pytestmark  # noqa: F401 (the stub-only skip)

IN_WORKFLOW = ("Not recorded: this folder belongs to a workflow, whose steps are recorded in the workflow's own "
               "database.")
PHONOPY_SET = "Not recorded: a phonopy displacement set; its results are recorded by mace analyze phonopy."
NOT_RECORDED = ("Not recorded in materials.db. Record it: Update from Folder… "
                "(mace analyze --extract-properties . --register).")


@pytest.fixture
def box(tmp_path):
    return RunBox(tmp_path)


@pytest.fixture
def plain(cbox, monkeypatch):  # noqa: F811
    """v's box, its "--track" left out of every command: a plain `mace run`"""
    run, popen = cbox.run, cbox.popen
    monkeypatch.setattr(cbox, "run", lambda *a, **e: run(*[x for x in a if x != "--track"], **e))
    monkeypatch.setattr(cbox, "popen", lambda *a, **e: popen(*[x for x in a if x != "--track"], **e))
    return cbox


def _rows(db):
    with sqlite3.connect(db) as c:
        c.row_factory = sqlite3.Row
        return [dict(r) for r in c.execute("SELECT * FROM calculations")]


def test_a_plain_run_that_fails_is_recorded_with_its_class(box):
    box.deck()
    rc, out, err = box.run("-n", "1", "--timeout", "2m", "dia.d12")
    assert rc == 1, out + err
    (row,) = _rows(box.work / "materials.db")
    assert row["status"] == "failed" and row["error_type"], row
    assert json.loads(row["settings_json"])["run_mode"] == "local"
    assert "Not recorded" not in out + err


def test_a_typed_track_is_the_same_route(box):
    box.deck()
    rc, out, err = box.run("--track", "-n", "1", "--timeout", "2m", "dia.d12")
    assert rc == 1, out + err
    assert [(m, s) for m, s, _, _ in calcs(box.work / "materials.db")] == [("dia", "failed")]


def test_no_track_records_nothing_and_says_how_to_record_it(box):
    box.deck()
    rc, out, err = box.run("--no-track", "-n", "1", "--timeout", "2m", "dia.d12")
    assert rc == 1, out + err
    assert not (box.work / "materials.db").exists()
    assert f"      {NOT_RECORDED}" in out.splitlines(), out


def test_in_a_workflow_folder_a_plain_run_runs_unrecorded(box):
    (box.work / "workflow_configs").mkdir()
    box.deck()
    rc, out, err = box.run("-n", "1", "--timeout", "2m", "dia.d12")
    assert rc == 1, out + err                       # it ran (the stub's failure), not refused
    assert len(box.binary_runs()) == 1
    assert (out + err).count(IN_WORKFLOW) == 1, out + err
    assert not (box.work / "materials.db").exists()
    rc, out, err = box.run("--track", "-n", "1", "--timeout", "2m", "dia.d12")
    assert rc == 2 and "--track inside a workflow tree" in err, out + err
    assert len(box.binary_runs()) == 1


def test_a_phonopy_displacement_set_is_not_recorded(box):
    box.deck("disp-001.d12")
    box.deck("disp-002.d12")
    (box.work / "phonopy_disp.yaml").write_text("phonopy:\n")
    (box.work / "mace_phonopy.json").write_text("{}\n")
    rc, out, err = box.run("-n", "1", "--timeout", "2m", "disp-001.d12", "disp-002.d12")
    assert rc == 1, out + err
    assert len(box.binary_runs()) == 2
    assert (out + err).count(PHONOPY_SET) == 1, out + err
    db = box.work / "materials.db"
    assert not db.exists() or _rows(db) == []


def test_v_the_inputs_run_and_say_they_are_not_recorded_plain(plain):
    v.test_the_inputs_run_and_say_they_are_not_recorded(plain)


def test_v_a_database_that_opens_by_the_end_records_the_run_plain(plain):
    v.test_a_database_that_opens_by_the_end_records_the_run(plain)


def test_v_two_inputs_the_database_opening_for_the_second_plain(plain):
    v.test_two_inputs_the_database_opening_for_the_second(plain)
