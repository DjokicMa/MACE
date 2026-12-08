"""`mace run`'s plan line and per-input line count with real plurals and say "input" for every code (U-413).

The plan line: "mace run: 1 input, 1 rank, timeout <T> each, in this order:" ("2 inputs, 2 ranks"); the line of
each input: "[1/1] <input> (<type>, 1 rank)". Only the words change: the timeout and "in this order:" stay.
Through `mace_cli` with the stub CRYSTAL of tests/test_uxr2_v_track_not_recorded.py and the stub lmp of
tests/test_local_run_lammps.py."""
import re

import pytest

from test_local_run_lammps import box, lbox  # noqa: F401 (fixtures)
from test_uxr2_v_track_not_recorded import RunBox, pytestmark  # noqa: F401 (the stub-only skip)


@pytest.fixture
def rbox(tmp_path):
    return RunBox(tmp_path)


def test_the_plan_line_counts_inputs_and_ranks(rbox):
    rbox.deck("a.d12")
    rc, out, err = rbox.run("--dry-run", "-n", "1", "--timeout", "2m", "a.d12")
    assert rc == 0, out + err
    assert "mace run: 1 input, 1 rank, timeout 2m00s each, in this order:" in out.splitlines(), out
    rbox.deck("b.d12")
    rc, out, err = rbox.run("--dry-run", "-n", "2", "--timeout", "2m", "a.d12", "b.d12")
    assert rc == 0, out + err
    assert "mace run: 2 inputs, 2 ranks, timeout 2m00s each, in this order:" in out.splitlines(), out
    assert "deck(s)" not in out


def test_the_input_line_of_a_crystal_deck(rbox):
    rbox.deck()
    rc, out, err = rbox.run("-n", "1", "--timeout", "2m", "dia.d12")
    assert "[1/1] dia.d12 (SP, 1 rank)" in out.splitlines(), out
    assert not re.search(r"\b1 ranks\b", out)


def test_the_input_line_of_a_lammps_input(lbox):
    lbox.mace_written()
    r = lbox.run("job.lmp", "--timeout", "10m", "-n", "1")
    assert r.returncode == 0, r.text
    assert "[1/1] job.lmp (SP, 1 rank)" in r.stdout.splitlines(), r.stdout
