"""The end of piped answers: one line that names the command.

A run whose piped answers ran out printed an empty line, then "Error: the
input ended at '...' before every question was answered, so the run stops
here." with no command name; answers out of step ended with "Error: 3 answers
in a row to '...' were not ..., and stdin is not a terminal. ...". Both now
print one line on stderr, "mace <command>: ...", that says what was written.
"""
import os
import shutil
import subprocess
import sys

import pytest

from conftest import REPO_ROOT

MACE_CLI = REPO_ROOT / "mace_cli"
CIF = REPO_ROOT / "tests" / "data" / "1_dia_opt_BULK_OPTGEOM_symm.cif"
STATUS = 2


def _env():
    return {k: v for k, v in os.environ.items()
            if k not in ("COLORTERM", "TERM", "NO_COLOR", "MACE_HOME")}


def _one_line(stderr, start):
    lines = [ln for ln in stderr.splitlines() if ln.strip()]
    hits = [ln for ln in lines if ln.startswith(start)]
    assert len(hits) == 1, stderr[-3000:]
    assert "Traceback" not in stderr and not stderr.startswith("\n"), stderr[-3000:]
    return hits[0]


def test_qe_convert_end_of_input_names_the_command(tmp_path):
    pytest.importorskip("ase")  # the route reads the CIF with ase
    shutil.copy(CIF, tmp_path / CIF.name)
    r = subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", "convert", "--code", "qe",
                        CIF.name], cwd=tmp_path, input="", capture_output=True, text=True,
                       timeout=240, env=_env())
    line = _one_line(r.stderr, "mace convert:")
    assert line.startswith('mace convert: the input ended at "Select QE dimensionality'), line
    assert line.endswith("before every question was answered; nothing was written."), line
    assert r.stderr.count("the input ended at") == 1, r.stderr
    assert r.returncode == STATUS, r.stderr[-3000:]


def _module(code):
    return subprocess.run([sys.executable, "-c", code], cwd=REPO_ROOT, input="",
                          capture_output=True, text=True, timeout=60, env=_env())


def test_without_mace_cli_the_line_starts_with_mace():
    r = _module("from mace.utils import piped_answers as p; p.read_answer('Q? ')")
    assert r.stderr == ('mace: the input ended at "Q?" before every question was answered; '
                        "nothing was written.\n"), r.stderr
    assert r.returncode == STATUS


def test_the_line_names_what_was_written():
    r = _module("from mace.utils import piped_answers as p; p.set_command('mace convert'); "
                "p.note_written('a.pwi'); p.read_answer('Q? ')")
    assert r.stderr.strip().endswith("; written before that: a.pwi."), r.stderr
    r = _module("from mace.utils import piped_answers as p; p.note_written('a.pwi'); "
                "p.note_written('b.pwi'); p.note_written('c.pwi'); p.read_answer('Q? ')")
    assert r.stderr.strip().endswith("; written before that: a.pwi and 2 more."), r.stderr
    assert r.returncode == STATUS


def test_three_wrong_answers_stop_with_one_line(tmp_path):
    shutil.copy(CIF, tmp_path / CIF.name)
    r = subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", "workflow", "--interactive"],
                       cwd=tmp_path, input="x\ny\nz\n" + "\n" * 5, capture_output=True,
                       text=True, timeout=180, env=_env())
    line = _one_line(r.stderr, "mace workflow:")
    assert line == ('mace workflow: 3 answers in a row to "Select input type" were not one of '
                    "1, 2, 3: the piped answers are out of step with the questions; nothing was "
                    "written."), line
    assert r.returncode == STATUS, r.stderr[-3000:]


def test_in_process_the_stop_carries_its_line_and_status(monkeypatch, capsys):
    from mace.utils import piped_answers as p
    monkeypatch.setattr(p, "COMMAND", "mace plotting")
    monkeypatch.setattr(p, "WROTE", [])
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False, raising=False)
    with pytest.raises(SystemExit) as e:
        p.stop_if_out_of_step(3, "Pick ", "one of 1, 2")
    assert e.value.code == STATUS
    assert str(e.value) == capsys.readouterr().err.strip()
    assert str(e.value).startswith('mace plotting: 3 answers in a row to "Pick" were not one of 1, 2:')
