"""CRYSTAL's question flows end piped answers that run out, or are wrong three times in a row, with one line
(U-311, U-316).

Before: "Stdin ran out before the setup questions were answered; no deck was written." after an empty line,
a hint with `--options_file` naming a file whether or not it exists, "Error: 3 answers in a row to '<question>'
were not ..., and stdin is not a terminal. ...", and in `mace opt2d3` "The input ended before every question was
answered (end of input); no D3 file was written.". Now, on stderr with no empty line first, the sentence of
`mace.utils.piped_answers` with the command's name: `mace convert: the input ended at "<question>" before every
question was answered; nothing was written.` (or `; written before that: <name>[ and N more].`) and
`mace convert: 3 answers in a row to "<question>" were not yes or no: the piped answers are out of step with the
questions; nothing was written.` The hint names the options file only when it exists. `menu_nav` keeps its own
copy of the rule and needs no mace package.

Every run is `mace_cli` as a subprocess on the example suite's diamond files, except the one that imports
`menu_nav` alone.
"""
import lzma
import os
import shutil
import subprocess
import sys

import pytest

from helpers import REPO_ROOT

#: the exit status of such a stop: 2, a usage error (S-20f)
STATUS = 2
SUITE = REPO_ROOT / "examples" / "suite" / "2-dense-3d" / "diamond"
FIRST = "Do you want to use these default settings? [Y/n]"


def _env():
    env = {k: v for k, v in os.environ.items() if k not in ("COLORTERM", "TERM", "NO_COLOR", "MACE_HOME", "PYTHONPATH")}
    env.update(MACE_NO_BANNER="1", MACE_FOLDER_SETTINGS="none")
    return env


def _mace(work, *args, stdin=""):
    return subprocess.run([sys.executable, str(REPO_ROOT / "mace_cli"), *args], cwd=str(work), input=stdin,
                          capture_output=True, text=True, env=_env(), timeout=300)


def _one_line(proc):
    lines = [ln for ln in proc.stderr.splitlines() if ln.strip()]
    assert len(lines) == 1 and not proc.stderr.startswith("\n"), proc.stderr
    assert "Traceback" not in proc.stdout + proc.stderr
    return lines[0]


def _cif(tmp_path, name="cif"):
    pytest.importorskip("ase", reason="mace convert reads the CIF with ase")
    work = tmp_path / name
    work.mkdir()
    shutil.copy(SUITE / "OPT" / "diamond_opt.cif", work / "diamond_opt.cif")
    return work


def test_convert_input_that_ends_says_where_in_one_line(tmp_path):
    work = _cif(tmp_path)
    proc = _mace(work, "convert", stdin="")
    assert proc.returncode == STATUS
    assert _one_line(proc) == (f'mace convert: the input ended at "{FIRST}" before every question was answered; '
                               "nothing was written.")
    assert "--batch" not in proc.stdout and "options_file" not in proc.stdout
    assert sorted(p.name for p in work.iterdir()) == ["diamond_opt.cif"]


def test_convert_names_its_options_file_only_when_it_exists(tmp_path):
    work = _cif(tmp_path)
    (work / "cif2d12_options.json").write_text("{}")
    proc = _mace(work, "convert", stdin="")
    assert proc.returncode == STATUS
    assert ("To convert with the options saved in cif2d12_options.json, add --batch "
            "(mace convert --batch --options-file cif2d12_options.json).") in proc.stdout
    assert _one_line(proc).startswith('mace convert: the input ended at "')


def test_three_wrong_answers_stop_in_one_line(tmp_path):
    work = _cif(tmp_path)
    proc = _mace(work, "convert", stdin="x\nx\nx\n")
    assert proc.returncode == STATUS
    assert _one_line(proc) == (f'mace convert: 3 answers in a row to "{FIRST}" were not yes or no: the piped '
                               "answers are out of step with the questions; nothing was written.")


def test_opt2d12_and_opt2d3_name_themselves(tmp_path):
    work = tmp_path / "o12"
    work.mkdir()
    with lzma.open(SUITE / "OPT" / "diamond_opt.out.xz") as fh:
        (work / "diamond_opt.out").write_bytes(fh.read())
    shutil.copy(SUITE / "OPT" / "diamond_opt.d12", work / "diamond_opt.d12")
    proc = _mace(work, "opt2d12", "--out-file", "diamond_opt.out", stdin="")
    assert proc.returncode == STATUS
    line = _one_line(proc)
    assert line.startswith('mace opt2d12: the input ended at "') and line.endswith(
        '" before every question was answered; nothing was written.'), line
    assert "Stdin ran out" not in proc.stdout + proc.stderr
    work = tmp_path / "o3"
    work.mkdir()
    with lzma.open(SUITE / "SP" / "diamond_sp.out.xz") as fh:
        (work / "diamond_sp.out").write_bytes(fh.read())
    (work / "diamond_sp.f9").write_text("wavefunction placeholder\n")
    proc = _mace(work, "opt2d3", stdin="")
    assert proc.returncode == STATUS
    assert _one_line(proc) == ('mace opt2d3: the input ended at "Select type (1-10):" before every question was '
                               "answered; nothing was written.")
    proc = _mace(work, "opt2d3", "-t", "BAND", stdin="")
    assert proc.returncode == STATUS
    assert _one_line(proc) == ('mace opt2d3: the input ended at "Select method (1-4) [1]:" before every question '
                               "was answered; nothing was written.")


def test_at_a_terminal_the_line_starts_on_a_line_of_its_own(monkeypatch):
    """The question asked last has no newline after it; at a terminal the stop's line starts below it (a pipe
    gets nothing more on stdout)."""
    import io
    import pytest
    from mace.codes.crystal.d12 import menu_nav

    class Terminal(io.StringIO):
        def isatty(self):
            return True

    screen = Terminal()
    monkeypatch.setattr(sys, "stdout", screen)
    monkeypatch.setattr(menu_nav, "WROTE", [])
    with pytest.raises(SystemExit):
        menu_nav.input_ended("Q? ")
    assert screen.getvalue() == "\n"
    monkeypatch.setattr(sys, "stdout", io.StringIO())
    with pytest.raises(SystemExit):
        menu_nav.input_ended("Q? ")
    assert sys.stdout.getvalue() == ""


MENU_NAV_ALONE = r"""
import sys
sys.path.insert(0, sys.argv[1])
import menu_nav
assert "mace" not in sys.modules
menu_nav.note_written("out/a.d12")
menu_nav.note_written("out/b.d12")
menu_nav.input_ended("Q? ")
"""


def test_menu_nav_needs_no_mace_and_names_what_was_written(tmp_path):
    d12 = REPO_ROOT / "mace" / "codes" / "crystal" / "d12"
    proc = subprocess.run([sys.executable, "-c", MENU_NAV_ALONE, str(d12)], cwd=str(tmp_path), capture_output=True,
                          text=True, env=_env(), timeout=60)
    assert proc.returncode == STATUS, proc.stderr
    assert _one_line(proc) == ('mace: the input ended at "Q?" before every question was answered; written before '
                               "that: a.d12 and 1 more.")
