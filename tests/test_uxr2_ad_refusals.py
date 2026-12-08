"""U-251, U-352: a missing input of the small commands (UXR2-ad rows 1 and 2; S-20d).

Each command names the file as it was typed in one line on stderr, ``mace <command>: <path>: no such file``
(``no such folder`` for ``mace completion -d``), with no traceback, and ends with exit status 2. ``mace
defects`` without an action prints its help with no reST marks and ends with 2 (0 in 1.1.6). The statuses
that change are the rows of S20-TABLE for package ad: ``mace tau strain`` and ``fit``, ``mace animate``,
``mace defects build`` (1, a traceback, in 1.1.6), ``mace completion -d`` and ``mace slice`` (1); the
others were 2 already and change their text only.

Every case runs ``mace_cli`` as a subprocess in an empty folder.
"""
import subprocess
import sys

import pytest

from helpers import MACE_CLI, mace_env


def _mace(tmp_path, *args):
    work = tmp_path / "work"
    work.mkdir(exist_ok=True)
    return subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", *args], cwd=str(work),
                          env=mace_env(tmp_path, MACE_SITE_CONFIG="none", USER="tester", COLUMNS="80"),
                          stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=600)


# (argv, the one line on stderr); the status is 2 in every case
MISSING = [
    (("preflight", "nosuch.d12"), "mace preflight: nosuch.d12: no such file"),
    (("supercell", "nosuch.cif"), "mace supercell: nosuch.cif: no such file"),
    (("transform", "nosuch.cif", "--atoms", "1", "--translate", "0", "0", "0.5"),
     "mace transform: nosuch.cif: no such file"),
    (("tau", "strain", "nosuch.d12", "--axis", "x"), "mace tau: nosuch.d12: no such file"),
    (("tau", "fit", "nosuch.out", "--carrier", "electron"), "mace tau: nosuch.out: no such file"),
    (("completion", "-d", "nosuchdir"), "mace completion: nosuchdir: no such folder"),
    (("animate", "nosuch.out", "--list-modes"), "mace animate: nosuch.out: no such file"),
    (("slice", "nosuch.cube"), "mace slice: nosuch.cube: no such file"),
    (("defects", "build", "nosuch.d12", "--vacancy", "O", "--supercell", "2x2x2"),
     "mace defects: nosuch.d12: no such file"),
]


@pytest.mark.parametrize("argv, line", MISSING, ids=["-".join(a[:2]) for a, _ in MISSING])
def test_a_missing_input_is_one_line_and_status_2(tmp_path, argv, line):
    p = _mace(tmp_path, *argv)
    # the last line: without ASE, the database package says so first ("Warning: ASE not available. ...")
    assert p.stderr.strip().splitlines()[-1] == line, p.stderr
    assert "Traceback" not in p.stderr
    assert p.stdout.strip() == "", p.stdout
    assert p.returncode == 2


def test_animate_without_list_modes_keeps_its_status(tmp_path):
    # not a row of S20-TABLE: a file the database still holds frames of is drawn from there, so a missing
    # name is the drawing's failure (1), as in 1.1.6
    p = _mace(tmp_path, "animate", "nosuch.out")
    assert p.stderr.strip() == "mace animate: nosuch.out: no such file", p.stderr
    assert p.returncode == 1


def test_a_missing_file_in_a_folder_keeps_its_relative_path(tmp_path):
    (tmp_path / "work" / "sub").mkdir(parents=True)
    p = _mace(tmp_path, "tau", "fit", "sub/a.out", "--carrier", "electron")
    assert p.stderr.strip() == "mace tau: sub/a.out: no such file", p.stderr
    assert p.returncode == 2


def test_defects_alone_prints_its_help_and_status_2(tmp_path):
    p = _mace(tmp_path, "defects")
    assert p.returncode == 2
    text = p.stdout + p.stderr
    assert "``" not in text, text
    assert "Usage: mace defects" in text
    for action in ("build", "potc", "analyze"):
        assert action in text
    assert p.stderr.strip().splitlines()[-1] == "mace defects: give an action: build, potc or analyze", p.stderr
