"""The names table (T-N1) fits the terminal it is printed on: a Why cell longer than the room after the Why
column goes on under that column, words never broken; piped, every row stays one line as before.

Through `mace_cli` as a subprocess under a pseudo-terminal of 80 and 120 columns, and piped:
- `mace workflow --spec` on OPT, SP, BAND with an OPT and an SP deck of one structure (the step pair's table);
- `mace analyze --extract-properties --register` over three structures of one name in three folders (the folder
  pass's table, printed two columns in).

Sources of the expected values (V2): the Why texts are `mace.core.names`' own constants and the step pair's
sentence as `mace workflow --spec` prints it piped; the decks are tests/data/existing_calcs/fresh_opt.d12 and
its SP form; the outputs are the example suite's (examples/suite)."""
import fcntl
import json
import lzma
import os
import pty
import shutil
import struct
import subprocess
import sys
import termios
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "tests"))
from fake_slurm import FakeSlurm  # noqa: E402

DATA = REPO / "tests" / "data" / "existing_calcs"
SUITE = REPO / "examples" / "suite"
SP_WHY = "SP: the settings of the SP step; it runs on the optimized structure"
FOLDERS = {"first_set": "2-dense-3d/diamond/OPT/diamond_opt",
           "second_set": "3-slab-2d/graphene/OPT/graphene_opt",
           "third_set": "3-slab-2d/hBN/OPT/hBN_opt"}
FOLDER_WHY = "3 files are named NiO: each gets its folder"


@pytest.fixture(autouse=True)
def _readers():
    pytest.importorskip("ase", reason="the two decks are compared as one structure with ase")
    pytest.importorskip("spglib", reason="a build compares two structures with spglib")


def _env(tmp):
    fake = FakeSlurm(tmp / "fs")
    env = dict(fake.env, HOME=str(tmp / "home"), MACE_SITE_CONFIG="none", MACE_FOLDER_SETTINGS="none",
               USER="tester", XDG_CONFIG_HOME=str(tmp / "xdg"), XDG_CACHE_HOME=str(tmp / "cache"),
               XDG_DATA_HOME=str(tmp / "data"), TERM="xterm")
    for k in ("PYTHONPATH", "MACE_HOME", "COLORTERM", "NO_COLOR"):
        env.pop(k, None)
    (tmp / "home").mkdir(parents=True, exist_ok=True)
    return env


def _run(cwd, env, cols, args):
    """``mace <args>`` under a pseudo-terminal of ``cols`` columns, or piped when ``cols`` is None."""
    argv = [sys.executable, str(REPO / "mace_cli"), "--no-banner", *args]
    if cols is None:
        p = subprocess.run(argv, cwd=str(cwd), env=dict(env, COLUMNS="80"), stdin=subprocess.DEVNULL,
                           capture_output=True, text=True, timeout=900)
        return p.stdout + p.stderr, p.returncode
    m, s = pty.openpty()
    fcntl.ioctl(s, termios.TIOCSWINSZ, struct.pack("HHHH", 40, cols, 0, 0))
    p = subprocess.Popen(argv, cwd=str(cwd), env=dict(env, COLUMNS=str(cols)), stdin=subprocess.DEVNULL,
                         stdout=s, stderr=s)
    os.close(s)
    out = b""
    while True:
        try:
            b = os.read(m, 65536)
        except OSError:
            break
        if not b:
            break
        out += b
    p.wait(timeout=900)
    os.close(m)
    return out.decode("utf-8", "replace").replace("\r", ""), p.returncode


def _table(text, indent=""):
    """The names table's lines: from ``Inputs:`` to the first line that is not indented."""
    lines, on = [], False
    for line in text.split("\n"):
        if line.startswith(indent + "Inputs:"):
            on = True
        elif on and not line.startswith(indent + "  "):
            on = False
        if on:
            lines.append(line)
    assert lines, text
    return lines


def _cell(lines, first, why_col):
    """The Why cell that starts on the row naming ``first``, with its continuation lines joined."""
    i = next(k for k, ln in enumerate(lines) if ln.lstrip().startswith(first))
    parts = [lines[i][why_col:]]
    for ln in lines[i + 1:]:
        if ln[:why_col].strip():
            break
        parts.append(ln[why_col:])
    return parts


def _spec(tmp):
    deck = (DATA / "fresh_opt.d12").read_text()
    sp = deck[:deck.index("OPTGEOM\n")] + deck[deck.index("ENDOPT\n") + 7:]
    sp = sp.replace("B3LYP-D3", "PBE0-D3").replace("SHRINK\n12 24\n", "SHRINK\n8 16\n")
    root = tmp / "decks"
    root.mkdir(parents=True)
    (root / "NiO_opt.d12").write_text(deck)
    (root / "NiO_sp.d12").write_text(sp)
    (root / "spec.json").write_text(json.dumps({"version": 1, "sequence": ["OPT", "SP", "BAND"],
                                                "inputs": {"type": "d12", "files": ["NiO_opt.d12", "NiO_sp.d12"]}}))
    return root


@pytest.mark.parametrize("cols", [80, 120, None], ids=["pty80", "pty120", "piped"])
def test_the_step_pair_table_fits_the_terminal(tmp_path, cols):
    text, rc = _run(_spec(tmp_path), _env(tmp_path), cols, ["workflow", "--spec", "spec.json"])
    lines = _table(text)
    why_col = lines[1].index("Why")
    sp = _cell(lines, "NiO_sp.d12", why_col)
    if cols == 80:
        assert all(len(ln) <= 80 for ln in lines), [len(ln) for ln in lines]
        assert len(sp) == 2 and " ".join(p.strip() for p in sp) == SP_WHY, sp
    else:
        assert sp == [SP_WHY], sp


def _tree(tmp):
    tree = tmp / "proj"
    for folder, src in FOLDERS.items():
        (tree / folder).mkdir(parents=True)
        (tree / folder / "NiO_opt.out").write_bytes(lzma.decompress((SUITE / f"{src}.out.xz").read_bytes()))
        shutil.copyfile(SUITE / f"{src}.d12", tree / folder / "NiO_opt.d12")
    return tree


@pytest.mark.parametrize("cols", [80, None], ids=["pty80", "piped"])
def test_the_folder_pass_table_fits_the_terminal_with_its_indent(tmp_path, cols):
    tree = _tree(tmp_path)
    text, rc = _run(tmp_path, _env(tmp_path), cols, ["analyze", "--extract-properties", str(tree), "--register",
                                                     "--db-path", str(tmp_path / "materials.db")])
    assert rc == 0, text
    lines = _table(text, indent="  ")
    why_col = lines[1].index("Why")
    cells = [_cell(lines, f"proj/{f}/NiO_opt.out", why_col) for f in FOLDERS]
    if cols == 80:
        assert all(len(ln) <= 80 for ln in lines), [len(ln) for ln in lines]
        assert all(len(c) > 1 and " ".join(p.strip() for p in c) == FOLDER_WHY for c in cells), cells
    else:
        assert cells == [[FOLDER_WHY]] * 3, cells
