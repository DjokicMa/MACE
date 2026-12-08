"""`mace opt2d3 -t DOSS`: the window sentence is said once (U-348).

After the user answered "This DOS needs N points ... Use a window around E_F (-20 to +15 eV) instead? [Y/n]",
the deck writer printed the same sentence again as a warning, and then four lines of internal keys
("DOSS configuration: project_orbital_types: ..., n_atoms: ..., n_ao: ..."; `mace opt2d3` has no --verbose
flag to keep them behind). Both are gone; the questions, their defaults and the deck are unchanged: Enter
writes the deck --non-interactive writes, which still says the sentence once (no question was asked).

Every run is `mace_cli` as a subprocess on the example suite's diamond SP with its BAND run beside it (so E_F
is known and the window is written).
"""
import lzma
import os
import re
import subprocess
import sys

from helpers import REPO_ROOT

SUITE = REPO_ROOT / "examples" / "suite" / "2-dense-3d" / "diamond"
SENTENCE = "This DOS needs 39552 points for a 0.02 eV step over all bands (~791 eV, including core levels)"
ANSI = re.compile(r"\x1b\[[0-9;]*m")


def _put(src, dst):
    xz = src.with_name(src.name + ".xz")
    dst.write_bytes(lzma.decompress(xz.read_bytes()) if xz.is_file() else src.read_bytes())


def _stage(root):
    root.mkdir(parents=True)
    _put(SUITE / "SP" / "diamond_sp.out", root / "diamond_sp.out")
    (root / "diamond_sp.f9").write_text("wavefunction placeholder\n")
    for name in ("diamond_band.out", "diamond_band.BAND.DAT"):
        _put(SUITE / "BAND" / name, root / name)
    return root / "diamond_sp.out"


def _opt2d3(parent, out_dir, *args, answers=""):
    env = {k: v for k, v in os.environ.items() if k not in ("COLORTERM", "TERM", "NO_COLOR", "MACE_HOME", "PYTHONPATH")}
    env.update(MACE_NO_BANNER="1", MACE_FOLDER_SETTINGS="none")
    proc = subprocess.run([sys.executable, str(REPO_ROOT / "mace_cli"), "opt2d3", "-i", str(parent), "-t", "DOSS",
                           "-o", str(out_dir), *args], cwd=str(parent.parent), input=answers, capture_output=True,
                          text=True, env=env, timeout=180)
    decks = list(out_dir.glob("*_doss.d3"))
    return proc, ANSI.sub("", proc.stdout + proc.stderr), (decks[0].read_text() if len(decks) == 1 else None)


def test_the_window_sentence_is_said_once_after_its_question(tmp_path):
    parent = _stage(tmp_path / "run")
    proc, out, enter = _opt2d3(parent, tmp_path / "enter", answers="\n" * 40)
    assert proc.returncode == 0 and enter is not None, out
    assert "Use a window around E_F (-20 to +15 eV) instead? [Y/n]: " in out
    assert out.count(SENTENCE) == 1, out
    assert "DOSS configuration" not in out and "project_orbital_types" not in out and "n_ao:" not in out
    quiet_proc, quiet, deck = _opt2d3(parent, tmp_path / "quiet", "--non-interactive")
    assert quiet_proc.returncode == 0 and deck == enter, quiet
    assert quiet.count(SENTENCE) == 1 and "--doss-window all for every band" in quiet
    assert "DOSS configuration" not in quiet
