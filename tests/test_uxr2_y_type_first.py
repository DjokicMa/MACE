"""`mace opt2d12` asks the calculation type before "Use these exact settings" (U-345; S-42).

Without --calc-type, answering y to "Use these exact settings for the new calculation? [y/N]" wrote another deck of
the parent's type without asking for one. The type question now comes first (OPT stays its default for an OPT
parent), so a piped "y" alone meets the type question, and "<type>, y" writes that type with the parent's
settings. With --calc-type nothing is added or moved: the workflow engine's own answers ("n" and Enter) write
the deck they wrote before.

Every run is `mace_cli` as a subprocess on the example suite's diamond OPT output.
"""
import lzma
import os
import shutil
import subprocess
import sys

from helpers import REPO_ROOT

PARENT = REPO_ROOT / "examples" / "suite" / "2-dense-3d" / "diamond" / "OPT"
TYPE_QUESTION = "Select calculation type (default: 2): "
EXACT = "Use these exact settings for the new calculation? [y/N] "


def _opt2d12(tmp_path, stdin, *args):
    work = tmp_path / "work"
    work.mkdir()
    with lzma.open(PARENT / "diamond_opt.out.xz") as fh:
        (work / "diamond_opt.out").write_bytes(fh.read())
    shutil.copy(PARENT / "diamond_opt.d12", work / "diamond_opt.d12")
    env = {k: v for k, v in os.environ.items() if k not in ("COLORTERM", "TERM", "NO_COLOR", "MACE_HOME", "PYTHONPATH")}
    env.update(MACE_NO_BANNER="1", MACE_FOLDER_SETTINGS="none")
    proc = subprocess.run([sys.executable, str(REPO_ROOT / "mace_cli"), "opt2d12", "--out-file", "diamond_opt.out",
                           *args], cwd=str(work), input=stdin, capture_output=True, text=True, env=env, timeout=300)
    decks = [p for p in work.glob("*.d12") if p.name != "diamond_opt.d12"]
    return proc, proc.stdout + proc.stderr, decks


def test_the_type_is_asked_before_the_exact_settings(tmp_path):
    proc, out, decks = _opt2d12(tmp_path, "1\ny\n" + "\n" * 40)
    assert proc.returncode == 0 and len(decks) == 1, out[-3000:]
    assert out.index(TYPE_QUESTION) < out.index(EXACT), out[-3000:]
    assert out.count(TYPE_QUESTION) == 1
    assert "_sp_" in decks[0].name.lower() and "OPTGEOM" not in decks[0].read_text()


def test_a_piped_y_alone_is_read_as_1_1_6_read_it(tmp_path):
    # UXR2-Q1 Rule A: a piped y (or n) at the type question is read as 1.1.6 read its first question
    proc, out, decks = _opt2d12(tmp_path, "y\n")
    assert proc.returncode == 0 and len(decks) == 1, out[-3000:]
    assert TYPE_QUESTION in out and EXACT not in out
    assert 'Note: "y" is read as MACE 1.1.6 read its first question' in out
    assert "_opt_" in decks[0].name


def test_with_calc_type_nothing_is_asked_first(tmp_path):
    proc, out, decks = _opt2d12(tmp_path, "n\n" + "\n" * 39, "--calc-type", "SP")
    assert proc.returncode == 0 and len(decks) == 1, out[-3000:]
    assert "Select calculation type" not in out and EXACT in out
