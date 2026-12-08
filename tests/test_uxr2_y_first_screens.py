"""The first screens of `mace convert`, `mace opt2d12` and `mace opt2d3` are shorter (U-341, U-343, U-346; Upgrading
sentence S-26: the questions and their order are unchanged).

`mace convert` (U-341): the defaults screen no longer prints a 47-line example deck of another material (NaCl);
"Found 1 CIF file to process" (it said "1 CIF files"); the "Equivalence mapping" lines of the symmetry step are gone
(`mace convert` has no --verbose flag to keep them behind). The deck is the one --batch writes from the options the
same run saved.

`mace opt2d12` (U-343): one line "Parent: <file> (settings kept: <method>, <basis>)" in place of the script history,
the "Preserving <key> from D12 file" lines and the doubled heading; no status mark alone on a line.

`mace opt2d3` (U-346): the type menu says "Found 1 output file" once (it said "Found 1 output file(s) ..." and then
"Found 1 output files"), its rows carry no status mark, and its question still has no default.

Every run is `mace_cli` as a subprocess on the example suite's files.
"""
import lzma
import re
import shutil

import pytest

from helpers import REPO_ROOT, mace_env, run_mace

pytest.importorskip("ase")
pytest.importorskip("spglib")

SUITE = REPO_ROOT / "examples" / "suite"
DIAMOND_CIF = SUITE / "2-dense-3d" / "diamond" / "OPT" / "diamond_opt.cif"
ANSI = re.compile(r"\x1b\[[0-9;]*m")


def plain(proc):
    return ANSI.sub("", proc.stdout + proc.stderr)


def test_convert_first_screen_has_no_example_deck_and_counts_one_file(tmp_path):
    folder = tmp_path / "ask"
    folder.mkdir()
    shutil.copy(DIAMOND_CIF, folder / DIAMOND_CIF.name)
    env = mace_env(tmp_path / "env", MACE_FOLDER_SETTINGS="none")
    proc = run_mace("convert", cwd=folder, env=env, stdin="\n" * 300)
    out = plain(proc)
    decks = sorted(folder.glob("*.d12"))
    assert proc.returncode == 0 and len(decks) == 1, out
    assert "EXAMPLE D12 OUTPUT" not in out and "EXAMPLE_STRUCTURE" not in out
    assert "DEFAULT RECOMMENDED SETTINGS FOR CRYSTAL23" in out
    assert "Found 1 CIF file to process" in out and "1 CIF files" not in out
    assert "Equivalence mapping" not in out and "equivalent to asymmetric atom" not in out
    again = tmp_path / "batch"
    again.mkdir()
    shutil.copy(DIAMOND_CIF, again / DIAMOND_CIF.name)
    shutil.copy(folder / "cif2d12_options.json", again / "cif2d12_options.json")
    batch = run_mace("convert", "--batch", cwd=again, env=env, stdin=None)
    written = sorted(again.glob("*.d12"))
    assert batch.returncode == 0 and len(written) == 1, plain(batch)
    assert decks[0].read_text() == written[0].read_text()


# ---- mace opt2d12 (U-343): one "Parent:" line in place of the script history, the per-key "Preserving" lines and
# the doubled heading; no status mark alone on a line. The parent's method is its deck's (diamond_opt.d12: B3LYP-D3).
DIAMOND_OPT = SUITE / "2-dense-3d" / "diamond" / "OPT"
MARKS = {"i", "✓", "!", "✗", "[i]", "[OK]", "[WARN]", "[ERROR]"}


def staged_output(tmp_path, name, folder, stem, wavefunction=False):
    """The suite's <stem>.out (unpacked) and its deck in a work folder; a placeholder .f9 when asked."""
    work = tmp_path / name
    work.mkdir()
    with lzma.open(folder / f"{stem}.out.xz") as fh:
        (work / f"{stem}.out").write_bytes(fh.read())
    shutil.copy(folder / f"{stem}.d12", work / f"{stem}.d12")
    if wavefunction:
        (work / f"{stem}.f9").write_text("fort9 placeholder\n")
    return work


def test_opt2d12_header_is_one_parent_line(tmp_path):
    work = staged_output(tmp_path, "o12", DIAMOND_OPT, "diamond_opt")
    env = mace_env(tmp_path / "env", MACE_FOLDER_SETTINGS="none")
    proc = run_mace("opt2d12", "--out-file", "diamond_opt.out", "--calc-type", "SP", cwd=work, env=env,
                    stdin="y\n" + "\n" * 60)
    out = plain(proc)
    assert proc.returncode == 0 and [p for p in work.glob("*.d12") if p.name != "diamond_opt.d12"], out
    for text in ("Enhanced version matching", "entirely reworked script", "Based on old versions", "Preserving ",
                 "SETTINGS FROM PREVIOUS CALCULATION", "The following settings were extracted"):
        assert text not in out, text
    assert out.count("EXTRACTED CALCULATION SETTINGS") == 1
    parent = [ln for ln in out.splitlines() if ln.startswith("Parent: ")]
    assert len(parent) == 1 and parent[0].startswith("Parent: diamond_opt.out (settings kept: B3LYP-D3, "), parent
    assert not [ln for ln in out.splitlines() if ln.strip() in MARKS], out


# ---- mace opt2d3 (U-346): one "Found 1 output file" line, the type menu's rows without a status mark, and the
# type question still without a default (Enter is not an answer).
DIAMOND_SP = SUITE / "2-dense-3d" / "diamond" / "SP"


def test_opt2d3_type_menu_says_found_once_and_has_plain_rows(tmp_path):
    work = staged_output(tmp_path, "o3", DIAMOND_SP, "diamond_sp", wavefunction=True)
    env = mace_env(tmp_path / "env", MACE_FOLDER_SETTINGS="none")
    proc = run_mace("opt2d3", cwd=work, env=env, stdin="\n1\n" + "\n" * 80)
    out = plain(proc)
    lines = out.splitlines()
    assert sum("Found 1 output file" in ln for ln in lines) == 1, out
    assert "output file(s)" not in out and "1 output files" not in out
    for row in ("1: BAND - Electronic band structure", "10: SPOLBP - Spontaneous polarization (Berry phase)",
                "Select calculation type for all files:"):
        assert row in lines, row
    assert "Select type (1-10): " in out and "'' is not a valid choice; enter a number 1-10." in out
