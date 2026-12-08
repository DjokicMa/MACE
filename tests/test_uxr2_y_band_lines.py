"""`mace opt2d3 -t BAND`: the lines around the automatic path say what is used, once (U-349, U-446).

Before: "Detected space group: 227 (cubic_fc, F-centered)" (an internal lattice id); for a slab the space group its
layer group corresponds to (hBN: 187) where the slab's own lattice is meant; the SeeK-path block (Parsing structure,
Found N atoms, Bravais lattice ...) printed at the question and again when the deck was written; "Using shrink
factor 12 from original D12 file" then "Using seekpath library's shrink factor: 8" without saying which one the deck
has; the input and the deck named by their resolved absolute paths. The questions and their text do not change.

Every run is `mace_cli` as a subprocess in the folder of the example suite's SP output, `-i <name>.out`.
"""
import lzma
import os
import re
import shutil
import subprocess
import sys

from helpers import REPO_ROOT

SUITE = REPO_ROOT / "examples" / "suite"
ANSI = re.compile(r"\x1b\[[0-9;]*m")


def _band(tmp_path, folder, stem):
    work = tmp_path / stem
    work.mkdir()
    with lzma.open(SUITE / folder / f"{stem}.out.xz") as fh:
        (work / f"{stem}.out").write_bytes(fh.read())
    shutil.copy(SUITE / folder / f"{stem}.d12", work / f"{stem}.d12")
    (work / f"{stem}.f9").write_text("wavefunction placeholder\n")
    env = {k: v for k, v in os.environ.items() if k not in ("COLORTERM", "TERM", "NO_COLOR", "MACE_HOME", "PYTHONPATH")}
    env.update(MACE_NO_BANNER="1", MACE_FOLDER_SETTINGS="none")
    proc = subprocess.run([sys.executable, str(REPO_ROOT / "mace_cli"), "opt2d3", "-i", f"{stem}.out", "-t", "BAND"],
                          cwd=str(work), input="\n" * 40, capture_output=True, text=True, env=env, timeout=180)
    return proc, ANSI.sub("", proc.stdout + proc.stderr), work


def test_diamond_band_names_its_lattice_shrink_and_files_once(tmp_path):
    proc, out, work = _band(tmp_path, "2-dense-3d/diamond/SP", "diamond_sp")
    assert proc.returncode == 0 and (work / "diamond_band.d3").is_file(), out
    assert "Detected space group: 227 (F-centered cubic)" in out and "cubic_fc" not in out
    for line in ("Parsing structure from: diamond_sp.out", "Bravais lattice: cF2", "Found 2 atoms"):
        assert out.count(line) == 1, line
    assert "The deck's shrink factor is 8, SeeK-path's for this path (its points are exact with it), not the SCF's 12" in out
    assert "Using seekpath library's shrink factor" not in out
    assert "Input file: diamond_sp.out" in out and "D3 file written: diamond_band.d3" in out
    assert str(work) not in out and str(work.resolve()) not in out
    assert "Select format (1-4) [4]: " in out and "Print eigenvalues to output? [y/N]: " in out


def test_a_slab_band_names_its_layer_group(tmp_path):
    proc, out, work = _band(tmp_path, "3-slab-2d/hBN/SP", "hBN_sp")
    assert proc.returncode == 0 and (work / "hBN_band.d3").is_file(), out
    assert "Detected layer group: 78 (hexagonal)" in out and "Detected space group" not in out
    assert "D3 file written: hBN_band.d3" in out
