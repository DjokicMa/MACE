"""F456-206: the "no gap wider than a bond" note names the CIF it is about.

``mace convert`` says once per process that a non-periodic axis has no gap wider than a bond and the atoms are used
as the file places them. The note named no file, and a folder of CIFs printed it for the first file only (the
note is said once per text), so the user could not tell which structures it was about. Each note now starts with
the file's name, on the other codes' route (``mace convert --code qe``) and on CRYSTAL's starting-spins route.
"""
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "tests" / "data" / "whole"
NOTE = ("the atoms leave no gap wider than a bond along a and b (not periodic in this run): they are used as the "
        "file places them")


def _mace(cwd, *args):
    return subprocess.run([sys.executable, str(REPO / "mace_cli"), *args], cwd=str(cwd), capture_output=True,
                          text=True, timeout=300)


def test_each_cif_of_a_folder_gets_its_own_note(tmp_path):
    pytest.importorskip("ase")
    folder = tmp_path / "cifs"
    folder.mkdir()
    for name in ("first.cif", "second.cif"):
        shutil.copy(DATA / "bilayer_wrapped.cif", folder / name)
    p = _mace(tmp_path, "convert", "--code", "qe", "--cif-dir", str(folder), "--batch", "--calc-type", "SP",
              "--dimensionality", "0", "--output-dir", str(tmp_path / "out"))
    assert p.returncode == 0, p.stderr
    for name in ("first.cif", "second.cif"):
        assert f"Note: {name}: {NOTE}" in p.stderr, p.stderr


def test_one_cif_names_its_file_too(tmp_path):
    pytest.importorskip("ase")
    shutil.copy(DATA / "bilayer_wrapped.cif", tmp_path / "bilayer_wrapped.cif")
    p = _mace(tmp_path, "convert", "--code", "qe", "--batch", "bilayer_wrapped.cif", "--calc-type", "SP",
              "--dimensionality", "0")
    assert p.returncode == 0, p.stderr
    assert f"Note: bilayer_wrapped.cif: {NOTE}" in p.stderr, p.stderr


def test_the_starting_spins_route_names_its_file(tmp_path, monkeypatch, capsys):
    pytest.importorskip("ase")
    from mace.codes.crystal.d12 import NewCifToD12 as N
    from mace.utils import folder_settings
    cif = tmp_path / "bilayer_wrapped.cif"
    shutil.copy(DATA / "bilayer_wrapped.cif", cif)
    monkeypatch.setattr(folder_settings, "_said", set())
    from mace.codes import cli
    monkeypatch.setattr(cli, "_WHOLE_SAID", set())     # the note is said once per text (U-445)
    try:
        N._spin_cell(str(cif), {"atomspin": "C=1", "dimensionality": "MOLECULE"}, str(tmp_path))
    except Exception:
        pass            # the note is said before the spins are checked; what follows is not this test's
    err = capsys.readouterr().err
    assert f"Note: bilayer_wrapped.cif: {NOTE.replace('a and b', 'a, b and c')}" in err or \
        f"Note: bilayer_wrapped.cif: the atoms leave no gap" in err, err
