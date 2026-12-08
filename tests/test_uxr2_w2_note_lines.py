"""The no-gap note prints as a ``Note:`` line, as the lines above it (U-445): ``folder_settings.note`` printed
"MACE: ...", which Calculation Setup's preview did not show as a note. ``mace_cli`` as a subprocess."""
import shutil
from pathlib import Path

import pytest

from test_cli_code_qe import child_env, mace

DATA = Path(__file__).resolve().parent / "data" / "whole"


def test_the_no_gap_note(tmp_path):
    pytest.importorskip("ase")
    shutil.copy(DATA / "bilayer_wrapped.cif", tmp_path / "bilayer_wrapped.cif")
    p = mace(child_env(tmp_path), "convert", "--code", "qe", "--batch", "--calc-type", "SP", "--dimensionality", "0",
             "bilayer_wrapped.cif", cwd=tmp_path)
    assert p.returncode == 0, p.stderr[-3000:]
    assert "Note: bilayer_wrapped.cif: the atoms leave no gap wider than a bond" in p.stderr, p.stderr
    assert "MACE: " not in p.stderr, p.stderr
