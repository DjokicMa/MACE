"""The QE, LAMMPS and ``mace next`` refusals and notes go through ``ui.wrap`` (U-310 part d): wrapped with the words
whole on a terminal, unchanged in a pipe (w1's rule)."""
import sys

from mace.codes import cli
from mace.utils import ui

TEXT = ("mace convert: diamond_dft_qe_sp_HSE06-D3_pdnc04.pwi exists: rename it, move it, or give --overwrite (the "
        "parent's own input has this name)")


def test_a_terminal_wraps(monkeypatch, capsys):
    monkeypatch.setattr(ui, "_terminal_columns", lambda stream: 60 if stream is sys.stderr else None)
    cli._err(TEXT)
    lines = capsys.readouterr().err.splitlines()
    assert len(lines) > 1 and max(len(x) for x in lines) <= 60, lines
    assert " ".join(lines) == TEXT


def test_a_pipe_is_unchanged(capsys):
    cli._err(TEXT)
    assert capsys.readouterr().err == TEXT + "\n"
