"""Two lines of `mace convert --code` granted to NAMES-d2 (MAG-p1's hand-off, lines 121 and 130).

(1) An ordering's input is written into its folder of the study (`NiO/FM/`); its "Wrote" line named the file alone
("Wrote NiO_..._FM.pwi"), as if it lay in the working folder. Now it names the file with its folder, relative to the
working folder ("Wrote NiO/FM/NiO_..._FM.pwi"); every other input's line is unchanged.
(2) Quantum ESPRESSO's `--help` named its positional argument "a CIF file, or a finished QE run of this code or of
another code" although a hand-written QE input is read too (MAG-p1); it now says so. LAMMPS reads no input of its
own: its row is unchanged.
"""
import re

import pytest

from test_cli_code_qe import child_env, mace
from test_mag_b_study import NIO_CIF


def _row(text):
    return " ".join(text.split())


def test_an_orderings_wrote_line_names_its_folder(tmp_path):
    pytest.importorskip("ase", reason="mace convert reads CIF files with ASE")
    pytest.importorskip("spglib", reason="the orderings are searched with spglib")
    work = tmp_path / "w"
    work.mkdir()
    (work / "NiO.cif").write_text(NIO_CIF, encoding="utf-8")
    p = mace(child_env(tmp_path), "convert", "--code", "qe", "--batch", "--calc-type", "SP", "--magnetic-order",
             "ferromagnetic", "NiO.cif", cwd=work)
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    assert re.search(r"^Wrote NiO/FM/NiO_\S+_FM\.pwi$", p.stdout, re.M), p.stdout[-2000:]
    assert not re.search(r"^Wrote NiO_\S+_FM\.pwi$", p.stdout, re.M)


def test_the_positional_row_names_a_qe_input(tmp_path):
    p = mace(child_env(tmp_path), "convert", "--code", "qe", "--help", cwd=tmp_path)
    assert p.returncode == 0, p.stderr
    assert "a CIF file, a QE input, or a finished run of this code or of another code" in _row(p.stdout)
    q = mace(child_env(tmp_path), "convert", "--code", "lammps", "--help", cwd=tmp_path)
    assert q.returncode == 0, q.stderr
    assert "a CIF file, or a finished LAMMPS run of this code or of another code" in _row(q.stdout)
