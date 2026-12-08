"""`mace convert --code qe|lammps --cif-dir`: two CIFs never share an input (NAMES-d2 row 2; N-15, N-34, X-8).

Before: `NiO.cif` and `NiO.mcif` in one folder both named their input after the material `NiO`; the second was
refused ("Error processing ... exists"), exit 0, and with `--overwrite` it replaced the first one's input, sidecar and
pseudopotential record. Only the input was checked before writing: a sidecar of that name was replaced without a word.
Now the run names of a folder's CIFs are settled first (`mace.core.names`, the material name as the key): the pair is
`NiO_cif` and `NiO_mcif`, each with its own input, sidecar and record, with or without `--overwrite`; an input is
never written over a file this run wrote; the sidecar and data file are checked with the input; a CIF that is refused
or fails ends the command with exit status 1 once the others are written. New since 1.1.6 (the other codes' convert).

Every run is `mace_cli convert --code ... --batch` as a subprocess, with the helpers of `tests/test_code_batch.py`.
"""
import shutil

import pytest

from test_code_batch import QE_SP, _ase, _cifs, _env, _inputs, _mace
from test_mag_b_study import NIO_CIF
from test_mag_c_convert_cli import MCIF


def _pair(folder):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "NiO.cif").write_text(NIO_CIF, encoding="utf-8")
    shutil.copyfile(MCIF, folder / "NiO.mcif")
    return folder


def _stems(folder, suffix):
    return sorted(p[:-len(suffix)] for p in _inputs(folder) if p.endswith(suffix))


@pytest.mark.parametrize("overwrite", [(), ("--overwrite",)], ids=["plain", "overwrite"])
def test_qe_writes_a_cif_and_a_magnetic_cif_of_one_name_apart(tmp_path, overwrite):
    _ase()
    env = _env(tmp_path)
    work = tmp_path / "w"
    _pair(work / "cifs")
    p = _mace(env, "convert", "--code", "qe", "--batch", "--calc-type", "SP", "--cif-dir", "cifs", "--output-dir",
              "out", *overwrite, cwd=work)
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    stems = _stems(work / "out", ".pwi")
    assert len(stems) == 2 and stems[0].startswith("NiO_cif_") and stems[1].startswith("NiO_mcif_"), stems
    for stem in stems:
        assert {k for k in _inputs(work / "out") if k.startswith(stem + ".")} == {
            stem + ".pwi", stem + ".mace.json", stem + ".pseudo.sha256"}
    assert "exists" not in p.stderr
    assert "Inputs: 2 files." in p.stdout


def test_lammps_writes_a_cif_and_a_magnetic_cif_of_one_name_apart(tmp_path):
    _ase()
    env = _env(tmp_path)
    work = tmp_path / "w"
    _pair(work / "cifs")
    p = _mace(env, "convert", "--code", "lammps", "--batch", "--cif-dir", "cifs", "--output-dir", "out", "--overwrite",
              cwd=work)
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    stems = _stems(work / "out", ".lmp")
    assert len(stems) == 2 and stems[0].startswith("NiO_cif_") and stems[1].startswith("NiO_mcif_"), stems
    for stem in stems:
        assert {k for k in _inputs(work / "out") if k.startswith(stem + ".")} == {
            stem + ".lmp", stem + ".data", stem + ".mace.json"}


def test_an_unreadable_cif_among_three_ends_with_exit_1(tmp_path):
    _ase()
    env = _env(tmp_path)
    work = tmp_path / "w"
    _cifs(work / "cifs", ("diamond_opt.cif", "hBN.cif"))
    (work / "cifs" / "broken.cif").write_text("data_broken\n_cell_length_a oops\n", encoding="utf-8")
    p = _mace(env, "convert", "--code", "qe", "--batch", "--calc-type", "SP", "--cif-dir", "cifs", "--output-dir",
              "out", cwd=work)
    assert p.returncode == 1, p.stdout[-3000:] + p.stderr[-3000:]
    assert _stems(work / "out", ".pwi") == sorted(QE_SP.values())
    assert "Error processing cifs/broken.cif" in p.stderr


def test_a_sidecar_of_the_name_is_checked_with_the_input(tmp_path):
    _ase()
    env = _env(tmp_path)
    work = tmp_path / "w"
    _cifs(work / "cifs", ("diamond_opt.cif",))
    (work / "out").mkdir()
    sidecar = work / "out" / (QE_SP["diamond_opt.cif"] + ".mace.json")
    sidecar.write_text("{}\n", encoding="utf-8")
    p = _mace(env, "convert", "--code", "qe", "--batch", "--calc-type", "SP", "--cif-dir", "cifs", "--output-dir",
              "out", cwd=work)
    assert p.returncode == 1, p.stdout[-3000:] + p.stderr[-3000:]
    assert "%s exists: rename it, move it, or give --overwrite" % sidecar.name in p.stderr
    assert sidecar.read_text(encoding="utf-8") == "{}\n"
    assert not (work / "out" / (QE_SP["diamond_opt.cif"] + ".pwi")).exists()
