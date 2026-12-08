"""MAG-p rows 1 and 3: an input without a finished run as the source of ``mace convert --code`` (MAG-SPEC §4.9 (b)),
``mace_cli`` as a subprocess.

A Quantum ESPRESSO input MACE wrote, with its record and no output, converted with no change asked, is written again
byte for byte (a new calculation of its structure: no parent), with the Note of the SPEC; with ``--calc-type OPT`` it
becomes an OPT of the same method, cutoffs, mesh and two Ni species.
A LAMMPS input MACE wrote (its ``.data`` and record beside it) is written again byte for byte, its data file too (no
atom moved to another periodic image); one without its record is
refused with its own sentence (row 3). An input with its finished run beside it is that run's follow-up, as before.
"""
import json
import shutil

import pytest

from helpers import REPO_ROOT
import test_codes_lammps_write as plb
from test_cli_code_qe import child_env, mace, p1_cif

SUITE = REPO_ROOT / "examples" / "suite" / "qe" / "2-dense-3d" / "NiO" / "SP"
NOTE = "Note: settings and geometry are read from the input itself, not from a finished run."
RECORDS = (".mace.json", ".pseudo.sha256")


@pytest.fixture(autouse=True)
def _ase():
    pytest.importorskip("ase", reason="mace convert reads CIF files with ASE")


def _qe_input(tmp_path, env):
    """``NiO_afm.pwi`` as MACE writes it from the suite's antiferromagnetic NiO, moved with its record and checksum
    list alone into a folder of its own (no structure file, no output)."""
    w = tmp_path / "w"
    w.mkdir()
    shutil.copy(SUITE / "NiO_afm_R-3m.mcif", w / "NiO_afm.mcif")
    p = mace(env, "convert", "--code", "qe", "--batch", "--calc-type", "SP", "NiO_afm.mcif", cwd=w)
    assert p.returncode == 0, p.stderr
    pwi = next(w.glob("*.pwi"))
    src = tmp_path / "src"
    src.mkdir()
    for suffix in (".pwi",) + RECORDS:
        shutil.copy(pwi.with_suffix(suffix), src / pwi.with_suffix(suffix).name)
    return src / pwi.name


def _species(text):
    """{species label: starting magnetization} of a pw.x input's text."""
    lines = text.splitlines()
    names = [ln.split()[0] for ln in lines[lines.index("ATOMIC_SPECIES") + 1:] if ln.startswith("  ")
             and len(ln.split()) == 3]
    mags = {}
    for ln in lines:
        if ln.strip().startswith("starting_magnetization("):
            i = int(ln.split("(")[1].split(")")[0])
            mags[names[i - 1]] = float(ln.split("=")[1])
    return mags


def _keys(text):
    return {ln.split("=")[0].strip(): ln.split("=")[1].strip() for ln in text.splitlines() if " = " in ln}


def test_a_mace_written_input_is_written_again(tmp_path):
    env = child_env(tmp_path)
    pwi = _qe_input(tmp_path, env)
    p = mace(env, "convert", "--code", "qe", "--batch", pwi.name, "--output-dir", "new", cwd=pwi.parent)
    assert p.returncode == 0, p.stderr
    assert NOTE in p.stderr.splitlines(), p.stderr
    new = pwi.parent / "new" / pwi.name
    assert new.read_bytes() == pwi.read_bytes()
    record = json.loads(new.with_suffix(".mace.json").read_text(encoding="utf-8"))
    assert "parent" not in record["run"]                 # a new calculation of the structure: no parent run
    assert record["material_id"] == json.loads(pwi.with_suffix(".mace.json").read_text())["material_id"]
    assert not (pwi.parent / "new" / "magnetic_ordering.json").exists()


def test_another_calculation_type_keeps_the_method_cutoffs_mesh_and_species(tmp_path):
    env = child_env(tmp_path)
    pwi = _qe_input(tmp_path, env)
    p = mace(env, "convert", "--code", "qe", "--batch", "--calc-type", "OPT", pwi.name, "--output-dir", "opt",
             cwd=pwi.parent)
    assert p.returncode == 0, p.stderr
    sp = pwi.read_text(encoding="utf-8")
    opt = next((pwi.parent / "opt").glob("*.pwi")).read_text(encoding="utf-8")
    a, b = _keys(sp), _keys(opt)
    assert b["calculation"] in ("'relax'", "'vc-relax'")
    for key in ("input_dft", "vdw_corr", "dftd3_version", "ecutwfc", "ecutrho", "nspin"):
        assert b[key] == a[key], key
    assert opt.split("K_POINTS automatic\n")[1].splitlines()[0] == sp.split("K_POINTS automatic\n")[1].splitlines()[0]
    mags = _species(opt)
    assert mags["Ni1"] == -mags["Ni2"] != 0 and mags == _species(sp)


def test_a_lammps_input_mace_wrote_is_written_again(tmp_path):
    env = child_env(tmp_path)
    w = tmp_path / "lw"
    w.mkdir()
    cif = p1_cif(plb.diamond(), w / "diamond.cif")
    p = mace(env, "convert", "--code", "lammps", "--batch", "--calc-type", "SP", cif.name, cwd=w)
    assert p.returncode == 0, p.stderr
    lmp = next(w.glob("*.lmp"))
    src = tmp_path / "lsrc"
    src.mkdir()
    for suffix in (".lmp", ".data", ".mace.json"):
        shutil.copy(lmp.with_suffix(suffix), src / lmp.with_suffix(suffix).name)
    p = mace(env, "convert", "--code", "lammps", "--batch", lmp.name, "--output-dir", "new", cwd=src)
    assert p.returncode == 0, p.stderr
    assert NOTE in p.stderr.splitlines(), p.stderr
    assert (src / "new" / lmp.name).read_bytes() == lmp.read_bytes()
    data = lmp.with_suffix(".data").name
    assert (src / "new" / data).read_bytes() == (src / data).read_bytes()


def test_a_hand_written_lammps_input_stays_refused(tmp_path):
    env = child_env(tmp_path)
    w = tmp_path / "lw"
    w.mkdir()
    cif = p1_cif(plb.diamond(), w / "diamond.cif")
    assert mace(env, "convert", "--code", "lammps", "--batch", "--calc-type", "SP", cif.name, cwd=w).returncode == 0
    lmp = next(w.glob("*.lmp"))
    lmp.with_suffix(".mace.json").unlink()
    p = mace(env, "convert", "--code", "lammps", "--batch", lmp.name, "--output-dir", "new", cwd=w)
    assert p.returncode == 2
    assert p.stderr == ("%s was not written by MACE: its structure and model cannot be read from the script\n"
                        % lmp.name)
    assert not (w / "new").exists() or not any((w / "new").iterdir())


def test_an_input_with_its_finished_run_is_that_runs_follow_up(tmp_path):
    env = child_env(tmp_path)
    run = tmp_path / "run"
    shutil.copytree(SUITE, run)
    stem = "NiO_afm_R-3m_dft_qe_sp_PBE_pdnc04"
    # the pseudopotentials are unpacked on first use (a note in the record): once before the two compared runs
    warm = mace(env, "convert", "--code", "qe", "--batch", stem + ".pwo", "--output-dir", "warm", cwd=run)
    assert warm.returncode == 0, warm.stderr
    by_output = mace(env, "convert", "--code", "qe", "--batch", stem + ".pwo", "--output-dir", "a", cwd=run)
    by_input = mace(env, "convert", "--code", "qe", "--batch", stem + ".pwi", "--output-dir", "b", cwd=run)
    assert by_output.returncode == by_input.returncode == 0, (by_output.stderr, by_input.stderr)
    assert by_input.stdout == by_output.stdout and by_input.stderr == by_output.stderr
    a, b = sorted((run / "a").iterdir()), sorted((run / "b").iterdir())
    assert [x.name for x in a] == [x.name for x in b] and a
    for x, y in zip(a, b):
        assert x.read_bytes() == y.read_bytes(), x.name
    assert NOTE not in by_input.stderr


def test_a_file_that_is_no_source_and_a_missing_source_name_what_is_read(tmp_path):
    env = child_env(tmp_path)
    (tmp_path / "notes.txt").write_text("nothing here\n", encoding="utf-8")
    p = mace(env, "convert", "--code", "qe", "--batch", "notes.txt", cwd=tmp_path)
    assert p.returncode == 2
    assert p.stderr == ("mace convert --code qe reads a CIF file, a QE input or a finished QE run: notes.txt is none "
                        "of these\n")
    p = mace(env, "convert", "--code", "qe", "--batch", cwd=tmp_path)
    assert p.returncode == 2
    assert p.stderr.splitlines()[-1] == ("mace convert --code qe: error: give a CIF file, a QE input or a finished "
                                         "QE run")
