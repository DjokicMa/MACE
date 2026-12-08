"""The planner's MD supercell question says the supercell's atom count (UXR2-z row 6's count, U-360).

"Run CRYSTAL on the MD supercell? [y/N]" gave no size: at plan time the size is known only to the LAMMPS writer (the
supercell rule on the input structure with the force field's topology). ``mace.codes.handoff.md_supercell_atoms``
asks the writer through ``codes.get``, so the question reads "Run CRYSTAL on the MD supercell (216 atoms)? [y/N]"
for the suite's diamond, or "(3 to 216 atoms)" with water beside it. The expected counts are the ``N atoms`` lines
of the data files ``mace convert --code lammps`` writes for each CIF.
"""
import os
import re
import shutil
import subprocess
import sys

import pytest

from conftest import REPO_ROOT

WATER = REPO_ROOT / "tests" / "data" / "mixed" / "smoke-water" / "water.cif"
DIAMOND = REPO_ROOT / "examples" / "suite" / "2-dense-3d" / "diamond" / "OPT" / "diamond_opt.cif"
#: CIF input; template 9 (custom) MD, OPT, SP; the resources question; MD with its defaults; OPT's code 1 (CRYSTAL)
#: at level 0; "y" to the supercell and "last" to the frame; SP's code 1 at level 0; the advanced options; "n"
MD_FIRST = ["", "", "9", "MD", "OPT", "SP", "done", "", "", "1", "0", "y", "last", "1", "0", "", "n"]


def _env(tmp_path):
    fake = tmp_path / "bin"
    if not fake.exists():
        fake.mkdir()
        (fake / "sbatch").write_text("#!/bin/sh\necho 'fake sbatch: nothing submitted' >&2\nexit 1\n")
        (fake / "sbatch").chmod(0o755)
        (tmp_path / "site.toml").write_text('[qe]\npw = "pw.x"\n\n[lammps]\nlmp = "lmp"\n')
        (tmp_path / "home").mkdir()
    env = {k: v for k, v in os.environ.items() if k not in ("COLORTERM", "TERM", "NO_COLOR", "MACE_HOME", "PYTHONPATH")}
    env.update(MACE_SITE_CONFIG=str(tmp_path / "site.toml"), MACE_FOLDER_SETTINGS="none", MACE_NO_BANNER="1",
               HOME=str(tmp_path / "home"), PATH=f"{fake}{os.pathsep}{env.get('PATH', '')}")
    return env


def _written_atoms(tmp_path, cif):
    """The atom count of the data file mace convert --code lammps writes for an MD run on ``cif``."""
    work = tmp_path / ("lmp-" + cif.stem)
    work.mkdir()
    shutil.copy(cif, work / cif.name)
    p = subprocess.run([sys.executable, str(REPO_ROOT / "mace_cli"), "convert", "--code", "lammps", "--batch",
                        "--calc-type", "MD", cif.name], cwd=work, capture_output=True, text=True, timeout=600,
                       env=_env(tmp_path))
    assert p.returncode == 0, (p.stdout + p.stderr)[-3000:]
    data = sorted(work.rglob("*.data"))
    assert len(data) == 1, sorted(str(x) for x in work.rglob("*"))
    return int(re.search(r"^\s*(\d+) atoms\s*$", data[0].read_text(), re.M).group(1))


def _planned(tmp_path, cifs):
    work = tmp_path / "work"
    work.mkdir()
    for cif in cifs:
        shutil.copy(cif, work / cif.name)
    r = subprocess.run([sys.executable, str(REPO_ROOT / "mace_cli"), "workflow", "--interactive"], cwd=work,
                       input="\n".join(MD_FIRST) + "\n", capture_output=True, text=True, timeout=600,
                       env=_env(tmp_path))
    return r, r.stdout + r.stderr


def test_the_supercell_question_says_the_written_atom_count(tmp_path):
    pytest.importorskip("ase")
    n = _written_atoms(tmp_path, DIAMOND)
    assert n > 2                                                  # a supercell: several copies of the cell
    r, log = _planned(tmp_path, [DIAMOND])
    assert r.returncode == 0, log[-3000:]
    assert "Run CRYSTAL on the MD supercell (%d atoms)? [y/N]:" % n in log, log[-6000:]


def test_several_input_structures_give_the_range(tmp_path):
    pytest.importorskip("ase")
    lo, hi = sorted((_written_atoms(tmp_path, WATER), _written_atoms(tmp_path, DIAMOND)))
    r, log = _planned(tmp_path, [WATER, DIAMOND])
    assert r.returncode == 0, log[-3000:]
    assert "Run CRYSTAL on the MD supercell (%d to %d atoms)? [y/N]:" % (lo, hi) in log, log[-6000:]
