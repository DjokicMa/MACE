"""QE and LAMMPS files in the GUI (UX-5 brief §1.7): their explorer kinds, and the structure each opens
with, read by the code's own reader (mace/codes/qe/read.py, mace/codes/lammps/read.py; no parser in the
GUI). A file whose reader finds no structure (no run record or data file beside it) raises the
ValueError the explorer answers by opening it as text; log.lammps is a log (text)."""
import math
import shutil
from pathlib import Path

import pytest

pytest.importorskip("ase")                 # the GUI's structure payloads

DATA = Path(__file__).resolve().parent / "data"
QE = DATA / "qe" / "F03_diamond_pbe_scf"
PH3 = DATA / "lammps" / "h2-ph3-85"


def test_kinds_by_name():
    from mace.gui import filekind
    K = filekind.kind_by_name
    assert [K(n) for n in ("a.pwi", "a.pwo", "job.lmp", "job.lammpstrj", "job_final.lammpstrj", "log.lammps")] == \
        ["pwi", "pwo", "lmp", "trj", "trj", "log"]
    assert filekind.CODE_STRUCTURE_KINDS == ("pwi", "pwo", "lmp", "trj", "mcif")    # QE-MAG: a magnetic CIF
    assert K("NiO_afm_R-3m.mcif") == "mcif"
    # the names listed before keep their kinds
    assert [K(n) for n in ("x.out", "job.log", "a.d12", "a.data", "a.mace.json")] == ["out", "log", "d12", "", "json"]


def test_qe_input_and_output_open_as_structures():
    from mace.gui import structures
    for name, kind in (("F03_diamond_pbe_scf.pwi", "pwi"), ("F03_diamond_pbe_scf.pwo", "pwo")):
        p = structures.read_structure(QE / name)
        # the .pwi: nat = 2, two C at (0,0,0) and (1/4,1/4,1/4) of an fcc cell (CELL_PARAMETERS angstrom rows
        # (0, 1.7834, 1.7834) ...): each vector 1.7834 * sqrt(2) = 2.52211 Å long (hand calculation); an scf run
        # keeps the input cell, so the output's final structure has the same cell
        assert p["numbers"] == [6, 6] and p["pbc"] == [True, True, True], name
        assert p["source"]["kind"] == kind
        for v in p["cell"]:
            assert math.isclose(math.sqrt(sum(x * x for x in v)), 1.7834 * math.sqrt(2), rel_tol=1e-4), (name, v)


def test_lammps_input_and_trajectory_open_as_structures(tmp_path):
    from mace.gui import structures
    run = tmp_path / "ph3"
    shutil.copytree(PH3, run)
    # job.data holds 4 atoms of 2 types: P (type 1) and three H (type 2), a molecule (0D, "supercell 1 1 1")
    for name, kind in (("job.lmp", "lmp"), ("job_final.lammpstrj", "trj")):
        p = structures.read_structure(run / name)
        assert sorted(p["symbols"]) == ["H", "H", "H", "P"] and p["pbc"] == [False, False, False], name
        assert p["source"]["kind"] == kind


def test_a_file_without_its_run_record_or_data_is_not_a_structure(tmp_path):
    from mace.gui import structures
    # a dump with no <name>.mace.json beside it opens alone by its element column (p3 row 10, U-200); without the
    # column it, an input with no <name>.data, and LAMMPS's own log are no structure
    import re
    shutil.copy(DATA / "lammps" / "h3-EC-opt" / "job.lammpstrj", tmp_path / "named.lammpstrj")
    assert len(structures.read_structure(tmp_path / "named.lammpstrj")["numbers"]) == 10
    (tmp_path / "job.lammpstrj").write_text(re.sub(r"(?m)^(ITEM: ATOMS id type) element|^(\d+ \d+) [A-Z][a-z]? ",
        lambda m: m.group(1) or f"{m.group(2)} ", (DATA / "lammps" / "h3-EC-opt" / "job.lammpstrj").read_text()))
    shutil.copy(DATA / "lammps" / "golden_inputs" / "diamond-sp" / "job.lmp", tmp_path / "other.lmp")
    shutil.copy(PH3 / "job.log", tmp_path / "log.lammps")
    for name in ("job.lammpstrj", "other.lmp", "log.lammps"):
        with pytest.raises(ValueError):
            structures.read_structure(tmp_path / name)


def test_a_database_backup_before_the_116_schema_is_not_listed():
    """FIX-W20 cB2 (UX-BLD1 carry): MaterialDatabase backs a database up once before its 1.1.6 schema update,
    as <stem>_pre116_backup_<YYYYMMDD_HHMMSS>[_n].db beside it (mace/database/materials.py,
    dbsafety.snapshot_backup); the explorer does not list that copy. Any other .db stays a database."""
    from mace.gui import filekind
    K = filekind.kind_by_name
    assert K("materials_pre116_backup_20261107_120000.db") == ""
    assert K("materials_pre116_backup_20261107_120000_2.db") == ""
    assert [K(n) for n in ("materials.db", "materials_backup_20261107_120000.db", "pre116_backup.db",
                           "my_pre116_backup_notes.db")] == ["db"] * 4
