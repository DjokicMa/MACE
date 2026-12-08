"""A run takes only its own job log and its own row (N-17, N-25).

`mace analyze --extract-properties <folder> --register` over real outputs of the example suite: ``NiO.out``
beside ``NiO2.out`` and ``NiO2-123.o`` gets no job id (a prefix glob gave it NiO2's job 123, and NiO2's row then
failed the unique job id and was dropped); and of two recorded decks in one folder (``NiO_sp_PBE.d12``,
``NiO_sp_HSE06.d12``), the finished ``NiO_sp_PBE.out`` completes its own row, never the other deck's. The rows
are read back with sqlite."""
import lzma
import os
import shutil
import sqlite3
from pathlib import Path

import pytest

from test_value_parity_routes import cli

REPO = Path(__file__).resolve().parent.parent
SUITE = REPO / "examples" / "suite"
DIA_SP = "2-dense-3d/diamond/SP/diamond_sp"
HBN_SP = "3-slab-2d/hBN/SP/hBN_sp"


def put(dst, src):
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(lzma.decompress((SUITE / f"{src}.out.xz").read_bytes()))
    return dst


def build(root, tree, db):
    return cli(root, "analyze", "--extract-properties", tree, "--register", "--db-path", db)


def rows(db, tree):
    """{output relative to the tree: (status, input relative to the tree, job id)} and the rows without output"""
    with sqlite3.connect(str(db)) as conn:
        got = conn.execute("SELECT output_file, status, input_file, slurm_job_id FROM calculations").fetchall()
    rel = lambda p: Path(os.path.relpath(p, tree)).as_posix() if p else None
    return sorted((rel(o), s, rel(i), j) for o, s, i, j in got)


def test_a_run_takes_only_its_own_job_log(tmp_path):
    tree = tmp_path / "proj"
    put(tree / "NiO.out", DIA_SP)
    put(tree / "NiO2.out", HBN_SP)
    (tree / "NiO2-123.o").write_text("the job log of NiO2\n")
    db = tmp_path / "materials.db"
    p = build(tmp_path, tree, db)
    assert "UNIQUE constraint" not in p.stdout
    got = {o: j for o, _s, _i, j in rows(db, tree)}
    assert got == {"NiO.out": None, "NiO2.out": "123"}


@pytest.mark.parametrize("log, job", [("NiO-555.o", "555"), ("NiO_5550001.o", "5550001"), ("NiO.o555", "555"),
                                      ("NiO-555_3.o", "555_3"), ("NiO2-123.o", None), ("NiO_sp-77.o", None),
                                      ("NiO_temp-556.o", "556")])   # the log of the _temp deck MACE ran
def test_the_four_forms_of_a_run_s_own_log(tmp_path, log, job):
    from mace.database.populate_completed_jobs import slurm_job_id_for
    (tmp_path / "NiO.out").write_text("")
    (tmp_path / log).write_text("")
    assert slurm_job_id_for(tmp_path / "NiO.out") == job


@pytest.mark.parametrize("order", [("PBE", "HSE06"), ("HSE06", "PBE")])
def test_a_finished_output_completes_only_its_own_deck_s_row(tmp_path, order):
    """The probe of the folder-and-type join: two SP decks of one material recorded (submitted) in one folder,
    only NiO_sp_PBE finished."""
    from mace.database.materials import MaterialDatabase
    run = tmp_path / "proj" / "run"
    run.mkdir(parents=True)
    for x in order:
        shutil.copyfile(SUITE / f"{DIA_SP}.d12", run / f"NiO_sp_{x}.d12")
    db = tmp_path / "materials.db"
    m = MaterialDatabase(str(db))
    m.create_material(material_id="NiO", formula="C", source_file=str(run / f"NiO_sp_{order[0]}.d12"))
    for x in order:                         # the output each row expects, as a submission records it
        cid = m.create_calculation(material_id="NiO", calc_type="SP", input_file=str(run / f"NiO_sp_{x}.d12"),
                                   work_dir=str(run))
        m.update_calculation_status(cid, "submitted", output_file=str(run / f"NiO_sp_{x}.out"))
    put(run / "NiO_sp_PBE.out", DIA_SP)
    build(tmp_path, tmp_path / "proj", db)
    assert rows(db, run) == [("NiO_sp_HSE06.out", "submitted", "NiO_sp_HSE06.d12", None),
                             ("NiO_sp_PBE.out", "completed", "NiO_sp_PBE.d12", None)]
