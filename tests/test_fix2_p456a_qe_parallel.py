"""A QE run's row records what ran in parallel (FIX2-P456a F456-186): the MPI process count and the k-point pool
count, read from the output's own lines, stored on the run's row (``settings_json``) by the one store path of both
routes (``mace.codes.qe.extract.store``: the folder build and the queue's callback), and shown by ``mace database
--action calculations`` and the Calculation page (its header and "Where it ran").

Independent sources (V2), the suite's outputs:
- ``qe/2-dense-3d/NiO/SP/NiO_afm_R-3m_dft_qe_sp_PBE_pdnc04.pwo``:14 "Number of MPI processes:                 8",
  :29 "K-points division:     npool     =       2" (and :30 "R & G space division:  proc/nbgrp/npool/nimage =       4");
- ``qe/2-dense-3d/diamond/SP/diamond_dft_qe_sp_HSE06-D3_pdnc04.pwo``:14 "Number of MPI processes:                 8",
  :39 "R & G space division:  proc/nbgrp/npool/nimage =       8", no "K-points division" line: pw.x prints that line
  only for more than one pool, and the R & G division then holds all 8 processes, so 1 pool;
- ``qe/2-dense-3d/diamond/OPT-atoms-only/diamond_dft_qe_opt_HSE06-D3_pdnc04.pwo.xz``:14 16 processes, :39 R & G 16.
"""
import json
import sqlite3
from pathlib import Path

import pytest

from test_bld_screen import suite_db  # noqa: F401  (the module fixture of the example suite)
from test_value_parity_routes import cli

#: output file -> (MPI processes, pools), from the lines quoted above
WANT = {"NiO_afm_R-3m_dft_qe_sp_PBE_pdnc04.pwo": (8, 2),
        "diamond_dft_qe_sp_HSE06-D3_pdnc04.pwo": (8, 1),
        "diamond_dft_qe_opt_HSE06-D3_pdnc04.pwo": (16, 1)}


@pytest.fixture(scope="module")
def rows(suite_db):  # noqa: F811
    with sqlite3.connect(str(suite_db)) as conn:
        got = {Path(o).name: (c, m, json.loads(s or "{}")) for c, m, o, s in conn.execute(
            "SELECT calc_id, material_id, output_file, settings_json FROM calculations WHERE code = 'qe'")}
    return suite_db, got


@pytest.mark.parametrize("name", sorted(WANT))
def test_the_row_stores_the_runs_parallel_counts(rows, name):
    _db, got = rows
    settings = got[Path(name).name][2]
    assert (settings.get("mpi_processes"), settings.get("pools")) == WANT[name], settings


def test_every_qe_run_of_the_suite_records_its_process_count(rows):
    _db, got = rows
    assert len(got) >= 10
    assert all(isinstance(s.get("mpi_processes"), int) and isinstance(s.get("pools"), int) for _c, _m, s in got.values()), \
        {n: s for n, (_c, _m, s) in got.items()}


def test_the_reader_reads_the_lines():
    from mace.codes.qe import read
    head = ("     Number of MPI processes:                 8\n     Threads/MPI process:                     1\n"
            "     K-points division:     npool     =       2\n"
            "     R & G space division:  proc/nbgrp/npool/nimage =       4\n")
    assert read.parallel(head) == {"mpi_processes": 8, "pools": 2}
    assert read.parallel(head.replace("     K-points division:     npool     =       2\n", "")
                         .replace("=       4", "=       8")) == {"mpi_processes": 8, "pools": 1}
    # band groups or images split the processes too: no pool count is guessed
    assert read.parallel(head.replace("     K-points division:     npool     =       2\n", "")) == {"mpi_processes": 8}
    assert read.parallel("     Serial version\n") == {}


def test_calculations_prints_them(rows):
    db, got = rows
    calc_id, mid, _s = got["NiO_afm_R-3m_dft_qe_sp_PBE_pdnc04.pwo"]
    text = cli(db.parent, "database", "--action", "calculations", "--material-id", mid, "--db-path", db).stdout
    lines = text.splitlines()
    line = lines[next(i for i, ln in enumerate(lines) if calc_id in ln) + 1]   # the run's second line (h2)
    assert "MPI processes: 8" in line and "k-point pools: 2" in line, line


def test_the_calculation_page_shows_them(rows):
    from mace.gui import db_routes
    from test_fix_p3d_rows import _st
    db, got = rows
    calc_id, _mid, _s = got["NiO_afm_R-3m_dft_qe_sp_PBE_pdnc04.pwo"]
    doc = db_routes.calc_doc(_st(db.parent), db, calc_id)
    assert doc["calc"]["mpi_processes"] == 8
    assert doc["node"].get("mpi_processes") == "8" and doc["node"].get("pools") == "2", doc["node"]
