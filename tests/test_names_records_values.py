"""The values of an output no calculation records (N-14, N-24).

`mace analyze --extract-properties <folder> --no-register` over real outputs of the example suite: two
``NiO_opt.out`` of two structures keep two sets of rows (the build's names: ``NiO_A``, ``NiO_B``) and no "share
one set" warning; extracting one output twice gives the same rows and no ``NiO_A``; and a second, different
output beside a tracked run, extracted without Register, never files its values on the tracked run's row (the
folder's only calculation is no longer every output's). The rows are read back with sqlite."""
import lzma
import shutil
import sqlite3
from pathlib import Path

import pytest

from test_value_parity_routes import cli

REPO = Path(__file__).resolve().parent.parent
SUITE = REPO / "examples" / "suite"
DIA_OPT = "2-dense-3d/diamond/OPT/diamond_opt"
DIA_SP = "2-dense-3d/diamond/SP/diamond_sp"
HBN_OPT = "3-slab-2d/hBN/OPT/hBN_opt"
HBN_SP = "3-slab-2d/hBN/SP/hBN_sp"


@pytest.fixture(autouse=True)
def _readers():
    pytest.importorskip("ase", reason="the build reads a deck's structure with ase")
    pytest.importorskip("spglib", reason="the build compares two structures with spglib")


def put(folder, src, stem, deck=True):
    folder.mkdir(parents=True, exist_ok=True)
    out = folder / f"{stem}.out"
    out.write_bytes(lzma.decompress((SUITE / f"{src}.out.xz").read_bytes()))
    if deck:
        shutil.copyfile(SUITE / f"{src}.d12", folder / f"{stem}.d12")
    return out


def extract(root, tree, db, *flags):
    return cli(root, "analyze", "--extract-properties", tree, "--db-path", db, *flags)


def q(db, sql, *args):
    with sqlite3.connect(str(db)) as conn:
        return conn.execute(sql, args).fetchall()


def values(db):
    """{(material, key): value} of the rows no calculation holds"""
    return {(m, k): v for m, k, v in q(db, "SELECT material_id, property_name, property_value FROM properties "
                                           "WHERE calc_id IS NULL")}


def test_two_structures_of_one_name_without_register_keep_two_sets_of_rows(tmp_path):
    tree = tmp_path / "proj"
    put(tree / "A", DIA_OPT, "NiO_opt")
    put(tree / "B", HBN_OPT, "NiO_opt")
    db = tmp_path / "materials.db"
    p = extract(tmp_path, tree, db, "--no-register")
    assert q(db, "SELECT count(*) FROM calculations") == [(0,)]
    got = values(db)
    assert {m for m, _k in got} == {"NiO_A", "NiO_B"}
    assert "share one set of rows" not in p.stdout
    # a build that writes the material rows (here --backup) names them the same, with their formulas
    db2 = tmp_path / "built.db"
    extract(tmp_path, tree, db2, "--no-register", "--backup")
    assert dict(q(db2, "SELECT material_id, formula FROM materials")) == {"NiO_A": "C", "NiO_B": "BN"}


def test_the_same_extraction_twice_gives_the_same_rows(tmp_path):
    tree = tmp_path / "proj"
    put(tree / "A", DIA_OPT, "NiO_opt")
    db = tmp_path / "materials.db"
    for flags in (("--no-register",), ("--no-register", "--backup")):     # without and with the material rows
        db = tmp_path / ("%d.db" % len(flags))
        extract(tmp_path, tree, db, *flags)
        first = values(db)
        assert {m for m, _k in first} == {"NiO"}
        extract(tmp_path, tree, db, *flags)
        assert values(db) == first
    assert [r[0] for r in q(db, "SELECT material_id FROM materials")] == ["NiO"]
    two = tmp_path / "two"                       # and with the second structure of the name beside it
    put(two / "A", DIA_OPT, "NiO_opt")
    put(two / "B", HBN_OPT, "NiO_opt")
    db2 = tmp_path / "two.db"
    extract(tmp_path, two, db2, "--no-register", "--backup")
    again = values(db2)
    extract(tmp_path, two, db2, "--no-register", "--backup")
    assert values(db2) == again
    assert sorted(r[0] for r in q(db2, "SELECT material_id FROM materials")) == ["NiO_A", "NiO_B"]


def test_another_output_beside_a_tracked_run_keeps_off_its_row(tmp_path):
    tree = tmp_path / "proj"
    put(tree / "run", DIA_SP, "NiO_sp")
    db = tmp_path / "materials.db"
    extract(tmp_path, tree, db, "--register")
    (calc,), = q(db, "SELECT calc_id FROM calculations")
    before = q(db, "SELECT property_name, property_value FROM properties WHERE calc_id = ? ORDER BY 1, 2", calc)
    assert before
    put(tree / "run", HBN_SP, "BN_sp", deck=False)     # a second, different output, no deck: no row of its own
    extract(tmp_path, tree, db, "--no-register")
    assert q(db, "SELECT property_name, property_value FROM properties WHERE calc_id = ? ORDER BY 1, 2",
             calc) == before
    assert q(db, "SELECT count(*) FROM calculations") == [(1,)]
    assert {m for m, _k in values(db)} == {"BN"}
