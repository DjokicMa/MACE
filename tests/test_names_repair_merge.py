"""``mace database --action merge-materials --from ID --into ID [--calc-ids LIST]``: the repair a user runs for a
material split by mistake or filed under another material's id, and the input lines of ``query --material-id``.

Every case runs ``mace_cli`` as a subprocess on a database: the split pair ``NiO``, ``NiO_projB`` that the join
makes from two decks of NiO of other structures, and the MACE 1.1.6 database of a Batch Setup over
``slab/NiO.cif``, ``bulk/NiO.cif``, ``pbe/NiO.cif``, ``pbe/MgO.cif``, ``hse/NiO.cif``, ``hse/MgO.cif``
(``tests/data/names/db_116_batch``: the materials ``slab``, ``bulk``, ``pbe`` holding NiO and MgO together,
``hse_NiO``, ``hse_MgO``). The merge moves every calculation and stored row (or only the named calculations and
their rows) in one transaction after a backup; each refusal is one sentence with exit status 2 and writes nothing.
Without ``--from`` the command is the automatic form as before.
"""
import contextlib
import hashlib
import json
import lzma
import os
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from conftest import REPO_ROOT

MACE_CLI = REPO_ROOT / "mace_cli"
FIXTURE = REPO_ROOT / "tests" / "data" / "names" / "db_116_batch" / "materials.db.xz"
DB_116 = REPO_ROOT / "tests" / "data" / "db_116" / "materials.db.xz"
MGO_OUT = REPO_ROOT / "tests" / "data" / "handoff_structures" / "mgo_doping.out"     # the fixture's MgO output
MGO_DECK = "pbe_MgO_CRYSTAL_OPT_symm_HSE06-D3_POB-TZVP-REV2"
ASE_WARNING = "Warning: ASE not available. Structure storage will be limited."


def _runs():
    """{deck stem: calc id} of the fixture's six runs."""
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        db = Path(d) / "materials.db"
        db.write_bytes(lzma.decompress(FIXTURE.read_bytes()))
        with sqlite3.connect(str(db)) as conn:
            return {Path(i).stem: c for c, i in conn.execute("SELECT calc_id, input_file FROM calculations")}


RUNS = _runs()
PBE_MGO = RUNS[MGO_DECK]                        # the MgO run Batch Setup filed under "pbe"
PBE_NIO = RUNS["pbe_NiO_CRYSTAL_OPT_symm_HSE06-D3_POB-TZVP-REV2"]
SLAB_RUN = RUNS["slab_NiO_CRYSTAL_OPT_symm_HSE06-D3_POB-TZVP-REV2"]
BULK_RUN = RUNS["bulk_NiO_CRYSTAL_OPT_symm_HSE06-D3_POB-TZVP-REV2"]


def mace(cwd, *args):
    env = {k: v for k, v in os.environ.items() if k not in ("COLORTERM", "TERM", "NO_COLOR", "PYTHONPATH")}
    env.update(MPLBACKEND="Agg", PYTHONNOUSERSITE="1")
    return subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", *args], cwd=str(cwd), env=env,
                          stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=300)


def merge(cwd, *args):
    return mace(cwd, "database", "--action", "merge-materials", "--db", "materials.db", *args)


def err(r):
    """The command's stderr without the warning mace/database/materials.py prints where ASE is not installed (as on
    CI's interpreters): what the command itself says."""
    return "".join(line for line in r.stderr.splitlines(keepends=True) if line.rstrip("\n") != ASE_WARNING)


def unpack(src, dest):
    dest.write_bytes(lzma.decompress(Path(src).read_bytes()))
    return dest


@pytest.fixture
def batch(tmp_path):
    """A copy of the 1.1.6 Batch Setup database in ``tmp_path``, opened once (the 1.1.7 columns added, as the first
    command of this MACE adds them), so that a refusal can be shown to write nothing."""
    from mace.database.materials import MaterialDatabase
    unpack(FIXTURE, tmp_path / "materials.db")
    MaterialDatabase(str(tmp_path / "materials.db"))
    return tmp_path


def rows(db, sql, *args):
    # closed here: a connection only left (``with`` commits, it does not close) stays open until a garbage
    # collection, and while it is open the database's last writes wait in its WAL; its close then copies them
    # into materials.db, which changes the file's bytes during whatever command runs at that moment
    with contextlib.closing(sqlite3.connect(str(db))) as conn:
        return [tuple(r) for r in conn.execute(sql, args)]


def stored(db, calc):
    """The stored rows of one calculation (values, blobs, arrays)."""
    return sum(rows(db, f"SELECT count(*) FROM {t} WHERE calc_id = ?", calc)[0][0]
               for t in ("properties", "property_blobs", "property_arrays"))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def metadata(db, material):
    got = rows(db, "SELECT metadata_json FROM materials WHERE material_id = ?", material)
    return json.loads(got[0][0] or "{}")


def split_pair(root):
    """The join's split pair: ``NiO`` from NiO.d12 and ``NiO_projB`` from projB/NiO.d12 (another cell edge), each
    with its run and one stored value of that run, recorded as ``mace submit`` records them."""
    pytest.importorskip("ase")
    pytest.importorskip("spglib")
    from test_names_join_function import NIO_A, nio
    from mace.database.materials import MaterialDatabase
    from mace.database.names_join import material_for
    db = MaterialDatabase(str(root / "materials.db"))
    decks = [nio(root / "NiO.d12"), nio(root / "projB" / "NiO.d12", a=NIO_A * 1.01)]
    for k, deck in enumerate(decks):
        join = material_for(db, "NiO", deck)
        if db.get_material(join.material_id) is None:
            db.create_material(join.material_id, "NiO", source_file=str(deck), metadata=dict(join.metadata) or None)
        calc = db.create_calculation(join.material_id, "OPT", input_file=str(deck))
        db.store_material_property(join.material_id, "total_energy_ev", -100.0 - k, "energy", calc_id=calc,
                                   property_unit="eV")
    assert rows(root / "materials.db", "SELECT material_id FROM materials ORDER BY 1") == [("NiO",), ("NiO_projB",)]
    return decks


def test_a_split_pair_becomes_one_material(tmp_path):
    a, b = split_pair(tmp_path)
    r = merge(tmp_path, "--from", "NiO_projB", "--into", "NiO")
    assert r.returncode == 0, r.stdout + r.stderr
    assert "  NiO_projB -> NiO  (1 calculation, 1 stored row)" in r.stdout
    db = tmp_path / "materials.db"
    assert rows(db, "SELECT material_id FROM materials") == [("NiO",)]
    assert rows(db, "SELECT count(*) FROM calculations WHERE material_id = 'NiO'") == [(2,)]
    assert rows(db, "SELECT material_id FROM properties GROUP BY 1") == [("NiO",)]
    assert rows(db, "SELECT alias, material_id, reason FROM material_aliases") == [("NiO_projB", "NiO",
                                                                                     "merge-materials")]
    assert [e["path"] for e in metadata(db, "NiO")["inputs"]] == [str(a), str(b)]
    backup = next(line[len("Backup: "):] for line in r.stdout.splitlines() if line.startswith("Backup: "))
    assert (tmp_path / backup).is_file()
    assert f"To undo: copy {backup} over materials.db." in r.stdout
    q = mace(tmp_path, "database", "--action", "query", "--material-id", "NiO_projB", "--db", "materials.db")
    assert q.returncode == 0, q.stdout + q.stderr
    assert "Material: NiO" in q.stdout and "Input: projB/NiO.d12" in q.stdout


def test_a_merge_back_is_refused_for_the_loop(tmp_path):
    split_pair(tmp_path)
    assert merge(tmp_path, "--from", "NiO_projB", "--into", "NiO").returncode == 0
    before = sha(tmp_path / "materials.db")
    r = merge(tmp_path, "--from", "NiO", "--into", "NiO_projB")
    assert r.returncode == 2
    assert err(r) == ("mace database: NiO_projB already stands for NiO (an earlier merge): NiO cannot be merged "
                      "into it\n")
    assert sha(tmp_path / "materials.db") == before


def test_rows_without_a_calculation_both_hold_are_refused(tmp_path):
    split_pair(tmp_path)
    from mace.database.materials import MaterialDatabase
    db = MaterialDatabase(str(tmp_path / "materials.db"))
    for material in ("NiO", "NiO_projB"):
        db.store_material_property(material, "band_gap", 4.0, "electronic", property_unit="eV")
    del db
    before = sha(tmp_path / "materials.db")
    r = merge(tmp_path, "--from", "NiO_projB", "--into", "NiO")
    assert r.returncode == 2
    assert err(r) == ("mace database: NiO_projB and NiO both store band_gap without a calculation: nothing was "
                      "merged (export or delete one of them first)\n")
    assert sha(tmp_path / "materials.db") == before


def test_the_batch_material_slab_is_renamed(batch):
    db = batch / "materials.db"
    n = sum(rows(db, f"SELECT count(*) FROM {t} WHERE material_id = 'slab'")[0][0]
            for t in ("properties", "property_blobs"))
    r = merge(batch, "--from", "slab", "--into", "NiO-slab")
    assert r.returncode == 0, r.stdout + r.stderr
    assert f"  slab -> NiO-slab  (1 calculation, {n} stored rows; creates NiO-slab)" in r.stdout
    assert rows(db, "SELECT material_id, formula FROM materials WHERE material_id IN ('slab', 'NiO-slab')") == [
        ("NiO-slab", "NiO")]
    assert rows(db, "SELECT material_id FROM calculations WHERE calc_id = ?", SLAB_RUN) == [("NiO-slab",)]
    assert rows(db, "SELECT DISTINCT material_id FROM properties WHERE calc_id = ?", SLAB_RUN) == [("NiO-slab",)]
    assert rows(db, "SELECT material_id FROM material_aliases WHERE alias = 'slab'") == [("NiO-slab",)]


def test_into_given_as_an_alias_is_its_material(batch):
    assert merge(batch, "--from", "slab", "--into", "NiO-slab").returncode == 0
    r = merge(batch, "--from", "bulk", "--into", "slab")
    assert r.returncode == 0, r.stdout + r.stderr
    assert "  bulk -> NiO-slab  (1 calculation" in r.stdout
    db = batch / "materials.db"
    assert rows(db, "SELECT material_id FROM calculations WHERE calc_id = ?", BULK_RUN) == [("NiO-slab",)]
    assert rows(db, "SELECT count(*) FROM materials WHERE material_id IN ('slab', 'bulk')") == [(0,)]
    assert rows(db, "SELECT alias, material_id FROM material_aliases ORDER BY 1") == [("bulk", "NiO-slab"),
                                                                                    ("slab", "NiO-slab")]


def test_calc_ids_take_one_run_out_of_pbe(batch):
    db = batch / "materials.db"
    nio_rows = rows(db, "SELECT count(*) FROM properties WHERE calc_id = ?", PBE_NIO)[0][0]
    mgo_rows = rows(db, "SELECT count(*) FROM properties WHERE calc_id = ?", PBE_MGO)[0][0]
    n = stored(db, PBE_MGO)
    r = merge(batch, "--from", "pbe", "--into", "MgO-pbe", "--calc-ids", PBE_MGO)
    assert r.returncode == 0, r.stdout + r.stderr
    assert f"  pbe -> MgO-pbe  (1 calculation, {n} stored rows; creates MgO-pbe)" in r.stdout
    assert rows(db, "SELECT calc_id, material_id FROM calculations WHERE material_id IN ('pbe', 'MgO-pbe') "
                    "ORDER BY 1") == [(PBE_MGO, "MgO-pbe"), (PBE_NIO, "pbe")]
    # each material's rows are its own: a row's material is its calculation's
    assert rows(db, "SELECT material_id, count(*) FROM properties WHERE material_id IN ('pbe', 'MgO-pbe') "
                    "GROUP BY 1 ORDER BY 1") == [("MgO-pbe", mgo_rows), ("pbe", nio_rows)]
    assert rows(db, "SELECT count(*) FROM properties p JOIN calculations c ON c.calc_id = p.calc_id "
                    "WHERE p.material_id != c.material_id") == [(0,)]
    assert rows(db, "SELECT material_id FROM material_aliases WHERE alias = ?", MGO_DECK) == [("MgO-pbe",)]
    assert rows(db, "SELECT count(*) FROM material_aliases WHERE alias = 'pbe'") == [(0,)]
    src = rows(db, "SELECT material_id, source_file FROM materials WHERE material_id IN ('pbe', 'MgO-pbe') ORDER BY 1")
    assert src[0][0] == "MgO-pbe" and src[0][1].endswith(MGO_DECK + ".d12")
    assert src[1][0] == "pbe" and src[1][1].endswith("pbe_NiO_CRYSTAL_OPT_symm_HSE06-D3_POB-TZVP-REV2.d12")
    assert metadata(db, "MgO-pbe")["split_from"] == "pbe"
    q = mace(batch, "database", "--action", "query", "--material-id", MGO_DECK, "--db", "materials.db")
    assert q.returncode == 0 and "Material: MgO-pbe" in q.stdout, q.stdout + q.stderr


def test_a_later_build_of_the_moved_run_files_its_output_under_the_new_material(batch):
    pytest.importorskip("ase")
    pytest.importorskip("spglib")
    assert merge(batch, "--from", "pbe", "--into", "MgO-pbe", "--calc-ids", PBE_MGO).returncode == 0
    again = batch / "again"
    again.mkdir()
    shutil.copyfile(MGO_OUT, again / (MGO_DECK + ".out"))
    r = mace(batch, "analyze", "--extract-properties", "again", "--register", "--db", "materials.db")
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    db = batch / "materials.db"
    assert rows(db, "SELECT material_id FROM calculations WHERE output_file LIKE ?", "%again%") == [("MgO-pbe",)],         r.stdout[-3000:]
    assert rows(db, "SELECT count(*) FROM calculations WHERE material_id = 'pbe'") == [(1,)]


@pytest.mark.parametrize("args, sentence", [
    (("--from", "nope", "--into", "NiO-x"), "there is no material nope in this database"),
    (("--from", "slab", "--into", "slab"), "--from and --into name one material (slab)"),
    (("--from", "slab", "--into", "X", "--calc-ids", BULK_RUN), f"calculation {BULK_RUN} belongs to bulk, not to slab"),
    (("--from", "slab", "--into", "X", "--calc-ids", "nope"), "there is no calculation nope in this database"),
    (("--from", "slab", "--into", "NiO_opt"), 'the name "NiO_opt" would be read as the material "NiO"; choose another'),
    (("--from", "slab"), "merge-materials takes --from and --into together"),
])
def test_each_refusal_is_one_sentence_and_writes_nothing(batch, args, sentence):
    before = sha(batch / "materials.db")
    r = merge(batch, *args)
    assert (r.returncode, err(r), r.stdout) == (2, f"mace database: {sentence}\n", "")
    assert sha(batch / "materials.db") == before
    assert not (batch / "backups").exists()


def test_dry_run_lists_the_counts_and_writes_nothing(batch):
    before = sha(batch / "materials.db")
    r = merge(batch, "--from", "pbe", "--into", "MgO-pbe", "--calc-ids", PBE_MGO, "--dry-run")
    assert r.returncode == 0, r.stderr
    n = stored(batch / "materials.db", PBE_MGO)
    assert r.stdout == (f"  pbe -> MgO-pbe  (1 calculation, {n} stored rows; creates MgO-pbe)\n"
                        "Nothing was written. Run without --dry-run to merge.\n")
    assert sha(batch / "materials.db") == before and not (batch / "backups").exists()
    j = merge(batch, "--from", "slab", "--into", "NiO-slab", "--dry-run", "--json")
    got = json.loads(j.stdout)
    assert (got["from"], got["to"], got["creates"], got["applied"], got["backup"]) == ("slab", "NiO-slab", True,
                                                                                        False, None)


def query(cwd, material):
    return mace(cwd, "database", "--action", "query", "--material-id", material, "--db", "materials.db")


def columns(db, material):
    """The columns a material's structure gives it."""
    return rows(db, "SELECT formula, space_group, dimensionality FROM materials WHERE material_id = ?", material)[0]


def test_validates_commands_give_each_material_the_formula_of_its_own_runs(batch):
    db = batch / "materials.db"
    assert columns(db, "pbe") == ("MgO", 225, "CRYSTAL")             # 1.1.6 took it from the MgO run
    assert merge(batch, "--from", "pbe", "--into", "MgO-pbe", "--calc-ids", PBE_MGO).returncode == 0
    assert columns(db, "MgO-pbe") == ("MgO", 225, "CRYSTAL")
    assert columns(db, "pbe") == ("NiO", 166, None)                  # only its NiO run is left
    r = merge(batch, "--from", "pbe", "--into", "NiO-pbe")
    assert r.returncode == 0, r.stdout + err(r)
    assert columns(db, "NiO-pbe") == ("NiO", 166, None)
    q = query(batch, "NiO-pbe")
    assert q.returncode == 0, q.stdout + err(q)
    assert "Formula: NiO" in q.stdout and "SG 166" in q.stdout and "MgO" not in q.stdout, q.stdout


def test_a_created_material_whose_runs_store_no_structure_shows_no_formula(batch):
    db = batch / "materials.db"
    with sqlite3.connect(str(db)) as conn:
        conn.execute("DELETE FROM properties WHERE calc_id = ? AND property_name IN ('initial_atomic_positions', "
                     "'space_group_number')", (SLAB_RUN,))
    r = merge(batch, "--from", "slab", "--into", "NiO-slab")
    assert r.returncode == 0, r.stdout + err(r)
    assert ("NiO-slab: its runs do not give one formula; mace analyze --extract-properties on its outputs reads "
            "it again.") in r.stdout, r.stdout
    assert columns(db, "NiO-slab") == ("Unknown", None, None)
    q = query(batch, "NiO-slab")
    assert q.returncode == 0, q.stdout + err(q)
    shown = " ".join(q.stdout.split())
    assert ("Formula: not known (mace analyze --extract-properties on its outputs reads it again)" in shown
            and "Formula: NiO" not in shown), q.stdout


@pytest.mark.parametrize("db", [DB_116, FIXTURE])
def test_without_from_the_automatic_form_is_as_before(tmp_path, db):
    unpack(db, tmp_path / "materials.db")
    r = merge(tmp_path)
    assert (r.returncode, r.stdout) == (0, "[i] No materials to merge: every material's runs are under one id.\n")
    j = merge(tmp_path, "--dry-run", "--json")
    assert json.loads(j.stdout) == {"merges": [], "skipped": [], "applied": False, "backup": None}


def test_query_prints_each_other_input_of_the_material(tmp_path):
    """A second path the join adds to a material (the same deck copied to another folder: test 2 by its bytes) is
    one Input line; the source file stays the Source line."""
    from test_names_join_function import nio
    from mace.database.materials import MaterialDatabase
    from mace.database.names_join import material_for
    db = MaterialDatabase(str(tmp_path / "materials.db"))
    first = nio(tmp_path / "NiO.d12")
    db.create_material("NiO", "NiO", source_file=str(first))
    db.create_calculation("NiO", "OPT", input_file=str(first))
    copy = tmp_path / "projA" / "NiO.d12"
    copy.parent.mkdir()
    shutil.copyfile(first, copy)
    join = material_for(db, "NiO", copy)
    assert join[:2] == ("NiO", 2)
    with db._get_connection() as conn:
        conn.execute("UPDATE materials SET metadata_json = ? WHERE material_id = 'NiO'", (json.dumps(join.metadata),))
    del db
    q = mace(tmp_path, "database", "--action", "query", "--material-id", "NiO", "--db", "materials.db")
    assert q.returncode == 0, q.stdout + q.stderr
    assert [line for line in q.stdout.splitlines() if line.startswith(("Source:", "Input:"))] == [
        "Source: NiO.d12", "Input: projA/NiO.d12"]
