"""The one materials.db migration of MACE 1.1.7 (contracts/QE.md Q17, DB_ARRAYS.md §5), on a database MACE 1.1.6
wrote.

The first 1.1.7 command that opens a materials.db adds six columns to ``calculations`` (``code`` with the default
'crystal', ``code_version``, ``method_json``, ``method_fingerprint``, ``geometry_source_calc_id``, ``flags_json``)
and the empty ``property_arrays`` table with its unique index; ``PRAGMA user_version`` stays 1, nothing is printed,
and MACE 1.1.6 still reads the file. The tests check:

  (1) the 1.1.6 fixture gains the columns and the table; a second open runs no statement; user_version stays 1;
  (2) its rows read ``code='crystal'`` through ``code_of`` and through every name-keyed reader of the rows;
  (3) a MACE 1.1.6 install still reads the migrated file (only with ``MACE_116_WORKTREE`` set);
  (4) a fresh 1.1.7 database and the upgraded fixture have the same table_xinfo;
  (5) two processes opening one copy at once both succeed and the columns are added once;
  (6) every ``SELECT * FROM calculations`` reader of the product returns the same values on a migrated copy;
  (7) opening prints nothing beyond what the base printed (a fresh database: its one input_settings_json line).

The fixture ``tests/data/db_116/materials.db`` was written by MACE 1.1.6's own ``MaterialDatabase`` (tag v1.1.6;
its sha in ``INDEX.json`` only), with ``INDEX.json`` holding the generator, the versions and the file's sha256.
Regenerating it is a deliberate fixture update, never part of a test run:

    python tests/test_db_migration_117.py --regen --mace-116 <worktree at v1.1.6> --work <folder>
"""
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

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
DATA = HERE / "data" / "db_116"
INDEX = DATA / "INDEX.json"
XZ_OVER = 100 * 1024          # the fixture is committed xz-compressed above this size (brief PQ-G, write set)

# contracts/QE.md Q17, the migration's SQL, in this order (ALTER appends after input_settings_json)
NEW_COLUMNS = (("code", "TEXT", "'crystal'"), ("code_version", "TEXT", None), ("method_json", "TEXT", None),
               ("method_fingerprint", "TEXT", None), ("geometry_source_calc_id", "TEXT", None),
               ("flags_json", "TEXT", None))
NEW_NAMES = tuple(c[0] for c in NEW_COLUMNS)
# DB_ARRAYS.md §5 (place S3) and tests/tools/bench_db_arrays.py ARRAYS_DDL, the measured layout
ARRAY_COLUMNS = (("array_id", "INTEGER", 0, 1), ("material_id", "TEXT", 1, 0), ("calc_id", "TEXT", 0, 0),
                 ("property_name", "TEXT", 1, 0), ("dtype", "TEXT", 0, 0), ("shape", "TEXT", 0, 0),
                 ("codec", "TEXT", 0, 0), ("precision", "TEXT", 0, 0), ("bound", "TEXT", 0, 0),
                 ("sha256", "TEXT", 0, 0), ("data", "BLOB", 1, 0))
# what a fresh database prints: nothing (U-302; until then the input_settings_json column line, because CREATE
# TABLE calculations lacks the column); the new steps add none
FRESH_STDOUT = ""


def _index():
    return json.loads(INDEX.read_text())


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fixture_copy(dest_dir, name="materials.db"):
    """The committed 1.1.6 database, checked against INDEX.json, copied (and decompressed) into ``dest_dir``."""
    info = _index()["db"]
    src = DATA / info["file"]
    assert _sha(src) == info["sha256"], "tests/data/db_116 changed without INDEX.json (regenerate both)"
    dest = Path(dest_dir) / name
    dest.parent.mkdir(parents=True, exist_ok=True)
    if info["file"].endswith(".xz"):
        dest.write_bytes(lzma.decompress(src.read_bytes()))
    else:
        shutil.copyfile(src, dest)
    assert _sha(dest) == info["db_sha256"]
    return dest


def _ro(path):
    conn = sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def xinfo(path, table):
    with _ro(path) as conn:
        return [tuple(r) for r in conn.execute("PRAGMA table_xinfo(%s)" % table)]


def columns(path, table):
    return [r[1] for r in xinfo(path, table)]


def master(path):
    with _ro(path) as conn:
        return sorted(tuple(r) for r in conn.execute("SELECT type, name, tbl_name, sql FROM sqlite_master "
                                                    "WHERE name NOT LIKE 'sqlite_%'"))


def pragma(path, name):
    with _ro(path) as conn:
        return conn.execute("PRAGMA %s" % name).fetchone()[0]


def open_db(path):
    from mace.database.materials import MaterialDatabase
    return MaterialDatabase(str(path), str(Path(path).with_name("structures.db")))


@pytest.fixture
def old_db(tmp_path):
    return fixture_copy(tmp_path / "old")


def _child_env():
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "MACE_116_WORKTREE")}
    env.update(PYTHONPATH=str(REPO_ROOT), PYTHONNOUSERSITE="1", MPLBACKEND="Agg")
    return env


def _run_child(code, cwd, env=None, stdin=None):
    return subprocess.run([sys.executable, "-c", code], cwd=str(cwd), env=env or _child_env(), input=stdin,
                          capture_output=True, text=True, timeout=120)


# ------------------------------------------------------------------ the fixture itself
def test_fixture_is_a_116_database():
    idx = _index()
    head = idx["header"]
    assert head["tag"] == "v1.1.6" and len(head["tag_sha"]) == 40
    assert head["generator"].startswith("python tests/test_db_migration_117.py --regen --mace-116")
    info = idx["db"]
    assert (DATA / info["file"]).stat().st_size == info["bytes"]
    assert info["file"] == ("materials.db.xz" if info["db_bytes"] > XZ_OVER else "materials.db")


def test_fixture_holds_the_116_schema(old_db):
    # v1.1.6:mace/database/materials.py:87-222 (the tables) and :259-288 (_apply_migrations)
    assert columns(old_db, "calculations")[-1] == "input_settings_json"     # 1.1.6's last ALTER (:271-273)
    assert not set(NEW_NAMES) & set(columns(old_db, "calculations"))
    names = {r[1] for r in master(old_db)}
    assert "property_arrays" not in names and "material_aliases" not in names
    assert {"materials", "calculations", "properties", "property_blobs", "files"} <= names
    assert pragma(old_db, "user_version") == 1
    with _ro(old_db) as conn:
        counts = {t: conn.execute("SELECT COUNT(*) FROM %s" % t).fetchone()[0]
                  for t in ("materials", "calculations", "properties", "property_blobs")}
        with_settings = conn.execute("SELECT COUNT(*) FROM calculations "
                                     "WHERE input_settings_json IS NOT NULL").fetchone()[0]
    assert counts == _index()["counts"]
    assert counts["calculations"] >= 3 and counts["property_blobs"] >= 1 and with_settings >= 1


# ------------------------------------------------------------------ (1) the migration, idempotent
def test_fixture_gains_the_columns_and_the_table(old_db):
    before = xinfo(old_db, "calculations")
    open_db(old_db)
    after = xinfo(old_db, "calculations")
    assert after[:len(before)] == before                       # the 1.1.6 columns untouched, in place
    n = len(before)
    assert after[n:] == [(n + i, name, typ, 0, dflt, 0, 0) for i, (name, typ, dflt) in enumerate(NEW_COLUMNS)]
    assert [(r[1], r[2], r[3], r[5]) for r in xinfo(old_db, "property_arrays")] == list(ARRAY_COLUMNS)
    idx = {r[1]: r for r in master(old_db)}["idx_property_arrays_key"]
    assert idx[0] == "index" and idx[2] == "property_arrays"
    assert "UNIQUE" in idx[3] and "ifnull(calc_id, '')" in idx[3]
    with _ro(old_db) as conn:
        assert conn.execute("SELECT COUNT(*) FROM property_arrays").fetchone()[0] == 0
        unique = [r for r in conn.execute("PRAGMA index_list(property_arrays)") if r[1] == "idx_property_arrays_key"]
    assert unique and unique[0][2] == 1
    assert pragma(old_db, "user_version") == 1                 # 1.1.6 compares with < (QE.md O12)


def test_second_open_runs_no_statement(old_db, monkeypatch):
    from mace.database.materials import MaterialDatabase
    open_db(old_db)
    schema, cols = pragma(old_db, "schema_version"), xinfo(old_db, "calculations")
    entered = []
    real = MaterialDatabase.transaction
    monkeypatch.setattr(MaterialDatabase, "transaction", lambda self: entered.append(1) or real(self))
    open_db(old_db)
    assert entered == []                                       # no write transaction on an up-to-date file
    assert pragma(old_db, "schema_version") == schema          # the schema cookie: no DDL ran
    assert xinfo(old_db, "calculations") == cols


def test_the_migration_writes_no_row(old_db):
    def snapshot(path):
        with _ro(path) as conn:
            return {t: [tuple(r) for r in conn.execute("SELECT * FROM %s ORDER BY rowid" % t)]
                    for t in ("materials", "properties", "property_blobs", "files")}
    before = snapshot(old_db)
    open_db(old_db)
    assert snapshot(old_db) == before
    assert not list(old_db.parent.glob("*backup*"))           # additive: no backup taken


# ------------------------------------------------------------------ (2) old rows are CRYSTAL rows
def _readers(db, path):
    """Every name-keyed reader of a calculations row (PQ-G §0.5): label -> rows (dicts)."""
    from types import SimpleNamespace
    from mace.cluster import totals
    from mace.queue import budget
    from mace.queue.manager import EnhancedCrystalQueueManager
    from mace.workflow import status
    calcs = db.get_all_calculations()
    wid = next(json.loads(c["settings_json"])["workflow_id"] for c in calcs if c["settings_json"])
    out = {
        "materials.get_all_calculations": calcs,
        "materials.get_calculations_by_status": db.get_calculations_by_status(),
        "materials.get_recent_calculations": db.get_recent_calculations(limit=50),
        "materials.get_calculation": [db.get_calculation(c["calc_id"]) for c in calcs],
        "materials.get_calculations_by_material": [r for m in sorted({c["material_id"] for c in calcs})
                                                   for r in db.get_calculations_by_material(m)],
        "materials.get_material_calculations": [r for m in sorted({c["material_id"] for c in calcs})
                                                for r in db.get_material_calculations(m)],
        "materials.get_calculation_by_slurm_id": [db.get_calculation_by_slurm_id(c["slurm_job_id"])
                                                  for c in calcs if c["slurm_job_id"]],
        "cluster.totals._db_rows": [totals._db_rows(path, c["slurm_job_id"])["me"]
                                    for c in calcs if c["slurm_job_id"]],
        "workflow.status.read_rows": status.read_rows(path, wid),
        "queue.manager._find_calculation_by_output_file": [
            EnhancedCrystalQueueManager._find_calculation_by_output_file(SimpleNamespace(db=db), c["output_file"])
            for c in calcs if c["output_file"]],
        "queue.budget.held_rows": budget.held_rows(path),
    }
    return out


def test_old_rows_read_code_crystal(old_db):
    from mace.core.run import RunRecord, code_of
    db = open_db(old_db)
    seen = 0
    for label, rows in _readers(db, old_db).items():
        for row in rows:
            if "calc_id" not in getattr(row, "keys", lambda: ())():
                continue                                       # budget.held_rows gives Candidates, not rows
            assert row["code"] == "crystal", label             # the column default (QE.md Q17)
            assert code_of(row) == "crystal", label
            assert RunRecord.from_row(row).code == "crystal", label
            assert all(row[c] is None for c in NEW_NAMES[1:]), label
            seen += 1
    assert seen >= 3 * 4
    with _ro(old_db) as conn:
        assert conn.execute("SELECT COUNT(*) FROM calculations WHERE code IS NOT 'crystal'").fetchone()[0] == 0


# ------------------------------------------------------------------ (3) MACE 1.1.6 still reads it
LIVE_116 = os.environ.get("MACE_116_WORKTREE")

READ_116 = r"""
import json, sys
from mace.database.materials import MaterialDatabase
db = MaterialDatabase(sys.argv[1], sys.argv[2])
mats = db.get_all_materials() if hasattr(db, "get_all_materials") else []
out = {"calcs": db.get_all_calculations(),
       "props": {m: db.get_material_properties(m) for m in sorted({c["material_id"] for c in db.get_all_calculations()})},
       "materials": mats}
print(json.dumps(out, sort_keys=True, default=str))
"""


@pytest.mark.skipif(not LIVE_116, reason="set MACE_116_WORKTREE to a v1.1.6 worktree")
def test_mace_116_reads_the_migrated_file(tmp_path):
    wt = Path(LIVE_116).resolve()
    head = subprocess.run(["git", "-C", str(wt), "rev-parse", "HEAD"], capture_output=True, text=True,
                          check=True).stdout.strip()
    assert head == _index()["header"]["tag_sha"], "MACE_116_WORKTREE is not at the fixture's v1.1.6 commit"
    plain = fixture_copy(tmp_path / "plain")
    migrated = fixture_copy(tmp_path / "migrated")
    open_db(migrated)
    assert "code" in columns(migrated, "calculations")
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env.update(PYTHONPATH=str(wt), PYTHONNOUSERSITE="1", MPLBACKEND="Agg")

    def read(db):
        r = subprocess.run([sys.executable, "-c", READ_116, str(db), str(db.with_name("structures.db"))],
                           cwd=str(db.parent), env=env, capture_output=True, text=True, timeout=120)
        assert r.returncode == 0, r.stderr
        assert r.stdout.count("\n") == 1, r.stdout             # 1.1.6 prints no migration line either
        return json.loads(r.stdout)

    a, b = read(plain), read(migrated)
    keep = set(a["calcs"][0])
    assert [{k: v for k, v in c.items() if k in keep} for c in b["calcs"]] == a["calcs"]
    assert b["props"] == a["props"] and b["materials"] == a["materials"]
    assert a["props"]["diamond"] and a["props"]["hBN"]

    def cli(db, *args):
        r = subprocess.run([sys.executable, str(wt / "mace_cli"), "database", "--db-path", str(db), *args],
                           cwd=str(db.parent), env=env, capture_output=True, text=True, timeout=300)
        assert r.returncode == 0, (args, r.stdout[-2000:], r.stderr[-2000:])
        return r.stdout.replace(str(db.parent), "@DIR@")

    for args in (("--action", "stats"), ("--action", "query"),
                 ("--action", "properties", "--material-id", "diamond")):
        assert cli(migrated, *args) == cli(plain, *args), args


def test_a_read_only_116_file_still_opens(old_db):
    """The base opens a read-only 1.1.6 file (nothing to write); 1.1.7 reads it as it is, rows as CRYSTAL's."""
    from mace.core.run import code_of
    os.chmod(old_db, 0o444)
    try:
        if os.access(old_db, os.W_OK):
            pytest.skip("this user can write a read-only file (root)")
        db = open_db(old_db)
        rows = db.get_all_calculations()
        assert rows and all(code_of(r) == "crystal" for r in rows)
        assert "code" not in columns(old_db, "calculations")
    finally:
        os.chmod(old_db, 0o644)


# ------------------------------------------------------------------ (4) fresh and upgraded alike
def test_fresh_and_upgraded_have_the_same_tables(old_db, tmp_path):
    fresh = tmp_path / "fresh" / "materials.db"
    fresh.parent.mkdir()
    open_db(fresh)
    open_db(old_db)
    for table in ("calculations", "property_arrays"):
        assert xinfo(fresh, table) == xinfo(old_db, table), table
    pick = lambda p: [r for r in master(p) if r[2] == "property_arrays"]  # noqa: E731
    assert pick(fresh) == pick(old_db)
    assert pragma(fresh, "user_version") == pragma(old_db, "user_version") == 1


# ------------------------------------------------------------------ (5) two processes at once
OPEN_ONE = r"""
import json, sys
sys.stdin.readline()                       # the parent releases both children together
from mace.database.materials import MaterialDatabase
MaterialDatabase(sys.argv[1], sys.argv[2])
import sqlite3
print(json.dumps([r[1] for r in sqlite3.connect(sys.argv[1]).execute("PRAGMA table_info(calculations)")]))
"""


def test_two_processes_open_one_old_file(old_db):
    # imports done before the go line, so both children reach the migration together
    code = "import mace.database.materials\n" + OPEN_ONE
    kids = [subprocess.Popen([sys.executable, "-c", code, str(old_db), str(old_db.with_name("structures.db"))],
                             cwd=str(old_db.parent), env=_child_env(), stdin=subprocess.PIPE,
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) for _ in range(2)]
    for k in kids:
        k.stdin.write("go\n")
        k.stdin.flush()
    results = [k.communicate(timeout=120) for k in kids]
    for k, (out, err) in zip(kids, results):
        assert k.returncode == 0, err
        assert "duplicate column" not in err
    cols = columns(old_db, "calculations")
    assert all(cols.count(c) == 1 for c in NEW_NAMES)
    assert cols[-len(NEW_NAMES):] == list(NEW_NAMES)
    for out, _ in results:
        assert json.loads(out.strip().splitlines()[-1]) == cols


# ------------------------------------------------------------------ (6) positional-reader guard
def test_every_reader_returns_the_same_values(tmp_path, monkeypatch):
    from mace.database.materials import MaterialDatabase
    plain = fixture_copy(tmp_path / "plain")
    migrated = fixture_copy(tmp_path / "migrated")
    with monkeypatch.context() as m:                           # the same code without the new step
        m.setattr(MaterialDatabase, "_migrate_117", lambda self: False)
        before = _readers(open_db(plain), plain)
    assert "code" not in columns(plain, "calculations")
    after = _readers(open_db(migrated), migrated)
    assert "code" in columns(migrated, "calculations")

    def drop(rows):
        return [{k: v for k, v in r.items() if k not in NEW_NAMES} if isinstance(r, dict) else r for r in rows]
    assert set(after) == set(before)
    for label in before:
        assert drop(after[label]) == before[label], label
        assert len(before[label]) or label == "queue.budget.held_rows", label


# ------------------------------------------------------------------ (7) silence
OPEN_PRINT = r"""
import sys
from mace.database.materials import MaterialDatabase
for stream in (sys.stdout, sys.stderr):    # what the import prints (without ASE: its warning) comes before
    stream.write("@OPEN@\n")
    stream.flush()
MaterialDatabase(sys.argv[1], sys.argv[2])
"""


def _open_output(db):
    r = subprocess.run([sys.executable, "-c", OPEN_PRINT, str(db), str(db.with_name("structures.db"))],
                       cwd=str(db.parent), env=_child_env(), capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    return tuple(s.split("@OPEN@\n", 1)[1] for s in (r.stdout, r.stderr))


def test_opening_prints_what_the_base_printed(old_db, tmp_path):
    fresh = tmp_path / "fresh" / "materials.db"
    fresh.parent.mkdir()
    # an old file says its one schema line on stderr (U-303)
    for db, expected in ((fresh, (FRESH_STDOUT, "")), (old_db, ("", f"{old_db}: updated to the current schema\n"))):
        assert _open_output(db) == expected, db
        assert "property_arrays" in {x[1] for x in master(db)}
    # and the second open of each prints nothing at all
    for db in (fresh, old_db):
        assert _open_output(db) == ("", "")


# ------------------------------------------------------------------ the one-row write helper
def test_store_run_columns_writes_only_the_six(old_db):
    db = open_db(old_db)
    calc = db.get_all_calculations()[0]
    db.store_run_columns(calc["calc_id"], code="qe", code_version="7.4.1", flags_json='{"hand_written":true}')
    row = db.get_calculation(calc["calc_id"])
    assert (row["code"], row["code_version"], row["flags_json"]) == ("qe", "7.4.1", '{"hand_written":true}')
    assert {k: v for k, v in row.items() if k not in NEW_NAMES} == {k: v for k, v in calc.items()
                                                                     if k not in NEW_NAMES}
    with pytest.raises(ValueError):
        db.store_run_columns(calc["calc_id"], status="failed")
    with pytest.raises(KeyError):
        db.store_run_columns("no-such-calc", code="qe")


# ------------------------------------------------------------------ the listed-change pin's adapter
def listed_case(text, what):
    """The adapter of tests/data/listed_changes/PQ-db-migration.json: ``text`` is the fixture folder
    (tests/data/db_116); ``what`` one of new_columns (the calculations columns after input_settings_json),
    new_tables (tables beyond 1.1.6's), user_version, old_rows_code (the codes of the 1.1.6 rows, through
    code_of) and fresh_stdout (what opening a new database prints)."""
    import contextlib
    import io
    import tempfile
    from mace.core.run import code_of
    assert (REPO_ROOT / text).resolve() == DATA.resolve(), text
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        if what == "fresh_stdout":
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                open_db(tmp / "materials.db")
            return buf.getvalue()
        path = fixture_copy(tmp)
        tables_116 = {r[1] for r in master(path) if r[0] == "table"}
        db = open_db(path)
        if what == "new_columns":
            cols = columns(path, "calculations")
            return cols[cols.index("input_settings_json") + 1:]
        if what == "new_tables":
            return sorted({r[1] for r in master(path) if r[0] == "table"} - tables_116)
        if what == "user_version":
            return pragma(path, "user_version")
        if what == "old_rows_code":
            return sorted({code_of(r) for r in db.get_all_calculations()})
    raise ValueError("unknown case %r" % what)


# ------------------------------------------------------------------ regeneration (never part of a test run)
WRITE_116 = r"""
import json, sys
from pathlib import Path
from mace.database.materials import MaterialDatabase
from mace.utils.settings_extractor import extract_and_store_input_settings

work, suite = Path(sys.argv[1]), Path(sys.argv[2])
dbp = work / "materials.db"
db = MaterialDatabase(str(dbp), str(work / "structures.db"))
# fixture values: the tests compare what 1.1.6 and 1.1.7 read back, never these numbers
db.create_material("diamond", "C2", space_group=227, dimensionality="CRYSTAL", source_type="cif",
                   source_file="diamond_opt.cif", metadata={"origin": "examples/suite/2-dense-3d/diamond"})
db.create_material("hBN", "BN", space_group=187, dimensionality="SLAB", source_type="d12",
                   source_file="hBN_opt.d12")
db.create_material("mgo", "MgO", space_group=225, dimensionality="CRYSTAL", source_type="cif",
                   source_file="mgo.cif")
wf = {"workflow_id": "workflow_fixture_116"}
opt = db.create_calculation("diamond", "OPT", input_file="diamond_opt.d12", work_dir=str(work / "diamond_opt"),
                            settings=wf)
db.update_calculation_status(opt, "completed", slurm_job_id="5001", output_file="diamond_opt.out", exit_code=0)
assert extract_and_store_input_settings(opt, suite / "2-dense-3d/diamond/OPT/diamond_opt.d12", str(dbp))
sp = db.create_calculation("diamond", "SP", input_file="diamond_sp.d12", work_dir=str(work / "diamond_sp"),
                           settings=wf, prerequisite_calc_id=opt)
db.update_calculation_status(sp, "completed", slurm_job_id="5002", output_file="diamond_sp.out", exit_code=0)
freq = db.create_calculation("mgo", "FREQ", input_file="mgo_freq.d12", work_dir=str(work / "mgo_freq"))
db.update_calculation_status(freq, "running", slurm_job_id="5003", output_file="mgo_freq.out")
hbn = db.create_calculation("hBN", "OPT", input_file="hBN_opt.d12", work_dir=str(work / "hBN_opt"))
db.update_calculation_status(hbn, "failed", slurm_job_id="5004", output_file="hBN_opt.out", exit_code=1,
                             error_type="scf_convergence", error_message="SCF not converged")
for name, value, cat, unit in (("total_energy_au", -75.83516, "energy", "Hartree"),
                               ("total_energy_ev", -2063.580, "energy", "eV"),
                               ("primitive_a", 2.5212, "lattice", "Å"),
                               ("space_group_number", 227, "crystallographic", "number"),
                               ("magnetic_classification", "non_magnetic", "electronic", "category"),
                               ("atomic_positions", [{"element": "C", "x": 0.0, "y": 0.0, "z": 0.0}],
                                "structural", "coordinates")):
    db.store_material_property("diamond", name, value, cat, calc_id=opt, property_unit=unit,
                               extractor_script="crystal_property_extractor.py")
db.store_material_property("diamond", "band_gap", 5.4, "electronic", calc_id=sp, property_unit="eV",
                           extractor_script="crystal_property_extractor.py")
db.store_material_property("hBN", "layer_group_number", 78, "crystallographic", calc_id=hbn, property_unit="number",
                           extractor_script="crystal_property_extractor.py")
db.store_material_property("diamond", "neighbor_analysis", {"C": {"C": [1.544, 4]}}, "structural", calc_id=opt,
                           property_unit="JSON", extractor_script="crystal_property_extractor.py", blob=True)
db.add_file_record(opt, "output", "diamond_opt.out", str(work / "diamond_opt" / "diamond_opt.out"))
del db
import sqlite3
conn = sqlite3.connect(str(dbp))
print(json.dumps({"journal_mode": conn.execute("PRAGMA journal_mode").fetchone()[0],
                  "checkpoint": conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()}))
conn.close()
"""


def regen(mace116, work):
    import datetime
    mace116, work = Path(mace116).resolve(), Path(work).resolve()
    if work.exists() and any(work.iterdir()):
        raise SystemExit("--work must be a new or empty folder: %s" % work)
    work.mkdir(parents=True, exist_ok=True)
    sha = subprocess.run(["git", "-C", str(mace116), "rev-parse", "HEAD"], capture_output=True, text=True,
                         check=True).stdout.strip()
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env.update(PYTHONPATH=str(mace116), PYTHONNOUSERSITE="1", MPLBACKEND="Agg")
    r = subprocess.run([sys.executable, "-c", WRITE_116, str(work), str(mace116 / "examples" / "suite")],
                       cwd=str(work), env=env, capture_output=True, text=True, timeout=600)
    sys.stdout.write(r.stdout)
    sys.stderr.write(r.stderr)
    if r.returncode != 0:
        raise SystemExit("the v1.1.6 worktree could not write the fixture (exit %d)" % r.returncode)
    db = work / "materials.db"
    for extra in (db.with_name(db.name + "-wal"), db.with_name(db.name + "-shm")):
        if extra.exists() and extra.stat().st_size and extra.name.endswith("-wal"):
            raise SystemExit("the WAL was not checkpointed: %s" % extra)
    raw = db.read_bytes()
    DATA.mkdir(parents=True, exist_ok=True)
    for old in ("materials.db", "materials.db.xz"):
        if (DATA / old).exists():
            (DATA / old).unlink()
    if len(raw) > XZ_OVER:
        name, payload = "materials.db.xz", lzma.compress(raw, preset=9)
    else:
        name, payload = "materials.db", raw
    (DATA / name).write_bytes(payload)
    with sqlite3.connect(str(db)) as conn:
        counts = {t: conn.execute("SELECT COUNT(*) FROM %s" % t).fetchone()[0]
                  for t in ("materials", "calculations", "properties", "property_blobs")}
        uv = conn.execute("PRAGMA user_version").fetchone()[0]
    header = {"tag": "v1.1.6", "tag_sha": sha,
              "generator": "python tests/test_db_migration_117.py --regen --mace-116 <worktree at v1.1.6> "
                           "--work <folder>",
              "python": sys.version.split()[0], "sqlite": sqlite3.sqlite_version,
              "date": datetime.date.today().isoformat(), "child": json.loads(r.stdout.strip().splitlines()[-1])}
    index = {"header": header,
             "db": {"file": name, "bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest(),
                    "db_bytes": len(raw), "db_sha256": hashlib.sha256(raw).hexdigest(), "user_version": uv},
             "counts": counts}
    INDEX.write_text(json.dumps(index, indent=1) + "\n")
    print("fixture:", DATA / name, len(payload), "bytes")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--regen", action="store_true", required=True)
    ap.add_argument("--mace-116", required=True)
    ap.add_argument("--work", required=True)
    a = ap.parse_args()
    regen(a.mace_116, a.work)
