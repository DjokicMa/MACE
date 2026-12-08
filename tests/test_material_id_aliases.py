"""P4-D2 (B18): the fallback material id no longer hashes where the project sits.

A calculation whose name matches a material of another structure gets "<id>_<folder>"; when that
is taken by yet another structure, it got "<id>_<folder>_<sha1 of the folder's absolute path>[:6]",
so the same project gave other ids on another machine. Now the six digits hash the structure
(reduced formula and space group, `mace.core.identity.short_hash`). An older database keeps its
ids: a new calculation proven to belong to one of them joins it, the new form is recorded in a
`material_aliases` table (created with the first alias, so a fresh database has none and
`PRAGMA user_version` stays), and every read getter, the CLI and the GUI find the material by
either id. Writes never resolve.

Outputs: example-suite SP outputs (diamond, hBN, polyacetylene) under one name, decompressed into
tmp_path; never the corpus. The structure reader needs ase.
"""
import hashlib
import io
import lzma
import os
import sqlite3
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest

from helpers import REPO_ROOT

OLDER = "daa5468e"   # the 1.1.5 base: tests may name only it and its ancestors (test_oracle_commits_reachable)
SUITE = REPO_ROOT / "examples" / "suite"
SP = {"diamond": "2-dense-3d/diamond/SP/diamond_sp.out.xz",
      "hBN": "3-slab-2d/hBN/SP/hBN_sp.out.xz",
      "polyacetylene": "4-polymer-1d/polyacetylene/SP/polyacetylene_sp.out.xz"}
# one name, three structures: the third shares the second's folder name ("B") one level down
LAYOUT = (("A", "diamond"), ("B", "hBN"), ("X/B", "polyacetylene"))
REASON = "the build tells structures apart with the structure reader, which needs ase"


def _env():
    e = {k: v for k, v in os.environ.items()
         if k not in ("COLORTERM", "TERM", "NO_COLOR", "MACE_HOME", "PYTHONPATH", "MACE_DB_JOURNAL",
                      "MACE_DB_LOCKING")}
    e["OMP_NUM_THREADS"] = "1"
    return e


def _out(dest, which):
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(lzma.decompress((SUITE / SP[which]).read_bytes()))
    return dest


def _project(root):
    return [_out(root / sub / "mat_sp.out", which) for sub, which in LAYOUT]


def _db(path):
    from mace.database.materials import MaterialDatabase
    path.mkdir(parents=True, exist_ok=True)
    return MaterialDatabase(str(path / "materials.db"), str(path / "structures.db"))


def _register(db, outs):
    from mace.database.populate_completed_jobs import populate_database, scan_for_completed_calculations
    calcs = scan_for_completed_calculations(Path(outs[0]).parent, files=outs)
    assert [c["material_id"] for c in calcs] == ["mat"] * len(outs)
    populate_database(calcs, db)


def _q(path, sql, *a):
    c = sqlite3.connect(str(path))
    try:
        return c.execute(sql, a).fetchall()
    finally:
        c.close()


def _by_folder(dbfile, root):
    return {Path(o).parent.relative_to(root).as_posix(): m
            for m, o in _q(dbfile, "SELECT material_id, output_file FROM calculations")}


def _path_hash(folder):
    return hashlib.sha1(str(Path(folder).resolve()).encode()).hexdigest()[:6]


def _old_build(monkeypatch, tmp_path):
    """A database as an older MACE built it: the first structure ``mat``, the second ``mat_B``, the third's
    id hashes its folder's path, and no material records ``split_from``."""
    from mace.core import names
    root = tmp_path / "proj"
    outs = _project(root)
    old = f"mat_B_{_path_hash(root / 'X' / 'B')}"
    older = {"A": "mat", "B": "mat_B", "X/B": old}
    real = names._distinct

    def as_older(pairs, taken, *a):
        got, kind = real(pairs, taken, *a)
        return {o: older[Path(o).parent.relative_to(root).as_posix()] for o in got}, kind
    monkeypatch.setattr(names, "_distinct", as_older)
    db = _db(tmp_path)
    _register(db, outs)
    monkeypatch.setattr(names, "_distinct", real)
    _q_write(db.db_path, "UPDATE materials SET metadata_json = NULL WHERE metadata_json LIKE ?", '%"split_from"%')
    assert _by_folder(db.db_path, root) == older
    return db, root, old


def _tables(dbfile):
    return {r[0] for r in _q(dbfile, "SELECT name FROM sqlite_master WHERE type = 'table'")}


def _rows(dbfile):
    return {t: sorted(map(tuple, _q(dbfile, f"SELECT * FROM {t}")), key=repr)
            for t in ("materials", "calculations", "properties")}


def test_second_candidate_is_the_same_in_two_folders(tmp_path):
    pytest.importorskip("ase", reason=REASON)
    ids = []
    for where in ("one", "two/deeper"):
        root = tmp_path / where / "proj"
        db = _db(tmp_path / where)
        _register(db, _project(root))
        ids.append(_by_folder(db.db_path, root))
    # three structures of one name are each named by their folders (the two "B" by one level more)
    assert ids[0] == ids[1] == {"A": "mat_proj-A", "B": "mat_proj-B", "X/B": "mat_X-B"}


def test_a_fresh_database_gets_no_alias_table(tmp_path):
    pytest.importorskip("ase", reason=REASON)
    from mace.database.materials import SCHEMA_VERSION
    db = _db(tmp_path)
    _register(db, _project(tmp_path / "proj"))
    assert "material_aliases" not in _tables(db.db_path)
    assert _q(db.db_path, "PRAGMA user_version") == [(SCHEMA_VERSION,)] == [(1,)]


def _new_output(root):
    """A new run in the third structure's folder (another file name, the same structure)."""
    return _out(root / "X" / "B" / "mat_sp2.out", "polyacetylene")


def test_an_old_database_keeps_its_ids_and_gets_an_alias(tmp_path, monkeypatch):
    pytest.importorskip("ase", reason=REASON)
    db, root, old = _old_build(monkeypatch, tmp_path)
    # a look-alike whose suffix happens to be hex, of the same structure, in the same folder name
    db.create_material("mat_B_beaded", "Unknown")
    db.create_calculation("mat_B_beaded", "SP", work_dir=str(root / "X" / "B"))
    _q_write(db.db_path, "UPDATE calculations SET output_file = ? WHERE material_id = 'mat_B_beaded'",
             str(root / "X" / "B" / "mat_sp.out"))
    before = _rows(db.db_path)
    version = _q(db.db_path, "PRAGMA user_version")
    _register(db, [_new_output(root)])
    after = _rows(db.db_path)
    for table in before:            # every existing row unchanged, ids and all
        assert set(before[table]) <= set(after[table]), table
    assert len(after["calculations"]) == len(before["calculations"]) + 1
    assert len(after["materials"]) == len(before["materials"])
    new = [r for r in after["calculations"] if r not in before["calculations"]]
    calc = dict(zip([d[1] for d in _q(db.db_path, "PRAGMA table_info(calculations)")], new[0]))
    assert calc["material_id"] == old and calc["calc_id"].startswith(old + "_SP_")
    aliases = _q(db.db_path, "SELECT alias, material_id, reason FROM material_aliases")
    assert len(aliases) == 1 and aliases[0][1] == old and aliases[0][0].startswith("mat_B_")
    assert aliases[0][0] not in (old, "mat_B_beaded") and "1.1.7" in aliases[0][2]
    assert db.resolve_material_id(aliases[0][0]) == old
    assert db.resolve_material_id("mat_B_beaded") == "mat_B_beaded"
    assert _q(db.db_path, "PRAGMA user_version") == version
    # registering again changes nothing
    snapshot = (_rows(db.db_path), _q(db.db_path, "SELECT * FROM material_aliases"))
    _register(db, [root / "X" / "B" / "mat_sp2.out"])
    assert (_rows(db.db_path), _q(db.db_path, "SELECT * FROM material_aliases")) == snapshot
    db.add_material_alias(aliases[0][0], old, "again")
    assert _q(db.db_path, "SELECT alias, material_id, reason FROM material_aliases") == aliases


def _q_write(path, sql, *a):
    c = sqlite3.connect(str(path))
    try:
        with c:
            c.execute(sql, a)
    finally:
        c.close()


def test_an_unprovable_old_id_is_left_alone(tmp_path, monkeypatch):
    """The old id's outputs are gone: nothing is aliased, the new id is used (best effort)."""
    pytest.importorskip("ase", reason=REASON)
    db, root, old = _old_build(monkeypatch, tmp_path)
    (root / "X" / "B" / "mat_sp.out").unlink()
    _register(db, [_new_output(root)])
    mats = {m for (m,) in _q(db.db_path, "SELECT material_id FROM materials")}
    assert old in mats and "material_aliases" not in _tables(db.db_path)
    new = [m for f, m in _q(db.db_path, "SELECT output_file, material_id FROM calculations")
           if f.endswith("mat_sp2.out")]
    # mat_B is another structure's: the names' hash form
    assert new and new[0] != old and new[0].startswith("mat_s") and len(new[0]) == len("mat_s") + 6


def _aliased(tmp_path, monkeypatch):
    db, root, old = _old_build(monkeypatch, tmp_path)
    _register(db, [_new_output(root)])
    alias = _q(db.db_path, "SELECT alias FROM material_aliases")[0][0]
    calc = _q(db.db_path, "SELECT calc_id FROM calculations WHERE material_id = ? ORDER BY calc_id", old)[0][0]
    db.store_material_property(old, "test_alias_value", 1.25, "General", calc_id=calc, property_unit="eV")
    return db, root, old, alias


def test_every_read_getter_takes_either_id(tmp_path, monkeypatch):
    pytest.importorskip("ase", reason=REASON)
    db, _, old, alias = _aliased(tmp_path, monkeypatch)
    calls = [
        lambda m: db.get_calculations_by_status(material_id=m),
        lambda m: db.get_material(m),
        lambda m: db.get_material_calculations(m),
        lambda m: db.get_calculations_by_material(m),
        lambda m: db.get_workflow_instances_by_material(m),
        lambda m: db.get_material_calculation_summary(m),
        lambda m: db.get_material_properties(m),
        lambda m: db.filter_properties(["test_alias_value > 1"], material_id=m),
        lambda m: db.analyze_missing_data([m])["summary"],
    ]
    for n, call in enumerate(calls):
        assert call(alias) == call(old), n
    assert db.get_material(alias)["material_id"] == old
    assert len(db.get_material_calculations(alias)) == 2
    assert [p["property_name"] for p in db.get_material_properties(alias)] == ["test_alias_value"]
    assert db.get_material("mat_B_nosuch") is None
    # writes never resolve: a calculation created under the alias is not filed under the old id
    n_old = len(db.get_calculations_by_material(old))
    try:
        db.create_calculation(alias, "SP")
    except sqlite3.IntegrityError:
        pass
    assert len(db.get_calculations_by_material(old)) == n_old


def test_cli_and_gui_find_the_material_by_its_alias(tmp_path, monkeypatch):
    pytest.importorskip("ase", reason=REASON)
    db, _, old, alias = _aliased(tmp_path, monkeypatch)
    # the properties header (and its Formula line) is printed only when the material's properties are found
    for action, shows in (("query", f"Material: {old}"), ("properties", "Formula: ")):
        p = subprocess.run([sys.executable, str(REPO_ROOT / "mace_cli"), "--no-banner", "database",
                            "--action", action, "--material-id", alias, "--db-path", str(db.db_path)],
                           capture_output=True, text=True, env=_env(), cwd=str(tmp_path), timeout=300)
        text = p.stdout + p.stderr
        assert p.returncode == 0, text[-3000:]
        assert shows in text and "not found" not in text, (action, text[-3000:])
    from mace.gui import db as gdb
    got = gdb.material(db.db_path, alias)
    assert got["material"]["material_id"] == old and len(got["calculations"]) == 2
    assert gdb.count(db.db_path, gdb.Filters(q=alias)) == 1
    assert [r["material_id"] for r in gdb.page(db.db_path, filters=gdb.Filters(q=alias))["rows"]] == [old]
    assert gdb.count(db.db_path, gdb.Filters(q="mat_B_")) == 1         # the old id, found once
    with pytest.raises(KeyError):
        gdb.material(db.db_path, "mat_B_nosuch")



def test_input_settings_query_takes_either_id(tmp_path, monkeypatch, capsys):
    """query_material_input_settings reads calculations with its own SELECT: it resolves first."""
    pytest.importorskip("ase", reason=REASON)
    db, _, old, alias = _aliased(tmp_path, monkeypatch)
    _q_write(db.db_path, "UPDATE calculations SET input_settings_json = ? WHERE material_id = ?",
             '{"crystal_keywords": ["DFT"]}', old)
    monkeypatch.chdir(tmp_path)
    from mace.database.query.queries import query_material_input_settings
    for m in (old, alias):
        query_material_input_settings(m, str(db.db_path))
        assert "Found 2 calculations with input settings" in capsys.readouterr().out, m

def test_gui_search_without_the_table(tmp_path):
    """A database with no alias table is searched as before (no error)."""
    from mace.gui import db as gdb
    from mace.database.materials import MaterialDatabase
    m = MaterialDatabase(str(tmp_path / "materials.db"), str(tmp_path / "structures.db"))
    m.create_material("graphene", "C")
    assert "material_aliases" not in _tables(m.db_path)
    assert gdb.count(m.db_path, gdb.Filters(q="graph")) == 1
    assert gdb.material(m.db_path, "graphene")["material"]["material_id"] == "graphene"
    assert m.resolve_material_id("graphene") == "graphene"


def _older_export(tmp_path):
    """1.1.5's mace/ and the deck modules it loads (git archive), or skip where its commit is not in
    the clone (CI's depth 1)."""
    try:
        blob = subprocess.run(["git", "-C", str(REPO_ROOT), "archive", "--format=tar", OLDER, "mace",
                               "Crystal_d12", ":(glob)Crystal_d3/*.py"],
                              capture_output=True, timeout=120).stdout
    except (OSError, subprocess.SubprocessError):
        blob = b""
    if not blob:
        pytest.skip(f"the 1.1.5 commit {OLDER} is not in this clone")
    dest = tmp_path / "older"
    with tarfile.open(fileobj=io.BytesIO(blob)) as tar:
        tar.extractall(dest, **({"filter": "data"} if hasattr(tarfile, "data_filter") else {}))
    return dest


def _older_run(export, code, *args):
    p = subprocess.run([sys.executable, "-c", code, *map(str, args)], capture_output=True, text=True,
                       env=dict(_env(), PYTHONPATH=str(export)), cwd=str(export), timeout=600)
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    return p.stdout


OLDER_OPEN = """
import sys
from mace.database.materials import MaterialDatabase
db = MaterialDatabase(sys.argv[1], sys.argv[2])
print(db.get_material(sys.argv[3])['material_id'], len(db.get_calculations_by_material(sys.argv[3])))
"""


def test_an_older_mace_opens_the_database_after_an_alias(tmp_path, monkeypatch):
    """A database with an old path-hashed id gets an alias; 1.1.5's own code still opens it by that id."""
    pytest.importorskip("ase", reason=REASON)
    export = _older_export(tmp_path)
    db, root, old = _old_build(monkeypatch, tmp_path)
    _register(db, [_new_output(root)])
    assert [m for (m,) in _q(db.db_path, "SELECT material_id FROM material_aliases")] == [old]
    assert _older_run(export, OLDER_OPEN, db.db_path, tmp_path / "structures.db", old).split() == [old, "2"]
