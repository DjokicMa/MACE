"""Golden item 6 (extraction JSON, fresh materials.db dump, provenance rows,
schema and registry) and the pure tests of its canonical helpers."""
import hashlib
import json
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from corpus_golden import item_06 as I
from corpus_golden.run import golden_params

TS = "20261028_101112345"
VERSION = "9.9.9"


@pytest.mark.parametrize("case_id", golden_params(6))
def test_item_06(case_id, golden):
    golden.check(6, case_id)


# ---------------------------------------------------------------- helpers

def _db(*ddl):
    conn = sqlite3.connect(":memory:")
    for stmt in ddl:
        conn.execute(stmt)
    return conn


def _calc_table(conn):
    conn.execute("CREATE TABLE calculations (calc_id TEXT PRIMARY KEY, material_id TEXT, calc_type TEXT, "
                 "calc_subtype TEXT, input_file TEXT, output_file TEXT, settings_json TEXT, created_at TEXT)")


def _hash(path):
    return hashlib.sha1(str(Path(path).resolve()).encode()).hexdigest()[:6]


def _dump(conn, tmp_path, **kw):
    kw.setdefault("workdir", tmp_path)
    kw.setdefault("version", VERSION)
    return json.loads(json.dumps(I.dump_db(conn, **kw)))


# ---------------------------------------------------------------- _plain

def test_plain_numpy():
    np = pytest.importorskip("numpy")
    got = I._plain({"a": np.float64(1.5), "b": np.arange(3), "c": np.int32(7), "d": np.array([[1.0, 2.0]])})
    assert got == {"a": 1.5, "b": [0, 1, 2], "c": 7, "d": [[1.0, 2.0]]}
    assert type(got["a"]) is float and type(got["c"]) is int


def test_plain_types():
    got = I._plain({"p": Path("/x/y.out"), "s": {3, 1, 2}, "t": (1, (2, 3)), 5: "five", None: 1})
    assert got == {"p": "/x/y.out", "s": [1, 2, 3], "t": [1, [2, 3]], "5": "five", "None": 1}
    with pytest.raises(TypeError):
        I._plain({"b": b"bytes"})
    with pytest.raises(TypeError):
        I._plain({"o": object()})
    with pytest.raises(ValueError):
        I._plain({1: "a", "1": "b"})


def test_extraction_version_masked_exactly():
    data = {"extraction_provenance": {"mace_version": VERSION, "registry_version": 1}}
    assert I._mask_extraction_version(data, VERSION)["extraction_provenance"] == {
        "mace_version": "@MACE_VERSION@", "registry_version": 1}
    with pytest.raises(ValueError):
        I._mask_extraction_version({"extraction_provenance": {"mace_version": "0.1"}}, VERSION)
    assert I._mask_extraction_version({}, VERSION) == {}


# ---------------------------------------------------------------- @DIRHASH

def test_dirhash(tmp_path):
    a, b = tmp_path / "c" / "SP", tmp_path / "s" / "x" / "m" / "OPT"
    a.mkdir(parents=True)
    b.mkdir(parents=True)
    mid = "MAT_SP_" + _hash(a)
    other = "MAT_OPT_" + _hash(b)
    conn = _db("CREATE TABLE materials (material_id TEXT PRIMARY KEY, metadata_json TEXT)")
    _calc_table(conn)
    conn.execute("INSERT INTO materials VALUES (?, ?)", (mid, json.dumps({"id": mid})))
    conn.execute("INSERT INTO materials VALUES (?, ?)", (other, None))
    conn.execute("INSERT INTO materials VALUES ('RAW_SP_abcdef', NULL)")
    conn.execute("INSERT INTO calculations (calc_id, material_id, calc_type) VALUES (?, ?, 'SP')",
                 ("%s_SP_%s" % (mid, TS), mid))
    arts = _dump(conn, tmp_path)
    ids = [r["material_id"] for r in arts["materials.json"]]
    assert ids == ["MAT_OPT_@DIRHASH:s/x/m/OPT@", "MAT_SP_@DIRHASH:c/SP@", "RAW_SP_abcdef"]
    assert json.loads(arts["materials.json"][1]["metadata_json"]) == {"id": "MAT_SP_@DIRHASH:c/SP@"}
    assert arts["calculations.json"][0]["calc_id"] == "MAT_SP_@DIRHASH:c/SP@_SP_@T1@"
    assert arts["result.json"]["dirhash"] == 5      # 3 in materials, 2 in calculations


# ---------------------------------------------------------------- calc ids

def _calc_rows(*rows):
    keys = ("calc_id", "calc_type", "calc_subtype", "output_file", "input_file")
    return [dict(zip(keys, r)) for r in rows]


def test_calc_ids_order_by_output_path():
    rows = _calc_rows(("M_SP_20260101_000000002", "SP", None, "/w/c/b.out", None),
                      ("M_SP_20260101_000000001", "SP", None, "/w/c/a.out", None))
    assert I.calc_id_map(rows, strip=("/w",)) == {"M_SP_20260101_000000001": "M_SP_@T1@",
                                                  "M_SP_20260101_000000002": "M_SP_@T2@"}
    # reverse insertion order, the same ids by path
    assert I.calc_id_map(rows[::-1], strip=("/w",)) == I.calc_id_map(rows, strip=("/w",))


def test_calc_ids_same_basename_by_folder():
    rows = _calc_rows(("M_SP_20260101_000000001", "SP", None, "/w/s/OPT/x.out", None),
                      ("M_SP_20260101_000000002", "SP", None, "/w/s/BAND/x.out", None))
    got = I.calc_id_map(rows, strip=("/w",))
    assert got["M_SP_20260101_000000002"] == "M_SP_@T1@"
    assert got["M_SP_20260101_000000001"] == "M_SP_@T2@"


def test_calc_ids_subtype_collision_retype():
    rows = _calc_rows(("M_BAND_%s_spin" % TS, "BAND", "spin", "/w/a.out", None),
                      ("M_BAND_%s_spin_2" % TS, "BAND", "spin", "/w/b.out", None),
                      ("M_SP_%s_3" % TS, "SP", None, "/w/c.out", None),
                      ("M_OPT_%s" % TS, "SP", None, "/w/d.out", None))      # retyped: keeps its OPT prefix
    got = I.calc_id_map(rows)
    assert got == {"M_BAND_%s_spin" % TS: "M_BAND_@T1@_spin", "M_BAND_%s_spin_2" % TS: "M_BAND_@T2@_spin",
                   "M_SP_%s_3" % TS: "M_SP_@T1@", "M_OPT_%s" % TS: "M_OPT_@T1@"}


@pytest.mark.parametrize("cid", ["M_SP", "M_SP_%s_%s" % (TS, TS), "M_SP_%s_extra" % TS, "M_SP_%s_123" % TS])
def test_calc_ids_bad_shape_raises(cid):
    with pytest.raises(ValueError):
        I.calc_id_map(_calc_rows((cid, "SP", None, None, None)))


def test_calc_ids_replaced_in_text_columns(tmp_path):
    conn = _db()
    _calc_table(conn)
    conn.execute("CREATE TABLE properties (property_id INTEGER PRIMARY KEY AUTOINCREMENT, material_id TEXT, "
                 "calc_id TEXT, property_name TEXT, property_value_text TEXT)")
    base, coll = "M_SP_%s" % TS, "M_SP_%s_2" % TS
    conn.execute("INSERT INTO calculations (calc_id, material_id, calc_type, output_file, settings_json) "
                 "VALUES (?, 'M', 'SP', ?, ?)", (coll, str(tmp_path / "b.out"), json.dumps({"parent": base})))
    conn.execute("INSERT INTO calculations (calc_id, material_id, calc_type, output_file) VALUES (?, 'M', 'SP', ?)",
                 (base, str(tmp_path / "a.out")))
    conn.execute("INSERT INTO properties (material_id, calc_id, property_name, property_value_text) "
                 "VALUES ('M', ?, 'x', ?)", (coll, "[%s]" % coll))
    arts = _dump(conn, tmp_path, strip=(str(tmp_path),))
    calcs = arts["calculations.json"]
    assert [c["calc_id"] for c in calcs] == ["M_SP_@T1@", "M_SP_@T2@"]
    assert json.loads(calcs[1]["settings_json"]) == {"parent": "M_SP_@T1@"}
    prop = arts["properties.json"][0]
    assert prop["calc_id"] == "M_SP_@T2@" and prop["property_value_text"] == "[M_SP_@T2@]"
    assert "property_id" not in prop


# ---------------------------------------------------------------- time columns, checksum

def test_time_columns_and_checksum(tmp_path):
    sha = "0123456789abcdef0123456789abcdef01234567"
    conn = _db("CREATE TABLE files (file_id INTEGER PRIMARY KEY AUTOINCREMENT, calc_id TEXT, file_type TEXT, "
               "file_name TEXT, file_path TEXT, created_at TEXT, checksum TEXT)",
               "CREATE TABLE odd_table (k TEXT, updated_at TEXT, extracted_at TEXT)")
    conn.execute("INSERT INTO files (calc_id, file_type, file_name, created_at, checksum) VALUES "
                 "(NULL, 'a', 'x', '2026-10-28T10:11:12.5', ?)", ("mtime_ns=1761646272000000000;head_tail_sha1=" + sha,))
    conn.execute("INSERT INTO files (calc_id, file_type, file_name, created_at, checksum) VALUES "
                 "(NULL, 'b', 'y', NULL, 'md5:abc')")
    conn.execute("INSERT INTO odd_table VALUES ('k', '2026', NULL)")
    arts = _dump(conn, tmp_path)
    f1, f2 = arts["files.json"]
    assert f1["created_at"] == "@DATETIME@" and f1["checksum"] == "mtime_ns=@MTIME@;head_tail_sha1=" + sha
    assert f2["created_at"] is None and f2["checksum"] == "md5:abc"
    assert "file_id" not in f1 and f1["file_size"] == "@ABSENT@"
    assert arts["odd_table.extra.json"] == [{"k": "k", "updated_at": "@DATETIME@", "extracted_at": None}]


# ---------------------------------------------------------------- column split

def test_column_split(tmp_path):
    cols = ", ".join("%s TEXT" % c for c in I.COLUMNS_116["materials"] if c != "notes")
    conn = _db("CREATE TABLE materials (%s, new_col TEXT)" % cols,
               "CREATE TABLE workflow_templates (%s)" % ", ".join("%s TEXT" % c
                                                                 for c in I.COLUMNS_116["workflow_templates"]))
    conn.execute("INSERT INTO materials (material_id, formula, new_col) VALUES ('B', 'C2', 'n2')")
    conn.execute("INSERT INTO materials (material_id, formula, new_col) VALUES ('A', 'C', 'n1')")
    conn.execute("INSERT INTO workflow_templates (template_id) VALUES ('t')")
    arts = _dump(conn, tmp_path)
    mats = arts["materials.json"]
    assert [list(m) for m in mats] == [list(I.COLUMNS_116["materials"])] * 2
    assert mats[0]["material_id"] == "A" and mats[0]["notes"] == "@ABSENT@"
    assert arts["materials.extra.json"] == [{"material_id": "A", "new_col": "n1"},
                                            {"material_id": "B", "new_col": "n2"}]
    assert list(arts["workflow_templates.json"][0]) == list(I.COLUMNS_116["workflow_templates"])
    assert "workflow_templates.extra.json" not in arts
    assert arts["files.json"] == "@ABSENT@" and arts["result.json"]["rows"]["materials"] == 2


# ---------------------------------------------------------------- provenance

def _prov_db():
    conn = _db("CREATE TABLE properties (property_id INTEGER PRIMARY KEY AUTOINCREMENT, material_id TEXT, "
               "calc_id TEXT, property_name TEXT, property_value_text TEXT)",
               "CREATE TABLE property_blobs (blob_id INTEGER PRIMARY KEY AUTOINCREMENT, material_id TEXT, "
               "calc_id TEXT, property_name TEXT, property_value_text TEXT)")
    return conn


def test_provenance_rows(tmp_path):
    conn = _prov_db()
    text = json.dumps({"mace_version": VERSION, "registry_version": 1})
    for mat in ("B", "A"):
        conn.execute("INSERT INTO properties (material_id, calc_id, property_name, property_value_text) "
                     "VALUES (?, NULL, 'extraction_provenance', ?)", (mat, text))
    conn.execute("INSERT INTO properties (material_id, calc_id, property_name, property_value_text) "
                 "VALUES ('A', NULL, 'band_gap', '1')")
    arts = _dump(conn, tmp_path)
    prov = arts["provenance.json"]
    assert [(p["material_id"], p["calc_id"], p["table"]) for p in prov] == [("A", None, "properties"),
                                                                             ("B", None, "properties")]
    assert prov[0]["property_value_text"] == text.replace(VERSION, "@MACE_VERSION@")
    assert [p["property_name"] for p in arts["properties.json"]] == ["band_gap"]
    assert arts["result.json"]["rows"]["properties"] == 3


@pytest.mark.parametrize("text", [json.dumps({"mace_version": "0.0.1"}),
                                  json.dumps({"mace_version": VERSION, "b": {"mace_version": VERSION}})])
def test_provenance_version_not_once_raises(tmp_path, text):
    conn = _prov_db()
    conn.execute("INSERT INTO property_blobs (material_id, calc_id, property_name, property_value_text) "
                 "VALUES ('A', NULL, 'extraction_provenance', ?)", (text,))
    with pytest.raises(ValueError):
        I.dump_db(conn, workdir=tmp_path, version=VERSION)


# ---------------------------------------------------------------- ordering

def test_row_order_every_kind(tmp_path):
    conn = _db("CREATE TABLE materials (material_id TEXT)",
               "CREATE TABLE files (file_id INTEGER PRIMARY KEY AUTOINCREMENT, calc_id TEXT, file_type TEXT, "
               "file_name TEXT, file_path TEXT)",
               "CREATE TABLE properties (property_id INTEGER PRIMARY KEY AUTOINCREMENT, material_id TEXT, "
               "calc_id TEXT, property_name TEXT)",
               "CREATE TABLE workflow_states (workflow_id TEXT, material_id TEXT)")
    _calc_table(conn)
    for m in ("b", "a"):
        conn.execute("INSERT INTO materials VALUES (?)", (m,))
        conn.execute("INSERT INTO workflow_states VALUES (?, ?)", ("w" + m, m))
    for name in ("z", "y"):
        conn.execute("INSERT INTO properties (material_id, calc_id, property_name) VALUES ('a', NULL, ?)", (name,))
    conn.execute("INSERT INTO properties (material_id, calc_id, property_name) VALUES ('a', ?, 'a')",
                 ("a_SP_%s" % TS,))
    conn.execute("INSERT INTO calculations (calc_id, material_id, calc_type) VALUES (?, 'a', 'SP')", ("a_SP_%s" % TS,))
    for ftype, fname in (("t2", "a"), ("t1", "b"), ("t1", "a")):
        conn.execute("INSERT INTO files (calc_id, file_type, file_name) VALUES (NULL, ?, ?)", (ftype, fname))
    arts = _dump(conn, tmp_path)
    assert [m["material_id"] for m in arts["materials.json"]] == ["a", "b"]
    assert [(p["calc_id"], p["property_name"]) for p in arts["properties.json"]] == [
        (None, "y"), (None, "z"), ("a_SP_@T1@", "a")]
    assert [(f["file_type"], f["file_name"]) for f in arts["files.json"]] == [("t1", "a"), ("t1", "b"), ("t2", "a")]
    assert [w["workflow_id"] for w in arts["workflow_states.json"]] == ["wa", "wb"]


# ---------------------------------------------------------------- SORTED_SCAN

_PROBE = """
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
print(json.dumps({"argv": sys.argv, "path0": sys.path[0], "name": __name__,
                  "rglob": [str(p) for p in root.rglob("*.out")],
                  "glob": [str(p) for p in root.glob("*")],
                  "iterdir": [str(p) for p in root.iterdir()]}))
"""


def test_sorted_scan_launcher(tmp_path):
    root = tmp_path / "scan"
    (root / "sub").mkdir(parents=True)
    for name in ("z.out", "m.out", "B.out", "a.out", "sub/y.out", "sub/b.out"):
        (root / name).write_text("")
    script = tmp_path / "probe.py"
    script.write_text(_PROBE)
    direct = json.loads(subprocess.run([sys.executable, str(script), str(root)], capture_output=True,
                                       text=True, check=True).stdout)
    got = json.loads(subprocess.run([sys.executable, "-c", I.SORTED_SCAN, str(script), str(root)],
                                    capture_output=True, text=True, check=True).stdout)
    for key in ("rglob", "glob", "iterdir"):
        assert got[key] == sorted(got[key], key=str) and sorted(got[key]) == sorted(direct[key])
    assert got["rglob"][0].endswith("/B.out") and len(got["rglob"]) == 6
    assert (got["argv"], got["path0"], got["name"]) == (direct["argv"], direct["path0"], "__main__")


def test_normalize_rounds_every_float_to_12_places_and_12_digits():
    """One rule for items 6 and 18: last-digit noise of numpy/BLAS/Python
    builds rounds away; integers, NaN, versions and the schema kind stay."""
    from types import SimpleNamespace
    pairs = [("31.43643580974006", "31.4364358097"), ("31.43643580974007", "31.4364358097"),
             ("1e-17", "0.0"), ("-1e-17", "0.0"), ("2.27e-13", "0.0"),
             ("7.230472452990355e-07", "7.23047e-07"), ("7.23047245299188e-07", "7.23047e-07"),
             ("-200083.8710434455", "-200083.871043"), ("-200083.8710434449", "-200083.871043"),
             ("0.031258160832373094", "0.031258160832"), ("0.03125816083237309", "0.031258160832"),
             ("0.0", "0.0"), ("-0.0", "0.0"), ("1e+300", "1e+300"), ("NaN", "NaN"), ("-Infinity", "-Infinity"),
             ('"1.1.7"', '"1.1.7"'), ("42", "42"), ("-7", "-7")]
    for raw, want in pairs:
        assert I.round_floats(raw) == want, raw
    text = json.dumps({"a": 31.43643580974006, "v": "1.1.7", "n": 3, "id": "x_1.5e3y",
                       "property_value_text": json.dumps([0.03125816083237309, 1e-17])}, indent=1)
    got = json.loads(I.round_floats(text))
    assert got["a"] == 31.4364358097 and got["v"] == "1.1.7" and got["n"] == 3 and got["id"] == "x_1.5e3y"
    assert json.loads(got["property_value_text"]) == [0.031258160832, 0.0]
    ctx = lambda kind: SimpleNamespace(case=SimpleNamespace(params={"kind": kind}))
    assert I.normalize("extraction.json", "[2.27e-13]", ctx("json")) == "[0.0]"
    assert I.normalize("calculations.json", "[2.27e-13]", ctx("db")) == "[0.0]"
    assert I.normalize("schema.json", "[2.27e-13]", ctx("schema")) == "[2.27e-13]"
    from corpus_golden import item_18
    assert item_18.normalize("rc.json", "[1e-17, 5]", ctx("sweep")) == "[0.0, 5]"


@pytest.mark.parametrize("key", ["intrinsic_carrier_concentration_298k_cm2", "intrinsic_carrier_concentration_300k_cm2",
                                 "intrinsic_carrier_concentration_298k_cm1", "intrinsic_carrier_concentration_300k_cm1"])
def test_2d_and_1d_carrier_concentrations_keep_9_significant_digits(key):
    """REV-W14 finding 5: a 2D cell's n_i per cm^2 (hBN's) and a 1D cell's per cm were rounded to 12 decimals,
    so hBN's was stored as 0.0. Hand rounding: 4.71234567891e-19 to 9 significant digits is 4.71234568e-19
    (the 10th digit, 9, rounds the 9th up); to 12 decimals it is 0.0."""
    assert I.round_floats_keyed('{"%s": 4.71234567891e-19}' % key) == '{"%s": 4.71234568e-19}' % key
    assert I.round_floats_keyed('{"other": 4.71234567891e-19}') == '{"other": 0.0}'


# V2: 1.0344077007862379e-19 cm^3 is the box of test/DOSS/1LiFSI-1DEC-conf1_..._doss.out (lines 129-132,
# DIRECT LATTICE VECTOR COMPONENTS 45.44771 / 47.13695 / 48.28567 A, orthogonal): 45.44771 x 47.13695 x
# 48.28567 A^3 x 1e-24 = 1.0344077007862379e-19 cm^3 (hand product, REV-W14 finding 3); to 9 significant digits
# 1.03440770e-19, written 1.0344077e-19. 0.031258160832373094 to 12 decimals is 0.031258160832 (the 13th, 3,
# rounds down).
CELL, CELL9, OTHER, OTHER12 = "1.0344077007862379e-19", "1.0344077e-19", "0.031258160832373094", "0.031258160832"


def test_round_floats_keyed_bare_pair():
    text = '{"cell_size": %s, "gap": %s}' % (CELL, OTHER)
    assert I.round_floats_keyed(text) == '{"cell_size": %s, "gap": %s}' % (CELL9, OTHER12)


def test_round_floats_keyed_escaped_pair_inside_a_json_string():
    text = json.dumps({"property_value_text": json.dumps({"cell_size": float(CELL), "gap": float(OTHER)})})
    assert text == '{"property_value_text": "{\\"cell_size\\": %s, \\"gap\\": %s}"}' % (CELL, OTHER)
    assert I.round_floats_keyed(text) == \
        '{"property_value_text": "{\\"cell_size\\": %s, \\"gap\\": %s}"}' % (CELL9, OTHER12)


def test_round_floats_keyed_properties_row():
    row = '{"property_name": "cell_size", "property_value": %s, "property_value_text": "%s", "x": %s}'
    assert I.round_floats_keyed(row % (CELL, CELL, OTHER)) == row % (CELL9, CELL9, OTHER12)
    # a row of another property keeps the 12-decimal rule
    other = '{"property_name": "band_gap", "property_value": %s}'
    assert I.round_floats_keyed(other % CELL) == other % "0.0"


# ---------------------------------------------------------------- property_arrays: the header exact, the values at 9 digits

# the table as mace/database/materials.py creates it
ARRAYS_DDL = ("CREATE TABLE property_arrays (array_id INTEGER PRIMARY KEY AUTOINCREMENT, material_id TEXT NOT NULL, "
              "calc_id TEXT, property_name TEXT NOT NULL, dtype TEXT, shape TEXT, codec TEXT, precision TEXT, "
              "bound TEXT, sha256 TEXT, data BLOB NOT NULL)")
# a geometry_cart as the product stores it: fractional coordinates times the cell, in Angstrom, with float64's
# 16-17 significant digits (no decimal mantissa holds them: precision float64); one of these products' last bits
# differs between CPU families (AMD EPYC 7H12 against Xeon Gold 6148, SOD and diamond)
CART = [[0.0, 0.0, 0.0], [4.527894974700001, 4.4603807471, 4.4417255],
        [2.29026844198692, 1.2501163575451801, 7.665529867900001], [1.32797527500017, 7.674857491450001, 2.22086275]]
GEOM = {"file": "SOD_opt.out", "label": "final geometry", "energy_au": -10342.123456789011,
        "pbc": [True, True, True], "dimensionality": 3, "n_frames": 7}
MARK_RE = r"@ARRAY header (\{.*\}) values sha256 ([0-9a-f]{16})@"


@pytest.fixture
def arr():
    np = pytest.importorskip("numpy")
    from mace.database import arrays as A
    return np, A


def _arrays_db(A, *rows):
    """property_arrays rows as the product writes them: (name, values, {ops, attrs, precision, sha256})."""
    import numpy as np
    conn = _db(ARRAYS_DDL)
    for name, values, kw in rows:
        a = np.asarray(values)
        blob, precision = A.encode(a, kw.get("ops", ()), kw.get("attrs"))
        conn.execute("INSERT INTO property_arrays (material_id, calc_id, property_name, dtype, shape, codec, precision, "
                     "bound, sha256, data) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                     ("SOD", None, name, "int64" if a.dtype.kind in "iub" else "float64", json.dumps(list(a.shape)),
                      A.CODEC, kw.get("precision", precision), "geometry", kw.get("sha256", A.sha256_of(a)), blob))
    return conn


def _arrays_text(conn, tmp_path):
    """property_arrays.extra.json as the golden compares it: the dump, its canonical text, item 6's normalize."""
    from types import SimpleNamespace
    from corpus_golden import normalize as N
    text = N.canonical(I.dump_db(conn, workdir=tmp_path, version=VERSION)["property_arrays.extra.json"])
    return I.normalize("property_arrays.extra.json", text, SimpleNamespace(case=SimpleNamespace(params={"kind": "db"})))


def test_arrays_differing_in_the_last_bit_dump_equal(arr, tmp_path):
    """(a) The CPU's last bit of a computed coordinate: the same dump; the header is in it verbatim and the
    row's sha256 column is checked against its data."""
    import re
    np, A = arr
    a, b = np.array(CART), np.array(CART)
    b[2, 1] = np.nextafter(b[2, 1], np.inf)
    assert a.tobytes() != b.tobytes() and A.sha256_of(a) != A.sha256_of(b)
    ta, tb = (_arrays_text(_arrays_db(A, ("geometry_cart", x, {})), tmp_path) for x in (a, b))
    assert ta == tb
    (row,) = json.loads(ta)
    blob = A.encode(a)[0]
    m = re.fullmatch(MARK_RE, row["data"])
    assert m and m.group(1) == bytes(blob[8:8 + int.from_bytes(blob[4:8], "little")]).decode("utf-8")
    assert json.loads(m.group(1)) == A.header(blob) and A.header(blob)["p"] == row["precision"] == "float64"
    assert row["sha256"] == "@SHA256 ok@"
    assert {k: row[k] for k in ("dtype", "shape", "codec", "bound")} == \
        {"dtype": "float64", "shape": "[4, 3]", "codec": A.CODEC, "bound": "geometry"}


def test_an_array_value_moved_by_1e7_dumps_different(arr, tmp_path):
    """(b) A coordinate moved by 1e-7 Angstrom (1.25011636 -> 1.25011646 at 9 significant digits)."""
    np, A = arr
    a, b = np.array(CART), np.array(CART)
    b[2, 1] += 1e-7
    assert _arrays_text(_arrays_db(A, ("geometry_cart", a, {})), tmp_path) != \
        _arrays_text(_arrays_db(A, ("geometry_cart", b, {})), tmp_path)


def test_an_array_row_whose_sha256_is_not_its_data_raises(arr, tmp_path):
    """(c) The row's integrity is checked on every dump."""
    np, A = arr
    conn = _arrays_db(A, ("geometry_cart", np.array(CART), {"sha256": A.sha256_of(np.array(CART) + 1)}))
    with pytest.raises(ValueError, match="sha256"):
        I.dump_db(conn, workdir=tmp_path, version=VERSION)


def test_an_integer_array_differing_by_one_dumps_different(arr, tmp_path):
    """(d) Integer arrays stay exact."""
    np, A = arr
    a = np.array([14, 14, 8, 8, 13, 11], dtype=np.int64)
    b = a.copy()
    b[3] += 1
    assert _arrays_text(_arrays_db(A, ("geometry_numbers", a, {})), tmp_path) != \
        _arrays_text(_arrays_db(A, ("geometry_numbers", b, {})), tmp_path)


def test_arrays_differing_only_in_a_header_attribute_dump_different(arr, tmp_path):
    """(e) The header is compared byte for byte: the frame's energy_au moved by 1e-9 Ha (below the 12
    significant digits the other floats keep) shows, and its 17 digits are in the dump unrounded."""
    np, A = arr
    cell = np.diag([8.883451, 8.883451, 8.883451])
    moved = dict(GEOM, energy_au=-10342.123456790012)
    ta, tb = (_arrays_text(_arrays_db(A, ("geometry_cell", cell, {"attrs": g})), tmp_path) for g in (GEOM, moved))
    assert ta != tb
    assert '\\"energy_au\\":-10342.123456789011' in ta and '\\"energy_au\\":-10342.123456790012' in tb


def test_arrays_differing_only_in_ops_or_the_precision_column_dump_different(arr, tmp_path):
    """(f) The reader's conversion (ops) and the precision column: equal decoded values, different dumps."""
    np, A = arr
    v = np.array([1.5, 2.25, -0.75])
    plain, mul = A.encode(v)[0], A.encode(v, (("mul", 1.0),))[0]
    assert A.header(plain)["ops"] == [] and A.header(mul)["ops"] == [["mul", 1.0]]
    assert A.decode(plain).tobytes() == A.decode(mul).tobytes()
    assert _arrays_text(_arrays_db(A, ("band_ticks", v, {})), tmp_path) != \
        _arrays_text(_arrays_db(A, ("band_ticks", v, {"ops": (("mul", 1.0),)})), tmp_path)
    assert _arrays_text(_arrays_db(A, ("band_ticks", v, {})), tmp_path) != \
        _arrays_text(_arrays_db(A, ("band_ticks", v, {"precision": "float64"})), tmp_path)


def test_cancellation_noise_at_a_true_zero_dumps_equal(arr, tmp_path):
    """(g) Fractional times cell at a true zero: -1.11e-16 on one CPU, -1.67e-16 on another (diamond's phonon
    supercell, largest |v| 5.01 A) are below 1e-12 of the array's largest value: 0.0 on both."""
    np, A = arr
    a, b = np.array(CART), np.array(CART)
    a[0, 0], b[0, 0] = -1.1102230246251565e-16, -1.6653345369377348e-16
    assert _arrays_text(_arrays_db(A, ("geometry_cart", a, {})), tmp_path) == \
        _arrays_text(_arrays_db(A, ("geometry_cart", b, {})), tmp_path)


def _shows(A, tmp_path, a_rows, b_rows):
    """The two databases dump different (or the second's dump refuses its BLOB)."""
    ta = _arrays_text(_arrays_db(A, *a_rows), tmp_path)
    try:
        tb = _arrays_text(_arrays_db(A, *b_rows), tmp_path)
    except Exception:            # the harness refuses the BLOB: the change shows
        return True
    return ta != tb


def test_a_relative_change_of_1e8_in_any_element_shows(arr, tmp_path):
    """Negative 1: every nonzero element of CART moved by 1e-8 of itself, one at a time."""
    np, A = arr
    a = np.array(CART)
    for i in zip(*np.nonzero(a)):
        b = a.copy()
        b[i] *= 1 + 1e-8
        assert _shows(A, tmp_path, [("geometry_cart", a, {})], [("geometry_cart", b, {})]), i


def test_a_true_zero_becoming_1e9_of_the_largest_value_shows(arr, tmp_path):
    """Negative 3: 1e-9 x max|a| is above the 1e-12 x max|a| zero floor."""
    np, A = arr
    a = np.array(CART)
    for i in zip(*np.nonzero(a == 0)):
        b = a.copy()
        b[i] = 1e-9 * np.max(np.abs(a))
        assert _shows(A, tmp_path, [("geometry_cart", a, {})], [("geometry_cart", b, {})]), i


def test_a_shape_or_dtype_change_shows(arr, tmp_path):
    """Negative 4: the same numbers as another shape, or integers stored as floats."""
    np, A = arr
    a = np.array(CART)
    assert _shows(A, tmp_path, [("geometry_cart", a, {})], [("geometry_cart", a.reshape(3, 4), {})])
    n = np.array([14, 14, 8, 8, 13, 11], dtype=np.int64)
    assert _shows(A, tmp_path, [("geometry_numbers", n, {})], [("geometry_numbers", n.astype(float), {})])


def _with_header(A, blob, key, value):
    """The BLOB with one header key replaced (its streams unchanged)."""
    head = A.header(blob)
    n = int.from_bytes(blob[4:8], "little")
    head[key] = value
    h = json.dumps(head, separators=(",", ":"), sort_keys=True, ensure_ascii=False).encode()
    return A.MAGIC + len(h).to_bytes(4, "little") + h + bytes(blob[8 + n:])


@pytest.mark.parametrize("key", ["p", "q", "f", "c", "dtype", "shape", "ops", "attrs", "s"])
def test_a_change_of_any_header_key_shows(arr, tmp_path, key):
    """Negative 2: each key of the BLOB's JSON header changed alone, the row otherwise the same: the dump
    differs or refuses the BLOB."""
    np, A = arr
    v = np.array([1.5, 2.25, -0.75])
    blob = A.encode(v, (("mul", 1.0),), {"file": "x.out", "energy_au": -1.5})[0]
    head = A.header(blob)
    old = head[key]
    new = {"p": "float64", "q": {"k": 3}, "f": "none", "c": "lzma-9", "dtype": "int64", "shape": [3, 1],
           "ops": [["mul", 2.0]], "attrs": dict(head["attrs"], energy_au=-1.5000000001), "s": [["m", "<i8", [3]]]}[key]
    assert new != old
    rows = []
    for b in (blob, _with_header(A, blob, key, new)):
        conn = _db(ARRAYS_DDL)
        conn.execute("INSERT INTO property_arrays (material_id, calc_id, property_name, dtype, shape, codec, precision, "
                     "bound, sha256, data) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                     ("SOD", None, "band_ticks", "float64", "[3]", A.CODEC, "qdec", "band", A.sha256_of(v), b))
        try:
            rows.append(_arrays_text(conn, tmp_path))
        except Exception:            # the harness refuses the BLOB: the change shows
            rows.append(None)
    assert rows[0] is not None and rows[1] != rows[0]


def test_a_small_value_of_a_spectrum_shows(arr, tmp_path):
    """Negative 5: only geometry_cart has the zero floor. An IR intensity at about 7e-11 or 2e-13 of the largest (1500)
    changed alone, or a zero becoming 2e-13 of it, shows."""
    np, A = arr
    a = np.array([[400.0, 1000.0], [812.5, 1.0e-7], [1210.0, 3.0e-10], [1500.0, 0.0]])
    for i, new in (((1, 1), 2.0e-7), ((2, 1), 6.0e-10), ((3, 1), 3.0e-10)):
        b = a.copy()
        b[i] = new
        assert _shows(A, tmp_path, [("spectra_ir", a, {})], [("spectra_ir", b, {})]), i
