"""Golden item 6: property extraction, a fresh materials.db, provenance rows.

Three case kinds:

    json    CrystalPropertyExtractor(db_path=None, enable_tracking=False)
            .extract_all_properties(out) on one output (no database);
            artifact extraction.json, the returned dict made JSON-plain.
    db      the real CLI, `mace_cli analyze --extract-properties <folder>
            --db-path <workdir>/materials.db`, started through SORTED_SCAN,
            then a canonical dump of every table of the fresh database.
    schema  a fresh MaterialDatabase (schema.sql, schema.json) and the
            derived-property registry (registry.json).

Inputs: every output of test/<FOLDER>/ (one level deep) and of
examples/suite/<archetype>/<material>/. Nothing is written into test/ or
the repository: a corpus case works on a file-level symlink farm in its work
folder (test/ must be mounted read-only, see _require_read_only), a suite
case on a decompressed copy with a fixed mtime.

Canonical database dump, in this order on every TEXT value of every row:
  1. _<folder>_<sha1 of the work folder>[:6] (populate_completed_jobs.
     distinct_material_id) -> _<folder>_@DIRHASH:<folder relative to the
     work folder>@, counted in result.json "dirhash";
  2. calc ids <prefix>_<YYYYmmdd_HHMMSSfff>[_<subtype>][_<n>] ->
     <prefix>_@T<n>@[_<subtype>], n counted per prefix in the order of the
     (output_file, input_file) paths, replaced in every TEXT column;
  3. time columns -> @DATETIME@ (null stays null);
  4. files.checksum mtime_ns=<n> -> mtime_ns=@MTIME@ (the content sha1 stays);
  5. property_arrays.data (a stored array, mace.database.arrays) ->
     @ARRAY header <the BLOB's JSON header, verbatim> values sha256 <16 hex>@,
     the digest of the decoded values (mace.database.arrays.decode): every
     float at 9 significant digits (-0.0 as 0.0), integers exact; in a
     geometry_cart array only, a float with |v| <= 1e-12 x the array's
     largest |v| counts as 0.0 first. geometry_cart is the one computed array
     (fractional coordinates times the cell): it differs by CPU in its last
     bits, about 1e-14 relative, and at a true zero by about 1e-16
     (cancellation); neither shows, while a change of 1e-8 relative in any
     element, a geometry zero becoming 1e-9 x the largest value, any small
     value of another array (an IR intensity at 2e-13 x the largest), and
     any change of the header (so of shape, dtype, ops or attrs) does.
     normalize() rounds no float inside the marker. The row's sha256 column ->
     @SHA256 ok@ once it is checked to be the decoded array's (a mismatch
     raises); its other columns stay as they are.
Then: autoincrement ids dropped; one artifact per table holding exactly the
1.1.6 columns (COLUMNS_116; a gone column reads @ABSENT@), any other column
in <table>.extra.json; extraction_provenance rows in provenance.json with
mace_version -> @MACE_VERSION@; rows sorted by their unique keys.
"""
import hashlib
import json
import lzma
import os
import re
import shutil
import sqlite3
import subprocess
import sys
from decimal import ROUND_HALF_EVEN, Decimal, localcontext
from pathlib import Path, PurePath
from urllib.parse import quote

from corpus_golden.run import Case, case_id_from_path

ITEM = 6
TITLE = "extraction JSON, fresh materials.db dump, provenance rows, schema and registry"
MASKS = ("iso_datetime",)
ENV = {"MACE_FOLDER_SETTINGS": "none", "MACE_DERIVED": "1"}
TIMEOUT = 1800
CORPUS = True

SUITE = Path("examples") / "suite"
SUITE_MTIME_NS = 946684800 * 10**9            # 2000-01-01T00:00:00Z
FARM_SKIP = (".db", ".db-wal", ".db-shm", ".db-journal", ".f9", ".f98")
LIVE_DB = (".db", ".db-wal", ".db-shm", ".db-journal")
VERSION_TOKEN = "@MACE_VERSION@"
ABSENT = "@ABSENT@"
PROVENANCE = "extraction_provenance"

# PRAGMA table_info of a fresh MaterialDatabase at 1.1.6 (mace/database/materials.py)
COLUMNS_116 = {
    "calculations": ("calc_id", "material_id", "calc_type", "calc_subtype", "status", "priority", "slurm_job_id",
                     "slurm_state", "created_at", "submitted_at", "started_at", "completed_at", "input_file",
                     "output_file", "job_script", "work_dir", "settings_json", "exit_code", "error_type",
                     "error_message", "recovery_attempts", "completion_type", "prerequisite_calc_id",
                     "input_settings_json"),
    "files": ("file_id", "calc_id", "file_type", "file_name", "file_path", "file_size", "created_at", "checksum"),
    "materials": ("material_id", "formula", "space_group", "dimensionality", "created_at", "updated_at",
                  "source_type", "source_file", "status", "metadata_json", "notes"),
    "properties": ("property_id", "material_id", "calc_id", "property_category", "property_name", "property_value",
                   "property_value_text", "property_unit", "confidence", "extracted_at", "extractor_script"),
    "property_blobs": ("blob_id", "material_id", "calc_id", "property_category", "property_name",
                       "property_value_text", "property_unit", "extracted_at", "extractor_script"),
    "workflow_instances": ("instance_id", "material_id", "template_id", "status", "current_step", "started_at",
                           "completed_at", "workflow_config_json", "workflow_scripts_json"),
    "workflow_states": ("workflow_id", "material_id", "planned_sequence", "completed_steps", "failed_steps",
                        "current_step", "status", "last_updated", "error_count", "recovery_count", "created_at",
                        "notes"),
    "workflow_templates": ("template_id", "template_name", "description", "workflow_steps_json", "created_at"),
}
SORT_KEYS = {
    "materials": ("material_id",),
    "calculations": ("material_id", "calc_id"),
    "properties": ("material_id", "calc_id", "property_name"),
    "property_blobs": ("material_id", "calc_id", "property_name"),
    "files": ("calc_id", "file_type", "file_name", "file_path"),
}
TIME_COLUMNS = frozenset(("created_at", "updated_at", "submitted_at", "started_at", "completed_at",
                          "extracted_at", "last_updated"))
TIMESTAMP_RE = re.compile(r"_\d{8}_\d{9}")
COLLISION_RE = re.compile(r"(?:_\d{1,2})?")
CHECKSUM_RE = re.compile(r"mtime_ns=\d+;(head_tail_sha1=[0-9a-f]{40})")

# Fixes the order of the product's folder scans (Path.glob, rglob, iterdir in
# populate_completed_jobs.scan_for_completed_calculations and slurm_job_id_for,
# property_extractor's _run and charge_potential.find) to sorted(key=str), as a
# product fix would.
SORTED_SCAN_PATCH = r'''
import pathlib as _golden_pl
def _golden_sorted(_name):
    _orig = getattr(_golden_pl.Path, _name)
    def _scan(self, *args, **kwargs):
        return iter(sorted(_orig(self, *args, **kwargs), key=str))
    _scan.__name__, _scan.__wrapped__ = _name, _orig
    return _scan
for _golden_n in ("glob", "rglob", "iterdir"):
    setattr(_golden_pl.Path, _golden_n, _golden_sorted(_golden_n))
del _golden_n, _golden_sorted
'''
# python -c SORTED_SCAN <script> [args...]: the script runs as `python
# <script> [args...]` would run it (argv, sys.path[0], __main__), with the
# scans sorted.
SORTED_SCAN = SORTED_SCAN_PATCH + r'''
import os as _golden_os, runpy as _golden_runpy, sys as _golden_sys
_golden_sys.argv = _golden_sys.argv[1:]
_golden_sys.path[0] = _golden_os.path.dirname(_golden_os.path.realpath(_golden_sys.argv[0]))
_golden_runpy.run_path(_golden_sys.argv[0], run_name="__main__")
'''


# ---------------------------------------------------------------- cases

def _suite_outputs(material: Path):
    """(path relative to the material folder without .xz) of each output."""
    outs = []
    for p in sorted(material.rglob("*"), key=lambda p: p.relative_to(material).as_posix()):
        name = p.name[:-3] if p.name.endswith(".xz") else p.name
        if p.is_file() and name.endswith(".out"):
            outs.append(p.relative_to(material).with_name(name).as_posix())
    return outs


def _corpus_folders(corpus: Path):
    """test/<FOLDER> folders holding outputs, with their outputs, sorted."""
    got = []
    for d in sorted(corpus.iterdir(), key=lambda p: p.name):
        if d.is_dir():
            outs = sorted(p.name for p in d.glob("*.out") if p.is_file())
            if outs:
                got.append((d.name, outs))
    return got


def cases(ctx):
    out = [Case("fresh@schema", "repo", {"kind": "schema"})]
    suite = ctx.repo / SUITE
    for arche in sorted((suite / a["folder"] for a in json.loads((suite / "MANIFEST.json").read_text())["archetypes"]), key=lambda p: p.name):
        for mat in sorted((p for p in arche.iterdir() if p.is_dir()), key=lambda p: p.name):
            material = "%s/%s" % (arche.name, mat.name)
            rels = _suite_outputs(mat)
            for rel in rels:
                out.append(Case(case_id_from_path("suite/%s/%s" % (material, rel), "json"), "repo",
                                {"kind": "json", "suite": material, "out": rel}, _requires([_calc_of(rel)])))
            out.append(Case(case_id_from_path("suite/" + material, "db"), "repo",
                            {"kind": "db", "suite": material}, _requires([_calc_of(r) for r in rels])))
    if ctx.corpus is not None:
        for folder, outs in _corpus_folders(ctx.corpus):
            for name in outs:
                out.append(Case(case_id_from_path("%s/%s" % (folder, name), "json"), "corpus",
                                {"kind": "json", "folder": folder, "out": name}, _requires([folder])))
            out.append(Case(case_id_from_path(folder, "db"), "corpus", {"kind": "db", "folder": folder},
                            _requires([folder])))
    return out


# What a case needs, by the calculation folder of its output (decided by
# comparing the capture environment with CI's venvs): the SCF-type runs store
# packing fractions only with ase (scf_summary.packing_fractions). The fits and
# eigen-solves of BAND/DOSS effective masses, ELASTIC, QHA and CHARGE+POTENTIAL
# store floats whose last digits (and round-off noise near zero) depend on the
# numerics: with numpy 1.26 built on OpenBLAS instead of MKL, 76 of these cases
# differ (BAND, DOSS, ELASTIC, QHA, CHARGE+POTENTIAL, ECH3POT3 and four suite
# databases), and with numpy 2 another 50 ECH3POT3 cases differ; Python 3.12's
# compensated sum() moves others (FREQ's msd_mean_300k_ang2). normalize() rounds
# every float of the json and db kinds (and of item 18) to 12 decimal places,
# then 12 significant digits, which hides that noise; a value within about
# 1e-12 of a rounding boundary can still show as changed, and a real change of
# a stored number still shows. Rounded, every case is equal under numpy 1.26
# on MKL (Python 3.12), numpy 2.5 on OpenBLAS (Python 3.12) and numpy 2.4 on
# OpenBLAS (Python 3.11); the MKL tags below stay until test_item_18 moves
# with them, so a numpy upgrade still skips those cases by name ("needs numpy<2").
NEEDS_ASE = ("SP", "OPT", "FREQ", "CPHF", "PHONON_BAND", "PHONON_DOS")
NEEDS_MKL = ("BAND", "DOSS", "ELASTIC", "QHA", "CHARGE+POTENTIAL", "ECH3POT3")


def _calc_of(rel):
    """The calculation of a suite output (its path in the material folder) for _requires: its folder's, but a
    SPOLBP folder's two SCF outputs (build_suite.py's *_sp.out) are SP runs and store packing fractions, and a
    magnetic study's outputs (MAGNETIC/<material>/<ordering>/) are the runs their deck names."""
    calc = rel.split("/")[0]
    if calc == "MAGNETIC":
        return next((t for t in ("SP", "OPT") if "_%s_" % t in rel.rsplit("/", 1)[-1]), calc)
    return "SP" if calc == "SPOLBP" and rel.endswith("_sp.out") else calc


def _requires(calcs):
    """What a case needs; a folder case needs what its outputs need."""
    need = set()
    for calc in calcs:
        if calc in NEEDS_ASE:
            need.add("ase")
        if calc in NEEDS_MKL:
            need.update(("numpy+mkl", "numpy<2"))
    return tuple(sorted(need))


# ---------------------------------------------------------------- rounded floats

# a float literal: a fraction or an exponent, not part of a word, a dotted
# version or an id; integers, NaN and Infinity never match
FLOAT_RE = re.compile(r"(?<![\w.])-?\d+(?:\.\d+(?:[eE][-+]?\d+)?|[eE][-+]?\d+)(?![\w.])")
ROUND_PLACES = Decimal("1e-12")


def _round_float(match):
    x = float(match.group(0))
    if x != x or x in (float("inf"), float("-inf")):
        return match.group(0)
    with localcontext() as dec:
        dec.prec = 400
        q = Decimal(repr(x)).quantize(ROUND_PLACES, rounding=ROUND_HALF_EVEN)
    y = float(format(float(q), ".12g"))
    return repr(y if y != 0 else 0.0)              # -0.0 -> 0.0


def round_floats(text):
    """Every float literal of `text` (also inside JSON strings) rounded to 12
    decimal places, then 12 significant digits."""
    return FLOAT_RE.sub(_round_float, text)


# Values far below 1e-12 that the 12 decimals would make 0.0, so items 6 and 18
# could not see a change in them (REV-W12 nit 14): the intrinsic carrier
# concentration of a 3D, 2D or 1D cell (per cm^3, cm^2 or cm; about 1e-27 for
# diamond) and the cell size in cm^3 (cm^2, cm). They keep 9 significant digits
# instead: n_i ~ exp(-E_g/2kT) carries about 100x the relative noise of E_g, which
# the 12 digits of the gap stay below.
SIG9_KEYS = tuple("intrinsic_carrier_concentration_%s_%s" % (t, u)
                  for u in ("cm3", "cm2", "cm1") for t in ("298k", "300k")) + ("cell_size",)
_SIG9_NUM = r"-?\d+(?:\.\d+(?:[eE][-+]?\d+)?|[eE][-+]?\d+)"
_SIG9_KEY = r"(?:%s)" % "|".join(re.escape(k) for k in SIG9_KEYS)
# "key": value, also inside a JSON string (\"key\": value)
_SIG9_PAIR_RE = re.compile(r'(\\?"%s\\?":\s*)(%s)(?![\w.])' % (_SIG9_KEY, _SIG9_NUM))
# a properties row of one of the keys (a flat object): its property_value and property_value_text
_SIG9_ROW_RE = re.compile(r"\{[^{}]*\}")
_SIG9_ROW_NAME_RE = re.compile(r'"property_name":\s*"%s"' % _SIG9_KEY)
_SIG9_ROW_VALUE_RE = re.compile(r'("property_value(?:_text)?":\s*"?)(%s)(?![\w.])' % _SIG9_NUM)
_SIG9_TOKEN_RE = re.compile(r"@SIG9_(\d+)@")


# a property_arrays marker (read_tables), a whole JSON string: its header is compared byte for byte and its
# values were rounded when it was made, so no float in it is rounded again
_ARRAY_MARK_RE = re.compile(r'"@ARRAY (?:[^"\\]|\\.)*@"')
_ARRAY_TOKEN_RE = re.compile(r'"@ARRAY_(\d+)@"')


def round_floats_keyed(text):
    """round_floats, except that the SIG9_KEYS values keep 9 significant digits and a property_arrays
    marker stays as it is."""
    marks = []

    def hide(m):
        marks.append(m.group(0))
        return '"@ARRAY_%d@"' % (len(marks) - 1)

    text = _ARRAY_MARK_RE.sub(hide, text)
    kept = []

    def keep(m):
        x = float(m.group(2))
        kept.append(repr(float(format(x, ".9g")) if x == x and abs(x) != float("inf") else x))
        return "%s@SIG9_%d@" % (m.group(1), len(kept) - 1)

    def row(m):
        block = m.group(0)
        return _SIG9_ROW_VALUE_RE.sub(keep, block) if _SIG9_ROW_NAME_RE.search(block) else block

    text = _SIG9_ROW_RE.sub(row, _SIG9_PAIR_RE.sub(keep, text))
    text = _SIG9_TOKEN_RE.sub(lambda m: kept[int(m.group(1))], round_floats(text))
    return _ARRAY_TOKEN_RE.sub(lambda m: marks[int(m.group(1))], text)


def normalize(name, text, ctx):
    """The json and db kinds' floats rounded (round_floats_keyed); the schema kind as it is."""
    if ctx.case.params.get("kind") == "schema":
        return text
    return round_floats_keyed(text)


# ---------------------------------------------------------------- JSON-plain values

def _plain(value):
    """The extraction dict as plain JSON; an unknown type raises."""
    if value is None or isinstance(value, (bool, str)):
        return value
    if type(value).__module__.split(".")[0] == "numpy" and hasattr(value, "tolist"):
        return _plain(value.tolist())
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        return float(value)
    if isinstance(value, PurePath):
        return str(value)
    if isinstance(value, dict):
        out = {}
        for key, item in value.items():
            k = key if isinstance(key, str) else str(key)
            if k in out:
                raise ValueError("two keys become %r" % k)
            out[k] = _plain(item)
        return out
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, (set, frozenset)):
        return sorted((_plain(v) for v in value), key=lambda v: json.dumps(v, sort_keys=True))
    raise TypeError("cannot make %s JSON-plain" % type(value).__name__)


def _mask_extraction_version(data, version):
    prov = data.get(PROVENANCE) if isinstance(data, dict) else None
    if isinstance(prov, dict) and "mace_version" in prov:
        if prov["mace_version"] != version:
            raise ValueError("extraction_provenance mace_version %r is not %r" % (prov["mace_version"], version))
        prov["mace_version"] = VERSION_TOKEN
    return data


# ---------------------------------------------------------------- canonical database dump

def dirhash_map(workdir: Path):
    """_<folder>_<hash> -> _<folder>_@DIRHASH:<rel>@ for every real folder
    under <workdir>/c and <workdir>/s (populate_completed_jobs.distinct_material_id)."""
    workdir = Path(workdir)
    mapping = {}
    for top in ("c", "s"):
        root = workdir / top
        if not root.is_dir():
            continue
        dirs = [root]
        for base, names, _ in os.walk(root):
            names.sort()
            dirs += [Path(base) / n for n in names if not os.path.islink(os.path.join(base, n))]
        for d in sorted(set(dirs), key=lambda p: p.as_posix()):
            folder = re.sub(r'[^A-Za-z0-9_-]+', '_', d.name) or 'run'
            h = hashlib.sha1(str(d.resolve()).encode()).hexdigest()[:6]
            mapping["_%s_%s" % (folder, h)] = "_%s_@DIRHASH:%s@" % (folder, d.relative_to(workdir).as_posix())
    return mapping


def _replace_all(tables, mapping):
    """Exact-string replacement (longest first) in every TEXT value; the count."""
    if not mapping:
        return 0
    pattern = re.compile("|".join(re.escape(k) for k in sorted(mapping, key=lambda k: (-len(k), k))))
    count = 0

    def sub(m):
        nonlocal count
        count += 1
        return mapping[m.group(0)]
    for _, rows, _ in tables.values():
        for row in rows:
            for col, val in row.items():
                if isinstance(val, str):
                    row[col] = pattern.sub(sub, val)
    return count


def _strip(path, prefixes):
    if path is None:
        return ""
    for pre in prefixes:
        if pre and (path == pre or path.startswith(pre.rstrip("/") + "/")):
            return path[len(pre.rstrip("/")):]
    return path


def calc_id_map(rows, strip=()):
    """old calc id -> <prefix>_@T<n>@[_<subtype>] (see the module docstring)."""
    prefixes = sorted({p for p in strip if p}, key=lambda p: (-len(p), p))
    parsed = []
    for row in rows:
        cid = row["calc_id"]
        found = list(TIMESTAMP_RE.finditer(cid))
        if len(found) != 1:
            raise ValueError("calc id %r has %d timestamps, not one" % (cid, len(found)))
        prefix, rest = cid[:found[0].start()], cid[found[0].end():]
        sub = row.get("calc_subtype")
        if sub and rest.startswith("_" + sub) and COLLISION_RE.fullmatch(rest[len(sub) + 1:]):
            keep = "_" + sub
        elif COLLISION_RE.fullmatch(rest):
            keep = ""
        else:
            raise ValueError("calc id %r: %r after the timestamp is not the subtype or a collision suffix"
                             % (cid, rest))
        order = (_strip(row.get("output_file"), prefixes), _strip(row.get("input_file"), prefixes), cid)
        parsed.append((prefix, order, cid, keep))
    mapping, counts = {}, {}
    for prefix, _, cid, keep in sorted(parsed):
        counts[prefix] = counts.get(prefix, 0) + 1
        mapping[cid] = "%s_@T%d@%s" % (prefix, counts[prefix], keep)
    return mapping


def array_marker(blob, zero_floor=False):
    """(the dump's text for a property_arrays BLOB, its decoded values): see the module docstring, step 5.
    ``zero_floor``: a geometry_cart array (|v| <= 1e-12 x max|v| as 0.0)."""
    from mace.database import arrays
    blob = bytes(blob)
    if blob[:4] != arrays.MAGIC:
        raise TypeError("property_arrays.data holds a BLOB that is no MACE array")
    head = blob[8:8 + int.from_bytes(blob[4:8], "little")].decode("utf-8")
    values = arrays.decode(blob, printed=False)
    if values.dtype.kind == "f":
        # 9 significant digits (the SIG9_KEYS rule; -0.0 as 0.0, as _round_float); in geometry_cart, the
        # cancellation noise at a true zero as 0.0 first
        flat = values.ravel().tolist()
        finite = [abs(x) for x in flat if x == x and abs(x) != float("inf")]
        floor = 1e-12 * max(finite) if zero_floor and finite else -1.0
        text = "\n".join("0.0" if abs(x) <= floor else repr(float(format(x, ".9g")) or 0.0) for x in flat)
    else:
        text = "\n".join(str(int(x)) for x in values.ravel().tolist())
    digest = hashlib.sha256(text.encode("ascii")).hexdigest()[:16]
    return "@ARRAY header %s values sha256 %s@" % (head, digest), values


def read_tables(conn):
    """name -> (columns, rows, autoincrement columns) for every table but
    sqlite_sequence; autoincrement columns are left out of columns and rows."""
    tables = {}
    for name, sql in conn.execute("SELECT name, sql FROM sqlite_master WHERE type = 'table' "
                                  "AND name != 'sqlite_sequence' ORDER BY name").fetchall():
        q = '"%s"' % name.replace('"', '""')
        info = conn.execute("PRAGMA table_info(%s)" % q).fetchall()
        auto = set()
        if "AUTOINCREMENT" in (sql or "").upper():
            auto = {r[1] for r in info if r[5] and (r[2] or "").upper() == "INTEGER"}
        cols = [r[1] for r in info]
        rows = []
        for values in conn.execute("SELECT * FROM %s" % q):
            row, decoded = {}, None
            for col, val in zip(cols, values):
                if isinstance(val, (bytes, bytearray, memoryview)) and (name, col) == ("property_arrays", "data"):
                    # a stored array: its header verbatim and its values at 9 significant digits
                    # (tests/test_db_arrays.py checks the codec's exact round trip)
                    val, decoded = array_marker(val, zero_floor=row.get("property_name") == "geometry_cart")
                elif isinstance(val, (bytes, bytearray, memoryview)):
                    raise TypeError("%s.%s holds a BLOB" % (name, col))
                if col not in auto:
                    row[col] = val
            if decoded is not None:
                from mace.database import arrays
                if row.get("sha256") != arrays.sha256_of(decoded):
                    raise ValueError("property_arrays row %s/%s/%s: its sha256 column is not its data's"
                                     % (row.get("material_id"), row.get("calc_id"), row.get("property_name")))
                row["sha256"] = "@SHA256 ok@"
            rows.append(row)
        tables[name] = ([c for c in cols if c not in auto], rows, auto)
    return tables


def _canon(row):
    return json.dumps(row, sort_keys=True, ensure_ascii=False)


def _sort_rows(table, rows):
    keys = SORT_KEYS.get(table, ())
    return sorted(rows, key=lambda r: tuple("" if r.get(k) is None else str(r.get(k)) for k in keys) + (_canon(r),))


def _split(table, rows, cols, auto, keys=None, add=()):
    """(rows with exactly the frozen columns, extra rows or None)."""
    frozen = [c for c in COLUMNS_116[table] if c not in auto]
    extras = [c for c in cols if c not in COLUMNS_116[table]]
    keys = list(SORT_KEYS.get(table, frozen) if keys is None else keys)
    main = [{**{c: r.get(c, ABSENT) for c in frozen}, **{a: r[a] for a in add}} for r in rows]
    extra = None
    if extras:
        extra = [{**{k: r.get(k) for k in keys}, **{a: r[a] for a in add}, **{c: r[c] for c in extras}}
                 for r in rows]
    return main, extra


def _mask_provenance(text, version):
    old = '"mace_version": "%s"' % version
    n = text.count(old) if isinstance(text, str) else 0
    if n != 1:
        raise ValueError("an extraction_provenance row holds %r %d times, not once" % (old, n))
    return text.replace(old, '"mace_version": "%s"' % VERSION_TOKEN)


def dump_db(conn, *, workdir, strip=(), version, rc=0):
    """The canonical artifacts of a materials.db (see the module docstring)."""
    tables = read_tables(conn)
    counts = {t: (len(tables[t][1]) if t in tables else ABSENT) for t in COLUMNS_116}
    dirhash = _replace_all(tables, dirhash_map(workdir))
    if "calculations" in tables:
        _replace_all(tables, calc_id_map(tables["calculations"][1], strip))
    for name, (_, rows, _) in tables.items():
        for row in rows:
            for col in row:
                if col in TIME_COLUMNS and row[col] is not None:
                    row[col] = "@DATETIME@"
            if name == "files" and isinstance(row.get("checksum"), str):
                m = CHECKSUM_RE.fullmatch(row["checksum"])
                if m:
                    row["checksum"] = "mtime_ns=@MTIME@;" + m.group(1)
    arts = {}
    prov = []
    for name in sorted(tables):
        cols, rows, auto = tables[name]
        if name in ("properties", "property_blobs"):
            keep = []
            for r in rows:
                if r.get("property_name") == PROVENANCE:
                    r = dict(r, property_value_text=_mask_provenance(r.get("property_value_text"), version))
                    prov.append((name, cols, auto, dict(r, table=name)))
                else:
                    keep.append(r)
            rows = keep
        if name not in COLUMNS_116:
            arts[name + ".extra.json"] = _sort_rows(name, rows)
            continue
        main, extra = _split(name, _sort_rows(name, rows), cols, auto)
        arts[name + ".json"] = main
        if extra is not None:
            arts[name + ".extra.json"] = extra
    for name in COLUMNS_116:
        arts.setdefault(name + ".json", ABSENT)
    prov.sort(key=lambda p: tuple("" if p[3].get(k) is None else str(p[3][k])
                                  for k in SORT_KEYS["properties"]) + (p[0], _canon(p[3])))
    rows_main, rows_extra = [], []
    for name, cols, auto, r in prov:
        main, extra = _split(name, [r], cols, auto, keys=SORT_KEYS["properties"], add=("table",))
        rows_main += main
        rows_extra += extra or []
    arts["provenance.json"] = rows_main
    if rows_extra:
        arts["provenance.extra.json"] = rows_extra
    arts["result.json"] = {"rc": rc, "dirhash": dirhash, "rows": counts}
    return arts


def open_ro(path: Path):
    """Read-only, as mace/utils/db_build.open_ro (never immutable=1: the WAL
    holds committed rows)."""
    return sqlite3.connect("file:%s?mode=ro" % quote(str(Path(path).resolve())), uri=True)


# ---------------------------------------------------------------- materializing a case

def _farm_skip(name):
    return name.endswith(FARM_SKIP) or name.endswith("~")


def _link_folder(root: Path, folder: str, dst: Path, only_out=False):
    """Symlink every file of root/folder into dst (sorted); the link targets."""
    dst.mkdir(parents=True, exist_ok=True)
    targets = []
    for p in sorted((root / folder).iterdir(), key=lambda p: p.name):
        if _farm_skip(p.name) or (only_out and not p.name.endswith(".out")) or not p.is_file():
            continue
        os.symlink(str(p), str(dst / p.name))
        targets.append(p)
    return targets


def _corpus_farm(ctx, folder):
    root = Path(os.path.realpath(str(ctx.corpus)))
    farm = ctx.workdir / "c"
    targets = _link_folder(root, folder, farm / folder)
    folders = [folder]
    if folder == "ECH3POT3":            # CHARGE+POTENTIAL reads the parent SCF beside its folder
        for parent in ("SP", "OPT"):
            if (root / parent).is_dir():
                targets += _link_folder(root, parent, farm / parent, only_out=True)
                folders.append(parent)
    return root, farm / folder, targets, folders


def _suite_copy(ctx, material):
    src = ctx.repo / SUITE / material
    dst = ctx.workdir / "s" / material
    for p in sorted(src.rglob("*"), key=lambda p: p.relative_to(src).as_posix()):
        if not p.is_file():
            continue
        rel = p.relative_to(src)
        target = dst / (rel.with_name(p.name[:-3]) if p.name.endswith(".xz") else rel)
        if target.exists():
            raise FileExistsError("two suite files materialize as %s" % target)
        target.parent.mkdir(parents=True, exist_ok=True)
        if p.name.endswith(".xz"):
            target.write_bytes(lzma.decompress(p.read_bytes()))
        else:
            shutil.copyfile(str(p), str(target))
    for base, _, names in os.walk(dst):
        for n in names:
            os.utime(os.path.join(base, n), ns=(SUITE_MTIME_NS, SUITE_MTIME_NS))
    return dst


def _require_read_only(corpus: Path):
    if os.statvfs(str(corpus)).f_flag & os.ST_RDONLY:
        return
    if shutil.which("bwrap"):
        raise RuntimeError("test/ is writable: start corpus runs under `bwrap --dev-bind / / --ro-bind "
                           "<repo>/test <repo>/test --` so a product write into the corpus fails")


def _snapshot(root: Path, targets, folders):
    """What a write into the corpus would change (live databases left out)."""
    stats = {}
    for p in targets:
        st = os.stat(str(p))
        stats[str(p)] = (st.st_size, st.st_mtime_ns, st.st_ctime_ns, st.st_ino)
    names = {}
    for d in [""] + list(folders):
        names[d] = sorted(n for n in os.listdir(str(root / d)) if not n.endswith(LIVE_DB))
    return stats, names


# ---------------------------------------------------------------- produce

def produce(case, ctx):
    kind = case.params["kind"]
    if kind == "schema":
        return _produce_schema(ctx)
    guard = None
    if case.source == "corpus":
        _require_read_only(ctx.corpus)
        root, folder, targets, folders = _corpus_farm(ctx, case.params["folder"])
        guard = (root, targets, folders)
        before = _snapshot(*guard)
    else:
        folder = _suite_copy(ctx, case.params["suite"])
    if kind == "json":
        arts = _produce_json(folder / case.params["out"])
    elif kind == "db":
        arts = _produce_db(ctx, folder)
    else:
        raise ValueError("unknown case kind %r" % kind)
    if guard is not None and _snapshot(*guard) != before:
        raise RuntimeError("the corpus changed during the case (a write through a link or into test/)")
    return arts


def _mace_version():
    from mace import __version__
    return __version__


def _produce_json(out: Path):
    exec(SORTED_SCAN_PATCH, {})              # the same scan order as the db kind's CLI
    from mace.utils.property_extractor import CrystalPropertyExtractor
    data = CrystalPropertyExtractor(db_path=None, enable_tracking=False).extract_all_properties(out)
    return {"extraction.json": _mask_extraction_version(_plain(data), _mace_version())}


def _produce_db(ctx, folder: Path):
    db = ctx.workdir / "materials.db"
    cmd = [sys.executable, "-c", SORTED_SCAN, str(ctx.repo / "mace_cli"), "--no-banner", "analyze",
           "--extract-properties", str(folder), "--db-path", str(db)]
    proc = subprocess.run(cmd, env=ctx.env, cwd=str(ctx.workdir), stdin=subprocess.DEVNULL,
                          capture_output=True, text=True, timeout=TIMEOUT - 60)
    (ctx.workdir / "cli.log").write_text(proc.stdout + "\n--- stderr ---\n" + proc.stderr, encoding="utf-8")
    if not db.is_file():
        raise RuntimeError("the CLI wrote no database (exit %d): %s" % (proc.returncode, proc.stderr[-2000:]))
    strip = [str(ctx.workdir), os.path.realpath(str(ctx.workdir))]
    if ctx.corpus is not None:
        strip += [str(ctx.corpus), os.path.realpath(str(ctx.corpus))]
    conn = open_ro(db)
    try:
        return dump_db(conn, workdir=ctx.workdir, strip=strip, version=_mace_version(), rc=proc.returncode)
    finally:
        conn.close()


def _dataclass_plain(obj):
    import dataclasses
    out = {}
    for f in dataclasses.fields(obj):
        value = getattr(obj, f.name)
        if "Callable" in str(f.type) or callable(value):
            continue
        out[f.name] = _registry_value(value)
    return out


def _registry_value(value):
    import dataclasses
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return _dataclass_plain(value)
    if isinstance(value, (list, tuple)):
        return [_registry_value(v) for v in value]
    return _plain(value)


def _produce_schema(ctx):
    from mace.database.materials import MaterialDatabase
    db = ctx.workdir / "materials.db"
    MaterialDatabase(str(db), ase_db_path=str(ctx.workdir / "structures.db"))
    conn = open_ro(db)
    try:
        lines = ["PRAGMA user_version = %d;" % conn.execute("PRAGMA user_version").fetchone()[0]]
        for typ, name, tbl, sql in sorted(conn.execute("SELECT type, name, tbl_name, sql FROM sqlite_master"),
                                          key=lambda r: (r[0], r[1])):
            lines.append("-- %s %s on %s\n%s;" % (typ, name, tbl, sql if sql is not None else "-- (no sql)"))
        schema = {}
        names = sorted(r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'"))
        for name in names:
            q = '"%s"' % name.replace('"', '""')
            cur = conn.execute("PRAGMA table_xinfo(%s)" % q)
            cols = [dict(zip([d[0] for d in cur.description], r)) for r in cur.fetchall()]
            cur = conn.execute("PRAGMA index_list(%s)" % q)
            indexes = [dict(zip([d[0] for d in cur.description], r)) for r in cur.fetchall()]
            for ix in indexes:
                cur = conn.execute('PRAGMA index_xinfo("%s")' % ix["name"].replace('"', '""'))
                ix["columns"] = [dict(zip([d[0] for d in cur.description], r)) for r in cur.fetchall()]
            cur = conn.execute("PRAGMA foreign_key_list(%s)" % q)
            fks = [dict(zip([d[0] for d in cur.description], r)) for r in cur.fetchall()]
            schema[name] = {"columns": cols, "indexes": sorted(indexes, key=lambda i: i["name"]),
                            "foreign_keys": fks}
    finally:
        conn.close()
    from mace.properties import registry
    from mace.utils.property_keys import BLOB_KEYS
    reg = registry.load()
    props = [_dataclass_plain(reg[name]) for name in sorted(reg)]
    return {"schema.sql": "\n".join(lines) + "\n", "schema.json": schema,
            "registry.json": {"registry_version": registry.REGISTRY_VERSION, "properties": props,
                              "blob_keys": sorted(BLOB_KEYS)}}
