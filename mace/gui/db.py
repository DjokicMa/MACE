"""Read-only view of a MACE materials.db, paged on the server (spec 8.4.7, plan B6).

``MaterialDatabase`` opens the file read-write (WAL mode, CREATE TABLE IF NOT
EXISTS, migrations, a structures.db beside it), so the browser uses sqlite3
directly with a read-only URI against the same schema instead.

A page is at most 200 materials, found by keyset on (sort column,
material_id) with LIMIT, never by reading the whole table: 100k materials
show their first page in milliseconds and stay under 30 KB. Counts, the KPI
strip and the property names are cached per (file mtime, size, filters).
Filters run on indexed columns only (formula, status, calc type and status,
property name), and the text search is a LIKE with its wildcards escaped.
"""
from __future__ import annotations

import json
import os
import re
import sqlite3
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import quote

from mace.utils import property_keys

PAGE_MAX = 200
# sort keys: the column, its NULL stand-in (keyset needs no NULLs), and whether it is computed
SORTS = {
    "material_id": ("m.material_id", None, False), "formula": ("m.formula", None, False),
    "space_group": ("m.space_group", "-1", False), "dimensionality": ("m.dimensionality", "''", False),
    "status": ("m.status", "''", False), "source_type": ("m.source_type", "''", False),
    "updated_at": ("m.updated_at", "''", False), "created_at": ("m.created_at", "''", False),
    "n_calcs": ("n_calcs", "0", True), "n_completed": ("n_completed", "0", True),
}
DIMS = ("CRYSTAL", "SLAB", "POLYMER", "MOLECULE")
_CACHE: "OrderedDict[Tuple, Any]" = OrderedDict()
_CACHE_LOCK = threading.Lock()
_CACHE_MAX = 256
QUERY_LOG: List[str] = []           # test hooks: every SQL statement run (the "always paged" check)


IMMUTABLE_OPENS: List[str] = []    # test hooks: every immutable=1 open (never while a writer may be active)
OPEN_BUSY_S = 5.0                   # how long a busy database is retried at open before DbBusy

# SQLite extended result codes (sqlite3.Error.sqlite_errorcode, Python >= 3.11)
SQLITE_CANTOPEN = 14
SQLITE_READONLY_RECOVERY = 264
SQLITE_READONLY_ROLLBACK = 776
SQLITE_READONLY_CANTINIT = 1288
SQLITE_READONLY_DIRECTORY = 1544
_WAL_INDEX_CODES = {SQLITE_CANTOPEN, SQLITE_READONLY_RECOVERY, SQLITE_READONLY_CANTINIT, SQLITE_READONLY_DIRECTORY}
INTERRUPTED_TEXT = ("A job was interrupted while writing the database; the next MACE command that writes it "
                    "repairs it.")
BUSY_TEXT = "Database busy (a job is recording its result) - retrying"


class DbBusy(Exception):
    """The database is being written (``reason`` "busy") or a writer was
    killed mid-transaction and left a hot journal ("interrupted"). The routes
    answer 503 {"busy": true}; the page keeps what it shows and retries."""

    def __init__(self, reason: str = "busy", detail: str = ""):
        self.reason = reason
        super().__init__(INTERRUPTED_TEXT if reason == "interrupted" else (detail or BUSY_TEXT))


class _Conn(sqlite3.Connection):
    immutable = False


def _code(exc) -> Optional[int]:
    return getattr(exc, "sqlite_errorcode", None)


def _is_busy(exc) -> bool:
    c = _code(exc)
    return c is not None and (c & 0xFF) in (5, 6)


def _journal(path: Path) -> Path:
    return Path(str(path) + "-journal")


def _open(uri: str) -> "_Conn":
    conn = sqlite3.connect(uri, uri=True, timeout=0.1, check_same_thread=False, factory=_Conn)
    conn.execute("SELECT 1 FROM sqlite_master LIMIT 1")
    return conn


def connect(path: Path) -> sqlite3.Connection:
    """A read-only connection. The fallback is chosen from SQLite's error
    code, never its message: busy -> retried for OPEN_BUSY_S, then DbBusy; a
    hot journal left by a killed writer (SQLITE_READONLY_ROLLBACK) ->
    DbBusy("interrupted"); the codes that only mean "cannot use the WAL
    index" (a folder we cannot write) -> ``immutable=1``, and only while no
    ``-journal`` exists. Anything else is raised as before."""
    path = Path(path)
    uri = f"file:{quote(str(path.resolve()))}?mode=ro"
    t0 = time.monotonic()
    while True:
        try:
            conn = _open(uri)
            break
        except sqlite3.OperationalError as exc:
            code = _code(exc)
            if _is_busy(exc):
                if time.monotonic() - t0 < OPEN_BUSY_S:
                    time.sleep(0.1)
                    continue
                raise DbBusy("busy") from exc
            if code == SQLITE_READONLY_ROLLBACK:
                raise DbBusy("interrupted") from exc
            wal_index = code in _WAL_INDEX_CODES and (code != SQLITE_CANTOPEN or os.access(path, os.R_OK))
            if code is None:          # Python < 3.11: no codes; the old fallback, but never over a hot journal
                wal_index = True
            if not wal_index:
                raise
            if _journal(path).exists():
                raise DbBusy("interrupted") from exc
            # a WAL database in a directory we cannot write: read the file as is
            conn = sqlite3.connect(uri + "&immutable=1", uri=True, timeout=5, check_same_thread=False, factory=_Conn)
            conn.immutable = True
            if os.environ.get("MACE_GUI_TEST_HOOKS") == "1":
                IMMUTABLE_OPENS.append(str(path))
            break
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA busy_timeout = 5000")
    if os.environ.get("MACE_GUI_TEST_HOOKS") == "1":
        conn.set_trace_callback(lambda s: (QUERY_LOG.append(s), QUERY_LOG.__delitem__(slice(0, -2000))))
    return conn


def _checked(conn, path: Path) -> bool:
    """Whether a read must be checked with stamps before and after it: an
    immutable read (SQLite ignores locks and the WAL), or a database on a
    mount without cluster-wide locks (dbsafety's degraded mode)."""
    if getattr(conn, "immutable", False):
        return True
    try:
        from .dbsafety_loader import dbsafety
        return dbsafety().journal_policy(path)[1]
    except Exception:
        return False


def read(path: Path, fn):
    """Run ``fn(conn)`` in one read transaction (a page and its count from one
    snapshot). Busy errors become DbBusy; a checked read whose file changed
    while it ran is retried once, then reported as DbBusy, never as a 500."""
    path = Path(path)
    for attempt in range(2):
        conn = connect(path)
        try:
            checked = _checked(conn, path)
            before = _stamp(path) if checked else None
            try:
                conn.execute("BEGIN")
                out = fn(conn)
                conn.execute("COMMIT")
            except sqlite3.OperationalError as exc:
                if _is_busy(exc):
                    raise DbBusy("busy") from exc
                if _code(exc) == SQLITE_READONLY_ROLLBACK:
                    raise DbBusy("interrupted") from exc
                raise
        finally:
            conn.close()
        if not checked or _stamp(path) == before:
            return out
    raise DbBusy("busy")


def db_stamp(path: Path) -> Dict[str, Any]:
    """Stat only (the database, -wal and -journal): what the live refresh polls."""
    st = _stamp(Path(path))
    return {"stamp": f"{st[1]}:{st[2]}:" + ",".join(f"{a}:{b}" for a, b in st[3])}


def _tables(conn) -> List[str]:
    return [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")]


def is_materials_db(path: Path) -> bool:
    try:
        conn = connect(path)
    except DbBusy:
        return True            # being written: shown as a database (it is opened when it is free)
    except sqlite3.Error:
        return False
    try:
        return {"materials", "calculations"} <= set(_tables(conn))
    except sqlite3.Error:
        return False
    finally:
        conn.close()


def _add_reduced(row: Dict[str, Any]) -> None:
    """The reduced formula and Z beside the stored cell formula, for display (every reader of the list shows them):
    an organic formula (C and H, no alkali or alkaline-earth metal) in Hill order ("C3H4O3", "CH"; rounds 140, 149),
    any other as 1.1.6 gave it ("SiC", "CaCO3", "LiF", 4); a material whose runs hold no structure ("Unknown") gets
    ``formula_note`` instead."""
    from mace.properties import rows as prop_rows
    from mace.utils.formula import display_reduced, parse_formula
    if prop_rows.hill(row.get("formula")) is None:
        row["formula_note"] = NO_STRUCTURE
        return
    counts = parse_formula(row.get("formula") or "")
    if counts:
        row["reduced_formula"], row["z"] = display_reduced(counts)


NO_STRUCTURE = "no structure in this material's runs"


def _stamp(path: Path) -> Tuple:
    st = os.stat(path)
    extra = []
    for suffix in ("-wal", "-journal"):
        w = Path(str(path) + suffix)
        try:
            ws = w.stat()
            extra.append((ws.st_mtime_ns, ws.st_size))
        except FileNotFoundError:
            extra.append((0, 0))
    return (str(Path(path).resolve()), st.st_mtime_ns, st.st_size, tuple(extra))


def _cached(key: Tuple, fn):
    with _CACHE_LOCK:
        if key in _CACHE:
            _CACHE.move_to_end(key)
            return _CACHE[key]
    val = fn()
    with _CACHE_LOCK:
        _CACHE[key] = val
        while len(_CACHE) > _CACHE_MAX:
            _CACHE.popitem(last=False)
    return val


# ---------------------------------------------------------------- filters
class Filters:
    """What the filter bar sends: text, dimensionalities, a calc type and status present,
    a space-group range, a property present. Every value goes in as a parameter."""

    def __init__(self, q: str = "", dims=(), calc_type: str = "", calc_status: str = "", sg_min=None, sg_max=None,
                 prop: str = "", code: str = "", method: str = "", finished_since: str = "", record: str = "",
                 exprs=(), license: str = ""):
        self.q = (q or "").strip()[:100]
        self.dims = tuple(d for d in (dims or ()) if d in DIMS)
        self.calc_type = (calc_type or "")[:40]
        self.calc_status = (calc_status or "")[:40]
        self.sg_min = _int_or_none(sg_min)
        self.sg_max = _int_or_none(sg_max)
        self.prop = (prop or "")[:120]
        self.code = (code or "")[:40]                   # a calculation of this code
        self.method = (method or "")[:80]               # a calculation of this method (its display name)
        self.finished_since = (finished_since or "")[:32]   # a calculation finished on or after (ISO date)
        self.record = (record or "")[:40]               # materials.status ("Record: active / archived")
        # property filters in `mace database --action query --filter`'s grammar, combined with AND
        self.exprs = tuple(e.strip()[:300] for e in (exprs or ()) if e and e.strip())[:12]
        # "License: Any / Commercial-safe / Academic": a run of an academic model (``rows.license_of``) or none
        self.license = license if license in LICENSES else ""

    @classmethod
    def from_query(cls, get) -> "Filters":
        dims = [d for d in (get("dim") or "").split(",") if d]
        exprs = [e for e in (get("expr") or "").split("\n") if e.strip()]
        return cls(get("q") or "", dims, get("calc_type") or "", get("calc_status") or "", get("sg_min"), get("sg_max"),
                   get("prop") or "", get("code") or "", get("method") or "", get("finished_since") or "",
                   get("record") or "", exprs, get("license") or "")

    def key(self) -> Tuple:
        return (self.q, self.dims, self.calc_type, self.calc_status, self.sg_min, self.sg_max, self.prop, self.code,
                self.method, self.finished_since, self.record, self.exprs, self.license)

    def command(self) -> Optional[str]:
        """The property filters as the CLI command that gives the same materials (``mace database --action
        query``), or None without one."""
        if not self.exprs:
            return None
        import shlex
        return "mace database --action query " + " ".join(f"--filter {shlex.quote(e)}" for e in self.exprs)

    def describe(self, method_labels: Optional[Dict[str, str]] = None) -> List[str]:
        """The filters in words, for an export's metadata (empty: none); ``method_labels`` (``_method_labels``)
        names an academic model with its tag."""
        out = []
        if self.q:
            out.append(f"search: {self.q}")
        if self.dims:
            out.append("dimensionality: " + ", ".join(self.dims))
        if self.calc_type:
            out.append(f"calc_type: {self.calc_type}")
        if self.calc_status:
            out.append(f"calc_status: {self.calc_status}")
        if self.sg_min is not None:
            out.append(f"space_group >= {self.sg_min}")
        if self.sg_max is not None:
            out.append(f"space_group <= {self.sg_max}")
        if self.prop:
            out.append(f"property: {self.prop}")
        if self.code:
            out.append(f"code: {self.code}")
        if self.method:
            out.append(f"method: {(method_labels or {}).get(self.method, self.method)}")
        if self.finished_since:
            out.append(f"finished since {self.finished_since}")
        if self.record:
            out.append(f"record: {self.record}")
        if self.license:
            out.append(f"license: {LICENSES[self.license]}")
        out += [f"filter: {e}" for e in self.exprs]
        return out

    def where(self, conn=None) -> Tuple[str, List[Any]]:
        """The WHERE clause and its arguments; with the read's ``conn``, the
        search also matches a material's other ids (1.1.7 aliases of an older
        database's ids), when the database has them."""
        parts, args = [], []
        from mace.core.screen_rows import runs_sql      # a calculation run, not a machine-learned pre-screen
        run_c = runs_sql(conn, "c.") if conn is not None else "1"
        if self.q:
            like = "%" + self.q.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%"
            if conn is not None and "material_aliases" in _tables(conn):
                parts.append("(m.material_id LIKE ? ESCAPE '\\' OR m.formula LIKE ? ESCAPE '\\' OR EXISTS "
                             "(SELECT 1 FROM material_aliases a WHERE a.material_id = m.material_id "
                             "AND a.alias LIKE ? ESCAPE '\\'))")
                args += [like, like, like]
            else:
                parts.append("(m.material_id LIKE ? ESCAPE '\\' OR m.formula LIKE ? ESCAPE '\\')")
                args += [like, like]
        if self.dims:
            parts.append(f"m.dimensionality IN ({','.join('?' * len(self.dims))})")
            args += list(self.dims)
        if self.calc_type:
            parts.append("EXISTS (SELECT 1 FROM calculations c WHERE c.material_id = m.material_id AND c.calc_type = ? "
                         f"AND {run_c})")
            args.append(self.calc_type)
        if self.calc_status:
            parts.append("EXISTS (SELECT 1 FROM calculations c WHERE c.material_id = m.material_id AND c.status = ? "
                         f"AND {run_c})")
            args.append(self.calc_status)
        if self.sg_min is not None:
            parts.append("m.space_group >= ?")
            args.append(self.sg_min)
        if self.sg_max is not None:
            parts.append("m.space_group <= ?")
            args.append(self.sg_max)
        if self.prop:
            # a name renamed in 1.1.6 finds the rows of its old names too
            names = property_keys.query_names(self.prop, warn=False)
            parts.append("EXISTS (SELECT 1 FROM properties p WHERE p.material_id = m.material_id "
                         f"AND p.property_name IN ({','.join('?' * len(names))}))")
            args += names
        if self.code:
            from mace import codes
            # a row without the 1.1.7 code column's value is the default code's
            parts.append("EXISTS (SELECT 1 FROM calculations c WHERE c.material_id = m.material_id "
                         "AND ifnull(c.code, ?) = ?)")
            args += [codes.code_or_default(None), self.code]
        if self.method and conn is not None:
            forms = _method_forms(conn).get(self.method) or ["\x00"]
            parts.append("EXISTS (SELECT 1 FROM calculations c WHERE c.material_id = m.material_id "
                         f"AND c.method_json IN ({','.join('?' * len(forms))}))")
            args += forms
        if self.finished_since:
            parts.append("EXISTS (SELECT 1 FROM calculations c WHERE c.material_id = m.material_id "
                         f"AND c.completed_at >= ? AND {run_c})")
            args.append(self.finished_since)
        if self.record:
            parts.append("ifnull(m.status, '') = ?")
            args.append(self.record)
        if self.license and conn is not None:
            # Academic: a material with an academic model's run; Commercial-safe: a material with none
            ids = _academic_ids(conn) or ["\x00"]
            parts.append(("" if self.license == "academic" else "NOT ") + "EXISTS (SELECT 1 FROM calculations c WHERE "
                         f"c.material_id = m.material_id AND c.calc_id IN ({','.join('?' * len(ids))}))")
            args += ids
        if self.exprs and conn is not None:
            for e in self.exprs:            # a plain filter it cannot read, or a name nothing stores: said, not a match
                problem = expr_problem(conn, e)
                if problem:
                    raise ValueError(problem)
            ids = sorted(filter_ids(conn, self.exprs)) or ["\x00"]
            parts.append(f"m.material_id IN ({','.join('?' * len(ids))})")
            args += ids
        return (" AND ".join(parts) if parts else "1"), args


#: the License filter's values and words
LICENSES = {"commercial": "Commercial-safe", "academic": "Academic"}


def _academic_ids(conn) -> List[str]:
    """The calculations of an academic model (their ``settings_json`` holds its license tag: ``rows.license_of``)."""
    from mace.properties import rows as prop_rows
    have = {r[1] for r in conn.execute("PRAGMA table_info(calculations)")}
    if "settings_json" not in have:
        return []
    return [cid for cid, sj in conn.execute("SELECT calc_id, settings_json FROM calculations WHERE settings_json LIKE "
                                            "'%license_tag%'") if prop_rows.license_of(sj)]


def _method_forms(conn) -> Dict[str, List[str]]:
    """A method's display name (``rows._method_name``: "B3LYP-D3") -> the stored ``method_json`` texts it reads from."""
    from mace.properties import rows as prop_rows
    have = {r[1] for r in conn.execute("PRAGMA table_info(calculations)")}
    if "method_json" not in have:
        return {}
    out: Dict[str, List[str]] = {}
    for (mj,) in conn.execute("SELECT DISTINCT method_json FROM calculations WHERE method_json IS NOT NULL"):
        name = prop_rows._method_name(mj)
        if name:
            out.setdefault(name, []).append(mj)
    return out


def _method_labels(conn) -> Dict[str, str]:
    """A method's display name -> the name with its license tag (``rows.tagged``), for each method a row of which
    carries an academic model's tag (``settings_json.license_tag``, ``rows.license_of``): the method filter's label
    (its value stays the name)."""
    from mace.properties import rows as prop_rows
    have = {r[1] for r in conn.execute("PRAGMA table_info(calculations)")}
    if not {"method_json", "settings_json"} <= have:
        return {}
    out: Dict[str, str] = {}
    for mj, sj in conn.execute("SELECT DISTINCT method_json, settings_json FROM calculations WHERE method_json IS NOT "
                               "NULL AND settings_json LIKE '%license_tag%'"):
        name, lic = prop_rows._method_name(mj), prop_rows.license_of(sj)
        if name and lic and name not in out:
            out[name] = prop_rows.tagged(name, lic)
    return out


def _advanced(expr: str) -> bool:
    """Whether ``mace database --action query --filter EXPR`` reads one expression with the advanced grammar
    (parentheses, AND/OR/LIKE/IN/IS, a single "="), as the CLI decides it."""
    upper = expr.upper()
    if any(op in upper for op in ("(", ")", " AND ", " OR ", " LIKE ", " IN ", " IS ")):
        return True
    return "=" in expr and not any(op in expr for op in ("==", "!=", "<=", ">="))


#: one expression of the plain grammar (``mace.database.query.filters.parse_filter_string``): a name, a comparison and
#: a value that does not start with another comparison sign ("gap >> x" is not one)
_PLAIN = re.compile(r"^\s*(\w+)\s*(>=|<=|!=|==|>|<|=)\s*([^<>=!\s].*?)\s*$")


def expr_problem(conn, expr: str) -> Optional[str]:
    """Why a property filter of the plain grammar filters nothing, in a sentence (None when it can be read): it is not
    a name, a comparison and a value, or no row of this database stores the name. The view's own column names
    (``rows.view_columns``), a Key result's name and a renamed key's old names are names it stores. The advanced
    grammar is not checked here (it reads each material on its own, as the CLI's query does)."""
    if _advanced(expr):
        return None
    m = _PLAIN.match(expr)
    if not m:
        return (f'Could not read "{expr.strip()}". A filter is a property name, a comparison (<, <=, =, !=, >=, >) '
                f'and a value, for example gap > 3.')
    name = m.group(1)
    from mace.properties import rows as prop_rows
    if name in prop_rows.view_columns() or "properties" not in _tables(conn):
        return None
    from mace.database.query.filters import unknown_names
    return f'No stored property is called "{name}".' if unknown_names(conn, [expr]) else None


def filter_ids(conn, exprs) -> set:
    """The materials ``mace database --action query --filter E1 --filter E2 ...`` lists, by the CLI's own filter
    functions (``mace.database.query``) on rows read here (read-only): one advanced expression alone, else the
    filters combined with AND. ValueError for an expression the grammar refuses."""
    exprs = [e for e in exprs if e]
    materials = [dict(r) for r in conn.execute("SELECT * FROM materials")]
    for m in materials:                 # as MaterialDatabase.get_all_materials gives them to the CLI
        if m.get("metadata_json"):
            m["metadata"] = _json_or_none(m["metadata_json"])
    from mace.database.query.filters import filter_rows
    # one value per material and name the expressions use, the one the Database view shows (mace.properties.select;
    # "gap": the Band gap column's), read for those names only
    props = filter_rows(conn, exprs) if "properties" in _tables(conn) else []
    if len(exprs) == 1 and _advanced(exprs[0]):
        from mace.database.query.advanced_filters import evaluate_advanced_filter
        by_m: Dict[str, List[Dict[str, Any]]] = {}
        for p in props:
            by_m.setdefault(p["material_id"], []).append(p)
        out = set()
        for m in materials:
            try:
                if evaluate_advanced_filter(exprs[0], m, by_m.get(m["material_id"], [])):
                    out.add(m["material_id"])
            except Exception:       # boundary: as the CLI's query, a material the expression cannot read is no match
                continue
        return out
    from mace.database.query.filters import create_filter_from_strings
    return set(create_filter_from_strings(exprs, "AND").apply_to_materials(materials, props))


def _int_or_none(v):
    try:
        return int(v) if v not in (None, "") else None
    except (TypeError, ValueError):
        return None


def _require(conn) -> None:
    if "materials" not in _tables(conn):
        raise ValueError("not a MACE materials.db (no materials table)")


# ---------------------------------------------------------------- pages
def page(path: Path, sort: str = "material_id", direction: str = "asc", after: Optional[str] = None,
         limit: int = PAGE_MAX, filters: Optional[Filters] = None, with_total: bool = False) -> Dict[str, Any]:
    """One page of materials: keyset on (sort, material_id) for the table's columns
    (``after`` is the last row's [value, material_id]); LIMIT/OFFSET for the computed
    calculation counts (``after`` is the offset)."""
    if sort not in SORTS:
        raise ValueError(f"sort by one of {', '.join(SORTS)}")
    desc = str(direction).lower() == "desc"
    limit = max(1, min(int(limit), PAGE_MAX))
    filters = filters or Filters()
    col, null, computed = SORTS[sort]

    def run(conn):
        _require(conn)
        from mace.core.screen_rows import runs_sql      # the counts are of calculation runs
        run_only = runs_sql(conn)
        where, args = filters.where(conn)
        expr = col if null is None else f"ifnull({col}, {null})"
        op, order = ("<", "DESC") if desc else (">", "ASC")
        offset = 0
        if computed:
            try:
                offset = max(0, int(after or 0))
            except ValueError:
                raise ValueError("after is the offset for a computed column")
            sql = (f"SELECT m.material_id, m.formula, m.space_group, m.dimensionality, m.source_type, m.status, m.updated_at, "
                   f"ifnull(c.n, 0) AS n_calcs, ifnull(c.done, 0) AS n_completed FROM materials m "
                   f"LEFT JOIN (SELECT material_id, COUNT(*) AS n, SUM(status = 'completed') AS done FROM calculations "
                   f"WHERE {run_only} GROUP BY material_id) c ON c.material_id = m.material_id WHERE {where} "
                   f"ORDER BY {expr} {order}, m.material_id {order} LIMIT ? OFFSET ?")
            rows = [dict(r) for r in conn.execute(sql, args + [limit + 1, offset])]
        else:
            kw, kargs = where, list(args)
            if after:
                try:
                    v, mid = json.loads(after)
                except (ValueError, TypeError):
                    raise ValueError("after is the last row's [value, material_id]")
                kw = f"({where}) AND ({expr}, m.material_id) {op} (?, ?)"
                kargs = args + [v, mid]
            sql = (f"SELECT m.material_id, m.formula, m.space_group, m.dimensionality, m.source_type, m.status, m.updated_at "
                   f"FROM materials m WHERE {kw} ORDER BY {expr} {order}, m.material_id {order} LIMIT ?")
            rows = [dict(r) for r in conn.execute(sql, kargs + [limit + 1])]
            # the page's calculation counts: one indexed query for its ids
            ids = [r["material_id"] for r in rows[:limit]]
            counts = {}
            if ids:
                counts = {r[0]: (r[1], r[2] or 0) for r in conn.execute(
                    f"SELECT material_id, COUNT(*), SUM(status = 'completed') FROM calculations "
                    f"WHERE material_id IN ({','.join('?' * len(ids))}) AND {run_only} GROUP BY material_id", ids)}
            for r in rows:
                r["n_calcs"], r["n_completed"] = counts.get(r["material_id"], (0, 0))
        more = len(rows) > limit
        rows = rows[:limit]
        for r in rows:
            _add_reduced(r)
        _decorate(conn, rows)
        nxt = None
        if more and rows:
            last = rows[-1]
            if computed:
                nxt = str(offset + limit)
            else:
                v = last.get(sort)
                if v is None:
                    v = int(null) if null and null.lstrip("-").isdigit() else ""
                nxt = json.dumps([v, last["material_id"]])
        out = {"rows": rows, "next": nxt, "sort": sort, "dir": "desc" if desc else "asc", "limit": limit,
               "offset": offset if computed else None, "readonly_snapshot": bool(getattr(conn, "immutable", False))}
        if with_total:          # the count from the same snapshot as the page
            out["total"] = conn.execute(f"SELECT COUNT(*) FROM materials m WHERE {where}", args).fetchone()[0]
        return out
    return read(path, run)


def _decorate(conn, rows: List[Dict[str, Any]]) -> None:
    """The Materials view's columns of one page's rows (DB_UX_AUDIT §3.1): the dimensionality words, the symmetry
    (``rows.symmetry_text``: SG, LG, rod or point group, DB-10), the codes, the runs by status (DB-16), the band gap
    of the Key results rule and the newest finished run's date. Queries of the page's ids only."""
    from mace import codes
    from mace.properties import rows as prop_rows
    ids = [r["material_id"] for r in rows]
    if not ids:
        return
    marks = ",".join("?" * len(ids))
    meta = {mid: _json_or_none(mj) for mid, mj in conn.execute(
        f"SELECT material_id, metadata_json FROM materials WHERE material_id IN ({marks})", ids)}
    have = {r[1] for r in conn.execute("PRAGMA table_info(calculations)")}
    default = codes.code_or_default(None)
    from mace.core.screen_rows import runs_sql      # the runs by status count calculation runs (the codes list all)
    run_only = runs_sql(conn)
    by_status: Dict[str, Dict[str, int]] = {}
    for mid, status, n in conn.execute(f"SELECT material_id, ifnull(status, ''), COUNT(*) FROM calculations "
                                       f"WHERE material_id IN ({marks}) AND {run_only} GROUP BY 1, 2", ids):
        by_status.setdefault(mid, {})[status] = n
    used: Dict[str, List[Tuple[str, Any]]] = {}
    if "code" in have:
        version = "code_version" if "code_version" in have else "NULL"
        for mid, code, ver in conn.execute(f"SELECT DISTINCT material_id, ifnull(code, ?), {version} FROM "
                                           f"calculations WHERE material_id IN ({marks})", [default] + ids):
            used.setdefault(mid, []).append((code, ver))
    finished = dict(conn.execute(f"SELECT material_id, max(completed_at) FROM calculations WHERE status = 'completed' "
                                 f"AND material_id IN ({marks}) AND {run_only} GROUP BY 1", ids).fetchall())
    for r in rows:
        mid = r["material_id"]
        r["dim_label"] = prop_rows.dimensionality_label(r.get("dimensionality"))
        sym = (meta.get(mid) or {}).get("symmetry") if isinstance(meta.get(mid), dict) else None
        if sym is None and r.get("space_group") not in (None, ""):
            sym = {"kind": "space", "number": r["space_group"], "source": "space_group"}
        r["symmetry"], r["symmetry_title"] = prop_rows.symmetry_text(sym)
        names = used.get(mid) or ([(default, None)] if r.get("n_calcs") else [])
        # a run that recorded no version adds no label of its own when a run of the same code recorded one
        versioned = {n for n, v in names if v}
        names = [(n, v) for n, v in names if v or n not in versioned]
        # each code with the versions its runs record ("CRYSTAL17 v1.0.2"), the default code first
        r["codes"] = list(dict.fromkeys(_code_label(codes, n, v) for n, v in
                                        sorted(names, key=lambda x: (x[0] != default, x[0], str(x[1] or "")))))
        r["source_label"] = source_label(r.get("source_type"))
        s = by_status.get(mid, {})
        r["runs"] = {"total": sum(s.values()), "finished": s.get("completed", 0), "failed": s.get("failed", 0),
                     "running": sum(s.get(k, 0) for k in ("running", "submitted", "pending"))}
        r["finished_at"] = finished.get(mid)
        # a crystal's band gap, a molecule's HOMO-LUMO gap (the Key results rule), with its note ("SCF mesh")
        gap = next((k for k in prop_rows.key_results(conn, mid, families=("gap", "homo_lumo_gap"))["rows"]
                    if k["primary"]), None)
        r["band_gap"] = {"display": gap["display"], "unit_text": gap["unit_text"], "calc_id": gap["calc_id"],
                         "type_label": gap["type_label"], "key": gap["key"], "note": gap["note"],
                         "label": gap["label_plain"], "family": gap["family"]} if gap else None


def _json_or_none(text):
    try:
        return json.loads(text) if text else None
    except ValueError:
        return None


#: where a material came from (``materials.source_type``), in words (the Inspector's badge, ``mace database``)
SOURCE_LABELS = {"cif": "From a CIF", "d12": "Input deck", "pwi": "Input file", "lmp": "Input file",
                 "manual": "Entered by hand", "builder": "Builder"}


def source_label(source_type) -> Optional[str]:
    """A material's source in words ("From a CIF"); a value MACE does not write is shown as stored."""
    if not source_type:
        return None
    return SOURCE_LABELS.get(str(source_type).lower(), str(source_type))


def _code_label(codes, name: str, version: Optional[str] = None, short: bool = False) -> str:
    """A code's product name with a run's stored version, once ("CRYSTAL17 v1.0.2", "Quantum ESPRESSO 7.4.1";
    ``short``: "CRYSTAL17"; ``codes.version_label``); without a version its product name; an unknown one as
    stored."""
    return codes.version_label(name, version, short=short)


def count(path: Path, filters: Optional[Filters] = None) -> int:
    filters = filters or Filters()

    def run():
        def q(conn):
            _require(conn)
            where, args = filters.where(conn)
            return conn.execute(f"SELECT COUNT(*) FROM materials m WHERE {where}", args).fetchone()[0]
        return read(path, q)
    return _cached(("count", _stamp(path), filters.key()), run)


def offset_of(path: Path, sort: str, direction: str, index: int, filters: Optional[Filters] = None) -> Optional[str]:
    """The ``after`` cursor that starts a page at row ``index`` (a jump to the end, Home/End, a scrollbar drag)."""
    if sort not in SORTS:
        raise ValueError("unknown sort")
    col, null, computed = SORTS[sort]
    if computed or index <= 0:
        return str(max(0, index)) if computed else None
    filters = filters or Filters()
    desc = str(direction).lower() == "desc"
    order = "DESC" if desc else "ASC"

    def run(conn):
        where, args = filters.where(conn)
        r = conn.execute(f"SELECT {col if null is None else f'ifnull({col}, {null})'} AS v, m.material_id FROM materials m WHERE {where} "
                         f"ORDER BY v {order}, m.material_id {order} LIMIT 1 OFFSET ?", args + [index - 1]).fetchone()
        return json.dumps([r[0], r[1]]) if r else None
    return read(path, run)


def stats(path: Path) -> Dict[str, Any]:
    def q(conn):
        _require(conn)
        tables = _tables(conn)
        from mace.core.screen_rows import runs_sql      # the counts are of calculation runs
        run_only = runs_sql(conn)
        status = dict(conn.execute(f"SELECT status, COUNT(*) FROM calculations WHERE {run_only} GROUP BY status").fetchall())
        types = dict(conn.execute(f"SELECT calc_type, COUNT(*) FROM calculations WHERE {run_only} "
                                  "GROUP BY calc_type").fetchall())
        n_props = conn.execute("SELECT COUNT(*) FROM properties").fetchone()[0] if "properties" in tables else 0
        n_mat = conn.execute("SELECT COUNT(*) FROM materials").fetchone()[0]
        dims = dict(conn.execute("SELECT ifnull(dimensionality, ''), COUNT(*) FROM materials GROUP BY 1").fetchall())
        last = conn.execute(f"SELECT max(ifnull(completed_at, created_at)) FROM calculations WHERE {run_only}").fetchone()[0]
        # DB-11: "Property values" counts the large JSON values (property_blobs) too; the stored arrays apart
        n_blobs = conn.execute("SELECT COUNT(*) FROM property_blobs").fetchone()[0] if "property_blobs" in tables else 0
        n_arrays = conn.execute("SELECT COUNT(*) FROM property_arrays").fetchone()[0] \
            if "property_arrays" in tables else 0
        from mace import codes
        have = {r[1] for r in conn.execute("PRAGMA table_info(calculations)")}
        default = codes.code_or_default(None)
        used = [r[0] for r in conn.execute("SELECT DISTINCT ifnull(code, ?) FROM calculations", (default,))] \
            if "code" in have else ([default] if sum(status.values()) else [])
        # the Calculations view lists the machine-learned pre-screens too: their types and statuses, when there are any
        screens = {}
        from mace.core.screen_rows import screen_count      # the MLIP pre-screens the totals leave out, when any
        n_screens = screen_count(conn)
        if n_screens:
            screens["screen_runs"] = n_screens
        if run_only != "1":
            for key, col in (("screen_calc_types", "calc_type"), ("screen_calc_status", "status")):
                got = dict(conn.execute(f"SELECT {col}, COUNT(*) FROM calculations WHERE NOT {run_only} "
                                        f"GROUP BY {col}").fetchall())
                if got:
                    screens[key] = got
        return {**screens, "n_materials": n_mat, "calc_status": status, "calc_types": types, "n_properties": n_props,
                "n_calculations": sum(status.values()), "last_calc_at": last,
                "dimensionality": dims, "readonly_snapshot": bool(getattr(conn, "immutable", False)),
                "n_blobs": n_blobs, "n_values": n_props + n_blobs, "n_arrays": n_arrays,
                "codes": [{"name": n, "label": _code_label(codes, n)} for n in sorted(used, key=lambda n: (n != default, n))],
                "methods": sorted(_method_forms(conn)), "method_labels": _method_labels(conn),
                "records": sorted(r[0] for r in conn.execute("SELECT DISTINCT status FROM materials") if r[0])}
    return _cached(("stats", _stamp(path)), lambda: read(path, q))


# ---------------------------------------------------------------- the flat Calculations view (DB_UX_AUDIT §3.5)
#: a machine-learned pre-screen's key result (mace.builder.screen's first screening key)
SCREEN_KEY = "mlip_energy_per_atom"
CALC_SORTS = {"finished": "ifnull(c.completed_at, '')", "material_id": "c.material_id", "calc_type": "c.calc_type",
              "status": "ifnull(c.status, '')"}


def _calc_where(conn, filters: Filters) -> Tuple[str, List[Any]]:
    """The Calculations view's filters: the materials' (search, dimensionality, record, property filters) and the
    calculation's own (type, status, code, method, finished since)."""
    parts, args = [], []
    mat = Filters(filters.q, filters.dims, "", "", filters.sg_min, filters.sg_max, filters.prop, "", "", "",
                  filters.record, filters.exprs)
    mw, ma = mat.where(conn)
    if mw != "1":
        parts.append(f"c.material_id IN (SELECT m.material_id FROM materials m WHERE {mw})")
        args += ma
    if filters.calc_type:
        parts.append("c.calc_type = ?")
        args.append(filters.calc_type)
    if filters.calc_status:
        parts.append("c.status = ?")
        args.append(filters.calc_status)
    have = {r[1] for r in conn.execute("PRAGMA table_info(calculations)")}
    if filters.code and "code" in have:
        from mace import codes
        parts.append("ifnull(c.code, ?) = ?")
        args += [codes.code_or_default(None), filters.code]
    if filters.method:
        forms = _method_forms(conn).get(filters.method) or ["\x00"]
        parts.append(f"c.method_json IN ({','.join('?' * len(forms))})")
        args += forms
    if filters.finished_since:
        parts.append("c.completed_at >= ?")
        args.append(filters.finished_since)
    if filters.license:
        ids = _academic_ids(conn) or ["\x00"]
        parts.append(("" if filters.license == "academic" else "NOT ") + f"c.calc_id IN ({','.join('?' * len(ids))})")
        args += ids
    return (" AND ".join(parts) if parts else "1"), args


def calculations_page(path: Path, filters: Optional[Filters] = None, sort: str = "finished", direction: str = "desc",
                      offset: int = 0, limit: int = PAGE_MAX) -> Dict[str, Any]:
    """One page of the flat Calculations view: every calculation of the database (or the filtered ones) with its
    material, type label, code, method, status, finished date, wall time and its key result (the first Key
    results family its type gives); ``total`` from the same snapshot."""
    if sort not in CALC_SORTS:
        raise ValueError(f"sort by one of {', '.join(CALC_SORTS)}")
    filters = filters or Filters()
    order = "DESC" if str(direction).lower() == "desc" else "ASC"
    limit = max(1, min(int(limit), PAGE_MAX))
    offset = max(0, int(offset or 0))

    def run(conn):
        _require(conn)
        from mace import codes
        from mace.properties import rows as prop_rows
        where, args = _calc_where(conn, filters)
        have = {r[1] for r in conn.execute("PRAGMA table_info(calculations)")}
        cols = ["c.calc_id", "c.material_id", "c.calc_type", "c.status", "c.completed_at", "c.output_file"]
        cols += [f"c.{x}" if x in have else f"NULL AS {x}" for x in ("calc_subtype", "code", "code_version",
                                                                         "method_json", "settings_json",
                                                                         "error_type", "error_message")]
        got = [dict(r) for r in conn.execute(
            f"SELECT {', '.join(cols)} FROM calculations c WHERE {where} ORDER BY {CALC_SORTS[sort]} {order}, "
            f"c.calc_id {order} LIMIT ? OFFSET ?", args + [limit, offset])]
        total = conn.execute(f"SELECT COUNT(*) FROM calculations c WHERE {where}", args).fetchone()[0]
        ids = [r["calc_id"] for r in got]
        keys = sorted({k for _f, ks, _t, _d in prop_rows.KEY_RESULTS for k in ks} | {"wall_time_s", SCREEN_KEY})
        stored: Dict[Tuple[str, str], Tuple[Any, Any, Any]] = {}
        if ids:
            for cid, name, value, text, unit in conn.execute(
                    f"SELECT calc_id, property_name, property_value, property_value_text, property_unit FROM properties "
                    f"WHERE calc_id IN ({','.join('?' * len(ids))}) AND property_name IN ({','.join('?' * len(keys))})",
                    ids + keys):
                stored[(cid, name)] = (value, text, unit)
        default = codes.code_or_default(None)
        from mace.core import screen_rows
        from mace.gui.db_routes import _error_text
        for r in got:
            r["calc_type_label"] = prop_rows.calc_type_label(r["calc_type"], r.get("calc_subtype"))
            r["type_label"] = prop_rows.type_label(r["calc_type"], r.pop("calc_subtype"))
            r["error_text"] = _error_text(r.get("error_type"), r.get("status"))     # the failure class in words
            r["screen"] = screen_rows.is_screen(r)          # a machine-learned pre-screen (its Type cell's chip)
            r["code_label"] = _code_label(codes, r["code"] or default, r.pop("code_version"), short=True)
            name, lic = prop_rows._method_name(r.pop("method_json")), prop_rows.license_of(r.pop("settings_json"))
            # the method as the CLI prints it (tagged), the name alone and an academic model's {"date"} (its chip)
            r["method"], r["method_name"], r["academic"] = prop_rows.tagged(name, lic), name, prop_rows._academic(lic)
            r["file"] = Path(str(r.pop("output_file") or "")).name or None
            wall = stored.get((r["calc_id"], "wall_time_s"))
            r["wall_time_s"] = wall[0] if wall else None
            r["key_result"] = None
            # a pre-screen's key result is its MLIP energy per atom; a run's the first Key results family its type gives
            fams = [("mlip", (SCREEN_KEY,), (r["calc_type"],), ())] if r["screen"] else prop_rows.KEY_RESULTS
            for family, names, types, _d in fams:
                if r["calc_type"] not in types:
                    continue
                name = next((n for n in names if (r["calc_id"], n) in stored), None)
                if name is None:
                    continue
                v, text, unit = stored[(r["calc_id"], name)]
                shown = prop_rows.row(name, v, text, unit, None, None, None, r, False, None)
                r["key_result"] = {"label": shown["label"], "label_plain": shown["label_plain"],
                                   "display": shown["display"], "unit_text": shown["unit_text"], "key": name}
                break
            r.pop("code")
        return {"rows": got, "total": total, "offset": offset, "limit": limit, "sort": sort,
                "dir": order.lower(), "readonly_snapshot": bool(getattr(conn, "immutable", False))}
    return read(path, run)


def property_names(path: Path) -> List[str]:
    def q(conn):
        if "properties" not in _tables(conn):
            return []
        names = {r[0] for r in conn.execute("SELECT DISTINCT property_name FROM properties")}
        if "property_blobs" in _tables(conn):
            names |= {r[0] for r in conn.execute("SELECT DISTINCT property_name FROM property_blobs")}
        # an old database's renamed names under their current ones
        return sorted({property_keys.ALIASES.get(n, n) for n in names})
    return _cached(("props", _stamp(path)), lambda: read(path, q))


def summary(path: Path) -> Dict[str, Any]:
    """Every material in one answer (the Phase 2 route, for scripts; the page uses page())."""
    return read(path, _summary)


def _summary(conn) -> Dict[str, Any]:
    tables = _tables(conn)
    if "materials" not in tables:
        raise ValueError("not a MACE materials.db (no materials table)")
    has_props = "properties" in tables
    from mace.core.screen_rows import runs_sql      # the counts are of calculation runs
    run_only = runs_sql(conn)
    rows = conn.execute(f"""
        SELECT m.material_id, m.formula, m.space_group, m.dimensionality,
               m.source_type, m.status, m.updated_at,
               ifnull(c.n, 0) AS n_calcs, ifnull(c.done, 0) AS n_completed
        FROM materials m LEFT JOIN (SELECT material_id, COUNT(*) AS n, SUM(status = 'completed') AS done
                                    FROM calculations WHERE {run_only} GROUP BY material_id) c
                                    ON c.material_id = m.material_id
        ORDER BY m.material_id""").fetchall()
    status = dict(conn.execute(f"SELECT status, COUNT(*) FROM calculations WHERE {run_only} GROUP BY status").fetchall())
    types = dict(conn.execute(f"SELECT calc_type, COUNT(*) FROM calculations WHERE {run_only} "
                              "GROUP BY calc_type").fetchall())
    n_props = conn.execute("SELECT COUNT(*) FROM properties").fetchone()[0] if has_props else 0
    materials = [dict(r) for r in rows]
    for m in materials:
        _add_reduced(m)
    return {"materials": materials, "calc_status": status, "calc_types": types, "n_properties": n_props}


def material(path: Path, material_id: str) -> Dict[str, Any]:
    return read(path, lambda conn: _material(conn, material_id))


def _material(conn, material_id: str) -> Dict[str, Any]:
    if "material_aliases" in _tables(conn):     # an older database's id under its 1.1.7 form
        alias = conn.execute("SELECT material_id FROM material_aliases WHERE alias = ?", (material_id,)).fetchone()
        material_id = alias[0] if alias else material_id
    m = conn.execute("SELECT * FROM materials WHERE material_id = ?", (material_id,)).fetchone()
    if m is None:
        raise KeyError(material_id)
    calcs = [dict(r) for r in conn.execute(
        """SELECT calc_id, calc_type, calc_subtype, status, slurm_job_id,
                  created_at, completed_at, input_file, output_file, work_dir, settings_json,
                  error_type
           FROM calculations WHERE material_id = ? ORDER BY created_at""",
        (material_id,))]
    from mace.properties import rows as prop_rows
    from mace.gui.db_routes import _error_text
    for c in calcs:
        c["type_label"] = prop_rows.type_label(c["calc_type"], c.get("calc_subtype"))
        c["error_text"] = _error_text(c.get("error_type"), c.get("status"))
        try:
            c["settings"] = json.loads(c.pop("settings_json") or "null")
        except json.JSONDecodeError:
            c["settings"] = None
    props = []
    tables = _tables(conn)
    if "properties" in tables:
        # the large JSON values (1.1.6: the property_blobs table) with the
        # rest, as one list; the page shows them cut, with Copy JSON
        blobs = ("""
               UNION ALL
               SELECT property_category, property_name, NULL, property_value_text, property_unit, calc_id
               FROM property_blobs WHERE material_id = ?""" if "property_blobs" in tables else "")
        props = [dict(r) for r in conn.execute(
            f"""SELECT property_category, property_name, property_value,
                      property_value_text, property_unit, calc_id
               FROM properties WHERE material_id = ?{blobs}
               ORDER BY property_category, property_name""",
            (material_id, material_id) if blobs else (material_id,))]
        # names renamed in 1.1.6 shown under their current names
        props = property_keys.normalize_rows(props, scope=('calc_id',))
    out = dict(m)
    _add_reduced(out)
    out["source_label"] = source_label(out.get("source_type"))
    try:
        out["metadata"] = json.loads(out.pop("metadata_json") or "null")
    except json.JSONDecodeError:
        out["metadata"] = None
    return {"material": out, "calculations": calcs, "properties": props}


# ---------------------------------------------------------------- export (plan B6; CLI/GUI parity 1.1.6)
EXPORT_TYPES = {"csv": "text/csv; charset=utf-8", "json": "application/json",
                "excel": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                "latex": "application/x-latex; charset=utf-8", "html": "text/html; charset=utf-8"}


def export(path: Path, fmt: str, sort: str = "material_id", direction: str = "asc",
           filters: Optional[Filters] = None) -> bytes:
    """The filtered, sorted materials as ``mace database --action export``
    writes them, in any of its formats (csv, json, excel, latex, html): the
    rows are read here (read-only: export_materials() needs a MaterialDatabase,
    which opens the file read-write), each the materials row with
    "metadata" read from metadata_json and the property values
    (db_export_values.add_property_values, as the CLI), and the CLI's own
    ExportFormatter writes them. Nothing is written on the server."""
    from mace.utils.db_export_formats import ExportFormatter
    from mace.utils.db_export_values import add_property_values
    if fmt not in EXPORT_TYPES:
        raise ValueError("format is " + ", ".join(EXPORT_TYPES))
    if sort not in SORTS:
        raise ValueError("unknown sort")
    filters = filters or Filters()
    col, null, computed = SORTS[sort]
    order = "DESC" if str(direction).lower() == "desc" else "ASC"
    conn = connect(path)
    try:
        _require(conn)
        where, args = filters.where(conn)
        labels = _method_labels(conn) if filters.method else None
        if computed:
            from mace.core.screen_rows import runs_sql      # the counts are of calculation runs
            sql = (f"SELECT m.* FROM materials m LEFT JOIN (SELECT material_id, COUNT(*) AS n_calcs, "
                   f"SUM(status = 'completed') AS n_completed FROM calculations WHERE {runs_sql(conn)} "
                   f"GROUP BY material_id) c "
                   f"ON c.material_id = m.material_id WHERE {where} ORDER BY ifnull({col}, {null}) {order}, m.material_id {order}")
        else:
            expr = col if null is None else f"ifnull({col}, {null})"
            sql = f"SELECT m.* FROM materials m WHERE {where} ORDER BY {expr} {order}, m.material_id {order}"
        data = [dict(r) for r in conn.execute(sql, args)]
        for r in data:
            if r.get("metadata_json"):
                try:
                    r["metadata"] = json.loads(r["metadata_json"])
                except json.JSONDecodeError:
                    pass
        if data and "properties" in _tables(conn):
            add_property_values(conn, data)
    finally:
        conn.close()
    described = filters.describe(labels)
    meta = ({"export_type": "filtered_materials", "filters": described} if described
            else {"export_type": "all_materials"})
    out = ExportFormatter().render(data, fmt, metadata=meta)
    if out is None:
        raise ValueError("no materials to export" + (" (the filters match none)" if described else ""))
    return out
