"""The run record a folder build writes beside each calculation's properties (`mace analyze --extract-properties
DIR --register`, the GUI's Update from Folder): what a workflow records for its own runs, read from the outputs
and the stored rows for runs that only exist as files.

* ``run_dates``: a run's start and end as its output prints them (CRYSTAL's STARTING/TERMINATION DATE lines,
  pw.x's banner and last line); a log whose program prints no date (LAMMPS) gives the file's time, flagged
  ``flags_json.dates = "file time"``; a date that is not printed stays None, never the build's clock;
* ``phonon_subtype``: ``calc_subtype`` of a phonon run (a FREQ calculation printing its phonon bands or DOS);
* ``infer_lineage``: a properties run's parent (``prerequisite_calc_id``) is the newest completed SP, else OPT,
  of its material in the same folder tree at the same geometry; a non-OPT run's ``geometry_source_calc_id`` is
  the OPT whose final geometry is its starting one; a restart of a run of its own type (an OPT from an OPT, an SP
  from an SP: its deck asks for GUESSP with the parent's ``.f9`` staged beside it as ``<deck stem>.f20``) has that
  run as its ``geometry_source_calc_id``, and only when the staged file is that run's ``.f9`` byte for byte and its
  final geometry is the restart's starting one; all flagged ``flags_json.lineage = "inferred"``. A recorded
  edge (set, and not flagged inferred) is never changed;
* ``fill_run_columns``: ``code_version``, ``method_json`` and ``method_fingerprint`` of the default code's runs
  from their output's banner and stored rows (``dft_functional``, ``basis_set``, the gCP rows) through
  ``mace.methods.descriptor``; a properties run has its wavefunction's method, its parent's
  (``flags_json.method_source = "parent"``); another code's run gets its columns from its own store path;
* ``store_symmetry``: ``materials.metadata_json.symmetry`` = ``{"kind", "number", "symbol", "source"}`` (space,
  layer, rod or point group by the material's dimensionality), ``"reason"`` when no run stores the group;
* ``finish_build``: all of the above for the calculations of one build;
* ``code_run_row``: the calculations row another code's run gets from its run record (its sidecar), one helper for
  the queue's ``register_run`` and the folder build's ``store_code_run``;
* ``record_submission``: the row of a job `mace submit` submitted without --track (``settings_json.run_mode =
  "submitted"``, recorded only: no recovery ever acts on it); ``settle_left_queue``: the end state of such a row
  whose job left the queue without its completion step settling it.

Standard library at module level; a code's reader, the methods registry and the calculation kinds are imported
inside the functions that need them. No code is named: a code is reached through the registry (record_submission
reads a deck of the default code with the queue manager's own readers, as `mace run` records one).
"""
from __future__ import annotations

import contextlib
import filecmp
import json
import math
import os
import re
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

PHONON_BAND = "PHONON_BAND"
PHONON_DOS = "PHONON_DOS"
INFERRED = "inferred"
FILE_TIME = "file time"
#: what CRYSTAL prints for a FREQCALC run with BANDS (the banner "*  PHONON BANDS  *",
#: examples/suite/2-dense-3d/diamond/PHONON_BAND/diamond_phonon_band.out:1376) and with PDOS (the information
#: lines "INFORMATION **** PDOS **** ...", diamond_phonon_dos.out:204, EC_phonon_dos.out:135)
_PHONON_BANDS = re.compile(r"^ \*\s+PHONON BANDS\s+\*\s*$", re.M)
_PHONON_DOS = re.compile(r"^ INFORMATION \*\*\*\* PDOS \*\*\*\*", re.M)

# --- dates ------------------------------------------------------------------------------------------------------
_EDGE = 256 * 1024
#: CRYSTAL: day, month, year, time (diamond_sp.out:61 " EEEEEEEEEE STARTING  DATE 22 10 2026 TIME 18:52:41.1",
#: :662 " EEEEEEEEEE TERMINATION  DATE 22 10 2026 TIME 18:53:09.2"; never the INT_CALC or SCF lines)
_CRY_START = re.compile(r"^ EEEEEEEEEE STARTING\s+DATE\s+(\d{1,2}) (\d{1,2}) (\d{4}) TIME (\d{1,2}):(\d{2}):(\d{2}(?:\.\d+)?)",
                        re.M)
_CRY_END = re.compile(r"^ EEEEEEEEEE TERMINATION\s+DATE\s+(\d{1,2}) (\d{1,2}) (\d{4}) TIME (\d{1,2}):(\d{2}):"
                      r"(\d{2}(?:\.\d+)?)", re.M)
#: pw.x: the banner (F03_diamond_pbe_scf.pwo:2 "Program PWSCF v.7.4.1 starts on 30Oct2026 at 14:43:10") and its
#: last line (:336 "This run was terminated on:  14:43:14  30Oct2026"); the day and the time fields may be
#: space-padded (Fortran i2)
_QE_START = re.compile(r"Program PWSCF v\.\S+ starts on\s*(\d{1,2})([A-Za-z]{3})(\d{4}) at\s*(\d{1,2}):\s*(\d{1,2}):"
                       r"\s*(\d{1,2})")
_QE_END = re.compile(r"This run was terminated on:\s*(\d{1,2}):\s*(\d{1,2}):\s*(\d{1,2})\s+(\d{1,2})([A-Za-z]{3})"
                     r"(\d{4})")
_MONTHS = {m: i for i, m in enumerate(("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov",
                                       "dec"), start=1)}
#: a log whose program prints no date: LAMMPS's first line names its version's date only ("LAMMPS (2 Aug 2023 -
#: Update 2)", tests/data/lammps/h2-diamond-sp/job.log:1); its "Total wall time: 0:00:00" (:105) gives the start
_NO_DATE_LOG = re.compile(r"\ALAMMPS \(")
_WALL = re.compile(r"^Total wall time:\s+(\d+):(\d{2}):(\d{2})\s*$", re.M)


def _head_tail(path) -> Tuple[str, str]:
    with open(path, "rb") as fh:
        head = fh.read(_EDGE)
        size = os.fstat(fh.fileno()).st_size
        if size > 2 * _EDGE:
            fh.seek(size - _EDGE)
            tail = fh.read()
        else:
            fh.seek(0)
            tail = fh.read()
    return head.decode("utf-8", "replace"), tail.decode("utf-8", "replace")


def _crystal_date(m) -> datetime:
    d, mo, y, h, mi, s = m.groups()
    return datetime(int(y), int(mo), int(d), int(h), int(mi)) + timedelta(seconds=float(s))


def _qe_date(d, mon, y, h, mi, s) -> Optional[datetime]:
    month = _MONTHS.get(mon.lower())
    return datetime(int(y), month, int(d), int(h), int(mi), int(s)) if month else None


def run_dates(out) -> Dict[str, Optional[str]]:
    """``{"started_at", "completed_at", "dates"}`` of the run whose output is ``out``: ISO times as the output
    prints them (``dates`` None), or for a log that prints no date its file's time as the end and the end minus
    its printed wall time as the start (``dates`` = ``FILE_TIME``). A time that cannot be read is None."""
    out_dates: Dict[str, Optional[str]] = {"started_at": None, "completed_at": None, "dates": None}
    try:
        head, tail = _head_tail(out)
    except OSError:
        return out_dates
    start = _CRY_START.search(head)
    ends = list(_CRY_END.finditer(tail))
    if start or ends:
        out_dates["started_at"] = _crystal_date(start).isoformat() if start else None
        out_dates["completed_at"] = _crystal_date(ends[-1]).isoformat() if ends else None
        return out_dates
    qs, qe = _QE_START.search(head), list(_QE_END.finditer(tail))
    if qs or qe:
        s = _qe_date(*qs.groups()) if qs else None
        e = None
        if qe:
            h, mi, sec, d, mon, y = qe[-1].groups()
            e = _qe_date(d, mon, y, h, mi, sec)
        out_dates.update(started_at=s.isoformat() if s else None, completed_at=e.isoformat() if e else None)
        return out_dates
    if _NO_DATE_LOG.match(head):
        try:
            end = datetime.fromtimestamp(os.stat(out).st_mtime)
        except OSError:
            return out_dates
        walls = list(_WALL.finditer(tail))
        out_dates["completed_at"] = end.isoformat()
        if walls:
            h, mi, s = (int(x) for x in walls[-1].groups())
            out_dates["started_at"] = (end - timedelta(hours=h, minutes=mi, seconds=s)).isoformat()
        out_dates["dates"] = FILE_TIME
    return out_dates


def merge_flags(db, calc_id: str, **flags) -> None:
    """Merge ``flags`` into the row's ``flags_json`` (other keys kept)."""
    from mace.core.identity import canonical_json
    with db._get_connection() as conn:
        row = conn.execute("SELECT flags_json FROM calculations WHERE calc_id = ?", (calc_id,)).fetchone()
        try:
            have = json.loads(row[0] or "{}") if row else {}
        except ValueError:
            have = {}
        have = have if isinstance(have, dict) else {}
        have.update(flags)
        conn.execute("UPDATE calculations SET flags_json = ? WHERE calc_id = ?", (canonical_json(have), calc_id))


def store_edge(db, calc_id: str, edge) -> bool:
    """Store the edge a parent record gives the row ``calc_id`` (``parent_run.resolve``'s ``Edge``): the only way a
    recorded edge is stored. ``geometry_source_calc_id`` through ``db.store_run_columns``, ``prerequisite_calc_id``
    by its own update; then ``flags_json.lineage`` is removed (the edge is recorded, not inferred). Refused, with
    one line on stderr naming both rows and nothing stored, when the edge would make the row its own parent or
    the parent's own edge (either column) is this row. Returns whether it was stored."""
    import sys
    if edge is None:
        return False
    parent = edge.calc_id
    with db._get_connection() as conn:
        back = conn.execute("SELECT geometry_source_calc_id, prerequisite_calc_id FROM calculations WHERE calc_id = ?",
                            (parent,)).fetchone()
    if parent == calc_id or (back and calc_id in back):
        why = "itself" if parent == calc_id else f"{parent}, whose own parent is {calc_id}"
        print(f"mace: the parent record of {calc_id} names {why}: no parent stored.", file=sys.stderr, flush=True)
        return False
    if edge.column == "prerequisite_calc_id":
        with db._get_connection() as conn:
            conn.execute("UPDATE calculations SET prerequisite_calc_id = ? WHERE calc_id = ?", (parent, calc_id))
    else:
        db.store_run_columns(calc_id, geometry_source_calc_id=parent)
    _drop_flag(db, calc_id, "lineage")
    return True


def _drop_flag(db, calc_id: str, key: str) -> None:
    """Remove ``key`` from the row's ``flags_json`` (other keys kept; nothing when it is not there)."""
    from mace.core.identity import canonical_json
    with db._get_connection() as conn:
        row = conn.execute("SELECT flags_json FROM calculations WHERE calc_id = ?", (calc_id,)).fetchone()
        try:
            have = json.loads(row[0] or "{}") if row else {}
        except ValueError:
            return
        if not isinstance(have, dict) or key not in have:
            return
        have.pop(key)
        conn.execute("UPDATE calculations SET flags_json = ? WHERE calc_id = ?",
                     (canonical_json(have) if have else None, calc_id))


def keep_row_flags(row, columns: Dict[str, Any]) -> Dict[str, Any]:
    """A completion's run columns with the flags its row already holds kept: ``columns["flags_json"]`` becomes the
    row's flags (the engine's ``from_trajectory_frame``, ``frame_fallback``, ...) with the completion's own over
    them. ``row``: the calculations row (a mapping); returns ``columns``."""
    from mace.core.identity import canonical_json
    have = _flags(row)
    try:
        own = json.loads(columns.get("flags_json") or "{}")
    except (TypeError, ValueError):
        own = {}
    have.update(own if isinstance(own, dict) else {})
    columns["flags_json"] = canonical_json(have)
    return columns


def store_dates(db, calc_id: str, out) -> Dict[str, Optional[str]]:
    """The output's dates on row ``calc_id`` (``started_at``, ``completed_at``: None where the output prints none,
    replacing the time the row was recorded at); ``flags_json.dates`` for a file time."""
    dates = run_dates(out)
    with db._get_connection() as conn:
        conn.execute("UPDATE calculations SET started_at = ?, completed_at = ? WHERE calc_id = ?",
                     (dates["started_at"], dates["completed_at"], calc_id))
    if dates["dates"]:
        merge_flags(db, calc_id, dates=dates["dates"])
    return dates


def phonon_subtype(out) -> Optional[str]:
    """``PHONON_BAND`` for a phonon dispersion run, ``PHONON_DOS`` for a phonon DOS run, None for any other output
    (a Gamma-point FREQ, an unreadable file). A run that printed both is filed by its bands (its DOS is stored
    with it)."""
    try:
        with open(out, "r", errors="replace") as fh:
            text = fh.read()
    except OSError:
        return None
    if _PHONON_BANDS.search(text):
        return PHONON_BAND
    if _PHONON_DOS.search(text):
        return PHONON_DOS
    return None


# --- the stored rows --------------------------------------------------------------------------------------------

_COLS = ("calc_id", "material_id", "calc_type", "calc_subtype", "status", "input_file", "output_file", "work_dir",
         "completed_at", "submitted_at", "started_at", "prerequisite_calc_id", "geometry_source_calc_id",
         "flags_json", "code", "code_version", "method_json", "method_fingerprint")


def _calcs(conn, where: str, args) -> List[Dict[str, Any]]:
    have = {r[1] for r in conn.execute("PRAGMA table_info(calculations)")}
    cols = [c for c in _COLS if c in have]
    out = []
    for r in conn.execute(f"SELECT {', '.join(cols)} FROM calculations WHERE {where}", args):
        row = dict(zip(cols, r))
        for c in _COLS:
            row.setdefault(c, None)
        out.append(row)
    return out


def _values(conn, calc_id: str, names: Iterable[str]) -> Dict[str, Any]:
    """The stored values of ``names`` for one calculation (numbers as numbers, JSON decoded)."""
    names = list(names)
    marks = ",".join("?" * len(names))
    out: Dict[str, Any] = {}
    for table, has_value in (("properties", True), ("property_blobs", False)):
        try:
            sel = "property_value, property_value_text" if has_value else "NULL, property_value_text"
            rows = conn.execute(f"SELECT property_name, {sel} FROM {table} WHERE calc_id = ? AND property_name "
                                f"IN ({marks})", [calc_id] + names).fetchall()
        except sqlite3.OperationalError as exc:        # property_blobs absent: a database older than 1.1.6
            if "no such table" not in str(exc):
                raise
            continue
        for name, value, text in rows:
            if value is not None:
                out[name] = value
                continue
            try:
                out[name] = json.loads(text) if text is not None else None
            except ValueError:
                out[name] = text
    return out


def _flags(row) -> Dict[str, Any]:
    try:
        f = json.loads(row.get("flags_json") or "{}")
    except ValueError:
        return {}
    return f if isinstance(f, dict) else {}


def _default_code() -> str:
    from mace import codes
    return codes.code_or_default(None)


def _is_default(row, default: str) -> bool:
    return (row.get("code") or default) == default


def _property_kinds() -> set:
    from mace.core.calc_types import kinds
    return {k.name for k in kinds(domains={"electronic"}) if k.stage == "properties"} | {"PROPERTIES"}


def _base(calc_type) -> str:
    return str(calc_type or "").upper().rstrip("0123456789")


def _is_properties_run(row, props: set) -> bool:
    inp = str(row.get("input_file") or "")
    return inp.lower().endswith(".d3") or _base(row.get("calc_type")) in props


def _in_tree(row, cand) -> bool:
    """``cand``'s folder lies in the folder above ``row``'s (its sibling step folders, or its own)."""
    a, b = row.get("work_dir"), cand.get("work_dir")
    if not a or not b:
        return False
    top = os.path.realpath(os.path.dirname(os.path.realpath(a)))
    there = os.path.realpath(b)
    return there == top or there.startswith(top.rstrip(os.sep) + os.sep)


# --- geometry ---------------------------------------------------------------------------------------------------

_CELL = ("a", "b", "c", "alpha", "beta", "gamma")
#: the precision the outputs print a geometry at: a CRYSTAL properties output's "LATTICE PARAMETERS (ANGSTROM AND
#: DEGREES) - PRIMITIVE CELL" line (2.50656 ... 60.0000) and its "ATOM N.AT. SHELL X(A) Y(A) Z(A)" table (3
#: decimals, diamond_band.out:86-99); the starting geometry an SCF output prints (lengths to 5 decimals, angles to
#: 4); a pair distance of two coordinates each within 0.0005 Å of the printed one is within 0.0018 Å
_LENGTH_TOL = 2e-5
_ANGLE_TOL = 2e-4
_FRACTION_TOL = 1e-4
_DISTANCE_TOL = 2e-3
_PROP_CELL = re.compile(r"^ LATTICE PARAMETERS\s+\(ANGSTROMS? AND DEGREES\) - PRIMITIVE CELL\s*\n\s+A\s+B\s+C\s+ALPHA\s+"
                        r"BETA\s+GAMMA.*\n((?:\s+-?\d+\.\d+){6})", re.M)
_PROP_VECTORS = re.compile(r"^ DIRECT LATTICE VECTOR COMPONENTS \(ANGSTROM\)\s*\n((?:\s+-?\d+\.\d+\s+-?\d+\.\d+\s+"
                           r"-?\d+\.\d+\s*\n){3})", re.M)
_PROP_ATOMS = re.compile(r"^\s+ATOM N\.AT\.\s+SHELL\s+X\(A\)\s+Y\(A\)\s+Z\(A\).*\n\s*\*+\s*\n((?:\s+\d+\s+\d+\s+\S+\s+"
                         r"\d+\s+-?\d+\.\d+\s+-?\d+\.\d+\s+-?\d+\.\d+.*\n)+)", re.M)


def _may(path) -> bool:
    """Whether a recorded file may be opened (MACE GUI opens none outside its folder; ``reference.may_compare``)."""
    from mace.properties.reference import may_compare
    return may_compare(path)


def _printed_geometry(out) -> Optional[Dict[str, Any]]:
    """The geometry a CRYSTAL properties output prints (the wavefunction's): {cell: (a, b, c, alpha, beta, gamma),
    numbers, positions (Å)}; None when it prints none."""
    try:
        head, _ = _head_tail(out)
    except OSError:
        return None
    atoms = _PROP_ATOMS.search(head)
    if not atoms:
        return None
    cell = _PROP_CELL.search(head)
    vecs = _PROP_VECTORS.search(head)
    numbers, positions = [], []
    for line in atoms.group(1).splitlines():
        w = line.split()
        numbers.append(int(w[1]) % 100)        # CRYSTAL's conventional atomic number: Z (+100, +200 for ECP sets)
        positions.append((float(w[4]), float(w[5]), float(w[6])))
    values = tuple(float(x) for x in cell.group(1).split()) if cell else ()
    return {"cell": dict(zip(_CELL, values)), "numbers": numbers, "positions": positions,
            "vectors": [tuple(float(x) for x in ln.split()) for ln in vecs.group(1).splitlines()] if vecs else []}


def _first_geometry(out) -> Optional[Dict[str, Any]]:
    """The first geometry a CRYSTAL output prints: the structure the run started from, after the deck's own
    edits ({cell by periodic axis, numbers, positions (Å), vectors}). Read by the reader of the last one
    (``mace.utils.ion_fragments.final_structure``) on the output cut before its second "ATOMS IN THE ASYMMETRIC
    UNIT" table. Atomic numbers come from the element symbols. None when it prints none, or when the table holds
    fewer atoms than its header counts (a parallel run's "PROCESS n OF m WORKING" line printed inside it)."""
    from mace.utils import ion_fragments
    try:
        text = Path(out).read_text(errors="replace")
    except OSError:
        return None
    mark = "ATOMS IN THE ASYMMETRIC UNIT"
    first = text.find(mark)
    second = text.find(mark, first + len(mark)) if first >= 0 else -1
    if second >= 0:
        text = text[:text.rfind("\n", 0, second) + 1]
    got = ion_fragments.final_structure(text)
    count = re.search(r"ATOMS IN THE UNIT CELL:\s*(\d+)", text[first:first + 200]) if first >= 0 else None
    if got is None or (count is not None and int(count.group(1)) != len(got["symbols"])):
        return None
    try:
        numbers = [ion_fragments.ATOMIC_NUMBER[s] for s in got["symbols"]]
    except KeyError:
        return None
    vecs = [tuple(got["cell"][i]) for i in got["periodic_dirs"]]
    cell: Dict[str, float] = {}
    for k, v in zip("abc", vecs):
        cell[k] = math.sqrt(sum(x * x for x in v))
    for k, (i, j) in (("alpha", (1, 2)), ("beta", (0, 2)), ("gamma", (0, 1))):
        if j < len(vecs):
            c = sum(x * y for x, y in zip(vecs[i], vecs[j])) / (cell["abc"[i]] * cell["abc"[j]])
            cell[k] = math.degrees(math.acos(max(-1.0, min(1.0, c))))
    return {"cell": cell, "numbers": numbers, "positions": [tuple(p) for p in got["xyz"]], "vectors": vecs}


def _structure_geometry(row, default: str) -> Optional[Dict[str, Any]]:
    """A run's final geometry from its output through its code's reader ({cell by periodic axis, numbers,
    positions}); None when it cannot be read."""
    from mace import codes
    out = row.get("output_file")
    if not out or not Path(out).is_file() or not _may(out):
        return None
    try:
        s = codes.get(row.get("code") or default).final_structure(Path(out))
    except Exception:  # boundary: a code's reader is not trusted to be total (the run then has no inferred parent)
        return None
    if s is None:
        return None
    vecs = list(s.lattice)

    def norm(v):
        return math.sqrt(sum(x * x for x in v))

    def angle(u, v):
        c = sum(x * y for x, y in zip(u, v)) / (norm(u) * norm(v))
        return math.degrees(math.acos(max(-1.0, min(1.0, c))))
    cell: Dict[str, float] = {}
    for i, k in enumerate("abc"):
        if vecs[i] is not None:
            cell[k] = norm(vecs[i])
    for k, (i, j) in (("alpha", (1, 2)), ("beta", (0, 2)), ("gamma", (0, 1))):
        if vecs[i] is not None and vecs[j] is not None:
            cell[k] = angle(vecs[i], vecs[j])
    return {"cell": cell, "numbers": [n % 100 for n in s.numbers], "positions": list(s.positions),
            "vectors": [v for v in vecs if v is not None]}


def _distances(pos, vectors) -> List[float]:
    """Every pair's distance to the nearest periodic image (the images of the periodic ``vectors``), so neither
    the frame nor the cell an atom was wrapped into matters."""
    import itertools
    shifts = [tuple(sum(n * v[k] for n, v in zip(ns, vectors)) for k in range(3))
              for ns in itertools.product((-1, 0, 1), repeat=len(vectors))]
    out = []
    for i in range(len(pos)):
        for j in range(i + 1, len(pos)):
            d = [pos[j][k] - pos[i][k] for k in range(3)]
            out.append(min(math.sqrt(sum((d[k] + s[k]) ** 2 for k in range(3))) for s in shifts))
    return out


def _same_cartesian(g, ref, length_tol: float = _LENGTH_TOL * 5, angle_tol: float = _ANGLE_TOL * 5) -> bool:
    """Geometry ``g`` (Cartesian, any frame) is ``ref`` (a code's reader's structure) at the printed precision:
    the same atoms in order, the cell parameters of ``ref``'s periodic axes, the nearest-image pair distances."""
    if g is None or ref is None or g["numbers"] != ref["numbers"]:
        return False
    for k, v in g["cell"].items():
        if k in ref["cell"] and abs(ref["cell"][k] - v) > (length_tol if k in "abc" else angle_tol):
            return False
    n = len(ref["vectors"])
    if len(g["vectors"]) < n:
        return False
    return all(abs(x - y) <= _DISTANCE_TOL
               for x, y in zip(_distances(g["positions"], g["vectors"][:n]), _distances(ref["positions"],
                                                                                       ref["vectors"])))


def _stored_geometry(conn, calc_id: str, prefix: str) -> Optional[Dict[str, Any]]:
    """A run's final (``prefix`` "") or starting (``prefix`` "initial_") geometry from its stored rows: the
    primitive cell's parameters and the atoms' positions."""
    cell_keys = [f"{prefix}primitive_{k}" for k in _CELL]
    atoms_key = f"{prefix}atomic_positions" if prefix else "atomic_positions"
    v = _values(conn, calc_id, cell_keys + [atoms_key])
    atoms = v.get(atoms_key)
    if not isinstance(atoms, list) or not atoms:
        return None
    try:
        numbers = [int(a["atomic_number"]) % 100 for a in atoms]
        positions = [(float(a["x"]), float(a["y"]), float(a["z"])) for a in atoms]
    except (KeyError, TypeError, ValueError):
        return None
    cell = {k: float(v[ck]) for k, ck in zip(_CELL, cell_keys) if isinstance(v.get(ck), (int, float))}
    return {"cell": cell, "numbers": numbers, "positions": positions} if cell else None


def _same_stored(start, final) -> bool:
    """Stored starting and final geometries agree: cell parameters, and positions (fractions of the periodic
    axes taken modulo 1: -0.5 and 0.5 are one site)."""
    if start is None or final is None or start["numbers"] != final["numbers"]:
        return False
    shared = set(start["cell"]) & set(final["cell"])
    if not shared or any(abs(start["cell"][k] - final["cell"][k]) > (_LENGTH_TOL if k in "abc" else _ANGLE_TOL)
                         for k in shared):
        return False
    periodic = sum(1 for k in "abc" if k in shared)

    def off(a, b, axis):
        d = a - b
        return abs(d - round(d)) if axis < periodic else abs(d)
    return all(off(a, b, axis) <= _FRACTION_TOL for p, q in zip(start["positions"], final["positions"])
               for axis, (a, b) in enumerate(zip(p, q)))


# --- lineage ----------------------------------------------------------------------------------------------------

def _newest(rows: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    return max(rows, key=lambda r: (r.get("completed_at") or "", r["calc_id"])) if rows else None


def _staged_matrix(row) -> Optional[Path]:
    """The density matrix a restart deck starts from: the deck asks for GUESSP and ``<deck stem>.f20`` (the
    parent's ``.f9`` as opt2d12 and the workflow engine copy it, guessp_chain.stage) lies beside it or in the
    run's folder; None otherwise."""
    inp = row.get("input_file")
    if not inp:
        return None
    deck = Path(inp)
    if not _may(deck):
        return None
    try:
        lines = deck.read_text(errors="replace").splitlines()
    except OSError:
        return None
    if not any(line.strip().upper() == "GUESSP" for line in lines):
        return None
    places = [deck.with_suffix(".f20")]
    if row.get("work_dir"):
        places.append(Path(row["work_dir"]) / f"{deck.stem}.f20")
    for f in places:
        if f.is_file() and f.stat().st_size > 0 and _may(f):
            return f
    return None


def _matrix_left(row) -> Optional[Path]:
    """The non-empty ``.f9`` a run left next to its output (the job script's copy of fort.9), or None."""
    out = row.get("output_file")
    if not out:
        return None
    out = Path(out)
    places = [out.with_suffix(".f9")]
    if row.get("work_dir"):
        places.append(Path(row["work_dir"]) / f"{out.stem}.f9")
    for f in places:
        if f.is_file() and f.stat().st_size > 0 and _may(f):
            return f
    return None


def _restart_source(conn, row, others: List[Dict[str, Any]], geometry) -> Optional[Dict[str, Any]]:
    """The run a restart started from: of ``others``, the newest of the row's own type whose ``.f9`` is the
    row's staged matrix byte for byte and whose final geometry is the row's starting one. None when the row is
    no such restart or no run left that matrix: two runs that only share a geometry are never linked."""
    staged = _staged_matrix(row)
    if staged is None:
        return None
    kind = _base(row["calc_type"])
    start = _stored_geometry(conn, row["calc_id"], "initial_")
    first: List[Any] = []
    cands = []
    for c in others:
        if _base(c["calc_type"]) != kind:
            continue
        f9 = _matrix_left(c)
        try:
            if f9 is None or not filecmp.cmp(str(f9), str(staged), shallow=False):
                continue
        except OSError:
            continue
        if start is not None:
            same = _same_stored(start, _stored_geometry(conn, c["calc_id"], ""))
        else:
            # no stored starting positions (the extractor keeps them for 3D runs): the first geometry the
            # restart's output prints, against the run's final one
            if not first:
                first.append(_first_geometry(row["output_file"]) if row["output_file"] and _may(row["output_file"]) else None)
            same = _same_cartesian(first[0], geometry(c))
        if same:
            cands.append(c)
    return _newest(cands)


def _record_of(row, default: str) -> Optional[Dict[str, Any]]:
    """The parent record of a row's input: a deck of the default code its ``<deck stem>.handoff/handoff.json``
    (``parent_run.load_record``), another code's input the ``run`` of its sidecar ``<stem>.mace.json``; None
    without one."""
    inp = row.get("input_file")
    if not inp or not _may(inp):
        return None
    from mace.codes import parent_run
    if _is_default(row, default):
        return parent_run.load_record(Path(inp)) if parent_run.record_path(Path(inp)).parent.is_dir() else None
    try:
        side = json.loads(Path(inp).with_suffix(".mace.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    run = side.get("run") if isinstance(side, dict) else None
    return run if isinstance(run, dict) and isinstance(run.get("parent"), dict) else None


def _recorded_id(record: Dict[str, Any]) -> Optional[str]:
    """The calc id a parent record carries as written (a hint of the database it was written beside)."""
    parent = record.get("parent") if isinstance(record.get("parent"), dict) else {}
    return parent.get("calc_id") or record.get("geometry_source_calc_id")


def _recorded_edge(row) -> bool:
    """Whether the row's edge column (``parent_run.edge_column`` of its input) is set and not flagged inferred."""
    from mace.codes import parent_run
    column = parent_run.edge_column(Path(row["input_file"]) if row.get("input_file") else None)
    return bool(row.get(column)) and _flags(row).get("lineage") != INFERRED


def infer_lineage(db, calc_ids: Iterable[str]) -> int:
    """The edges of the calculations ``calc_ids``: first the parent record of every code's row whose input has a
    usable one (``parent_run.usable``) and no recorded edge, applied (``parent_run.resolve``, ``store_edge``); then,
    for the default code's rows without a usable record, the inferred edges (the module's rule). The number set."""
    from mace.codes import parent_run
    default = _default_code()
    props = _property_kinds()
    ids = set(calc_ids)
    n = 0
    seen: Dict[str, Any] = {}
    recorded: List[Tuple[str, Any]] = []
    cleared: List[Tuple[str, str]] = []
    followed: set = set()

    def geometry(c):            # each run's output is read once
        if c["calc_id"] not in seen:
            seen[c["calc_id"]] = _structure_geometry(c, default)
        return seen[c["calc_id"]]
    with db._get_connection() as conn:
        mine = [r for r in _calcs(conn, "calc_id IN (%s)" % ",".join("?" * len(ids)), list(ids))] if ids else []
        mats = {r["material_id"] for r in mine}
        by_mat: Dict[str, List[Dict[str, Any]]] = {}
        for r in _calcs(conn, "material_id IN (%s)" % ",".join("?" * len(mats)), list(mats)) if mats else []:
            if r["status"] == "completed" and _is_default(r, default):
                by_mat.setdefault(r["material_id"], []).append(r)
        for row in mine:                # recorded beats inferred, for every code
            rec = _record_of(row, default)
            if rec is None:
                continue
            inp = Path(row["input_file"])
            column = parent_run.edge_column(inp)
            # an edge recorded otherwise is kept; one that is the record's own calc id as written (another code's
            # store path copies its run record's columns) is checked in this database like the record
            if _recorded_edge(row) and row[column] != _recorded_id(rec):
                continue
            edge = parent_run.resolve(rec, inp.parent, conn=conn, exclude=row["calc_id"], child=inp)
            if edge is not None and (edge.calc_id != row[column] or not _recorded_edge(row)):
                recorded.append((row["calc_id"], edge))
            elif edge is None and _recorded_edge(row):
                cleared.append((row["calc_id"], column))      # an id of another database: never a dangling edge
            if edge is not None or parent_run.usable(rec, inp.parent, conn, exclude=row["calc_id"], child=inp):
                followed.add(row["calc_id"])
        edges = []
        for row in mine:
            if not _is_default(row, default) or row["calc_id"] in followed:
                continue
            inferred = _flags(row).get("lineage") == INFERRED
            others = [c for c in by_mat.get(row["material_id"], []) if c["calc_id"] != row["calc_id"]
                      and _in_tree(row, c)]
            source = None if _is_properties_run(row, props) else _restart_source(conn, row, others, geometry)
            if source is not None:
                if (not row["geometry_source_calc_id"] or inferred) \
                        and source["calc_id"] != row["geometry_source_calc_id"]:
                    edges.append((row["calc_id"], "geometry_source_calc_id", source["calc_id"]))
            elif _is_properties_run(row, props):
                if row["prerequisite_calc_id"] and not inferred:
                    continue          # a recorded edge
                printed = _printed_geometry(row["output_file"]) if row["output_file"] and _may(row["output_file"]) else None
                parent = None
                for kind in ("SP", "OPT"):
                    cands = [c for c in others if _base(c["calc_type"]) == kind and not _is_properties_run(c, props)
                             and _same_cartesian(printed, geometry(c))]
                    parent = _newest(cands)
                    if parent:
                        break
                if parent and parent["calc_id"] != row["prerequisite_calc_id"]:
                    edges.append((row["calc_id"], "prerequisite_calc_id", parent["calc_id"]))
            elif _base(row["calc_type"]) != "OPT":
                if row["geometry_source_calc_id"] and not inferred:
                    continue
                start = _stored_geometry(conn, row["calc_id"], "initial_")
                opts = [c for c in others if _base(c["calc_type"]) == "OPT"]
                if start is not None:
                    cands = [c for c in opts if _same_stored(start, _stored_geometry(conn, c["calc_id"], ""))]
                else:
                    # no stored starting positions (the extractor keeps them for 3D runs): the geometry the run's
                    # output carries through its code's reader, against the OPT's final one; a run that moves
                    # its atoms (a strained ELASTIC/EOS/QHA geometry) matches none
                    mine_g = geometry(row) if opts else None
                    cands = [c for c in opts if _same_cartesian(mine_g, geometry(c),
                                                                _LENGTH_TOL * 5, _ANGLE_TOL * 5)]
                parent = _newest(cands)
                if parent and parent["calc_id"] != row["geometry_source_calc_id"]:
                    edges.append((row["calc_id"], "geometry_source_calc_id", parent["calc_id"]))
    for calc_id, column in cleared:
        with db._get_connection() as conn:
            conn.execute(f"UPDATE calculations SET {column} = NULL WHERE calc_id = ?", (calc_id,))
    for calc_id, edge in recorded:
        n += store_edge(db, calc_id, edge)
    for calc_id, column, parent in edges:
        with db._get_connection() as conn:
            conn.execute(f"UPDATE calculations SET {column} = ? WHERE calc_id = ?", (parent, calc_id))
        merge_flags(db, calc_id, lineage=INFERRED)
        n += 1
    return n


# --- run columns ------------------------------------------------------------------------------------------------

_METHOD_KEYS = ("dft_functional", "basis_set", "gcp_energy_au", "gcp_energy_ev", "d3_dispersion_energy_au")


def _run_method(values: Dict[str, Any], output_file=None):
    """The method of a run (``same_method.RunMethod``) from its stored rows and, for the dispersion correction's
    form and parameters, from the deck beside ``output_file``, else from the output."""
    from mace.properties import same_method

    def text() -> str:
        try:
            return Path(output_file).read_text(errors="replace")
        except OSError:
            return ""
    name, basis = (v if isinstance(v, str) and v.strip() else None
                   for v in (values.get("dft_functional"), values.get("basis_set")))
    return same_method.read(output_file, functional=name, basis=basis, text=text, energies={
        "d3": values.get("d3_dispersion_energy_au") is not None,
        "gcp": any(values.get(k) is not None for k in ("gcp_energy_au", "gcp_energy_ev"))})


def _method_of(values: Dict[str, Any], output_file=None):
    """``_run_method``'s registry record; None when its functional is not one the registry knows."""
    return _run_method(values, output_file).descriptor()


def _new_form(row, method) -> bool:
    """Whether ``method`` (read again) gives the row's stored method another dispersion form: a row an earlier MACE
    stored under the functional's short name. Any other stored method stays."""
    try:
        have = json.loads(row["method_json"])
    except (TypeError, ValueError):
        return False
    return (isinstance(have, dict) and method.composite is None and have.get("name") == method.name
            and method.dispersion is not None and have.get("dispersion") != method.dispersion)


def fill_run_columns(db, calc_ids: Iterable[str]) -> int:
    """``code_version``, ``method_json``, ``method_fingerprint`` of the default code's calculations ``calc_ids``
    that have none (the module's rule), and the dispersion form of a method an earlier MACE stored without it
    (``_new_form``); the number of methods recorded. A deck's own D3 parameters are kept in
    ``flags_json.d3_parameters``."""
    from mace import codes
    from mace.properties import same_method
    from mace.properties.reference import may_read
    from mace.core.identity import canonical_json
    default = _default_code()
    props = _property_kinds()
    ids = list(dict.fromkeys(calc_ids))
    n = 0
    with db._get_connection() as conn:
        mine = _calcs(conn, "calc_id IN (%s)" % ",".join("?" * len(ids)), ids) if ids else []
    mine = [r for r in mine if _is_default(r, default)]
    # a properties run takes its parent's method: parents first
    mine.sort(key=lambda r: _is_properties_run(r, props))
    backend = codes.get(default)
    for row in mine:
        columns: Dict[str, Any] = {}
        if not row["code_version"] and row["output_file"]:
            try:
                head, _ = _head_tail(row["output_file"])
                version = backend.detect_version(head[:65536])
            except OSError:
                version = None
            if version:
                columns["code_version"] = version
        source = None
        from_parent = _flags(row).get("method_source") == "parent"
        out = row["output_file"] if row["output_file"] and may_read(row["output_file"]) else None
        with db._get_connection() as conn:
            run = _run_method(_values(conn, row["calc_id"], _METHOD_KEYS), out)
            method = run.descriptor()
            parent_id = row["prerequisite_calc_id"] or row["geometry_source_calc_id"]
            parent = conn.execute("SELECT method_json, method_fingerprint FROM calculations WHERE calc_id = ?",
                                  (parent_id,)).fetchone() if parent_id else None
        if row["method_json"] and not from_parent:
            if method is not None and _new_form(row, method):
                columns.update(method_json=canonical_json(method.to_dict()), method_fingerprint=method.fingerprint())
        elif method is not None and not from_parent:
            columns.update(method_json=canonical_json(method.to_dict()), method_fingerprint=method.fingerprint())
        elif _is_properties_run(row, props) and parent and parent[0]:
            if parent[0] != row["method_json"]:
                columns.update(method_json=parent[0], method_fingerprint=parent[1])
            source = None if from_parent else "parent"
        own = same_method.NOT_RECORDED if run.parameters is None else run.parameters or None
        if method is not None and run.dispersion and own != _flags(row).get("d3_parameters"):
            merge_flags(db, row["calc_id"], d3_parameters=own)
        if columns:
            db.store_run_columns(row["calc_id"], **columns)
            n += "method_json" in columns
        if source:
            merge_flags(db, row["calc_id"], method_source=source)
    return n


# --- the group record -------------------------------------------------------------------------------------------

#: by the material's periodicity: the group's kind, the stored number and symbol keys (None: not extracted), and
#: the reason given without one. CRYSTAL prints a slab's "TWO-SIDED PLANE GROUP N. 78" (hBN_sp.out:66), a
#: polymer's "POLYMER GROUP N. 1" (polyacetylene_sp.out:65) and a molecule's "POINT GROUP N. 1" (EC_sp.out:65);
#: the extractor stores the space, the layer, the rod and the point group
_GROUPS = {3: ("space", "space_group_number", None),
           2: ("layer", "layer_group_number", "layer_group_symbol"),
           1: ("rod", "rod_group_number", "rod_group_symbol"),
           0: ("point", "point_group_number", "point_group_symbol")}
_NOT_EXTRACTED: Dict[str, str] = {}


def symmetry_of(db, material_id: str) -> Optional[Dict[str, Any]]:
    """The group record of ``material_id`` from its runs' stored rows (OPT first, then SP, then the others;
    phonon runs' supercells last); None for a material of unknown dimensionality."""
    from mace.core.dimensionality import DIM_LABELS
    by_label = {v: k for k, v in DIM_LABELS.items()}
    with db._get_connection() as conn:
        mat = conn.execute("SELECT dimensionality FROM materials WHERE material_id = ?", (material_id,)).fetchone()
        dim = by_label.get(str(mat[0] or "").upper()) if mat else None
        if dim is None:
            return None
        kind, number_key, symbol_key = _GROUPS[dim]
        if number_key is None:
            return {"kind": kind, "number": None, "symbol": None, "source": None, "reason": _NOT_EXTRACTED[kind]}
        order = {"OPT": 0, "SP": 1}
        calcs = sorted(_calcs(conn, "material_id = ?", (material_id,)),
                       key=lambda r: (r["calc_subtype"] is not None, order.get(_base(r["calc_type"]), 2),
                                      r["calc_id"]))
        for c in calcs:
            v = _values(conn, c["calc_id"], [number_key] + ([symbol_key] if symbol_key else []))
            if isinstance(v.get(number_key), (int, float)):
                symbol = v.get(symbol_key) if symbol_key else None
                return {"kind": kind, "number": int(v[number_key]), "symbol": symbol if isinstance(symbol, str)
                        else None, "source": number_key}
    return {"kind": kind, "number": None, "symbol": None, "source": None,
            "reason": f"no run of this material stores its {kind} group"}


def store_symmetry(db, material_ids: Iterable[str]) -> int:
    """``metadata_json.symmetry`` of each material (other metadata keys kept); the number written."""
    n = 0
    for mid in dict.fromkeys(material_ids):
        record = symmetry_of(db, mid)
        if record is None:
            continue
        with db._get_connection() as conn:
            row = conn.execute("SELECT metadata_json FROM materials WHERE material_id = ?", (mid,)).fetchone()
            try:
                meta = json.loads(row[0]) if row and row[0] else {}
            except ValueError:
                meta = {}
            meta = meta if isinstance(meta, dict) else {}
            if meta.get("symmetry") == record:
                continue
            meta["symmetry"] = record
            conn.execute("UPDATE materials SET metadata_json = ? WHERE material_id = ?", (json.dumps(meta), mid))
        n += 1
    return n


# --- one build --------------------------------------------------------------------------------------------------

def finish_build(db, calc_ids: Iterable[str]) -> Dict[str, int]:
    """The run record of one build's calculations: the dates and phonon subtype of a folder-registered row that
    has none yet (a database an earlier MACE built; a submitted row keeps the queue's times), then the inferred
    lineage, the run columns and the materials' group record. Returns the counts."""
    ids = list(dict.fromkeys(c for c in calc_ids if c))
    counts = {"dates": 0, "subtypes": 0, "lineage": 0, "methods": 0, "symmetry": 0}
    if not ids:
        return counts
    default = _default_code()
    with db._get_connection() as conn:
        rows = _calcs(conn, "calc_id IN (%s)" % ",".join("?" * len(ids)), ids)
    for r in rows:
        out = r["output_file"]
        if not out or not Path(out).is_file() or not _may(out):
            continue
        if r["started_at"] is None and r["submitted_at"] is None and not _flags(r).get("dates"):
            if any(store_dates(db, r["calc_id"], out).get(k) for k in ("started_at", "completed_at")):
                counts["dates"] += 1
        if r["calc_subtype"] is None and _base(r["calc_type"]) == "FREQ" and _is_default(r, default):
            sub = phonon_subtype(out)
            if sub:
                with db._get_connection() as conn:
                    conn.execute("UPDATE calculations SET calc_subtype = ? WHERE calc_id = ?", (sub, r["calc_id"]))
                counts["subtypes"] += 1
    # a child stored before its parent (the queue stores one run at a time) gets its edge and its parent's method
    # now: the same materials' runs that still have neither, inferred with this build's runs
    waiting = _waiting_children(db, rows, default)
    counts["lineage"] = infer_lineage(db, ids + waiting)
    counts["methods"] = fill_run_columns(db, ids + waiting)
    counts["symmetry"] = store_symmetry(db, [r["material_id"] for r in rows])
    return counts


def _waiting_children(db, rows: List[Dict[str, Any]], default: str) -> List[str]:
    """The completed runs of ``rows``' materials (and of any material, when their settings keep a recorded parent),
    not in ``rows``, whose input has a parent record and no recorded edge (any code), and the default code's that
    have no lineage edge (a properties run no prerequisite, any other non-OPT run or an OPT restart no geometry
    source) or a properties run with no method: the children an earlier build stored before their parent."""
    mats = sorted({r["material_id"] for r in rows if r.get("material_id")})
    mine = {r["calc_id"] for r in rows}
    props = _property_kinds()
    with db._get_connection() as conn:
        cands = _calcs(conn, "material_id IN (%s) AND status = 'completed'" % ",".join("?" * len(mats)),
                       mats) if mats else []
        # a recorded child of another material (its settings keep the parent its record names) with no edge yet
        cands += _calcs(conn, "status = 'completed' AND settings_json LIKE '%\"parent\"%' AND "
                              "geometry_source_calc_id IS NULL AND prerequisite_calc_id IS NULL", [])
    out = []
    for c in cands:
        if c["calc_id"] in mine or c["calc_id"] in out:
            continue
        if not _recorded_edge(c) and _record_of(c, default) is not None:
            out.append(c["calc_id"])    # a recorded parent, of any code, stored after it (infer_lineage applies it)
            continue
        if not _is_default(c, default):
            continue
        if _base(c["calc_type"]) == "OPT":
            if not c["geometry_source_calc_id"] and _staged_matrix(c) is not None:
                out.append(c["calc_id"])
        elif _is_properties_run(c, props):
            if not c["prerequisite_calc_id"] or not c["method_json"]:
                out.append(c["calc_id"])
        elif not c["geometry_source_calc_id"]:
            out.append(c["calc_id"])
    return out


# --- another code's calculations row --------------------------------------------------------------------------------

def recording(backend):
    """The code package's ``foreign.recording()`` (its run records made with missing pseudopotential files listed
    as not found, U-300), else a context that does nothing."""
    import importlib
    name = type(backend).__module__.rpartition(".")[0] + ".foreign"
    try:
        foreign = importlib.import_module(name)
    except ModuleNotFoundError as e:
        if e.name != name:
            raise
        return contextlib.nullcontext()
    fn = getattr(foreign, "recording", None)
    return fn() if fn is not None else contextlib.nullcontext()


class RunRecordError(ValueError):
    """Another code's input whose run record gives no calculations row (the message says why)."""


def code_run_row(backend, inp, *, need_sidecar: bool = False, verify_pseudo: bool = True,
                 from_input: bool = False, conn=None) -> Dict[str, Any]:
    """The calculations row another code's run gets from its run record: the queue's ``register_run`` and the folder
    build's ``populate_completed_jobs.store_code_run`` (one row, whichever records the run). The record is the
    sidecar ``<stem>.mace.json`` beside the input, made first for a hand-written input when the code can (QC13).
    Returns ``material_id``, ``formula``, ``metadata`` (the code's run-time ``material_record``, else the sidecar's
    id and the input's formula), ``columns`` (the sidecar's run columns and the code), ``settings`` (the rest of
    its run record), ``calc_subtype`` (the code's own calculation word) and ``dimensionality`` (the stored word of
    the record's periodicity, or None). ``verify_pseudo`` False (the folder build, U-300): a code whose package
    records missing pseudopotential files (its ``foreign.ensure_sidecar`` takes ``missing_pseudo``) makes the record
    with them listed as not found instead of refusing it. ``from_input`` (the folder build of a run that did not
    complete): a code whose ``ensure_sidecar`` builds the record in memory (``in_memory``: nothing written, so
    ``mace run`` keeps refusing the input) gives the row of a hand-written input with no record; otherwise that
    ``ensure_sidecar`` is not asked. ``conn`` (the database the row is stored in): ``edge`` is the parent the record
    names, found there (``parent_run.resolve``; stored by ``store_edge``) and no edge column is among the columns.
    A refusal of ``ensure_sidecar`` is raised as it is; ``RunRecordError`` when the record cannot be read (or,
    with ``need_sidecar``, is absent) or names no material."""
    import importlib
    from mace.database.materials import CALC_COLUMNS_117
    inp = Path(inp)
    code = backend.name
    side = inp.with_suffix(".mace.json")
    ensure = getattr(backend, "ensure_sidecar", None)
    with (recording(backend) if not verify_pseudo else contextlib.nullcontext()):
        return _code_run_row(backend, inp, code, side, ensure, need_sidecar, from_input, conn)


def _code_run_row(backend, inp, code, side, ensure, need_sidecar, from_input=False, conn=None) -> Dict[str, Any]:
    import importlib
    from mace.database.materials import CALC_COLUMNS_117
    made = None
    if not side.is_file() and ensure is not None and (from_input or not getattr(ensure, "in_memory", False)):
        made = ensure(inp)
    made = made if isinstance(made, dict) and not side.is_file() else None    # a record built in memory
    if need_sidecar and not side.is_file() and made is None:
        raise RunRecordError(f"{side.name} cannot be read: the run has no run record")
    try:
        sidecar = made if made is not None else json.loads(side.read_text(encoding="utf-8")) if side.is_file() else {}
    except (OSError, ValueError) as e:
        raise RunRecordError(f"{side.name} cannot be read: {e}") from None
    run = sidecar.get("run") if isinstance(sidecar, dict) else None
    run = run if isinstance(run, dict) else {}
    names = [name for name, _ in CALC_COLUMNS_117]
    columns = {name: run[name] for name in names if name in run}
    columns["code"] = code
    settings = {k: v for k, v in run.items() if k not in names}
    # the parent the record names, in the database the row is stored in (``conn``): the edge apart, stored by
    # store_edge; without a connection the recorded calc id stays a column, as the record has it
    edge = None
    if conn is not None:
        from mace.codes import parent_run
        columns.pop("geometry_source_calc_id", None)
        edge = parent_run.resolve(run, inp.parent, conn=conn, child=inp)
        if edge is not None:
            settings["parent"] = edge.parent
    own = settings.get(code)
    calc_subtype = own["calculation"] if isinstance(own, dict) and isinstance(own.get("calculation"), str) else None
    runtime_name = type(backend).__module__.rpartition(".")[0] + ".runtime"
    try:
        runtime = importlib.import_module(runtime_name)
    except ModuleNotFoundError as e:
        if e.name != runtime_name:
            raise
        runtime = None
    record = getattr(runtime, "material_record", None)
    if record is not None:
        material_id, formula, metadata = record(inp) if made is None else record(inp, made)
    else:
        # a code with no run-time material_record yet: the sidecar's id, the input's formula
        from mace.utils.ion_fragments import SYMBOLS, formula_string
        material_id = sidecar.get("material_id") if isinstance(sidecar, dict) else None
        if not isinstance(material_id, str) or not material_id:
            raise RunRecordError(f"{inp.name} has no run record naming its material ({side.name})")
        counts: Dict[str, int] = {}
        for z in backend.input_structure(inp).numbers:
            counts[SYMBOLS[z]] = counts.get(SYMBOLS[z], 0) + 1
        formula, metadata = formula_string(counts), {"code": code}
    if not isinstance(material_id, str) or not material_id:
        raise RunRecordError(f"{side.name} names no material")
    # the dimensionality the run declared (its run record's periodicity): every route stores it, never the
    # CRYSTAL default; None when the record declares none
    from mace.core.dimensionality import DIM_LABELS
    periodicity = metadata.get("periodicity") if isinstance(metadata, dict) else None
    if periodicity is None and isinstance(sidecar, dict):
        periodicity = sidecar.get("periodicity")
    dimensionality = DIM_LABELS.get(periodicity) if type(periodicity) is int else None
    return {"material_id": material_id, "formula": formula, "metadata": metadata, "columns": columns,
            "settings": settings, "calc_subtype": calc_subtype, "dimensionality": dimensionality, "edge": edge}


# --- a job `mace submit` submitted without --track: its row and its end state ---------------------------------------

#: ``settings_json.run_mode`` of the row of a job the default route of `mace submit` submitted: recorded only
SUBMITTED = "submitted"
#: the one line of a `mace run` or `mace submit` inside a workflow's folder, which records nothing
IN_WORKFLOW = ("Not recorded: this folder belongs to a workflow, whose steps are recorded in the workflow's own "
               "database.")
#: the one line of a phonopy displacement set, which is not recorded (its analysis records it)
PHONOPY_SET = "Not recorded: a phonopy displacement set; its results are recorded by mace analyze phonopy."
#: the database the default route of `mace submit` records into (``./materials.db`` of the working folder), set by
#: the command for the submission modules it calls; None records nothing (--no-track, --nosubmit, a workflow's
#: folder, a submission module run as a bare script)
SUBMIT_DB: Optional[str] = None

_MANAGERS: Dict[str, Any] = {}
_SAID: set = set()


def phonopy_set(folder) -> bool:
    """Whether ``folder`` holds a phonopy displacement set (``phonopy_disp.yaml`` beside ``mace_phonopy.json``)."""
    folder = Path(folder)
    return (folder / "phonopy_disp.yaml").is_file() and (folder / "mace_phonopy.json").is_file()


def recording_manager(db_path):
    """The queue manager a recorded run is written with, built as `mace run` builds it (local_run.Tracker):
    ``db_path`` (created if absent), error recovery and follow-ups off. One per database."""
    key = str(Path(os.path.abspath(str(db_path))))
    m = _MANAGERS.get(key)
    if m is None:
        import io
        from mace.queue.manager import EnhancedCrystalQueueManager
        with contextlib.redirect_stdout(io.StringIO()):
            m = EnhancedCrystalQueueManager(d12_dir=str(Path(key).parent), enable_tracking=True,
                                            organize_outputs=False, enable_error_recovery=False, db_path=key)
        m.auto_submit_followups = False
        m.workflow_enabled = False
        _MANAGERS[key] = m
    return m


def record_submission(db, input_file, *, work_dir, job_id, code=None, note_prefix="mace submit: ") -> str:
    """The row of one job the default route of `mace submit` submitted (a job array's task is one job, ``A_T``):
    status submitted, its job id, input and code, ``settings_json.run_mode = "submitted"``, in the database at
    ``db``. A deck of the default code gets its row as the queue manager's _prepare_calculation makes it (the
    material from names_join.material_for through material_for_run, whose one Note: line goes to stderr after
    ``note_prefix``; the lineage of a deck mace next wrote); another code's input is the manager's register_run.
    An earlier row of the input still waiting for its job is settled first (settle_left_queue). Returns the calc
    id; raises when the row cannot be written (the caller says so and the job runs)."""
    m = recording_manager(db)
    m.note_prefix = note_prefix
    inp = Path(os.path.abspath(str(input_file)))
    _settle_earlier(db, m, inp)
    default = _default_code()
    if (code or default) != default:
        return m.register_run(inp, work_dir=work_dir, slurm_job_id=job_id, status="submitted",
                              settings={"run_mode": SUBMITTED})
    from mace.codes.crystal.formula_extractor import registration_info
    name, formula, metadata = m.extract_material_info_from_d12(inp)
    material_id = m.material_for_run(
        name, inp,
        lambda: dict(formula=formula, source_type="d12", source_file=str(inp), metadata=metadata,
                     dimensionality=registration_info(inp)["dimensionality"] or "CRYSTAL"))
    calc_id = m.db.create_calculation(material_id=material_id, calc_type=m.determine_calc_type_from_file(inp),
                                      input_file=str(inp), work_dir=str(work_dir),
                                      settings={"run_mode": SUBMITTED})
    from mace.codes.next import store_deck_lineage     # a deck mace next wrote from another code's run
    store_deck_lineage(m.db, calc_id, inp)
    m.db.update_calculation_status(calc_id, "submitted", slurm_job_id=job_id)
    return calc_id


def _settle_earlier(db, m, inp: Path) -> None:
    """A second submission of an input is a new row: an earlier recorded row of it still waiting is settled
    first (its job left the queue), or left as it is when its job is still queued."""
    earlier = [r for st in ("submitted", "running") for r in m.db.get_calculations_by_status(st)
               if r.get("input_file") == str(inp)]
    if earlier:
        settle_left_queue(db, rows=earlier)


def submitted(input_file, job_id, *, code=None, work_dir=None) -> Optional[str]:
    """What a submission module calls after each successful sbatch of the default route: the job's row in
    SUBMIT_DB (nothing when it is None, for a phonopy displacement set, or with a workflow active), else the
    "not recorded" line on stderr; the job is never affected. Returns the calc id or None."""
    import sys
    if SUBMIT_DB is None:
        return None
    inp = Path(os.path.abspath(str(input_file)))
    if phonopy_set(inp.parent):
        if str(inp.parent) not in _SAID:
            _SAID.add(str(inp.parent))
            print(PHONOPY_SET, flush=True)
        return None
    from mace.queue import trust
    why = trust.linked_db(SUBMIT_DB)
    if why:
        if why not in _SAID:
            _SAID.add(why)
            print(f"mace submit: not recorded: {why}", file=sys.stderr, flush=True)
        return None
    here = os.getcwd()
    try:
        os.chdir(Path(SUBMIT_DB).parent)        # paths in its lines relative to the working folder
        shown = os.path.relpath(inp)
        try:
            return record_submission(SUBMIT_DB, inp, work_dir=work_dir or inp.parent, job_id=job_id, code=code)
        except Exception as exc:  # boundary: a job that cannot be recorded is said, it runs all the same
            why = str(exc).strip() or type(exc).__name__
            print(f"mace submit: {shown} is not recorded in materials.db: {why}.", file=sys.stderr, flush=True)
            return None
    finally:
        os.chdir(here)


def _age_s(row) -> Optional[float]:
    for key in ("submitted_at", "created_at"):
        try:
            return (datetime.now() - datetime.fromisoformat(str(row.get(key)))).total_seconds()
        except (TypeError, ValueError):
            continue
    return None


def settle_left_queue(db_path, *, rows=None, snapshot=None, out=print) -> List[str]:
    """The end state of the rows of jobs `mace submit` recorded (``run_mode`` "submitted", status submitted or
    running) whose job left the queue and whose own completion step did not settle them (a walltime kill,
    scancel, a job whose Python could not run the step, a deck folder that is not the working folder). Only rows
    whose ``work_dir`` exists on this machine, older than budget.PHANTOM_AGE_S, and only with the queue read in
    hand (budget.squeue_snapshot(); None settles nothing). Each row goes through the queue manager's own row path
    (check_completed_or_failed_job with the scheduler's end state and time as the queue's sweep reads them,
    _sacct_job_state), recovery off: nothing is submitted, resubmitted, canceled or released and no follow-up
    starts. One line per settled row through ``out``; returns the lines. Nothing happens without the database."""
    import io
    path = Path(db_path)
    if not path.is_file():
        return []
    from mace.queue import budget
    if rows is None:
        try:
            with contextlib.closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
                conn.row_factory = sqlite3.Row
                rows = [dict(r) for r in conn.execute(
                    "SELECT * FROM calculations WHERE status IN ('submitted', 'running') AND settings_json LIKE ?",
                    (f'%"run_mode": "{SUBMITTED}"%',))]
        except sqlite3.Error:
            return []
    candidates = []
    for calc in rows:
        try:
            mode = json.loads(calc.get("settings_json") or "{}").get("run_mode")
        except (TypeError, ValueError, AttributeError):
            mode = None
        job = str(calc.get("slurm_job_id") or "")
        if mode != SUBMITTED or calc.get("status") not in ("submitted", "running") or not job:
            continue
        if not calc.get("work_dir") or not Path(calc["work_dir"]).is_dir():
            continue
        age = _age_s(calc)
        if age is None or age < budget.PHANTOM_AGE_S:
            continue
        candidates.append(calc)
    if not candidates:
        return []                       # the queue is not read and the database is not opened for writing
    snap = budget.squeue_snapshot() if snapshot is None else snapshot
    if snap is None:
        return []
    m = recording_manager(path)
    queued = snap.ids() | snap.listed_bases()
    lines = []
    for calc in candidates:
        job = str(calc["slurm_job_id"])
        if job in queued or job.split("_", 1)[0] in queued:
            continue
        calc = m.db.get_calculation(calc["calc_id"]) or calc
        if calc.get("status") not in ("submitted", "running"):
            continue                    # settled meanwhile (its completion step)
        with contextlib.redirect_stdout(io.StringIO()):
            state = m._sacct_job_state(job)
            if state in ("RUNNING", "COMPLETING", "SUSPENDED", "PENDING", "CONFIGURING", "REQUEUED"):
                continue
            # the queue no longer lists it: ended (own_job: a missing output is "left the queue without one")
            m.check_completed_or_failed_job(calc, slurm_state=state or None, own_job=True,
                                            own_output_only="_" in job, ended_at=m._sacct_end.get(job))
        row = m.db.get_calculation(calc["calc_id"]) or {}
        if row.get("status") == "completed":
            line = f"Settled {calc['calc_id']}: completed; its job left the queue."
        elif row.get("status") == "failed":
            from mace.recovery import failure_text
            line = (f"Settled {calc['calc_id']}: failed ({failure_text.sentence(row.get('error_type'))}); "
                    f"its job left the queue.")
        else:
            continue
        out(line)
        lines.append(line)
    return lines
