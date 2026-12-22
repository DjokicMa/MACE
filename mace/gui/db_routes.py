"""The Database explorer's views of a materials.db (DB_UX_AUDIT §3): read-only, through ``mace.gui.db``'s read-only
connections, every value through the shared row builder (``mace.properties.rows``).

GET  db/x/material?path=DB&id=MID     the Material page: header (Hill formula, dimensionality words, symmetry, codes,
                                      run counts), Key results (``rows.key_results``), the Magnetic orderings
                                      (``rows.orderings``; the key only for a material that has a group) and the
                                      calculations with their parents (recorded or inferred), dates, methods, key
                                      values and files
GET  db/x/summary?path=DB&id=MID      the Inspector's summary of a material: its header, the first Key results and the
                                      calculations by type (DB-5)
GET  db/x/calc?path=DB&calc=ID        the Calculation page: header (code and version, method, dates, wall time,
                                      parent and children, lineage), settings, provenance, files (present, missing,
                                      stored in the database) and the plots the database can draw; its Results are
                                      ``properties/run?db=DB&calc=ID`` (the Properties tab's JSON, DB-6)
GET  db/x/plot?path=DB&calc=ID&kind=band|dos|transport|modes (kind=array&name=N: one stored array, ``array_doc``)
                                      a band, DOS or transport plot or the mode table of the calculation (``plot_doc``:
                                      from its file, else from the arrays the database stored, ``source`` "database")
GET  db/x/compare?path=DB&calcs=A,B   Compare's values (``rows.compare``: energies only within one method), as
                                      ``mace database --action compare --calcs A,B --json``
GET  db/x/calcs?path=DB&...           the flat Calculations view: one page of calculations (``db.calculations_page``)
GET  db/x/example                     where the example database is and whether it is built (``examples_suite``)
POST db/x/example {rebuild}           build it (a pool task with progress): MACE's own folder build of the suite
POST db/x/orderings/copy {path, id, dest, rule | chosen, sequence, include_changed}
                                      the Magnetic orderings card's "Continue With…": the selected orderings' magnetic
                                      CIFs into ``dest`` (a new or empty folder in the served folder) by the copy of
                                      ``mace database --action orderings --select`` (``mace.magnetic.select.copy``)

The routes take ``path`` (the database, inside the served folder) and answer 404 for an unknown material or
calculation, 503 {busy} while the database is written.
"""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional

from . import db as gui_db
from . import dbwriters

GET_ROUTES = {"db/x/material", "db/x/summary", "db/x/calc", "db/x/plot", "db/x/compare", "db/x/calcs", "db/x/example"}
POST_ROUTES = {"db/x/example", "db/x/orderings/copy"}
OWNER = "Example database"
SUMMARY_KEYS = 6            # the Inspector's Key results (DB_UX_AUDIT §3.6: "first 6")


def _q(query, name: str, default: Any = None):
    return (query.get(name) or [default])[0]


def _db(st, query) -> Path:
    p = st.resolve(_q(query, "path", ""))
    if dbwriters.owner(p):
        raise gui_db.DbBusy("building", f"Updating... ({dbwriters.owner(p).lower()} is in progress)")
    if not gui_db.is_materials_db(p):
        raise ValueError(f"{p.name} is not a MACE materials database")
    return p


def _resolver(db: Path):
    from mace.database.materials import MaterialDatabase
    return MaterialDatabase(str(db), auto_initialize=False)


def _here(st, p: Optional[Path]):
    """``(there, why)`` of a file the database names: whether it is there and may be opened, and why it may not
    (``roots.recorded``; "" when it may). A refused file is never looked at: ``there`` is False either way."""
    from .roots import recorded
    if p is None:
        return False, ""
    r, why = recorded(st.root, p)
    return r is not None and os.path.isfile(r), why


def _data_file(out: Optional[Path], name) -> Optional[Path]:
    """The data file ``name`` a stored array was read from, beside the output ``out``; None without an output, or for
    a name that is not a plain file name (a folder, "..", an absolute path)."""
    from mace.database.arrays import bare_name
    return out.parent / name if out is not None and isinstance(name, str) and bare_name(name) == name else None


#: the endings (any case) of the files a plot's reader opens beside the plot's own: the run's output, its decks and its
#: data (BAND.DAT, DOSS.DAT, fort.25). A link of any other name (a scratch folder's, a wavefunction's) is never opened.
READ_ENDINGS = (".out", ".d3", ".d12", ".dat", ".f25", ".25")


def _may_read(st, path: Optional[Path]) -> bool:
    """Whether a plot may be read from ``path``: a file (or nothing: it is gone) that passes ``roots.recorded``, as does
    every link in its folder that a reader could open beside it (``READ_ENDINGS``)."""
    from .roots import recorded
    target = None if path is None else recorded(st.root, path)[0]
    if target is None or (os.path.exists(target) and not os.path.isfile(target)):       # a pipe would never answer
        return False
    try:
        with os.scandir(path.parent) as entries:
            return all(recorded(st.root, e.path)[0] is not None for e in entries
                       if e.is_symlink() and e.name.lower().endswith(READ_ENDINGS))
    except OSError:                     # the folder is gone: there is nothing to read
        return True


def _served(st, db: Path, row: Dict[str, Any], key: str) -> Optional[str]:
    """A calculation's recorded file as a path in the served folder (``MaterialDatabase.resolve_path``; a moved
    project's old absolute path is found under the database's folder as the Inspector finds it), else None."""
    p = _resolver(db).resolve_path(row, key)
    if p is not None and _here(st, p)[0]:
        return st.rel(p)
    from .server import _db_file
    return _db_file(st, db, row.get(key), row.get("work_dir"))


def _material_id(conn, mid: str) -> str:
    """The material's id (an older database's id under its 1.1.7 form, material_aliases); KeyError when unknown."""
    if "material_aliases" in gui_db._tables(conn):
        alias = conn.execute("SELECT material_id FROM material_aliases WHERE alias = ?", (mid,)).fetchone()
        mid = alias[0] if alias else mid
    if conn.execute("SELECT 1 FROM materials WHERE material_id = ?", (mid,)).fetchone() is None:
        raise KeyError(mid)
    return mid


def _header(conn, mid: str, calcs: List[Dict[str, Any]]) -> Dict[str, Any]:
    from mace.properties import rows as prop_rows
    m = dict(conn.execute("SELECT * FROM materials WHERE material_id = ?", (mid,)).fetchone())
    row = {k: m.get(k) for k in ("material_id", "formula", "space_group", "dimensionality", "status", "source_type",
                                  "source_file")}
    gui_db._add_reduced(row)
    row["n_calcs"] = len(calcs)
    gui_db._decorate(conn, [row])
    row["n_finished"] = sum(1 for c in calcs if str(c.get("status") or "").lower() == "completed")
    row["dim_word"] = m.get("dimensionality")
    row["methods"] = [x for x in dict.fromkeys(c.get("method") for c in calcs) if x]
    row["primary_method"] = prop_rows.primary_method(calcs)
    inputs = _inputs_of(m)
    if inputs:
        row["inputs"] = inputs
    return row


def _inputs_of(m: Dict[str, Any]) -> List[str]:
    """The files a material was recorded from, as recorded: its ``source_file`` (none when empty or the folder
    build's ``unknown``, a material made from an output without a deck) and every path of ``metadata_json``'s
    ``inputs`` (the recording routes' join, names_join), each once."""
    out = []
    src = m.get("source_file")
    if isinstance(src, str) and src.strip() and src.strip() != "unknown":
        out.append(src.strip())
    try:
        meta = json.loads(m.get("metadata_json") or "{}")
    except (TypeError, ValueError):
        meta = {}
    for e in (meta.get("inputs") if isinstance(meta, dict) else None) or []:
        p = e.get("path") if isinstance(e, dict) else None
        if isinstance(p, str) and p.strip() and p.strip() != "unknown":
            out.append(p.strip())
    return list(dict.fromkeys(out))


def _input_row(st, db: Path, path: str) -> Dict[str, Optional[str]]:
    """One input of the Material page's Input row: ``path`` relative to the served folder when it lies inside it
    (``open``: the same, when the file is there), else as recorded."""
    rel = _served(st, db, {"source_file": path}, "source_file")
    if rel is not None:
        return {"path": rel, "open": rel}
    p = Path(path) if os.path.isabs(path) else db.parent / path
    try:
        r = Path(os.path.normpath(p))
        if r == st.root or st.root in r.parents:
            return {"path": st.rel(r), "open": None}
    except (OSError, ValueError):
        pass
    return {"path": path, "open": None}


def _error_text(error_type, status) -> Optional[str]:
    """A failure class in words (``mace.recovery.failure_text.sentence``: lower case, no period), None for a run
    that did not fail."""
    if not error_type and str(status or "").lower() != "failed":
        return None
    from mace.recovery import failure_text
    return failure_text.sentence(error_type)


#: how the Calculation page says an inferred parent was found (once, beside the lineage)
INFERRED_NOTE = "inferred (from file names and times)"


def _derived(prov: Optional[Dict[str, Any]]) -> List[str]:
    """The derived properties the extraction record stores, named as a reader says them ("Energy per atom")."""
    from mace.properties import display
    known = (prov or {}).get("derived") or {}
    return [display.label_of_name(n) for n in sorted(known)
            if isinstance(known[n], dict) and known[n].get("status") == "stored"]


def _key_of(stored: Dict, c: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """A calculation's own key value (the first Key results family its type gives; a machine-learned pre-screen's
    MLIP energy per atom), for a tree node or a table row."""
    from mace.core import screen_rows
    from mace.properties import rows as prop_rows
    fams = ([("mlip", (gui_db.SCREEN_KEY,), (c["calc_type"],), ())] if screen_rows.is_screen(c)
            else prop_rows.KEY_RESULTS)
    for _family, names, types, _d in fams:
        if c["calc_type"] not in types:
            continue
        name = next((n for n in names if (c["calc_id"], n) in stored), None)
        if name is None:
            continue
        v, text, unit = stored[(c["calc_id"], name)]
        r = prop_rows.row(name, v, text, unit, None, None, None, c, False, None)
        return {"label": r["label"], "label_plain": r["label_plain"], "display": r["display"],
                "unit_text": r["unit_text"], "key": name}
    return None


def material_doc(st, db: Path, mid: str) -> Dict[str, Any]:
    from mace.core import screen_rows
    from mace.properties import rows as prop_rows

    def look(conn):
        m = _material_id(conn, mid)
        calcs = prop_rows.calculations(conn, m)
        keys = sorted({k for _f, ks, _t, _d in prop_rows.KEY_RESULTS for k in ks} | {"wall_time_s", gui_db.SCREEN_KEY})
        stored: Dict = {}
        for cid, name, value, text, unit in conn.execute(
                f"SELECT calc_id, property_name, property_value, property_value_text, property_unit FROM properties "
                f"WHERE material_id = ? AND property_name IN ({','.join('?' * len(keys))})", (m, *keys)):
            stored[(cid, name)] = (value, text, unit)
        files = {r["calc_id"]: dict(r) for r in conn.execute(
            "SELECT calc_id, input_file, output_file, work_dir, error_type FROM calculations WHERE material_id = ?", (m,))}
        return (m, calcs, stored, files, _header(conn, m, calcs), prop_rows.key_results(conn, m),
                prop_rows.orderings(conn, m))
    m, calcs, stored, files, header, keys, orderings = gui_db.read(db, look)
    if header.get("inputs"):
        # the page's Input row: each path as the served folder names it (opened from the page), else as recorded
        rows = [_input_row(st, db, x) for x in header["inputs"]]
        header["inputs"] = list({r["path"]: r for r in rows}.values())       # one file recorded in two spellings: once
    ids = {c["calc_id"] for c in calcs}
    by_id = {c["calc_id"]: c for c in calcs}
    from mace import codes
    for c in calcs:
        f = files.get(c["calc_id"]) or {}
        c["code_label"] = gui_db._code_label(codes, c.get("code") or codes.code_or_default(None), c.get("code_version"),
                                             short=True)
        c["parent_label"] = (by_id.get(c["parent"]) or {}).get("type_label")
        c["calc_type_label"] = prop_rows.calc_type_label(c["calc_type"], c.get("calc_subtype"))
        c["output_rel"] = _served(st, db, f, "output_file")
        c["input_rel"] = _served(st, db, f, "input_file")
        c["error_type"] = f.get("error_type")
        c["error_text"] = _error_text(c["error_type"], c.get("status"))
        c["screen"] = screen_rows.is_screen(c)          # a machine-learned pre-screen (its Type cell's chip)
        c["key"] = _key_of(stored, c)
        wall = stored.get((c["calc_id"], "wall_time_s"))
        c["wall_time_s"] = wall[0] if wall else None
        c["parent_here"] = c["parent"] in ids
        c["children"] = [x["calc_id"] for x in calcs if x["parent"] == c["calc_id"]]
    # the structure and the next step come from the calculation runs (a pre-screen's output is its index.jsonl)
    done = [c for c in screen_rows.runs(calcs)
            if str(c.get("status") or "").lower() == "completed" and (c["output_rel"] or c["input_rel"])]
    opt = [c for c in done if c["calc_type"] == "OPT"]
    structure = (opt or done or [None])[-1]
    out = {"db": st.rel(db), "material": header, "key_results": keys, "calculations": calcs,
           "structure": (structure["output_rel"] or structure["input_rel"]) if structure else None,
           "next_from": (done[-1]["output_rel"] if done and done[-1]["output_rel"] else None)}
    if orderings["groups"]:
        # the Magnetic orderings card: only a material with a group has it; "choices": what "Continue With…" can
        # tick (rows.select_orderings with the rule "all": the candidates and the lines of the runs left out)
        out["orderings"] = dict(orderings, choices=prop_rows.select_orderings(orderings, "all"))
        # tables of more than one code: "codes", the choice the dialog offers first (rows.code_choices), each with
        # what it can tick once chosen; energies of different codes are never ranked together
        codes = prop_rows.code_choices(orderings)
        if codes:
            out["orderings"]["codes"] = codes
    return out


def summary_doc(st, db: Path, mid: str) -> Dict[str, Any]:
    from mace.properties import rows as prop_rows

    def look(conn):
        m = _material_id(conn, mid)
        calcs = prop_rows.calculations(conn, m)
        return _header(conn, m, calcs), prop_rows.key_results(conn, m), calcs
    header, keys, calcs = gui_db.read(db, look)
    by_type: Dict[str, int] = {}
    for c in calcs:
        by_type[c["type_label"]] = by_type.get(c["type_label"], 0) + 1
    primary = [k for k in keys["rows"] if k["primary"]]
    return {"db": st.rel(db), "material": header, "key_results": primary[:SUMMARY_KEYS],
            "more_key_results": max(0, len(primary) - SUMMARY_KEYS), "by_type": by_type}


# ------------------------------------------------------------------ the Calculation page
#: the stored array classes the Calculation page names in its Plots tab (mace.database.arrays.NAMES' classes), and
#: the plot each draws
PLOT_CLASSES = {"band": "Band structure", "dos": "Density of states", "f25": "Band structure or DOS (fort.25)",
                "phonon": "Phonon bands and DOS", "transport": "Transport (S, σ, κ against μ)",
                "modes": "Normal modes", "spectra": "IR and Raman spectra", "opt_history": "Optimization history",
                "scf": "SCF convergence", "geometry": "Final structure", "xfac": "Structure factors (XFAC)"}


#: the array classes no plot reads (DBV-SPEC §12.1 WO-7): the Results tab lists their arrays with "View", and the
#: final geometry's three open as a structure (``array_doc``); their charts stay DBV-5's
NO_VIEW = ("geometry", "opt_history", "scf")


def _shape(text) -> List[int]:
    try:
        got = json.loads(text) if isinstance(text, str) else text
    except (TypeError, ValueError):
        return []
    return [int(x) for x in got] if isinstance(got, (list, tuple)) else []


def array_doc(st, db: Path, calc_id: str, name: str) -> Dict[str, Any]:
    """One stored array of a calculation, for the Results tab's "View" (WO-7): its name, what it holds
    (``arrays.NAMES``), shape, attributes and values; ``name`` "structure": the final structure the three geometry
    arrays store, as extended XYZ text (``[Open Structure]``), with the output gone too."""
    from mace.database import arrays as A

    def look(conn):
        if conn.execute("SELECT 1 FROM calculations WHERE calc_id = ?", (calc_id,)).fetchone() is None:
            raise KeyError(calc_id)
        if name == "structure":
            return {k: A.load(conn, calc_id, k) for k in ("geometry_cell", "geometry_cart", "geometry_numbers")}
        if name not in A.NAMES or A.NAMES[name][0] not in NO_VIEW:
            raise ValueError(f"{name} is not an array the Results tab shows")
        return A.load(conn, calc_id, name)
    got = gui_db.read(db, look)
    if name == "structure":
        if any(v is None for v in got.values()):
            raise FileNotFoundError(f"{calc_id}: no final structure is stored")
        import io
        from ase import Atoms
        from ase.io import write
        cell, attrs = got["geometry_cell"].values, got["geometry_cell"].attrs
        atoms = Atoms(numbers=[int(z) for z in got["geometry_numbers"].values], positions=got["geometry_cart"].values,
                      cell=cell, pbc=attrs.get("pbc") or [True, True, True])
        buf = io.StringIO()
        write(buf, atoms, format="extxyz")
        return {"name": f"{calc_id}_final.xyz", "text": buf.getvalue(), "label": attrs.get("label"),
                "source": "database"}
    if got is None:
        raise FileNotFoundError(f"{calc_id}: no {name} is stored")
    import math

    def plain(v):            # JSON the browser reads: a value an output does not print (NaN) is null
        if isinstance(v, list):
            return [plain(x) for x in v]
        return None if isinstance(v, float) and not math.isfinite(v) else v
    values = plain(got.values.tolist() if hasattr(got.values, "tolist") else got.values)
    return {"name": name, "what": A.NAMES[name][1], "shape": list(getattr(got.values, "shape", ())),
            "attrs": {k: v for k, v in got.attrs.items() if isinstance(v, (str, int, float, bool, list))},
            "values": values}


def calc_doc(st, db: Path, calc_id: str) -> Dict[str, Any]:
    from mace.properties import rows as prop_rows

    def look(conn):
        row = conn.execute("SELECT * FROM calculations WHERE calc_id = ?", (calc_id,)).fetchone()
        if row is None:
            raise KeyError(calc_id)
        row = dict(row)
        calcs = prop_rows.calculations(conn, row["material_id"])
        props = {r[0]: (r[1], r[2]) for r in conn.execute(
            "SELECT property_name, property_value, property_value_text FROM properties WHERE calc_id = ? AND "
            "property_name IN ('wall_time_s', 'mpi_processes', 'basis_set', 'crystal_version', "
            "'extraction_provenance', 'dft_functional')", (calc_id,))}
        files = [dict(r) for r in conn.execute(
            "SELECT file_type, file_name, file_path, file_size, checksum FROM files WHERE calc_id = ?", (calc_id,))] \
            if "files" in gui_db._tables(conn) else []
        arrays = []
        if "property_arrays" in gui_db._tables(conn):
            from mace.database import arrays as A
            # each row's header only (its file name), never its data; a trajectory's later blocks name no file
            for array_id, name, shape in conn.execute(
                    "SELECT array_id, property_name, shape FROM property_arrays WHERE calc_id = ?", (calc_id,)):
                block = A.array_class(name) in A.BLOCKED and "." in name
                arrays.append((name, None if block else (A.row_header(conn, array_id).get("attrs") or {}).get("file"),
                               shape))
        header = _header(conn, row["material_id"], calcs)
        # the recorded parents the database holds (a page links only these)
        held = {r[0] for r in conn.execute("SELECT calc_id FROM calculations WHERE calc_id IN (?, ?)",
                                           (row.get("prerequisite_calc_id"), row.get("geometry_source_calc_id")))}
        return row, calcs, props, files, arrays, header, held
    row, calcs, props, files, arrays, header, held = gui_db.read(db, look)
    me = next((c for c in calcs if c["calc_id"] == calc_id), None) or {}
    by_id = {c["calc_id"]: c for c in calcs}
    flags = gui_db._json_or_none(row.get("flags_json")) or {}
    parent = me.get("parent")
    from mace import codes
    code = row.get("code") or codes.code_or_default(None)
    try:
        prov = json.loads(props["extraction_provenance"][1]) if props.get("extraction_provenance") else None
    except (TypeError, ValueError):
        prov = None
    out_rel = _served(st, db, row, "output_file")
    in_rel = _served(st, db, row, "input_file")
    out_path = _resolver(db).resolve_path(row, "output_file")
    in_why = "" if in_rel else _here(st, _resolver(db).resolve_path(row, "input_file"))[1]
    out_why = "" if out_rel else _here(st, out_path)[1]
    from mace.database import arrays as A
    stored_files = {}
    classes = []
    # WO-7: the arrays no plot reads, listed on the Results tab with "View" (and the final structure's three)
    stored_arrays = [{"name": name, "what": A.NAMES[name][1], "shape": _shape(shape), "class": A.NAMES[name][0]}
                     for name, _f, shape in sorted(arrays) if name in A.NAMES and A.NAMES[name][0] in NO_VIEW]
    for name, fname, _shape_text in arrays:
        cls = (A.NAMES.get(name) or ("other",))[0]
        if cls not in classes:
            classes.append(cls)
        if fname and isinstance(fname, str):
            stored_files.setdefault(fname, []).append(name)
    data_files = []
    seen = set()
    for f in files:
        seen.add(f["file_name"])
        here, why = _here(st, _resolver(db).resolve_path({"p": f["file_path"]}, "p"))
        rel = _served(st, db, {"p": f["file_path"], "work_dir": row.get("work_dir")}, "p")
        data_files.append({"name": f["file_name"], "kind": f["file_type"], "present": here, "rel": rel,
                           "why": "" if rel else why,
                           "stored": stored_files.get(f["file_name"], []), "checksum": f.get("checksum")})
    for fname, names in stored_files.items():
        if fname in seen:
            continue
        p = _data_file(out_path, fname)
        here, why = _here(st, p)
        data_files.append({"name": fname, "kind": "data", "present": here, "why": why,
                           "rel": _served(st, db, {"p": str(p)}, "p") if here else None, "stored": names,
                           "checksum": None})
    for key, kind in (("input_file", "input"), ("output_file", "output")):
        name = Path(str(row.get(key) or "")).name
        if name and name not in seen and name not in stored_files:
            data_files.insert(0, {"name": name, "kind": kind,
                                  "present": _here(st, _resolver(db).resolve_path(row, key))[0],
                                  "why": in_why if kind == "input" else out_why,
                                  "rel": in_rel if kind == "input" else out_rel, "stored": [], "checksum": None})
    try:
        settings = json.loads(row.get("input_settings_json") or "null") if row.get("input_settings_json") else None
    except ValueError:
        settings = None
    try:
        run_settings = json.loads(row.get("settings_json") or "null")
    except ValueError:
        run_settings = None
    from mace.core import screen_rows
    rs = run_settings if isinstance(run_settings, dict) else {}
    screen = {"tier": rs.get("tier"), "reference": rs.get("reference")} if screen_rows.is_screen(row) else None
    version = row.get("code_version") or (props.get("crystal_version") or (None, None))[1]
    wall = props.get("wall_time_s", (None,))[0]
    # CRYSTAL's run-info row, else what the row's run record says ran (a QE run's output: F456-186)
    mpi = props.get("mpi_processes", (None,))[0] or rs.get("mpi_processes")
    return {
        "db": st.rel(db), "material": header, "calc_id": calc_id,
        "calc": {"calc_id": calc_id, "calc_type": row.get("calc_type"),
                 "calc_type_label": prop_rows.calc_type_label(row.get("calc_type"), row.get("calc_subtype")),
                 "type_label": me.get("type_label"),
                 "status": row.get("status"), "code": code, "code_label": gui_db._code_label(codes, code, version),
                 "code_version": version,
                 "method": me.get("method"), "method_source": flags.get("method_source"),
                 # an academic model's run: the name alone and {"date"} of its acknowledgment (the chip's words)
                 "method_name": me.get("method_name"), "academic": me.get("academic"),
                 "basis_set": (props.get("basis_set") or (None, None))[1],
                 "started_at": row.get("started_at"), "completed_at": row.get("completed_at"),
                 "created_at": row.get("created_at"), "dates": flags.get("dates"), "wall_time_s": wall,
                 "mpi_processes": mpi, "error_type": row.get("error_type"),
                 "error_text": _error_text(row.get("error_type"), row.get("status")),
                 "error_message": row.get("error_message"),
                 # the code by its prose name ("Quantum ESPRESSO"; the run strip's label is the short one)
                 "code_name": prop_rows._code_name(code),
                 # a run the folder build recorded after the fact (populate_completed_jobs.RECORDED): MACE did not track it
                 "recorded": isinstance(run_settings, dict) and run_settings.get("run_mode") == "recorded",
                 "file": Path(str(row.get("output_file") or "")).name or None},
        "parent": ({"calc_id": parent, "type_label": (by_id.get(parent) or {}).get("type_label"),
                    "file": (by_id.get(parent) or {}).get("file"), "edge": me.get("edge")}
                   if parent and (parent in by_id or parent in held) else None),
        "children": [{"calc_id": c["calc_id"], "type_label": c["type_label"], "edge": c["edge"]}
                     for c in calcs if c["parent"] == calc_id],
        "lineage": flags.get("lineage") or ("recorded" if parent else None),
        "lineage_note": INFERRED_NOTE if (flags.get("lineage") or ("recorded" if parent else None)) == "inferred"
        else None,
        "derived_count": len(_derived(prov)), "derived_names": _derived(prov),
        "output_rel": out_rel, "input_rel": in_rel,
        "settings": settings, "run_settings": run_settings,
        "provenance": prov, "files": data_files,
        "plots": [{"class": c, "label": PLOT_CLASSES.get(c, c)} for c in classes if c not in NO_VIEW],
        # per plot class the kinds its arrays can draw (a phonon run: the one of band and DOS it has)
        "plot_kinds": {c: plot_kinds(n for n, _f, _s in arrays if (A.NAMES.get(n) or ("other",))[0] == c)
                       for c in classes if c not in NO_VIEW},
        "stored_arrays": stored_arrays,
        "flags": flags,
        # where it ran (the completion's node and CPU model; the Provenance tab), a pre-screen's tier and reference
        "node": prop_rows.run_node(run_settings), "screen": screen,
    }


#: the stored arrays naming the file each plot of the Calculation page reads (their attrs["file"]), in order
PLOT_ARRAYS = {"band": ("band_energies", "f25_band_energies", "phonon_band_energies"),
               "dos": ("dos_values", "f25_dos_values", "phonon_dos_values", "coop_energy"),
               "transport": ("transport_seebeck", "transport_sigma", "transport_kappa", "transport_sigmas",
                             "transport_tdf"),
               "modes": ("modes_table",),
               "map": ("map_values",),
               "xfac": ("xfac_factors",)}
PLOT_WHAT = {"band": "band structure", "dos": "DOS", "transport": "transport data", "modes": "normal modes",
             "map": "2D maps", "xfac": "structure factors"}
#: why a slab's or chain's XFAC run shows its structure factors as a table
XFAC_TABLE_NOTE = "A powder pattern needs a 3D crystal; these are the stored structure factors."
#: a phonon run's band and DOS documents: their heading (the plot kinds are the electronic ones'; ``domain``)
PHONON_HEADINGS = {"band": "Phonon bands", "dos": "Phonon DOS"}


#: what a plot that could not be read says: never the reader's own error, which can quote the file
UNREADABLE = "The {what} of this calculation cannot be drawn: MACE could not read its data."


def plot_kinds(names) -> List[str]:
    """The plot kinds the stored arrays ``names`` can draw (``PLOT_ARRAYS``), in its order: a phonon run lists
    only the one of band and DOS it has."""
    have = set(names)
    return [k for k, arrays in PLOT_ARRAYS.items() if have & set(arrays)]


def plot_doc(st, db: Path, calc_id: str, kind: str, coop: Optional[str] = None) -> Dict[str, Any]:
    """The calculation's plot data, from its file, or from the arrays the database stored when the file is gone
    (``source`` "database"): a band structure or DOS (``results.band_data``/``dos_data``), its transport (the
    SEEBECK file's quantity, ``results.transport_data``, with the curves ``transport_plot.traces`` draws at the
    first temperature and the axis titles: what the GUI's transport plot and mace plotting --transport draw), or
    its normal modes (``freq.read_modes``: the mode table)."""
    if kind not in PLOT_ARRAYS:
        raise ValueError(f"kind is one of {', '.join(PLOT_ARRAYS)}")
    if coop and str(coop).upper() not in ("COOP", "COHP"):
        raise ValueError("coop is COOP or COHP")
    from mace.database import arrays as A

    def look(conn):
        row = conn.execute("SELECT c.output_file, c.work_dir, m.dimensionality FROM calculations c LEFT JOIN "
                           "materials m ON m.material_id = c.material_id WHERE c.calc_id = ?", (calc_id,)).fetchone()
        if row is None:
            raise KeyError(calc_id)
        for name in PLOT_ARRAYS[kind]:
            got = A.load(conn, calc_id, name)
            if got is not None and got.attrs.get("file"):
                return dict(row), got.attrs["file"], name
        return dict(row), None, None
    row, fname, array = gui_db.read(db, look)
    out = _resolver(db).resolve_path(row, "output_file")
    if fname is None or out is None:
        raise FileNotFoundError(f"{calc_id}: no {PLOT_WHAT[kind]} is stored")
    path, name = _data_file(out, fname), A.bare_name(fname)
    readable = _may_read(st, path)
    try:
        if readable:
            data = _drawn(db, calc_id, row, path, kind, array, coop)
        else:
            # not a file this server opens: the stored arrays, as when it is gone. The readers get a name under a
            # file (the database), where nothing can be, so they have nothing to open.
            nowhere = db / hashlib.sha256(calc_id.encode()).hexdigest()[:16] / name
            with A.only(calc_id):
                data = _drawn(db, calc_id, row, nowhere, kind, array, coop)
    except (gui_db.DbBusy, sqlite3.Error):
        raise
    except FileNotFoundError:
        raise FileNotFoundError(f"{calc_id}: no {PLOT_WHAT[kind]} is stored") from None
    except Exception:       # boundary: a reader's error can quote the file's text, which is never sent
        raise ValueError(UNREADABLE.format(what=PLOT_WHAT[kind])) from None
    data["file"] = name
    return data


def _drawn(db: Path, calc_id: str, row: Dict[str, Any], path: Path, kind: str, array: Optional[str],
           coop: Optional[str]) -> Dict[str, Any]:
    """``plot_doc``'s data of the file ``path``, or of the stored arrays when it is not there."""
    from mace.database import arrays as A
    from . import results
    if kind == "transport":
        from mace.utils import transport_plot as TP
        data = results.transport_data(path, db=str(db))
        data.update(traces=TP.traces(data), xtitle=TP.x_title(data), ytitle=TP.y_title(data),
                    temperature=data["blocks"][0]["T"])
    elif kind == "modes":
        from . import freq
        got = freq.read_modes(path, db=str(db))
        data = {"modes": got["modes"], "source": got["source"]}
    elif kind == "map":
        from . import maps
        data = maps.map_payload(path, db=str(db))
    elif kind == "xfac" and str(row.get("dimensionality") or "").upper() in ("SLAB", "POLYMER", "MOLECULE"):
        # a slab's or chain's structure factors: the table itself (a powder pattern needs a 3D crystal)
        from mace.codes.crystal.properties.xfac import read_xfac
        got = read_xfac(path) if path.is_file() else A.stored_xfac(path, str(db))
        if not got:
            raise FileNotFoundError(f"{calc_id}: no structure factors are stored")
        data = {"table": [[*r["hkl"], r["F"]] for r in got["factors"]], "powder": False, "note": XFAC_TABLE_NOTE,
                "indices": got.get("indices")}
    elif kind == "xfac":
        # R456-B-8: the powder pattern of the run's computed structure factors, the file's or the stored ones, as
        # `mace analyze pxrd <out> --factors computed` gives it (its defaults: Cu Kα, 2θ 5-90°)
        from mace.analysis import pxrd
        from mace.codes.crystal.properties.xfac import structure_and_factors
        st, factors = structure_and_factors(path, db=str(db))
        sim = pxrd.simulate(st, "CuKa", (5.0, 90.0), factors=factors)
        data = {k: sim[k] for k in ("source", "wavelength", "peaks", "two_theta", "intensity", "formula")}
        data["factors"] = "computed"
        data["powder"] = True
    else:
        data = results.band_data(path, db=str(db)) if kind == "band" else results.dos_data(path, db=str(db), coop=coop)
        phonon = str(array or "").startswith("phonon_")
        data["domain"] = "phonon" if phonon else "electronic"
        if phonon:
            data["heading"] = PHONON_HEADINGS[kind]
    data.setdefault("source", "file" if path.is_file() else "database")
    return data


def compare_doc(st, db: Path, ids: List[str]) -> Dict[str, Any]:
    from mace.properties import rows as prop_rows
    if not 2 <= len(ids) <= 6:
        raise ValueError("Compare takes 2 to 6 calculations")

    def look(conn):
        doc = prop_rows.compare(conn, ids)
        stored = "property_arrays" in gui_db._tables(conn)
        for c in doc["calcs"]:
            sub = conn.execute("SELECT calc_subtype FROM calculations WHERE calc_id = ?", (c["calc_id"],)).fetchone()
            c["type_label"] = prop_rows.type_label(c["calc_type"], sub[0] if sub else None)
            c["calc_type_label"] = prop_rows.calc_type_label(c["calc_type"], sub[0] if sub else None)
            # the plot kinds the run's stored arrays draw: Compare asks db/x/plot for these and no other
            c["plots"] = plot_kinds(r[0] for r in conn.execute(
                "SELECT DISTINCT property_name FROM property_arrays WHERE calc_id = ?", (c["calc_id"],))) \
                if stored else []
        return doc
    doc = gui_db.read(db, look)
    return {"db": st.rel(db), **doc}


# ------------------------------------------------------------------ Continue With… (Magnetic orderings)
def orderings_copy(st, body) -> Dict[str, Any]:
    """The card's "Continue With…": ``mace.magnetic.select.copy`` (the one copy ``mace database --action orderings
    --select`` calls) of the material ``id`` of the database ``path`` into ``dest`` (resolved in the served folder
    as every route's path: hidden and credential paths refused; a folder that exists and is not empty refused by
    the copy's own sentence). ``chosen``: the ordering ids ticked in the dialog, else ``rule`` (default lowest).
    ``code``: the code whose table is ranked, for a material run in more than one code (the copy's ``code``)."""
    from mace.magnetic import select
    db = st.resolve(str(body.get("path") or ""))
    if dbwriters.owner(db):
        raise gui_db.DbBusy("building", f"Updating... ({dbwriters.owner(db).lower()} is in progress)")
    if not gui_db.is_materials_db(db):
        raise ValueError(f"{db.name} is not a MACE materials database")
    dest = st.resolve(str(body.get("dest") or ""), must_exist=False)
    mid = str(body.get("id") or "")
    chosen = body.get("chosen")
    if chosen is not None and not (isinstance(chosen, list) and all(isinstance(x, str) for x in chosen)):
        raise ValueError("chosen: a list of ordering ids")
    code = body.get("code") or None
    if code is not None and not isinstance(code, str):
        raise ValueError("code: a code's name")
    seq = body.get("sequence") or None
    if isinstance(seq, str):
        seq = [x.strip() for x in seq.split(",") if x.strip()] or None

    def look(conn):
        m = _material_id(conn, mid)
        return select.copy(conn, [m], str(body.get("rule") or ("all" if chosen is not None else "lowest")), dest,
                           sequence=seq, include_changed=bool(body.get("include_changed")),
                           chosen={m: chosen} if chosen is not None else None, code=code)
    got = gui_db.read(db, look)
    return {"dest": st.rel(dest) if dest.exists() else st.rel_new(dest), "lines": got["lines"],
            "written": got["written"], "spec": st.rel(Path(got["spec"])) if got["spec"] else None}


# ------------------------------------------------------------------ the example database
def example_doc(st) -> Dict[str, Any]:
    """The example suite of this install, where its database is (``examples_suite.db_location``), whether it is
    built for this MACE (``db_state``) and how the page opens it: ``db_rel`` when it is inside the served folder,
    else the folder Open Folder serves (``folder``)."""
    from mace import examples_suite as ES
    root = ES.default_suite_dir()
    try:
        ES.load_manifest(root)
    except (OSError, ValueError) as exc:
        return {"available": False, "reason": f"the example suite is not available here ({exc})"}
    db = ES.db_location(root)
    state = ES.db_state(root, db)
    try:
        rel = st.rel(db) if db.is_file() and (db.resolve() == st.root or st.root in db.resolve().parents) else None
    except (OSError, ValueError):
        rel = None
    return {"available": True, "suite": str(root), "db": str(db), "db_rel": rel, "state": state["state"],
            "reason": state["reason"], "folder": str(db.parent), "command": "mace examples hydrate"}


def _build_example(handler, body):
    from mace import examples_suite as ES
    from . import clirun
    from . import tasks as gui_tasks
    from .server import cli_task
    st = handler.state
    root = ES.default_suite_dir()
    db = ES.db_location(root)
    token = dbwriters.acquire(db, OWNER)

    def job(ctx):
        try:
            ctx.progress(0.02, "Unpacking the example suite")
            res = ES.hydrate(root)
            if res["errors"]:
                raise RuntimeError("The example suite could not be unpacked: " + res["errors"][0])
            n = {"n": 1}

            def on_line(line: str):
                line = line.strip()
                if not line.startswith("{"):
                    return
                try:
                    rec = json.loads(line)
                except ValueError:
                    return
                if rec.get("i"):
                    n["n"] = max(1, int(rec.get("n") or 1))
                    ctx.progress(min(0.98, int(rec["i"]) / n["n"]),
                                 f"Building the example database: {rec['i']}/{n['n']} {Path(rec.get('file') or '').name}")

            def run(argv, cwd, line_cb):
                return clirun.run(clirun.mace_argv("--no-banner", *argv), cwd, ctx, timeout=3600,
                                  on_line=line_cb).returncode
            got = ES.build_db(root, rebuild=bool(body.get("rebuild")), progress=True, on_line=on_line, run=run)
        finally:
            dbwriters.release(db, token)
        return {**example_doc(st), "built": got["built"]}
    try:
        t = cli_task(st, "exampledb", "Building the example database", job,
                     client=handler.headers.get("X-Mace-Client"), supersede=("exampledb", str(db)))
    except BaseException:
        dbwriters.release(db, token)
        raise
    return gui_tasks.answer(handler, st.tasks, t, gui_tasks.clamp_wait(body.get("wait", 0.3)))


# ------------------------------------------------------------------ dispatch
def get(handler, route: str, query):
    st = handler.state
    if route == "db/x/example":
        return handler._json(example_doc(st))
    db = _db(st, query)
    if route == "db/x/plot" and _q(query, "kind") == "array":     # WO-7: a stored array no plot reads, or the
        return handler._json(array_doc(st, db, _q(query, "calc", ""), _q(query, "name", "")))   # final structure
    if route == "db/x/material":
        return handler._json(material_doc(st, db, _q(query, "id", "")))
    if route == "db/x/summary":
        return handler._json(summary_doc(st, db, _q(query, "id", "")))
    if route == "db/x/calc":
        return handler._json(calc_doc(st, db, _q(query, "calc", "")))
    if route == "db/x/plot":
        return handler._json(plot_doc(st, db, _q(query, "calc", ""), _q(query, "kind", "band"), _q(query, "coop", "") or None))
    if route == "db/x/compare":
        ids = [x for x in (_q(query, "calcs", "") or "").split(",") if x]
        return handler._json(compare_doc(st, db, ids))
    # db/x/calcs: the flat Calculations view
    filters = gui_db.Filters.from_query(lambda k: _q(query, k))
    return handler._json(gui_db.calculations_page(db, filters, _q(query, "sort", "finished") or "finished",
                                                  _q(query, "dir", "desc") or "desc", int(_q(query, "offset", 0) or 0),
                                                  int(_q(query, "limit", gui_db.PAGE_MAX) or gui_db.PAGE_MAX)))


def handle(handler, method: str, route: str, payload):
    try:
        if method == "GET" and route in GET_ROUTES:
            return get(handler, route, payload)
        if method == "POST" and route == "db/x/orderings/copy":
            return handler._json(orderings_copy(handler.state, payload or {}))
        if method == "POST" and route in POST_ROUTES:
            return _build_example(handler, payload or {})
        return handler._error(404, f"unknown API route {route}")
    except gui_db.DbBusy as exc:
        return handler._json({"error": str(exc), "busy": True, "reason": exc.args[0] if exc.args else "busy"}, 503)
    except dbwriters.WriterBusy as exc:
        return handler._json({"error": str(exc), "busy": True}, 409)
    except PermissionError as exc:
        return handler._error(403, str(exc))
    except (FileNotFoundError, KeyError) as exc:
        return handler._error(404, f"not found: {exc.args[0] if exc.args else exc}")
    except ValueError as exc:
        return handler._error(400, str(exc))
