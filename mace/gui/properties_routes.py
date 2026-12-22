"""The bottom panel's Properties tab (1.1.6): what materials.db holds for the
run of the document in focus, the same values computed on the fly when the
run is not in a database, and Extract (that one run into the database).

GET  properties/run?path=REL[&db=REL][&scope=run|material]
        the run the document came from, the database that has it (or would),
        and its stored rows: {state: "db"|"not-in-db"|"no-db"|"no-run", run,
        db, calc, rows, units, derived, missing, extract}
GET  properties/run?db=REL&calc=ID[&scope=run|material]
        the same JSON for a calculation of the database by its id (the Database
        explorer's Calculation page), its output here or not ("run" empty)
GET  properties/compute?path=REL     -> task (pool job "properties.compute"):
        the run's values from the extractor and the derived-property registry,
        nothing written ({state: "computed", rows, units, derived})

Each row carries its unit facts (mace/properties/units.annotate: dimension,
stored unit, basis, extensive, the run's atoms and formula units; of keys
holding one quantity in several units, ``also`` on the one shown and
``merged_into`` on the others) and ``units`` is the catalog the tab converts
with (display only: the database is never changed).
GET  properties/value?db=REL&calc=ID&name=KEY[&material=ID]
        one stored value in full (a JSON curve, a table)
POST properties/extract {path, db, root_gen} -> task: mace analyze
        --extract-properties --output-file RUN --db-path DB --register
        --register-output-only --backup
GET  properties/thermo?path=REL[&db=REL]
        the Thermo view of an MD run (mace/plotting/thermo.view_model, the view
        ``mace plotting --thermo`` draws): its stored series and averages
GET  properties/frames?path=REL[&db=REL][&every=N][&shape=structure]
        the frames of the run's <stem>_traj.extxyz (every N-th), each with
        its stored time (the frame player); shape=structure: each frame also
        as the payload the viewer draws (the Timeline of a LAMMPS dump)
GET  properties/references?path=REL[&db=REL]
        the Add reference… picker: the run's reference energies (formation,
        cohesive, surface, adsorption, reaction), each reference's saved and
        used runs, and the database's runs with whether each may be combined
        with the run (check: ok, warn, refuse, and why)
POST properties/references {path, db, property, references: {name: [CALC_ID |
        N*CALC_ID]}, clear} -> task: the Extract command with --reference
        NAME=CALC_ID for each (clear: NAME=auto, the database's choice again);
        the extraction stores the property and saves the choice with the run

Which database: the one the page names (the open Database document) when it
has the run; else the nearest materials.db from the run's folder up to the
served folder; else the workflow database of the run's folder or the served
folder (.mace_context_*). The first that exists is the one Extract writes
when none has the run.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from . import clirun
from . import db as gui_db
from . import dbwriters
from . import tasks as gui_tasks

GET_ROUTES = {"properties/run", "properties/compute", "properties/value", "properties/references", "properties/thermo",
              "properties/frames", "properties/frames/compare"}
POST_ROUTES = {"properties/extract", "properties/references"}
INLINE_JSON = 4096          # a JSON value up to this many characters comes with the rows
OWNER = "Extract to database"


def _q(query, name: str, default: Any = None):
    return (query.get(name) or [default])[0]


# ------------------------------------------------------------------ the run and its database
_STEM_TAILS = (".BAND.DAT", ".DOSS.DAT", "_IRSPEC.DAT", "_RAMSPEC.DAT", ".IRSPEC.DAT", ".RAMSPEC.DAT",
               "_SEEBECK.DAT", "_SIGMA.DAT", "_KAPPA.DAT", "_SIGMAS.DAT", ".SEEBECK.DAT", ".SIGMA.DAT", ".KAPPA.DAT")


def _job_log(path: Path) -> bool:
    """A job log named like an output (slurm-123.out, X-123.out: related._JOBLOG) without a CRYSTAL
    banner: never a run (a MOF-5.out with one stays a run)."""
    from .related import _JOBLOG
    if not _JOBLOG.match(path.name):
        return False
    from . import filekind
    try:
        h, t, _ = filekind.head_tail(path)
    except OSError:
        return False
    return filekind.role_of(path.name, h.decode("utf-8", "replace"),
                            t.decode("utf-8", "replace")) not in ("crystal_out", "properties_out")


def _code_of(run: Path) -> Optional[str]:
    """The code of a run's output: None (the default code) unless a registered code other than the
    default claims the file (its ``claims_output`` on the first ``codes.HEAD_BYTES`` bytes). Only the
    other codes are asked: the default code's backend is never built here."""
    from mace import codes
    default = codes.code_or_default(None)
    others = [n for n in codes.names() if n != default]
    if not others:
        return None
    try:
        with open(run, "rb") as fh:
            head = fh.read(codes.HEAD_BYTES)
    except OSError:
        return None
    for name in others:
        try:
            if codes.get(name).claims_output(Path(run), head):
                return name
        except Exception:                             # boundary: an unavailable code claims nothing
            continue
    return None


def run_of(path: Path, root: Optional[Path] = None) -> Optional[Path]:
    """The CRYSTAL output a document belongs to: an .out itself (not a job
    log); else the .out of the same stem beside the file (a BAND.DAT, a
    spectrum, a cube, a deck, a run's f25 or job log), or one folder up.
    An .out.json that another registered code claims (_code_of) is its own run.
    ``root``: only an output inside it (not one folder above the served
    folder, nor a link out of it)."""
    path = Path(path)
    if path.name.lower().endswith(".out.json") and path.is_file() and _code_of(path) is not None:
        return path
    other = _other_code_run(path, root)
    if other is not None:
        return other
    if path.suffix.lower() == ".out":
        if not path.is_file():
            return None
        if not _job_log(path):
            return path
    from .related import stems
    names = list(dict.fromkeys(stems(path)))
    up = path.name.upper()
    for tail in _STEM_TAILS:
        if up.endswith(tail):
            names.insert(0, path.name[: -len(tail)])
    for d in (path.parent, path.parent.parent):
        for s in names:
            p = d / f"{s}.out"
            if p != path and p.is_file() and (root is None or _inside(root, p)) and not _job_log(p):
                return p
    return _recorded_output(path, root)


def _recorded_output(path: Path, root: Optional[Path]) -> Optional[Path]:
    """``path`` itself when its folder's materials.db records it as a calculation's output (``calc_for_output``, by the
    path the row names; code-neutral): a run no code claims by content still shows its row, e.g. a pw.x run the job
    script stopped before pw.x started (its .pwo holds only the checksum line; the row: failed, PSEUDO_CHANGED)."""
    db = path.parent / "materials.db"
    if not path.is_file() or not db.is_file() or (root is not None and not _inside(root, db)):
        return None
    import sqlite3
    from mace.utils import db_build
    conn = db_build.open_ro(db)
    if conn is None:
        return None
    try:
        cid = db_build.calc_for_output(conn, path, db.parent)
        row = conn.execute("SELECT output_file FROM calculations WHERE calc_id = ?", (cid,)).fetchone() if cid else None
    except sqlite3.Error:
        return None
    finally:
        conn.close()
    # by the recorded path only (calc_for_output also falls back to the folder's one calculation)
    names = set(db_build.spellings(path)) | set(db_build._relative_spellings(path, db.parent))
    return path if row and row[0] in names else None


#: the final-structure files a code's extraction writes beside its output (QE: extract.py, out.with_suffix)
_FINAL_TAILS = (".final.cif", ".final.extxyz")
#: the files of a run rule (iii) maps to it: the final structures and an MD run's trajectory (LAMMPS: extract.py)
_RUN_FILE_TAILS = _FINAL_TAILS + ("_traj.extxyz",)


def _other_code_run(path: Path, root: Optional[Path]) -> Optional[Path]:
    """A registered code other than the default (by content, never a name): (i) its output, when it is the
    ``output_for`` of a sibling input the same code claims (a ``.screen`` with the same banner is not); (ii) its
    input, mapped to ``output_for(input)`` when that file exists inside ``root``; (iii) ``<stem>.final.cif`` /
    ``<stem>.final.extxyz`` / ``<stem>_traj.extxyz`` / a LAMMPS dump ``<stem>.lammpstrj``, ``<stem>_final.lammpstrj``:
    the run of a ``<stem>.*`` file of the same folder that (i) or (ii) accepts."""
    if not path.is_file():
        return None
    low = path.name.lower()
    for tail in _RUN_FILE_TAILS + ("_final.lammpstrj", ".lammpstrj"):
        if low.endswith(tail):
            stem = path.name[:-len(tail)]
            for sib in _siblings(path, stem):
                if not any(sib.name.lower().endswith(t) for t in _FINAL_TAILS):
                    run = _claimed_run(sib, root)
                    if run is not None:
                        return run
            return None
    return _claimed_run(path, root)


def _siblings(path: Path, stem: str) -> List[Path]:
    import glob
    return sorted(x for x in path.parent.glob(glob.escape(stem) + ".*") if x != path and x.is_file())


def _claimed_run(path: Path, root: Optional[Path]) -> Optional[Path]:
    from .code_setup import claimed_input
    code = _code_of(path)
    if code is not None:
        for sib in _siblings(path, path.stem):
            b = claimed_input(sib)
            if b is not None and b.name == code and Path(b.output_for(sib)) == path:
                return path
        return None
    b = claimed_input(path)
    if b is not None:
        out = Path(b.output_for(path))
        if out.is_file() and (root is None or _inside(root, out)):
            return out
    return None


def _inside(root: Path, p: Path) -> bool:
    try:
        r = p.resolve()
    except (OSError, RuntimeError):
        return False
    return r == root or root in r.parents


def _readable(root: Path, p: Path) -> bool:
    """Whether ``p``, a file a database names, is there and may be opened (``roots.recorded``)."""
    from .roots import recorded
    r, _why = recorded(root, p)
    return r is not None and os.path.isfile(r)


def candidate_dbs(st, run: Path, hint: Optional[str]) -> List[Path]:
    """The databases to look in, in order (existing materials databases only)."""
    from .dbbuild import context_db
    out: List[Path] = []
    if hint:
        try:
            out.append(st.resolve(hint))
        except Exception:                             # noqa: BLE001 - a stale hint is skipped
            pass
    d = run.parent
    root = st.root
    while True:
        out.append(d / "materials.db")
        if d == root or root not in d.parents:
            break
        d = d.parent
    for folder in (run.parent, root):
        c = context_db(folder)
        if c is not None:
            out.append(c)
    seen, keep = set(), []
    for p in out:
        try:
            r = p.resolve()
        except (OSError, RuntimeError):
            continue
        if r in seen or not r.is_file() or not _inside(root, r) or not gui_db.is_materials_db(r):
            continue
        seen.add(r)
        keep.append(r)
    return keep


def _calc_of(conn, run: Path, db: Optional[Path] = None, settings: bool = False) -> Optional[Dict[str, Any]]:
    from mace.utils import db_build
    # db: a run recorded by a path relative to the database's folder is found too
    cid = db_build.calc_for_output(conn, run, db.parent if db is not None else None)
    if not cid:
        return None
    row = conn.execute("SELECT calc_id, material_id, calc_type, status, output_file, completed_at "
                       "FROM calculations WHERE calc_id = ?", (cid,)).fetchone()
    if not row:
        return None
    out = dict(zip(("calc_id", "material_id", "calc_type", "status", "output_file", "completed_at"), row))
    # a run that did not complete: its error class and reason, as the queue recorded them (the tab's banner names them)
    if out["status"] not in (None, "completed"):
        cols = {r[1] for r in conn.execute("PRAGMA table_info(calculations)")}
        why = [c for c in ("error_type", "error_message") if c in cols]
        got = conn.execute(f"SELECT {', '.join(why)} FROM calculations WHERE calc_id = ?", (cid,)).fetchone() if why else None
        out.update({k: v for k, v in zip(why, got or ()) if v})
    if settings:
        # the run strip's record: another code's code, version, method and settings, and any run's hand-off record
        # (settings_json, flags_json) (PQ-G's columns; an older materials.db has fewer, PRAGMA table_info)
        cols = {r[1] for r in conn.execute("PRAGMA table_info(calculations)")}
        extra = [c for c in ("code", "code_version", "method_json", "settings_json", "flags_json") if c in cols]
        if extra:
            vals = conn.execute(f"SELECT {', '.join(extra)} FROM calculations WHERE calc_id = ?", (cid,)).fetchone()
            out["_run"] = dict(zip(extra, vals))
    return out


def _run_strip(st, run: Path, code: Optional[str], calc: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The run-settings strip of a run, read from its calculations row (never recomputed; ``calc`` from
    ``_calc_of(..., settings=True)``, whose ``_run`` it takes out): for another code's run the code's label and
    version, the method, the net charge (the charge spec's recorded value, else the record's charge; absent =
    neutral) and the run's notes, the final structure beside the output when extracted; for any run whose row has a
    hand-off record (``settings_json.handoff``, ``flags_json``) its lines (``status.handoff_lines``, the lines of
    ``mace workflow --status``). A CRYSTAL run (``code`` None): the hand-off lines only, None when it has none."""
    from mace import codes
    from mace.workflow.status import handoff_lines
    cols = calc.pop("_run", None) or {}
    try:
        settings = json.loads(cols.get("settings_json") or "{}") or {}
    except ValueError:
        settings = {}
    try:
        flags = json.loads(cols.get("flags_json") or "{}") or {}
    except ValueError:
        flags = {}
    lines = handoff_lines(settings, flags)
    if code is None:
        return {"code": None, "handoff": lines} if lines else None
    try:
        method = (json.loads(cols.get("method_json") or "{}") or {}).get("name")
    except ValueError:
        method = None
    opts = settings.get("options") or {}
    from mace.codes import schema
    from mace.core.selection import PartialSelection
    from .code_setup import _charge_key
    try:
        key = _charge_key(schema.specs_for(PartialSelection(code=code, calc_type=calc.get("calc_type"))))
    except (schema.LegacySchemaError, codes.UnknownCode, codes.CodeUnavailable, ValueError):
        key = None                                      # a row of a kind the code no longer takes
    entry = opts.get(key) if key else None
    charge = None
    if isinstance(entry, dict) and entry.get("value") is not None:
        charge = entry["value"]
    elif settings.get("charge") is not None:
        charge = settings["charge"]
    own = settings.get(code)
    notes = own.get("notes") if isinstance(own, dict) else None
    per = next((v.get("value") for k, v in opts.items() if k.endswith(".periodicity") and isinstance(v, dict)), None)
    finals = [run.with_suffix(t) for t in (_FINAL_TAILS if per in (None, 3) else _FINAL_TAILS[::-1])]
    final = next((f for f in finals if _readable(st.root, f)), None)
    out = {"code": code, "label": codes.entry(code).label, "version": cols.get("code_version"), "method": method,
           "charge": charge, "notes": list(notes or []), "final": st.rel(final) if final is not None else None}
    if lines:
        out["handoff"] = lines
    return out


def _untracked_count(conn, run: Path) -> Tuple[str, int]:
    from mace.utils import db_build
    mid = db_build.untracked_material_id(conn, run)
    n = conn.execute("SELECT count(*) FROM properties WHERE material_id = ? AND calc_id IS NULL", (mid,)).fetchone()[0]
    return mid, int(n)


# ------------------------------------------------------------------ rows
# one builder for every surface (mace/properties/rows.py): the tab, the Database explorer, the CLI
from mace.properties.rows import BASIS_KEYS as _BASIS_KEYS, read as _rows_of, row as _row  # noqa: E402,F401


def _derived_summary(provenance: Optional[Dict[str, Any]], calc_type: Optional[str], *,
                     code: Optional[str] = None) -> Tuple[List[Dict], List[str]]:
    """(each derived property that applies: name, status, reason, version),
    and the names the stored provenance does not know (extracted by an
    earlier MACE or before the property existed: Extract computes them).
    ``code``: the run's code (_code_of; None: the default code's run)."""
    from mace.properties import registry
    known = (provenance or {}).get("derived") or {}
    out, missing = [], []
    for p in registry.properties_for(calc_type, interactive=False, code=code):
        e = known.get(p.name)
        if e is None:
            missing.append(p.name)
            out.append({"name": p.name, "status": "not computed yet", "version": p.version, "reason": "",
                        "references": [r.name for r in p.references]})
            continue
        status = e.get("status")
        if status == "stored" and str(e.get("version")) != str(p.version):
            status = "stored (older version)"
            missing.append(p.name)
        out.append({"name": p.name, "status": status, "version": e.get("version"), "reason": e.get("reason", ""),
                    "inputs": e.get("inputs"), "references": [r.name for r in p.references]})
    return out, missing


def extract_argv(run_arg: str, db_arg: str) -> List[str]:
    # --register-output-only: the one run is recorded, never the rest of its folder tree
    return ["analyze", "--extract-properties", "--output-file", run_arg, "--db-path", db_arg,
            "--register", "--register-output-only", "--backup", "--keep-backups", "3"]


def run_view(st, path: Optional[Path], hint: Optional[str] = None, scope: str = "run",
             calc_id: Optional[str] = None) -> Dict[str, Any]:
    """The tab's JSON for the run of the document ``path``; with ``calc_id`` (and the database ``hint``) for that
    calculation of the database, found by its id whether or not its output is in the served folder (the Database
    explorer's Calculation page, DB-6): ``run`` is then the output's path here, "" when it is not here."""
    from .dbbuild import command_text, rel_or_abs
    by_id = calc_id is not None
    if by_id:
        if not hint:
            raise ValueError("calc= needs the database (db=)")
        dbs = [st.resolve(hint)]
        if not gui_db.is_materials_db(dbs[0]):
            raise ValueError(f"{dbs[0].name} is not a MACE materials database")
        run = _recorded_run(st, dbs[0], calc_id)
        base = {"path": st.rel(run) if run is not None else ""}
    else:
        run = run_of(path, st.root)
        base = {"path": st.rel(path) if _inside(st.root, path) else path.name}
        if run is None:
            return {**base, "state": "no-run", "rows": []}
        dbs = candidate_dbs(st, run, hint)
    run_rel = st.rel(run) if run is not None else ""
    # the run's code and its result views (None for the default code: the tab as before)
    code = _code_of(run) if run is not None else None
    if by_id and run is None:
        code = gui_db.read(dbs[0], lambda conn: _stored_code(conn, calc_id))
    views = None
    if code is not None:
        from mace import codes
        from mace.properties import registry
        views = registry.views_for(codes.get(code).capabilities.property_kinds)
    for db in dbs:
        if dbwriters.owner(db):
            raise gui_db.DbBusy("building", f"Updating... ({dbwriters.owner(db).lower()} is in progress)")

        def look(conn):
            if by_id:
                # the row by its id (DB-6), the output here or not
                from mace.properties import rows as prop_rows
                calc = prop_rows.calc_dict(conn, calc_id)
                if calc:
                    # the run strip's record, as by path: another code's columns, any run's hand-off lines
                    calc["_run"] = prop_rows.run_columns(conn, calc_id)
            else:
                calc = _calc_of(conn, run, db, settings=True)
            if not calc:
                return None
            rows, prov, basis = _rows_of(conn, calc, scope == "material")
            return calc, rows, prov, basis
        got = gui_db.read(db, look)
        if got:
            calc, rows, prov, basis = got
            derived, missing = _derived_summary(prov, calc.get("calc_type"), code=code)
            from mace.properties import units
            # the run strip, from its calculations row: another code's run, or any run with a hand-off record
            # (a run whose output is gone: its recorded path)
            strip = _run_strip(st, run if run is not None else Path(str(calc.get("output_file") or "")), code, calc)
            extract = ({"command": command_text(extract_argv(rel_or_abs(st.root, run), rel_or_abs(st.root, db)))}
                       if run is not None else None)
            return {**base, "state": "db", "run": run_rel, "db": st.rel(db), "calc": calc, "scope": scope,
                    "code": code, "views": views, **({"run_info": strip} if strip is not None else {}),
                    "rows": rows, "units": units.annotate(rows, basis),
                    "provenance": {k: v for k, v in (prov or {}).items() if k != "derived"},
                    "derived": derived, "missing": missing, "extract": extract}
    if by_id:
        raise FileNotFoundError(f"{calc_id} is not a calculation of {dbs[0].name}")
    out = {**base, "run": run_rel, "rows": [], "scope": "run", "code": code, "views": views}
    if dbs:
        db = dbs[0]
        mid, n = gui_db.read(db, lambda conn: _untracked_count(conn, run))
        out.update(state="not-in-db", db=st.rel(db), untracked={"material_id": mid, "rows": n},
                   extract={"command": command_text(extract_argv(rel_or_abs(st.root, run), rel_or_abs(st.root, db)))})
    else:
        out.update(state="no-db", db=None, folder=st.rel(run.parent) if run.parent != st.root else "")
    return out


def _recorded_run(st, db: Path, calc_id: str) -> Optional[Path]:
    """The output a calculation records, when it is a file in the served folder (MaterialDatabase.resolve_path:
    a path relative to the database's folder, else as recorded); else None."""
    from mace.database.materials import MaterialDatabase
    rec = gui_db.read(db, lambda conn: conn.execute("SELECT output_file, work_dir FROM calculations WHERE calc_id = ?",
                                                    (calc_id,)).fetchone())
    if rec is None:
        return None
    p = MaterialDatabase(str(db), auto_initialize=False).resolve_path(dict(rec), "output_file")
    return p if p is not None and _readable(st.root, p) else None


def _stored_code(conn, calc_id: str) -> Optional[str]:
    """A calculation's code column when it is not the default code's (None: the default code's run)."""
    from mace import codes
    from mace.properties import rows as prop_rows
    code = (prop_rows.run_columns(conn, calc_id) or {}).get("code")
    return code if code and code != codes.code_or_default(None) else None


# ------------------------------------------------------------------ computed on the fly (a pool job)
def computed_values(path: Path, db: Optional[Path] = None) -> Dict[str, Any]:
    """{key: value} of a run as an extraction would store them (the extractor
    and the derived-property registry), nothing written: what the tab shows
    for a run not in a database. ``db``: a database the reference energies
    look their reference runs up in (read only). A run that database holds
    is computed as that run (its calc_id and material: the lookups leave it
    and its material out, and its saved reference choices apply), as an
    extraction into it does."""
    import contextlib
    import io
    import sqlite3
    from mace.properties import reference as R
    from mace.utils import db_build
    from mace.utils.property_extractor import CrystalPropertyExtractor
    x = CrystalPropertyExtractor(db_path=None, enable_tracking=False)
    x.reference_db = str(db) if db else None
    calc_id = material_id = None
    if db and Path(db).is_file():
        conn = db_build.open_ro(db)
        if conn is not None:
            try:
                calc_id = R.tracked_calc(conn, Path(path))
                row = R.calc_row(conn, calc_id) if calc_id else None
                material_id = row[0] if row else None
            except sqlite3.Error:
                calc_id = material_id = None
            finally:
                conn.close()
    with contextlib.redirect_stdout(io.StringIO()):
        props = x.extract_all_properties(Path(path), material_id=material_id, calc_id=calc_id)
    return {k: v for k, v in props.items() if not k.startswith("_")}


def compute_job(ctx=None, path: str = "", db: Optional[str] = None, **_) -> Dict[str, Any]:
    """The run's values as an extraction would store them, nothing written."""
    p = Path(path)
    if ctx is not None:
        ctx.progress(0.1, f"Reading {p.name}")
    props = computed_values(p, Path(db) if db else None)
    if ctx is not None:
        ctx.progress(0.9, "Formatting")
    prov = props.get("extraction_provenance") or {}
    calc = {"calc_id": None, "material_id": None, "calc_type": props.get("calculation_type"), "output_file": str(p)}
    from mace.utils import property_keys
    from mace.properties import registry
    registry.load()
    from mace.codes.crystal import dimensionality
    dim = dimensionality.of_output(p)[0]        # the run's own: a molecule's Fermi energy is its HOMO
    from mace.properties import molecule_box
    boxed = molecule_box.molecule_in_output(p) if any(molecule_box.is_carrier_key(n) for n in props) else None
    rows = []
    for name, v in props.items():
        k = property_keys.key(name)
        if isinstance(v, (dict, list)):
            text, num = json.dumps(v), None
        elif isinstance(v, bool):
            text, num = str(v), float(v)
        elif isinstance(v, (int, float)):
            text, num = str(v), float(v)
        else:
            text, num = str(v), None
        rows.append(_row(name, num, text, k.unit if k else None, k.category if k else None, "computed now (not stored)",
                         None, calc, property_keys.is_blob(name), prov, dimensionality=dim, molecule=boxed))
    derived, _ = _derived_summary(prov, calc["calc_type"])
    from mace.properties import units
    return {"state": "computed", "calc": calc, "rows": rows, "units": units.annotate(rows, {None: props}),
            "derived": derived}


# ------------------------------------------------------------------ Add reference… (reference energies)
#: references that take a stoichiometric coefficient (N*CALC_ID)
WEIGHTED = {"reactants", "products"}
CANDIDATES = 500


def _fits(role: str, run, cand) -> bool:
    """Whether a run is the kind a reference asks for (the picker lists those
    first; "Show all runs" lists the rest)."""
    from mace.properties import reference as R
    c, rc = cand.comp, run.comp
    if role == "elements":
        return bool(c) and len(c) == 1 and (not rc or set(c) <= set(rc))
    if role == "atoms":
        return cand.atoms == 1 and (not rc or set(c or {}) <= set(rc))
    if role == "bulk":
        return cand.dim == 3 and bool(c and rc and R.ratio(rc, c))
    if role == "surface":
        return cand.dim == run.dim and bool(c and rc and set(c) <= set(rc))
    if role == "adsorbate":
        return bool(c and rc and set(c) <= set(rc))
    return True


def _role_text(prop, ref) -> Dict[str, Any]:
    return {"name": ref.name, "many": ref.many, "required": ref.required, "description": ref.description,
            "weighted": ref.name in WEIGHTED}


def references_view(st, path: Path, hint: Optional[str] = None) -> Dict[str, Any]:
    """The picker's data: the run's reference energies and the database's runs."""
    from mace.properties import reference as R
    from mace.properties import registry
    from .dbbuild import command_text, rel_or_abs
    run = run_of(path, st.root)
    if run is None:
        raise ValueError(f"{Path(path).name}: no CRYSTAL output")
    registry.load()
    for db in candidate_dbs(st, run, hint):
        def look(conn):
            calc = _calc_of(conn, run, db)
            if not calc:
                return None
            cid = calc["calc_id"]
            vals = R.light_values(conn, [cid]).get(cid) or {}
            me = R.Part(run.name, vals, calc_id=cid, material_id=calc["material_id"], output_file=run,
                        calc_type=calc["calc_type"])
            r = conn.execute("SELECT property_value_text FROM properties WHERE calc_id = ? AND property_name = ?",
                             (cid, registry.PROVENANCE_KEY)).fetchone()
            try:
                prov = (json.loads(r[0]) if r and r[0] else {}).get("derived") or {}
            except ValueError:
                prov = {}
            saved = registry.saved_choices(conn, cid)
            props = []
            for p in registry.properties_for(calc["calc_type"], interactive=False):
                if not p.references:
                    continue
                e = prov.get(p.name) or {}
                props.append({"name": p.name, "description": p.description, "source": p.source,
                              "status": e.get("status") or "not computed yet", "reason": e.get("reason", ""),
                              "used": e.get("references") or {}, "saved": saved.get(p.name) or {},
                              "roles": [_role_text(p, r) for r in p.references]})
            cands = []
            for c in R.candidates(conn, exclude=[cid], limit=CANDIDATES):
                refuse, warn = R.check(me, c)
                cands.append({"calc_id": c.calc_id, "label": c.label, "calc_type": c.calc_type,
                              "material_id": c.material_id, "formula": R.formula(c.comp), "atoms": c.atoms,
                              "dim": c.dim, "functional": c.settings["functional"],
                              "basis_set": c.settings["basis_set"], "energy_au": c.energy,
                              "check": "refuse" if refuse else "warn" if warn else "ok", "reasons": refuse + warn,
                              "fits": [r["name"] for p in props for r in p["roles"] if _fits(r["name"], me, c)]})
            return calc, me, props, cands
        got = gui_db.read(db, look)
        if got:
            calc, me, props, cands = got
            return {"state": "db", "run": st.rel(run), "db": st.rel(db), "calc": calc,
                    "formula": R.formula(me.comp), "dim": me.dim, "functional": me.settings["functional"],
                    "basis_set": me.settings["basis_set"], "properties": props, "candidates": cands,
                    "command": command_text(extract_argv(rel_or_abs(st.root, run), rel_or_abs(st.root, db)))}
    return {"state": "not-in-db", "run": st.rel(run), "properties": [], "candidates": []}


def reference_argv(prop_name: str, refs: Dict[str, Any], clear: bool, known) -> List[str]:
    """The --reference arguments of a picker's choice: NAME=CALC_ID (N*CALC_ID
    with a coefficient) per run, NAME=auto per reference to forget. Only
    calc_ids the database has (``known``): no paths reach the command line."""
    import re
    from mace.properties import registry
    prop = registry.get(prop_name)
    if prop is None or not prop.references or prop.interactive:
        raise ValueError(f"{prop_name!r} is not a reference energy")
    names = {r.name: r for r in prop.references}
    out: List[str] = []
    if clear:
        for n in names:
            out += ["--reference", f"{n}={registry.AUTO}"]
        return out
    if not isinstance(refs, dict) or not any(refs.values()):
        raise ValueError("Choose at least one run")
    for n, vals in refs.items():
        if n not in names:
            raise ValueError(f"{prop_name} has no reference {n!r}")
        vals = vals if isinstance(vals, list) else [vals]
        if len(vals) > 1 and not names[n].many:
            raise ValueError(f"{n}: one run")
        for v in vals:
            m = re.fullmatch(r"(?:(\d+(?:\.\d+)?)\*)?([^\s=*]+)", str(v).strip())
            if not m or m.group(2) not in known:
                raise ValueError(f"{n}: {v!r} is not a calculation of the database")
            if m.group(1) and n not in WEIGHTED:
                raise ValueError(f"{n}: a coefficient is for the reactants and products of a reaction")
            out += ["--reference", f"{n}={str(v).strip()}"]
    return out


def _save_references(handler, body):
    st = handler.state
    p = st.resolve(str(body.get("path") or ""))
    run = run_of(p, st.root)
    if run is None:
        raise ValueError(f"{p.name}: no CRYSTAL output")
    if not body.get("db"):
        raise ValueError("Choose a database")
    db = st.resolve(str(body["db"]))
    if not _inside(st.root, db):
        from .dbbuild import OUTSIDE
        raise PermissionError(OUTSIDE)
    if not gui_db.is_materials_db(db):
        raise ValueError(f"{db.name} is not a MACE materials database")

    def look(conn):
        calc = _calc_of(conn, run, db)
        known = {r[0] for r in conn.execute("SELECT calc_id FROM calculations")}
        return calc, known
    calc, known = gui_db.read(db, look)
    if not calc:
        raise ValueError(f"{run.name} is not in {db.name}: Extract it first")
    extra = reference_argv(str(body.get("property") or ""), body.get("references") or {}, bool(body.get("clear")),
                           known)
    return _extract(handler, {**body, "path": st.rel(run)}, extra=extra,
                    title=f"{body.get('property')} of {run.name}")


# ------------------------------------------------------------------ the Thermo view and the frame player (an MD run)
def _stored_run(st, run: Path, hint: Optional[str]) -> Tuple[Optional[Path], Optional[str], List[Path]]:
    """(the database that holds ``run``, its calc_id, the databases looked in): the tab's own lookup."""
    dbs = candidate_dbs(st, run, hint)
    for db in dbs:
        if dbwriters.owner(db):
            raise gui_db.DbBusy("building", f"Updating... ({dbwriters.owner(db).lower()} is in progress)")
        calc = gui_db.read(db, lambda conn: _calc_of(conn, run, db))
        if calc:
            return db, calc["calc_id"], dbs
    return None, None, dbs


def thermo_view(st, path: Path, hint: Optional[str] = None) -> Dict[str, Any]:
    """The Thermo view of the run of ``path`` (mace/plotting/thermo.view_model, the model ``mace plotting --thermo``
    draws) with ``state`` (db, not-in-db, no-run), ``run`` and ``db``. Only stored values: a run that is in no
    database has none to draw (as the tab shows another code's run)."""
    from mace.plotting import thermo
    run = run_of(path, st.root)
    if run is None:                                 # the CLI's texts (REVIEW-P1-A finding 19)
        return {"state": "no-run", "run": None, "db": None, "message": thermo.NOT_A_RUN.format(name=path.name)}
    db, calc_id, dbs = _stored_run(st, run, hint)
    if db is None:
        return {"state": "not-in-db", "run": st.rel(run), "db": st.rel(dbs[0]) if dbs else None,
                "message": thermo.NOT_IN_DB.format(name=run.name)}
    return {**thermo.view_model(db, calc_id, root=st.root), "state": "db", "run": st.rel(run), "db": st.rel(db)}


#: the trajectory file the frame player reads, when it is gone (second round item 15: the rest is in materials.db)
NO_TRAJECTORY = "the trajectory file {name} is not here; the thermo values and series come from materials.db"
#: the same, when materials.db stored the frames too (the payload's ``note``)
STORED_TRAJECTORY = ("the trajectory file {name} is not here; the thermo values and series and the frames come "
                     "from materials.db")


def _frames_source(run: Path) -> Optional[str]:
    """Where the code of ``run`` keeps its frames (its capability record's ``trajectory_source``): "output" (every
    geometry step is in the output), "dump" (a dump file beside the output), None (the run's ``<stem>_traj.extxyz``:
    the default code's runs and a code that names neither)."""
    from mace import codes
    code = _code_of(run)
    if code is None:
        return None
    try:
        return codes.get(code).capabilities.trajectory_source
    except (codes.UnknownCode, codes.CodeUnavailable):     # a code that cannot load here keeps its _traj.extxyz
        return None


def _trajectory_of(st, path: Path, run: Path, hint: Optional[str]) -> Path:
    """The run's ``<stem>_traj.extxyz``: ``path`` itself, else its ``files`` row in the run's database, else the one
    beside the run (inside the served folder only). A LAMMPS dump: ``path`` itself when it is one; a LAMMPS run with
    no ``_traj.extxyz`` here that is not a stored MD run (whose trajectory is that file: gone, it says so) plays its
    dump ``<stem>.lammpstrj`` (every frame; an OPT dump too), else ``<stem>_final.lammpstrj`` (one frame)."""
    if path.name.lower().endswith(("_traj.extxyz", ".lammpstrj")):
        return path
    beside = run.with_name(run.stem + "_traj.extxyz")
    db, calc_id, _ = _stored_run(st, run, hint)
    if db is not None:
        def rows_of(conn):
            if not conn.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'files'").fetchone():
                return []
            return conn.execute("SELECT file_path FROM files WHERE calc_id = ? AND file_type = 'property'",
                                (calc_id,)).fetchall()
        for (fp,) in gui_db.read(db, rows_of):
            p = Path(str(fp or ""))
            if p.name.lower().endswith("_traj.extxyz") and _readable(st.root, p):
                return p.resolve()
    if beside.is_file() or _frames_source(run) != "dump":
        return beside
    from mace.codes.lammps import read as lmp_read
    if db is not None and lmp_read.Run(run).kind == "MD":
        return beside
    dumps = [run.with_name(run.stem + t) for t in (".lammpstrj", "_final.lammpstrj")]
    return next((d for d in dumps if _readable(st.root, d)), dumps[0])


#: about this many frames are read when the player asks for its default stride (``every=auto``: every
#: ceil(n / FRAMES_SHOWN)-th frame); the player's Every field changes it (decision 58)
FRAMES_SHOWN = 200
#: and at most about this many atom positions (frames x atoms): auto thins a trajectory of large frames further
#: (Settings › Files, ``files.atomFramesShown``; the Every field changes it)
ATOM_FRAMES_SHOWN = 250_000
#: an Every that would send more atom positions than this is refused before a frame is read (Settings › Files ›
#: Frames sent at once, ``files.maxAtomFrames``)
MAX_ATOM_FRAMES = 2_000_000


class SizeRefused(ValueError):
    """A frames request refused for its size: the route answers 400 with ``refused`` "size"."""


def _refusal(exc) -> ValueError:
    """animexport's refusal as the route's: one out of memory is refused for its size."""
    from .animexport import OutOfMemory
    return (SizeRefused if isinstance(exc, OutOfMemory) else ValueError)(str(exc))


def _setting(key: str, default: int) -> int:
    try:
        from . import settings as gui_settings
        value = gui_settings.load().get(key)
    except Exception:  # boundary: an unreadable settings file keeps the default
        value = None
    return int(value) if value is not None else default


def _dump_index(st, traj: Path):
    """The dump's frame index (lammps.read.dump_index), kept in the GUI's parse cache by the file's real path, one
    entry a file: a second open reads only its kept frames; a dump that grew since is indexed from its last indexed
    frame on (lammps.read.refreshed_index), and the entry replaced."""
    import os
    from mace.codes.lammps import read as lmp_read
    from . import cache as gui_cache
    cache = getattr(st, "parse_cache", None)
    key = (os.path.realpath(traj), gui_cache.PARSER_VERSION, "dumpindex", lmp_read.DUMP_INDEX_VERSION)
    hit = cache.get(key) if cache is not None else None
    fresh = lmp_read.refreshed_index(traj, hit)
    if fresh is not hit and cache is not None:
        cache.put(key, fresh, fresh.nbytes)
    return fresh


def _run_energies(st, traj: Path):
    """The dump's run energies (lammps.read.run_energies: pe by step, timestep, kind), parsed from its log once and
    kept in the GUI's parse cache by the log's real path with the log's and the input's size and mtime: a frame
    asked for later reads no log; a log that grew is parsed once more. None for a dump with no run record (it is read
    alone)."""
    import os
    from mace.codes.lammps import read as lmp_read
    from . import cache as gui_cache
    run = lmp_read.dump_run(traj)
    if not run.path(".mace.json").is_file():
        return None

    def stamp(p):
        try:
            s = os.stat(p)
        except OSError:
            return None
        return s.st_size, s.st_mtime_ns
    log = run.path(".log")
    seal = (stamp(log), stamp(run.path(".lmp")))
    cache = getattr(st, "parse_cache", None)
    key = (os.path.realpath(log), gui_cache.PARSER_VERSION, "runenergies", 1)
    hit = cache.get(key) if cache is not None else None
    if hit is not None and hit[0] == seal:
        return hit[1]
    got = lmp_read.run_energies(run)
    if cache is not None:
        cache.put(key, (seal, got), 48 * len(got[0]) + 256)
    return got


def _atom_frames(n: int, atoms, every: int) -> int:
    """The atom positions the frames ``kept_frames(n, every)`` hold: ``atoms`` is one count for every frame, or each
    frame's count."""
    from mace.core.trajectory import kept_frames
    kept = kept_frames(n, every)
    if isinstance(atoms, int):
        return len(kept) * atoms
    return sum(atoms[k] for k in kept)


def _smallest_every(n: int, atoms, start: int, limit: int) -> int:
    """The smallest Every from ``start`` whose frames hold at most ``limit`` atom positions; never fewer than the
    first and the last frame (Every n - 1)."""
    every = max(1, start)
    while every < max(1, n - 1) and _atom_frames(n, atoms, every) > limit:
        every += 1
    return every


def _frame_count(traj: Path, index=None) -> int:
    """The frames of a trajectory, counted without parsing one: a LAMMPS dump's complete frames (its frame index,
    ``index`` or one pass), a Quantum ESPRESSO output's ``ATOMIC_POSITIONS`` blocks and its input geometry, else an
    extended XYZ file's atom-count lines. The default stride needs only this count."""
    low = traj.name.lower()
    if low.endswith(".lammpstrj"):
        from mace.codes.lammps import read as lmp_read
        return len(index if index is not None else lmp_read.dump_index(traj))
    if low.endswith(".pwo"):
        with open(traj, "rb") as fh:
            n = sum(1 for line in fh if line.lstrip().startswith(b"ATOMIC_POSITIONS"))
        return n + 1
    n = 0
    with open(traj, "rb") as fh:
        while True:
            head = fh.readline()
            if not head:
                return n
            if not head.strip():
                continue
            try:
                atoms = int(head.split()[0])
            except ValueError:
                return n
            for _ in range(atoms + 1):
                if not fh.readline():
                    return n
            n += 1


def _xyz_atoms(traj: Path) -> Optional[int]:
    """The atom count of an extended XYZ file's first frame (its first line), or None."""
    try:
        with open(traj, "rb") as fh:
            for line in fh:
                if line.strip():
                    return int(line.split()[0])
    except (OSError, ValueError):
        return None
    return None


def _ase_frames(traj: Path, every: int):
    """``<stem>_traj.extxyz`` read by ASE with ``::every``, and its last frame when that stride does not hold it
    (``kept_frames``): animexport's document form (its labels, ``index``) and each frame's stored time."""
    import numbers
    import numpy as np
    n = _frame_count(traj)
    if n < 2:
        raise ValueError(f"{traj.name} holds one structure: nothing to animate")
    try:
        import ase.io
    except ImportError:
        raise ValueError("reading MD and NEB trajectories needs ASE (pip install ase)") from None
    try:
        images = ase.io.read(str(traj), index=f"::{every}")
    except Exception as exc:  # boundary: ASE's readers raise anything on a broken file
        raise ValueError(f"{traj.name}: ASE cannot read it as a trajectory ({exc})") from None
    images = images if isinstance(images, list) else [images]
    from mace.core.trajectory import kept_frames
    kept = kept_frames(n, every)
    if len(kept) > len(images):
        try:
            images.append(ase.io.read(str(traj), index=n - 1))
        except Exception as exc:  # boundary: ASE's readers raise anything on a broken file
            raise ValueError(f"{traj.name}: ASE cannot read it as a trajectory ({exc})") from None
    from .animexport import frame_label
    frames, times = [], []
    for j, a in enumerate(images):
        pbc = [bool(x) for x in a.get_pbc()]
        label = frame_label(kept[j], n, 1) if j < len(kept) else frame_label(j, n, every)   # the frame's own number
        try:
            label += f" · E = {a.get_potential_energy():.4f} eV"
        except Exception:  # boundary: a frame without an energy has none to show
            pass
        frames.append({"numbers": [int(z) for z in a.get_atomic_numbers()], "cart": np.asarray(a.get_positions(), float),
                       "cell": a.get_cell().array if any(pbc) else None, "pbc": pbc, "label": label})
        t = a.info.get("time_ps")       # ASE gives a whole number (time 0, 1 ps) as a numpy integer
        ok = isinstance(t, numbers.Real) and not isinstance(t, bool) and type(t).__name__ != "bool_"
        times.append(float(t) if ok else None)
    return {"title": f"{traj.name}: {n} frames", "frames": frames, "index": kept[:len(frames)]}, times


def _located(st, path: Path, hint: Optional[str], calc_id: Optional[str]):
    """Where frames_view reads the frames of ``path`` from: (stored head or None, database, calc_id, the trajectory
    file or None, read by the code's own reader?)."""
    from mace.database import arrays
    head, db, traj, own = None, None, None, False
    if calc_id is not None:
        db = st.resolve(hint or "")
        if not db.is_file() or not gui_db.is_materials_db(db):
            raise ValueError(f"{db.name} is not a MACE materials database")
        head = arrays.stored_trajectory(None, db, calc_id)
        if head is None:
            raise ValueError(f"no frames are stored for {calc_id}")
    else:
        run = run_of(path, st.root)
        if run is None and not path.exists() and path.name.lower().endswith(".lammpstrj"):
            # a LAMMPS dump that is gone: its run is <name>.log (lammps.read's names), whose frames materials.db stored
            stem = path.name[:-len(".lammpstrj")]
            run = run_of(path.with_name((stem[:-len("_final")] if stem.endswith("_final") else stem) + ".log"),
                         st.root)
        if run is None and path.is_file() and path.name.lower().endswith(".lammpstrj"):
            run = path      # a dump without its run record: its own reader reads it alone (its element column)
        if run is None and path.is_file() and path.name.lower().endswith((".extxyz", ".pwo")):
            run = path      # an extended XYZ or a QE output without its run record: its frames are read from it alone
        if run is None:
            raise ValueError(f"{path.name}: no run to play the frames of")
        traj = run if _frames_source(run) == "output" else _trajectory_of(st, path, run, hint)
        own = traj == run or traj.name.lower().endswith(".lammpstrj")    # read by the code's own reader, not ASE's
        if not traj.is_file() or not _inside(st.root, traj):
            db, calc_id, _ = _stored_run(st, run, hint)
            head = arrays.stored_trajectory(None, db, calc_id) if db is not None else None
            if head is None:
                raise ValueError(f"the trajectory file {traj.name} is not here" if own
                                 else NO_TRAJECTORY.format(name=traj.name))
    return head, db, calc_id, traj, own


def frames_view(st, path: Path, hint: Optional[str] = None, every: Any = 1,
                calc_id: Optional[str] = None, shape: Optional[str] = None, at: Any = None,
                step: Any = None) -> Dict[str, Any]:
    """The frames of the run (every ``every``-th, from the first) for the frame player: ``{title, path, every,
    frames: [{numbers, symbols, cart, cell, pbc, label}], time_ps}``, read by animexport's reader (``mace animate``'s):
    a Quantum ESPRESSO run's .pwo steps, a LAMMPS run's dump (``_trajectory_of``) by its own reader, else the run's
    ``<stem>_traj.extxyz``; each frame's time as the file stores it (the dump's: timestep times the input's
    ``timestep``, for MD), None where it has none. ``every=auto``: every ``ceil(n / FRAMES_SHOWN)``-th frame. Each file
    is read once (REVIEW-P1-A finding 21): its own reader with the stride, or ASE's with ``::every``. When the file is
    gone, the frames materials.db stored for the run (animexport.stored_frames_doc; ``source`` "database", ``note``);
    ``calc_id``: those of that calculation of the database ``hint`` (the Database explorer), output here or not.
    ``shape="structure"`` (the viewport's Timeline of a dump, F456-66): also ``structures``, each frame as the payload
    the viewer draws (structures.frame_payloads), ``index``, each frame's index in the file, and ``energy_ev``, each
    frame's energy where the reader gives one (else None); with ``unwrapped`` (the positions are unwrapped, so a
    comparison of two frames measures a move across the cell whole) and, for a LAMMPS dump, ``n`` (its frames) and
    ``steps`` (every frame's TIMESTEP: lammps.read.steps_summary). ``at`` (a LAMMPS dump only): frames read on demand
    instead (_frames_at); ``step``: the frame whose TIMESTEP is nearest."""
    auto = str(every).strip().lower() == "auto"
    if not auto:
        try:
            every = int(every)
        except (TypeError, ValueError):
            raise ValueError(f"every={every!r}: give a whole number of at least 1") from None
        if every < 1:
            raise ValueError(f"every={every}: give a whole number of at least 1")
    head, db, calc_id, traj, own = _located(st, path, hint, calc_id)
    index = None
    if head is None and traj.name.lower().endswith(".lammpstrj"):
        index = _dump_index(st, traj)               # one pass, kept for the next open of the same file
    if at is not None or step is not None:
        if index is None:
            raise ValueError(ON_DEMAND_DUMPS)
        return _frames_at(st, traj, index, at, step, shape)
    n, atoms = _sizes(traj, head, index, auto)
    keys: List[str] = []
    if auto:
        import math
        every = max(1, math.ceil(n / FRAMES_SHOWN))
        if atoms is not None:
            every = _smallest_every(n, atoms, every, _setting("files.atomFramesShown", ATOM_FRAMES_SHOWN))
    elif atoms is not None:
        _check_size(n, atoms, every)
    try:
        if head is not None:
            from .animexport import AnimError, stored_frames_doc
            try:
                doc = stored_frames_doc(None, every, db, calc_id)
            except AnimError as exc:
                raise _refusal(exc) from None
            times = doc.get("time_ps") or [None] * len(doc["frames"])
        elif own:
            from .animexport import AnimError, dump_doc, frames_from_path
            try:
                if index is not None:
                    doc = dump_doc(traj, every, index, energies=_run_energies(st, traj), ids=keys)
                else:
                    doc = frames_from_path(traj, every=every, source="auto", index=index)
            except AnimError as exc:
                raise _refusal(exc) from None
            times = doc.get("time_ps") or [None] * len(doc["frames"])
        else:
            doc, times = _ase_frames(traj, every)
    except MemoryError:
        from mace.core.trajectory import out_of_memory
        raise SizeRefused(out_of_memory(traj if traj is not None else head.attrs.get("file") or "")) from None
    frames = _player_frames(doc)
    shown = traj
    if head is not None and traj is not None and head.attrs.get("file"):
        # the file the frames were read from at extraction (the dump, the .pwo): `mace animate` on it draws them
        shown = traj.with_name(head.attrs["file"])
    step = list(doc.get("step") or [])
    got = {"title": doc["title"], "path": st.rel(shown) if shown is not None else None, "every": every,
           "frames": frames, "time_ps": times if len(times) == len(frames) else [None] * len(frames),
           "step": step if len(step) == len(frames) else [None] * len(frames)}
    if shape == "structure":
        from mace.core.trajectory import kept_frames
        from . import structures
        name = str(shown) if shown is not None else ""
        dump = name.lower().endswith(".lammpstrj")
        got["structures"] = structures.frame_payloads(
            doc["frames"], {"kind": "trj" if dump else "trajectory", "path": name},
            structures.frame_symmetry_max() if dump else None)
        got["index"] = list(doc.get("index") or (kept_frames(n, every)[:len(frames)] if n is not None
                                                 else [j * every for j in range(len(frames))]))
        got["energy_ev"] = list(doc.get("energy_ev") or [None] * len(frames))
        got["unwrapped"] = _unwrapped(st, traj, head, index)
        if index is not None:
            from mace.codes.lammps import read as lmp_read
            got.update(n=len(index), steps=lmp_read.steps_summary(index.steps))
            _atom_ids(got["structures"], keys, index)
    if head is not None:
        got.update(source="database", note=STORED_TRAJECTORY.format(name=traj.name if traj is not None
                                                                     else head.attrs.get("file")))
    return got


def _player_frames(doc) -> List[Dict[str, Any]]:
    """animexport's document frames as the reply sends them (numbers, symbols, cart, cell, pbc, label)."""
    from mace.utils.formula import ELEMENTS
    sym = [""] + list(ELEMENTS)
    return [{"numbers": f["numbers"], "symbols": [sym[z] if 0 < z < len(sym) else "X" for z in f["numbers"]],
             "cart": f["cart"].tolist(), "cell": f["cell"].tolist() if f["cell"] is not None else None,
             "pbc": f["pbc"], "label": f["label"]} for f in doc["frames"]]


def _sizes(traj: Optional[Path], head, index, auto: bool = True):
    """(frames, atoms) of a trajectory before a frame is read: a dump's from its index (each frame's count), the
    stored frames' from their head, an extended XYZ file's from its first frame; atoms None for a Quantum ESPRESSO
    output (a relaxation's steps keep today's stride) or when unknown."""
    if head is not None:
        return int(head.attrs["frames"]), len(head.values)
    if index is not None:
        counts = index.natoms
        same = len(counts) and min(counts) == max(counts)
        return len(index), (int(counts[0]) if same else list(counts))
    low = traj.name.lower()
    if low.endswith(".pwo") or not low.endswith((".xyz", ".extxyz")):
        return (_frame_count(traj) if auto else None), None
    return _frame_count(traj), _xyz_atoms(traj)


def _check_size(n: int, atoms, every: int) -> None:
    """``SizeRefused`` when Every ``every`` would send more atom positions than Settings › Files › Frames sent at
    once allows, naming the smallest Every that fits."""
    from mace.core.trajectory import kept_frames
    limit = _setting("files.maxAtomFrames", MAX_ATOM_FRAMES)
    product = _atom_frames(n, atoms, every)
    if product <= limit:
        return
    frames = len(kept_frames(n, every))
    smallest = _smallest_every(n, atoms, every + 1, limit)
    raise SizeRefused(f"Every {every} would send {frames:,} frames of {round(product / max(1, frames)):,} atoms "
                      f"({product:,} atom positions), more than the {limit:,} set in Settings › Files › Frames sent at "
                      f"once. Every {smallest} or more fits.")


# ------------------------------------------------------------------ frames on demand and the comparison of two frames
#: a frame or a range asked of a trajectory that is not a LAMMPS dump (its frames are the kept ones only)
ON_DEMAND_DUMPS = "frames on demand are for LAMMPS dumps"
#: a frame or a timestep outside the trajectory (the Go to field's sentences; frames counted from 1 as shown)
NO_FRAME = "No frame {k:,}: this trajectory has frames 1 to {n:,}."
NO_TIMESTEP = "No timestep {s}: this dump has timesteps {first} to {last}."
#: why two frames have no comparison, or what limits it
NOT_UNWRAPPED_DUMP = ("This dump has no image flags: each atom is compared at its nearest image, at most half the "
                      "cell away, so a larger move cannot be told from a smaller one. A dump with ix iy iz, or with "
                      "unwrapped coordinates (xu yu zu), removes this limit.")
NOT_UNWRAPPED = ("This trajectory may hold wrapped positions: each atom is compared at its nearest image, at most "
                 "half the cell away, so a larger move cannot be told from a smaller one.")
NO_IDS = ("This dump has no id column, so an atom cannot be found again in another frame: a dump with an id "
          "column (and dump_modify sort id) can be compared.")
OTHER_COUNT = "Frame {k:,} has {n:,} atoms and the reference {m:,}: the comparison needs the same atoms."
OTHER_ATOMS = "Frame {k:,} holds other atoms than the reference (frame {r:,}): the comparison needs the same atoms."
#: what a trajectory's displacement is (the legend says it): the move in fractions of the cell, in the shown frame's
#: cell (a cell that changed, NPT, carries no atom; for a fixed cell it is the move in Å)
DISPLACEMENT_DEFINITION = "current cell"


def _whole(value, name: str, least: int = 0) -> int:
    try:
        got = int(str(value).strip())
    except (TypeError, ValueError):
        raise ValueError(f"{name}={value!r}: give a whole number of at least {least}") from None
    if got < least:
        raise ValueError(f"{name}={got}: give a whole number of at least {least}")
    return got


def _at_frames(at, n: int) -> List[int]:
    """The frames ``at`` names (from 0): one frame ``k``, or ``start:stop:every``, the frames from ``start`` below
    ``stop`` every ``every``-th and frame ``stop - 1`` (core.trajectory.kept_frames, as Every keeps the last)."""
    from mace.core.trajectory import kept_frames
    parts = str(at).split(":")
    if len(parts) == 1:
        k = _whole(parts[0], "at")
        if k >= n:
            raise ValueError(NO_FRAME.format(k=k + 1, n=n))
        return [k]
    if len(parts) != 3:
        raise ValueError(f"at={at!r}: give a frame, or start:stop:every")
    start, stop, every = _whole(parts[0], "start"), _whole(parts[1], "stop", 1), _whole(parts[2], "every", 1)
    if stop > n:
        raise ValueError(NO_FRAME.format(k=stop, n=n))
    if stop <= start:
        raise ValueError(f"at={at!r}: stop must be after start")
    return [start + j for j in kept_frames(stop - start, every)]


def _check_range(index, ks: List[int], every: int) -> None:
    """``SizeRefused`` (TRJ-T2's sentence) when the frames ``ks`` of a range hold more atom positions than Settings ›
    Files › Frames sent at once allows."""
    limit = _setting("files.maxAtomFrames", MAX_ATOM_FRAMES)
    product = sum(int(index.natoms[k]) for k in ks)
    if product <= limit:
        return
    sub = [int(index.natoms[k]) for k in range(ks[0], ks[-1] + 1)]
    smallest = _smallest_every(len(sub), sub, every + 1, limit)
    raise SizeRefused(f"Every {every} would send {len(ks):,} frames of {round(product / max(1, len(ks))):,} atoms "
                      f"({product:,} atom positions), more than the {limit:,} set in Settings › Files › Frames sent at "
                      f"once. Every {smallest} or more fits.")


def _unwrapped(st, traj: Optional[Path], head, index) -> bool:
    """The frames' positions are unwrapped (a comparison may take them as read): a LAMMPS dump by its ATOMS line
    (lammps.read.dump_unwrapped); the stored frames of a dump, and the ``_traj.extxyz`` of a run whose code keeps its
    frames in a dump (_frames_source), which its reader wrote from the dump's image flags (every dump MACE writes has
    them); anything else is not known, so not."""
    from mace.codes.lammps import read as lmp_read
    if index is not None:
        return lmp_read.dump_unwrapped(index.head)
    if head is not None:
        return str(head.attrs.get("file") or "").lower().endswith(".lammpstrj")
    if traj is not None and traj.name.lower().endswith("_traj.extxyz"):
        log = traj.with_name(traj.name[:-len("_traj.extxyz")] + ".log")
        return log.is_file() and _frames_source(log) == "dump"     # written from the dump by its reader
    return False


def _frames_at(st, traj: Path, index, at, step, shape: Optional[str]) -> Dict[str, Any]:
    """Frames of a LAMMPS dump read on demand through its frame index: ``at`` one frame ``k`` or ``start:stop:every``
    (_at_frames); ``step``: the frame whose TIMESTEP is nearest (lammps.read.nearest_frame). The run's energies come
    from the parse cache (_run_energies: its log is not read again for each request). The reply: ``n``, each frame's
    ``index``, ``step``, ``time_ps``, ``energy_ev`` and ``label``, ``unwrapped``, and with ``shape="structure"`` each
    frame's payload without its symmetry (``structures.FRAME_SYMMETRY_NOTE``, the rule of the frames between the first
    and the last; Compute Now finds it), else the player's ``frames``."""
    from mace.codes.lammps import read as lmp_read
    n = len(index)
    every = 1
    if step is not None:
        try:
            s = int(str(step).strip())
        except (TypeError, ValueError):
            raise ValueError(f"step={step!r}: give a whole number") from None
        k = lmp_read.nearest_frame(index.steps, s)
        if k is None:
            raise ValueError(NO_TIMESTEP.format(s=s, first=min(index.steps) if n else 0,
                                                last=max(index.steps) if n else 0))
        ks = [k]
    else:
        ks = _at_frames(at, n)
        if len(ks) > 1:
            every = max(1, ks[1] - ks[0])
            _check_range(index, ks, every)
    from .animexport import AnimError, dump_doc
    built: List[Any] = []
    keys: List[str] = []
    try:
        doc = dump_doc(traj, every, index, at=ks, energies=_run_energies(st, traj), structures=built, ids=keys)
    except AnimError as exc:
        raise _refusal(exc) from None
    except MemoryError:
        from mace.core.trajectory import out_of_memory
        raise SizeRefused(out_of_memory(traj)) from None
    count = len(doc["frames"])
    got = {"title": doc["title"], "path": st.rel(traj), "n": n, "index": doc["index"], "step": doc["step"],
           "time_ps": list(doc.get("time_ps") or [None] * count), "energy_ev": doc["energy_ev"],
           "label": [f["label"] for f in doc["frames"]], "unwrapped": lmp_read.dump_unwrapped(index.head)}
    if shape == "structure":
        got["structures"] = _payloads_on_demand(doc["frames"], str(traj), built)
        _atom_ids(got["structures"], keys, index)
    else:
        got["frames"] = _player_frames(doc)
    return got


def _atom_ids(payloads, keys, index) -> None:
    """Each payload of a dump's frames gains ``atom_ids``: the key of the frame's atom ids (lammps.read.atom_ids_key),
    or False when the dump has no id column (the page then compares no two frames: NO_IDS)."""
    from mace.codes.lammps import read as lmp_read
    if len(keys) != len(payloads):
        return
    has = lmp_read.dump_has_ids(index.head)
    for p, k in zip(payloads, keys):
        p["atom_ids"] = k if has else False


def _payloads_on_demand(frames, name: str, built=None) -> List[Dict[str, Any]]:
    """structures.frame_payloads' payloads of frames read on demand, none with its symmetry computed: a frame of more
    atoms than ``files.frameSymmetryAtoms`` says so (structures.frame_symmetry), any other carries the rule of the
    frames between the first and the last (``FRAME_SYMMETRY_NOTE``). ``built``: the frames' ``Structure``s as the
    reader built them (animexport.dump_doc's ``structures``: the same numbers, positions and cell), not built
    again."""
    import numpy as np
    from mace.core.structure import Structure
    from . import structures
    limit = structures.frame_symmetry_max()
    out = []
    for k, f in enumerate(frames):
        pbc = tuple(bool(p) for p in f["pbc"])
        rows = list(f["cell"]) if f["cell"] is not None else [None, None, None]
        s = built[k] if built is not None and k < len(built) else \
            Structure.from_cell([int(z) for z in f["numbers"]], np.asarray(f["cart"], float).tolist(),
                                [list(r) if p else None for r, p in zip(rows, pbc)], pbc=pbc)
        sym = structures.frame_symmetry(len(f["numbers"]), limit) or \
            {"available": False, "note": structures.FRAME_SYMMETRY_NOTE}
        out.append(structures.code_payload(s, {"kind": "trj", "path": name}, None, sym))
    return out


def _compare_cell(lattice, pbc) -> List[List[float]]:
    """A frame's cell for structures.compare: its periodic rows as they are, each other row a unit vector at right
    angles to them (the same in both frames: along it the comparison is in Å)."""
    import numpy as np
    rows = [np.asarray(r, float) if p and r is not None else None for r, p in zip(lattice, pbc)]
    have = [r for r in rows if r is not None]
    if not have:                    # a molecule: compared with its rigid motion taken out, no cell used
        rows = list(np.eye(3))
    elif len(have) == 2:
        n = np.cross(have[0], have[1])
        rows = [r if r is not None else n / np.linalg.norm(n) for r in rows]
    elif len(have) == 1:
        a = have[0] / np.linalg.norm(have[0])
        t = np.eye(3)[int(np.argmin(np.abs(a)))]
        b = np.cross(a, t)
        b /= np.linalg.norm(b)
        c = np.cross(a, b)
        spare = iter((b, c))
        rows = [r if r is not None else next(spare) for r in rows]
    return [list(map(float, r)) for r in rows]


def _two_frames(st, traj: Optional[Path], head, db, calc_id, index, i: int, j: int):
    """(frames i and j as structures.compare's input {cell, cart, numbers, pbc}, their atom counts, a sentence
    when they cannot be compared or None) of a dump (by its frame index; atoms by their id), a stored trajectory
    (arrays.stored_frames) or an ``_traj.extxyz`` (ASE's ``index=``)."""
    import numpy as np
    if index is not None:
        from mace.codes.lammps import read as lmp_read
        n = len(index)
        for k in (i, j):
            if not 0 <= k < n:
                raise ValueError(NO_FRAME.format(k=k + 1, n=n))
        if index.natoms[i] != index.natoms[j]:
            return None, OTHER_COUNT.format(k=j + 1, n=int(index.natoms[j]), m=int(index.natoms[i]))
        if not lmp_read.dump_has_ids(index.head):
            return None, NO_IDS
        recs, structs = lmp_read.dump_frames_of(traj, index=index, at=[i, j], energies=_run_energies(st, traj))
        if sorted(recs[0]["atoms"]) != sorted(recs[1]["atoms"]):
            return None, OTHER_ATOMS.format(k=j + 1, r=i + 1)
        pair = [{"cell": _compare_cell(s.lattice, s.pbc), "cart": [list(p) for p in s.positions],
                 "numbers": list(s.numbers), "pbc": list(s.pbc)} for s in structs]
    elif head is not None:
        from mace.database import arrays
        n = int(head.attrs["frames"])
        for k in (i, j):
            if not 0 <= k < n:
                raise ValueError(NO_FRAME.format(k=k + 1, n=n))
        numbers, pbc = [int(z) for z in head.values], [bool(x) for x in head.attrs["pbc"]]
        pair = []
        for k in (i, j):
            f = next(iter(arrays.stored_frames(None, db, start=k, stop=k + 1, calc_id=calc_id)))
            rows = [None if any(np.isnan(x) for x in r) else list(r) for r in np.asarray(f["cell"], float).tolist()]
            pair.append({"cell": _compare_cell(rows, pbc), "cart": np.asarray(f["positions"], float).tolist(),
                         "numbers": numbers, "pbc": pbc})
    else:
        try:
            import ase.io
        except ImportError:
            raise ValueError("reading MD and NEB trajectories needs ASE (pip install ase)") from None
        n = _frame_count(traj)
        for k in (i, j):
            if not 0 <= k < n:
                raise ValueError(NO_FRAME.format(k=k + 1, n=n))
        pair = []
        for k in (i, j):
            try:
                a = ase.io.read(str(traj), index=k)
            except Exception as exc:  # boundary: ASE's readers raise anything on a broken file
                raise ValueError(f"{traj.name}: ASE cannot read it as a trajectory ({exc})") from None
            pbc = [bool(x) for x in a.get_pbc()]
            pair.append({"cell": _compare_cell(a.get_cell().array.tolist(), pbc), "cart": a.get_positions().tolist(),
                         "numbers": [int(z) for z in a.get_atomic_numbers()], "pbc": pbc})
    if len(pair[0]["numbers"]) != len(pair[1]["numbers"]):
        return None, OTHER_COUNT.format(k=j + 1, n=len(pair[1]["numbers"]), m=len(pair[0]["numbers"]))
    if list(pair[0]["numbers"]) != list(pair[1]["numbers"]):
        return None, OTHER_ATOMS.format(k=j + 1, r=i + 1)
    return pair, None


def frames_compare_view(st, path: Path, hint: Optional[str] = None, i: Any = 0, j: Any = 0,
                        calc_id: Optional[str] = None, sym: bool = False) -> Dict[str, Any]:
    """The comparison of frame ``j`` of a trajectory with its reference frame ``i`` (the frames of frames_view's
    file, counted from 0): structures.compare's cell rows, bond rows, ``cell_changed`` and its maximum and rms
    displacement, without the per-atom arrays (the page has both frames' positions). One definition: each atom's move
    in fractions of the cell, carried in the shown frame's cell (``definition``); positions taken as read when they are
    unwrapped (``images`` "as_read"), else at the nearest image with ``note`` saying the limit; each bonded pair of the
    reference measured at its minimum image in the shown frame. ``comparable`` false with ``note`` (no number) when
    the two frames do not hold the same atoms, or a dump has no id column. ``sym``: also ``symmetry_change`` while a
    frame holds at most ``files.frameSymmetryAtoms`` atoms, else ``symmetry_note``."""
    i, j = _whole(i, "i"), _whole(j, "j")
    head, db, calc_id, traj, _own = _located(st, path, hint, calc_id)
    index = _dump_index(st, traj) if head is None and traj.name.lower().endswith(".lammpstrj") else None
    if head is None and index is None and not traj.name.lower().endswith((".xyz", ".extxyz")):
        raise ValueError(f"{traj.name}: two frames are compared for a trajectory (a LAMMPS dump, an extended XYZ "
                         f"file or a run's frames in its database)")
    unwrapped = _unwrapped(st, traj, head, index)
    got = {"i": i, "j": j, "unwrapped": unwrapped, "definition": DISPLACEMENT_DEFINITION}
    pair, why = _two_frames(st, traj, head, db, calc_id, index, i, j)
    if pair is None:
        return {**got, "comparable": False, "note": why}
    from . import structures
    cmp = structures.compare(pair[0], pair[1], images="as_read" if unwrapped else "nearest", bonds="nearest")
    got.update(comparable=True, images="as_read" if unwrapped else "nearest",
               note=None if unwrapped else (NOT_UNWRAPPED_DUMP if index is not None else NOT_UNWRAPPED),
               max_displacement=cmp["max_displacement"], rms_displacement=cmp["rms_displacement"],
               cell=cmp["cell"], cell_changed=bool(cmp.get("cell_changed")), bonds=cmp["bonds"],
               aligned=cmp.get("aligned"))
    if sym:
        import numpy as np
        atoms = len(pair[0]["numbers"])
        limit = structures.frame_symmetry_max()
        if atoms > limit:
            got["symmetry_note"] = structures.frame_symmetry(atoms, limit)["note"]
        else:
            got["symmetry_change"] = structures.symmetry_change(
                *({**p, "frac": np.linalg.solve(np.asarray(p["cell"]).T, np.asarray(p["cart"]).T).T.tolist()}
                  for p in pair))
    return got


# ------------------------------------------------------------------ routes
def _value(st, query) -> Dict[str, Any]:
    db = st.resolve(_q(query, "db", ""))
    if not db.is_file() or not gui_db.is_materials_db(db):
        raise ValueError(f"{db.name} is not a MACE materials database")
    calc_id, name = _q(query, "calc"), _q(query, "name", "")
    from mace.properties import registry

    def get(conn):
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
        for t in ("properties", "property_blobs"):
            if t not in tables:
                continue
            num = "property_value" if t == "properties" else "NULL"
            r = conn.execute(f"SELECT {num}, property_value_text FROM {t} WHERE calc_id = ? AND property_name = ?",
                             (calc_id, name)).fetchone()
            if r:
                return registry.decode(r[0], r[1], name)
        raise FileNotFoundError(f"{name} is not stored for {calc_id}")
    return {"name": name, "calc_id": calc_id, "value": gui_db.read(db, get)}


def get(handler, route: str, query):
    st = handler.state
    if route == "properties/run":
        scope = "material" if _q(query, "scope") == "material" else "run"
        if _q(query, "calc"):              # by calculation (the Database explorer): the output here or not
            return handler._json(run_view(st, None, _q(query, "db") or None, scope, calc_id=_q(query, "calc")))
        p = st.resolve(_q(query, "path", ""))
        return handler._json(run_view(st, p, _q(query, "db") or None, scope))
    if route == "properties/value":
        return handler._json(_value(st, query))
    if route == "properties/references":
        p = st.resolve(_q(query, "path", ""))
        return handler._json(references_view(st, p, _q(query, "db") or None))
    if route == "properties/thermo":
        p = st.resolve(_q(query, "path", ""))
        return handler._json(thermo_view(st, p, _q(query, "db") or None))
    if route == "properties/frames":
        # a LAMMPS dump may be gone: frames_view plays the frames materials.db stored for its run (F456-66)
        rel = _q(query, "path", "")
        p = st.resolve(rel, must_exist=not str(rel).lower().endswith(".lammpstrj"))
        try:
            got = frames_view(st, p, _q(query, "db") or None, _q(query, "every", "1"),
                              calc_id=_q(query, "calc") or None, shape=_q(query, "shape") or None,
                              at=_q(query, "at"), step=_q(query, "step"))
        except SizeRefused as exc:      # too large: the page keeps what it shows and says why (no other route tried)
            return handler._json({"error": str(exc), "refused": "size"}, 400)
        return handler._json(got)
    if route == "properties/frames/compare":
        rel = _q(query, "path", "")
        p = st.resolve(rel, must_exist=not str(rel).lower().endswith(".lammpstrj"))
        return handler._json(frames_compare_view(st, p, _q(query, "db") or None, _q(query, "i", "0"),
                                                 _q(query, "j", "0"), calc_id=_q(query, "calc") or None,
                                                 sym=_q(query, "sym") == "1"))
    if route == "properties/compute":
        p = st.resolve(_q(query, "path", ""))
        run = run_of(p, st.root)
        if run is None:
            raise ValueError(f"{p.name}: no CRYSTAL output to read")
        from . import cache as gui_cache
        # the reference energies look their reference runs up in the run's database (read only)
        dbs = candidate_dbs(st, run, _q(query, "db") or None)
        ref_db = dbs[0] if dbs else None
        stamp = ref_db.stat().st_mtime_ns if ref_db else 0
        key = gui_cache.file_key(run, ("propcompute", 2, str(ref_db or ""), stamp))
        hit = st.parse_cache.get(key)

        def finish(res):
            st.parse_cache.put(key, res, 2048)
            # the job reads the run by its absolute path: the page gets it relative to the served folder
            calc = {**(res.get("calc") or {}), "output_file": st.rel(run)}
            return {**res, "calc": calc, "run": st.rel(run), "path": st.rel(p)}
        if hit is not None:
            return handler._json(finish(hit))
        t = st.tasks.submit("properties", f"Properties of {run.name}", "properties.compute",
                            {"path": str(run), "db": str(ref_db) if ref_db else None},
                            client=handler.headers.get("X-Mace-Client"), finish=finish,
                            supersede=("properties", st.rel(run)))
        return gui_tasks.answer(handler, st.tasks, t, gui_tasks.clamp_wait(_q(query, "wait", 0.05)))
    return handler._error(404, f"unknown API route {route}")


def _extract(handler, body, extra: Optional[List[str]] = None, title: Optional[str] = None):
    from .dbbuild import OUTSIDE, material_notes, rel_or_abs
    from .mechanics_routes import _gen
    from .server import cli_task
    st = handler.state
    p = st.resolve(str(body.get("path") or ""))
    run = run_of(p, st.root)
    if run is None:
        raise ValueError(f"{p.name}: no CRYSTAL output to extract")
    if not body.get("db"):
        raise ValueError("Choose a database (Create Database… makes one)")
    db = st.resolve(str(body["db"]))
    if not _inside(st.root, db):
        raise PermissionError(OUTSIDE)
    if not gui_db.is_materials_db(db):
        raise ValueError(f"{db.name} is not a MACE materials database")
    st.check_write(db, allow=("database",))
    _gen(handler, body)
    argv = extract_argv(rel_or_abs(st.root, run), rel_or_abs(st.root, db)) + list(extra or [])
    if st.test_hooks:
        st.test_log.append({"properties_extract_argv": argv})
    token = dbwriters.acquire(db, OWNER)
    try:
        def job(ctx):
            ctx.progress(0.1, f"Extracting {run.name}")
            try:
                r = clirun.run(clirun.mace_argv("--no-banner", *argv), st.root, ctx, timeout=1800,
                               env=clirun.folder_env(st.root))
            finally:
                # given back before the task is done: the tab's next read must not find the database busy
                # (release_when_done below covers a task canceled before it ran)
                dbwriters.release(db, token)
            log = r.log.replace(str(st.root) + os.sep, "")
            if r.returncode != 0:
                raise RuntimeError("The extraction failed: " + ((r.stderr or log).strip().splitlines() or ["no output"])[-1][-500:])
            return {"code": r.returncode, "log": log[-8000:], "command": "mace " + " ".join(argv), "db": st.rel(db),
                    "run": st.rel(run), "notes": material_notes(st.root, r.log)}
        t = cli_task(st, "propextract", title or f"Extract {run.name} into {db.name}", job,
                     client=handler.headers.get("X-Mace-Client"), supersede=("propextract", st.rel(run)))
    except BaseException:
        dbwriters.release(db, token)
        raise
    import threading

    def release_when_done():
        t.done.wait()
        dbwriters.release(db, token)
    threading.Thread(target=release_when_done, name=f"mace-propextract-{t.id}", daemon=True).start()
    return gui_tasks.answer(handler, st.tasks, t, gui_tasks.clamp_wait(body.get("wait", 0.3)))


def post(handler, route: str, body):
    if route == "properties/extract":
        return _extract(handler, body)
    if route == "properties/references":
        return _save_references(handler, body)
    return handler._error(404, f"unknown API route {route}")


def handle(handler, method: str, route: str, payload):
    from .submit import SubmitConflict
    try:
        if method == "GET" and route in GET_ROUTES:
            return get(handler, route, payload)
        if method == "POST" and route in POST_ROUTES:
            return post(handler, route, payload or {})
        return handler._error(404, f"unknown API route {route}")
    except gui_db.DbBusy as exc:
        return handler._json({"error": str(exc), "busy": True, "reason": exc.args[0] if exc.args else "busy"}, 503)
    except SubmitConflict as exc:
        return handler._json({"error": str(exc), "conflict": True}, 409)
    except dbwriters.WriterBusy as exc:
        return handler._json({"error": str(exc), "busy": True}, 409)
    except PermissionError as exc:
        return handler._error(403, str(exc))
    except FileNotFoundError as exc:
        return handler._error(404, str(exc))
    except ValueError as exc:
        return handler._error(400, str(exc))


# ------------------------------------------------------------------ interactive saves (the tau dialog)
def save_interactive(st, run: Path, prop_name: str, values: Dict[str, Any], who: str) -> Dict[str, Any]:
    """Store an interactive property's values with ``run`` in its database
    (candidate_dbs: the first that exists). The run's calculation when the
    database tracks it; else untracked, under the material id its file name
    gives. Raises ValueError when there is no database."""
    from mace.properties import registry
    from mace.utils import db_build
    dbs = candidate_dbs(st, run, None)
    if not dbs:
        raise ValueError(f"No materials.db for {run.name}: Create or Update Database from its folder first")
    db = dbs[0]
    st.check_write(db, allow=("database",))

    def look(conn):
        return _calc_of(conn, run, db)
    calc = gui_db.read(db, look)
    material_id = calc["material_id"] if calc else gui_db.read(
        db, lambda conn: db_build.untracked_material_id(conn, run, Path(db).parent))
    calc_id = calc["calc_id"] if calc else None
    with dbwriters.holding(db, who):
        stored = registry.store_interactive(db, prop_name, values, material_id=material_id, calc_id=calc_id)
    return {"db": st.rel(db), "run": st.rel(run), "calc_id": calc_id, "material_id": material_id, "keys": stored}
