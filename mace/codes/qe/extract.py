"""The Quantum ESPRESSO store path (contracts/QE.md Q11, Q17, QC13): a pw.x run into materials.db.

``store`` writes the Q11 keys of a run as property rows (one per key with a value; ``extractor_script``
"qe_property_extractor.py"), fills the six run columns of the run's calculations row (``code`` 'qe', the code
version, the method, the geometry source, the flags) and writes ``<name>.final.cif`` and ``<name>.final.extxyz``
beside the run. The values are ``read.extract``'s (the one QE reader); keys, units and categories are
``mace.utils.property_keys``'s, the registry every reader and the GUI's Properties tab use.

A run is stored for the material its run record names: the record the caller gives, else the run's MACE sidecar
``<name>.mace.json`` (written by ``write.py`` for a MACE input, or for a hand-written one at submission). A
``.pwo`` with neither is refused: the queue callback writes its sidecar first. The calculations row is the
caller's to create; ``store`` only fills it.

Standard library at import; the reader, the registry and ASE are imported inside the functions.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

EXTRACTOR_SCRIPT = "qe_property_extractor.py"       # contracts/QE.md Q17 (backend.extractor_script())
SIDECAR_SCHEMA = 1                                  # write.py: {"schema": 1, "run": ..., "material_id": ..., ...}
RUN_COLUMNS = ("code", "code_version", "method_json", "method_fingerprint", "geometry_source_calc_id",
               "flags_json")                        # materials.CALC_COLUMNS_117, RunRecord.to_columns()
CODE = "qe"


class StoreRefused(Exception):
    """A run ``store`` does not write; ``reason`` is the sentence to show. Nothing was written."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


def extractor_script() -> str:
    """The ``extractor_script`` of every QE property row."""
    return EXTRACTOR_SCRIPT


def find_sibling(out: Path, kind: str) -> Optional[Path]:
    """None for every kind: a QE run has no properties siblings in 1.1.7 (FREQ, BAND and DOSS are not supported
    for QE yet, contracts/QE.md X15)."""
    return None


def sidecar_path(out: Path) -> Path:
    """``<name>.mace.json`` beside ``<name>.pwo``."""
    return Path(out).with_suffix(".mace.json")


def read_sidecar(out: Path) -> Optional[Dict[str, Any]]:
    """The run's MACE sidecar as a dict, or None when there is none or it is not JSON."""
    try:
        data = json.loads(sidecar_path(out).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def record_from_sidecar(data: Mapping[str, Any], calc_type: str, out: Path):
    """The ``RunRecord`` of a sidecar (write.py's schema: ``run`` holds the six columns and the settings_json
    additions, ``material_id`` the material); ``StoreRefused`` when it is not one."""
    from mace.core.run import RunRecord
    name = sidecar_path(out).name
    run = data.get("run")
    if data.get("schema") != SIDECAR_SCHEMA or not isinstance(run, dict):
        raise StoreRefused("%s is not a MACE sidecar of schema %d" % (name, SIDECAR_SCHEMA))
    row = {k: run.get(k) for k in RUN_COLUMNS}
    row.update(calc_type=calc_type, material_id=data.get("material_id"),
               settings_json={k: v for k, v in run.items() if k not in RUN_COLUMNS})
    try:
        return RunRecord.from_row(row)
    except (ValueError, TypeError, KeyError) as exc:
        raise StoreRefused("%s cannot be read: %s" % (name, exc)) from None


def run_columns(record, facts, periodicity: Optional[int]) -> Dict[str, Optional[str]]:
    """The six columns of a QE row (contracts/QE.md Q17 "A QE row"): the record's method and geometry source,
    the version the output prints, and the flags: the record's, ``basis_drift`` (an OPT_BASIS_DRIFT run) and
    ``hand_written`` (a sidecar of a hand-written input, ``qe.foreign_input``). A 0D run is flagged no more than any
    other ("we should support whatever QE actually supports", Marcus Djokic, 2026-11-14); rows already stored keep
    theirs."""
    from mace.core.identity import canonical_json
    columns = dict(record.to_columns())
    columns["code"] = CODE
    version = (facts.raw or {}).get("version")
    if version:
        columns["code_version"] = version
    flags = json.loads(columns["flags_json"] or "{}")
    if facts.error_class == "OPT_BASIS_DRIFT":
        flags["basis_drift"] = True
    qe = record.settings.get("qe")
    if isinstance(qe, Mapping) and qe.get("foreign_input") is True:
        flags["hand_written"] = True
    edit = record.settings.get("input_edit")
    if isinstance(edit, Mapping) and edit.get("state") == "hand_edited":
        flags["hand_edited"] = True                 # changed after MACE wrote it (foreign.input_state, D6)
    columns["flags_json"] = canonical_json(flags)
    return columns


def write_final_files(out: Path, structure) -> Tuple[List[str], List[str]]:
    """``<name>.final.extxyz`` and ``<name>.final.cif`` of the final structure, beside ``out``, through ASE
    (([written paths], [notes])). A non-periodic axis gets the run's own cell vector from its input (the box);
    without ASE, a structure or that box, the file is skipped and a note says why."""
    out = Path(out)
    cif, xyz = out.with_suffix(".final.cif"), out.with_suffix(".final.extxyz")
    if structure is None:
        return [], ["no final structure in the run: %s and %s are not written" % (cif.name, xyz.name)]
    try:
        import ase.io
        atoms = structure.to_ase()
    except ImportError:
        return [], ["ASE is not installed: %s and %s are not written" % (cif.name, xyz.name)]
    notes: List[str] = []
    boxed = all(structure.pbc)
    if not boxed:
        from mace.codes.qe import read
        inp = out.with_suffix(".pwi")
        try:
            box = read.parse_input(inp).cell_A
        except (OSError, ValueError):
            box = None
        if box is not None:
            cell = atoms.cell.array.copy()
            for axis in range(3):
                if not structure.pbc[axis]:
                    cell[axis] = box[axis]
            atoms.set_cell(cell)
            boxed = True
    written: List[str] = []
    try:
        ase.io.write(str(xyz), atoms, format="extxyz")
        written.append(str(xyz))
    except (OSError, ValueError) as exc:
        notes.append("%s is not written: %s" % (xyz.name, exc))
    if not boxed:
        notes.append("%s is not written: the run's input (%s) gives no box for the non-periodic axes"
                     % (cif.name, out.with_suffix(".pwi").name))
        return written, notes
    try:
        ase.io.write(str(cif), atoms, format="cif", wrap=False)
        written.append(str(cif))
    except (OSError, ValueError) as exc:
        notes.append("%s is not written: %s" % (cif.name, exc))
    return written, notes


_ITER_RE = re.compile(r"^\s*iteration #\s*(\d+)")
_ETOT_RE = re.compile(r"^!{0,2}\s*total energy\s*=\s*(\S+)\s+Ry")
_ACC_RE = re.compile(r"^\s*estimated scf accuracy\s*<\s*(\S+)\s+Ry")
_FORCE_RE = re.compile(r"^\s*Total force =\s*(\S+)\s+Total SCF correction =\s*(\S+)")
_PRESS_RE = re.compile(r"P=\s*(\S+)\s*$")
_BANG_RE = re.compile(r"^!{1,2}\s*total energy\s*=\s*(\S+)\s+Ry")


def histories(out: Path, classes) -> List[Tuple[str, Any, Dict[str, Any]]]:
    """(name, rows, attrs) of a pw.x run's relaxation history (``qe_opt_history``: one row per converged SCF, the
    "!" energy and the Total force, SCF correction and P= lines printed after it, NaN where pw.x printed none) and
    SCF history (``qe_scf_history``: one row per SCF iteration, its "total energy" and "estimated scf accuracy" lines;
    the last iteration's energy is the "!" line), as printed, for the enabled ``classes``. A single point (scf) has
    no relaxation history."""
    import math
    from mace.codes.qe import read
    nan = math.nan
    scf_rows: List[List[float]] = []
    opt_rows: List[List[float]] = []
    scf, last_iter, cur = -1, None, None
    for line in read.read_text(Path(out)).splitlines():
        m = _ITER_RE.match(line)
        if m:
            it = int(m.group(1))
            if last_iter is None or it <= last_iter:
                scf += 1
            last_iter = it
            cur = [float(scf), float(it), nan, nan]
            scf_rows.append(cur)
            continue
        m = _BANG_RE.match(line)
        if m:
            if cur is not None and math.isnan(cur[2]):
                cur[2] = float(m.group(1))
            opt_rows.append([float(max(scf, 0)), float(m.group(1)), nan, nan, nan])
            continue
        m = _ETOT_RE.match(line)
        if m and cur is not None:
            cur[2] = float(m.group(1))
            continue
        m = _ACC_RE.match(line)
        if m and cur is not None:
            try:
                cur[3] = float(m.group(1))
            except ValueError:
                pass
            continue
        m = _FORCE_RE.match(line)
        if m and opt_rows:
            opt_rows[-1][2], opt_rows[-1][3] = float(m.group(1)), float(m.group(2))
            continue
        if "P=" in line and opt_rows and "kbar" in line:
            m = _PRESS_RE.search(line)
            if m:
                opt_rows[-1][4] = float(m.group(1))
    found = []
    if "opt_history" in classes and len(opt_rows) > 1 and read.relaxes(out):
        found.append(("qe_opt_history", opt_rows, {"file": Path(out).name, "columns": [
            "scf", "energy_ry", "total_force_ry_bohr", "scf_correction_ry_bohr", "pressure_kbar"]}))
    if "scf" in classes and scf_rows:
        found.append(("qe_scf_history", scf_rows, {"file": Path(out).name, "columns": [
            "scf", "iteration", "energy_ry", "scf_accuracy_ry"]}))
    return found


def relax_blocks(out: Path):
    """The frame blocks of a relax/vc-relax's geometry steps (``read`` stdout_steps: the starting geometry, then
    every ATOMIC_POSITIONS block; the steps that cannot be placed are left out, as the frame player leaves them),
    for ``mace.database.arrays.store_frames``: positions and cell (Å), the step's energy (eV, NaN where pw.x
    printed none) and its index; block 0 also carries the atomic numbers and the trajectory's attributes (pbc,
    whether the cell changes). Nothing for an scf. ``ValueError`` when a label is not an element or the labels
    change between steps."""
    import math
    import numpy as np
    from mace.codes.qe import read
    from mace.database import arrays
    from mace.utils.formula import ELEMENTS
    out = Path(out)
    run = read._Run(out)
    steps = [st for st in run.stdout_steps() if st["positions"] is not None]
    if not steps:
        return
    labels = steps[0]["labels"]
    els = [read.element_of(lab) for lab in labels]
    if None in els:
        raise ValueError("atom label %r is not an element symbol" % labels[els.index(None)])
    if any(st["labels"] != labels for st in steps):
        raise ValueError("the atom labels change between the steps")
    vols = [abs(float(np.linalg.det(np.asarray(st["cell"], float)))) for st in steps]
    head = {"traj_numbers": [ELEMENTS.index(e) + 1 for e in els],
            "_attrs": {"file": out.name, "reader": "steps", "kind": "OPT", "pbc": [bool(x) for x in run.pbc()],
                       "variable_cell": max(vols) - min(vols) > 1e-9 * max(vols)}}
    per = arrays.frames_per_block(len(labels))
    for i in range(0, len(steps), per):
        chunk = steps[i:i + per]
        yield {"traj_positions": np.asarray([st["positions"] for st in chunk], dtype=float),
               "traj_cells": np.asarray([st["cell"] for st in chunk], dtype=float),
               "traj_energies": np.asarray([math.nan if st["energy_ev"] is None else st["energy_ev"] for st in chunk],
                                           dtype=float),
               "traj_steps": np.arange(i, i + len(chunk), dtype=np.int64), **head}
        head = {}


def store(db, out: Path, *, material_id: Optional[str] = None, calc_id: str, run_record=None) -> Dict[str, Any]:
    """Store pw.x run ``out`` (``<name>.pwo``) on calculations row ``calc_id`` of ``db`` (a ``MaterialDatabase``).

    The run record is ``run_record``, else the run's sidecar; ``material_id``, when given, must be the record's.
    In one transaction: one property row per Q11 key with a value (replacing the row's earlier value) and the
    six run columns; then the final-structure files. Returns ``{"material_id", "calc_id", "stored": [keys],
    "columns": {...}, "files": [paths], "notes": [...]}``. ``StoreRefused`` (nothing written) when QE is not
    stored (``codes.submission_refusal``), the row is missing, there is no record, or the material differs."""
    from mace import codes
    from mace.codes.qe import read
    from mace.utils import property_keys
    out = Path(out)
    refusal = codes.submission_refusal(CODE)
    if refusal is not None:
        raise StoreRefused(refusal.reason)
    row = db.get_calculation(calc_id)
    if row is None:
        raise StoreRefused("there is no calculation %s in %s to store %s on" % (calc_id, db.db_path.name, out.name))
    sidecar = None
    record = run_record
    edited = None
    if record is None:
        sidecar = read_sidecar(out)
        if sidecar is None:
            raise StoreRefused("%s has no MACE sidecar (%s): a run is stored once it is registered"
                               % (out.name, sidecar_path(out).name))
        sidecar, edited = _edited_record(out, sidecar)
        record = record_from_sidecar(sidecar, row["calc_type"], out)
    if record.code != CODE:
        raise StoreRefused("%s is a %s run record, not a Quantum ESPRESSO one" % (out.name, record.code))
    for other, what in ((material_id, "the caller"), (row["material_id"], "calculation %s" % calc_id)):
        if other is not None and other != record.material_id:
            raise StoreRefused("%s belongs to material %s, not %s (%s)" % (out.name, record.material_id, other, what))
    facts = read.facts(out)
    values = read.extract(out, record.material_id, calc_id)
    # the derived properties that list QE in their codes (as LAMMPS's store runs them); the ones that read other
    # runs look them up in a read-only connection to this database
    from mace.properties import registry
    from mace.utils import db_build
    opened = []
    try:
        derived, _report = registry.run_derived(out, "", values, calc_type=row["calc_type"], code=CODE, calc_id=calc_id,
                                                material_id=record.material_id,
                                                conn=lambda: opened.append(db_build.open_ro(db.db_path)) or opened[-1])
    finally:
        for conn in opened:
            if conn is not None:
                conn.close()
    values.update(derived)
    periodicity = sidecar.get("periodicity") if sidecar is not None else None
    if not isinstance(periodicity, int) and facts.final_structure is not None:
        periodicity = sum(1 for p in facts.final_structure.pbc if p)
    columns = run_columns(record, facts, periodicity)
    from mace.database import arrays
    classes = arrays.enabled_classes()
    stored: List[str] = []
    with db.transaction():
        for name, value in values.items():
            if value is None:
                continue
            db.store_material_property(record.material_id, name, value, property_keys.category(name),
                                       calc_id=calc_id, property_unit=property_keys.unit(name),
                                       extractor_script=EXTRACTOR_SCRIPT, blob=property_keys.is_blob(name))
            stored.append(name)
        from mace.database.run_record import keep_row_flags   # the engine's flags on the row stay (frame, fallback)
        keep_row_flags(row, columns)
        # a sidecar's parent is this database's row of it, as every route stores it (parent_run.resolve, then
        # store_edge): its calc id as written may be another database's
        run = sidecar.get("run") if sidecar is not None else None
        named = isinstance(run, dict) and isinstance(run.get("parent"), dict)
        if named:
            columns.pop("geometry_source_calc_id", None)
        db.store_run_columns(calc_id, **columns)
        if named:
            from mace.codes import parent_run
            from mace.database.run_record import store_edge
            with db._get_connection() as conn:
                edge = parent_run.resolve(run, out.parent, conn=conn, exclude=calc_id, child=out.with_suffix(".pwi"))
            if edge is not None and edge.calc_id != row.get(edge.column):
                store_edge(db, calc_id, edge)
        parallel = read.parallel(read.read_text(out))   # what ran: MPI processes, k-point pools (F456-186)
        if parallel:
            db.update_calculation_settings(calc_id, parallel, merge=True)
        if edited is not None:                          # the record the edited text gives, over the registered one
            db.update_calculation_settings(calc_id, {k: v for k, v in sidecar["run"].items()
                                                     if k not in RUN_COLUMNS}, merge=True)
        # a row without a charge (a hand-written input's): pw.x's tot_charge, 0 (neutral) when the input sets none
        try:
            have = json.loads(row.get("settings_json") or "{}")
        except ValueError:
            have = {}
        if not isinstance(have, dict) or have.get("charge") is None:
            try:
                charge = float(read.parse_input(out.with_suffix(".pwi")).namelists.get("system", {}).get("tot_charge", 0))
            except (OSError, ValueError, TypeError):
                charge = None
            if charge is not None:
                db.update_calculation_settings(calc_id, {"charge": int(charge) if charge.is_integer() else charge},
                                               merge=True)
        entries = arrays.structure_entries(facts.final_structure, {"file": out.name}) \
            if facts.final_structure is not None and "geometry" in classes else []
        entries += [arrays.Entry(name, rows, attrs, ()) for name, rows, attrs in histories(out, classes)]
        if entries:                                     # the final geometry and the histories' arrays
            with db._get_connection() as conn:
                arrays.store_entries(conn, record.material_id, calc_id, entries)
    files, notes = write_final_files(out, facts.final_structure)
    # the relaxation steps after the run's rows: block by block, each in a short transaction of its own
    trajectory = {"frames": 0, "blocks": 0}
    if "trajectory" in classes:
        try:
            trajectory = arrays.store_frames(db, record.material_id, calc_id, relax_blocks(out), None)
        except (OSError, ValueError) as exc:
            notes.append("the relaxation steps are not stored in the database: %s" % exc)
    from mace.codes.qe import foreign
    return {"material_id": record.material_id, "calc_id": calc_id, "stored": stored, "columns": columns,
            "files": files, "notes": notes, "trajectory": trajectory,
            "input_edit": foreign.edit_line(out.with_suffix(".pwi"), sidecar) if sidecar is not None else None}


def _edited_record(out: Path, sidecar: Dict[str, Any]) -> Tuple[Dict[str, Any], Optional[str]]:
    """``(record, line)``: the sidecar as it is, or, when the input beside ``out`` changed after MACE wrote it
    (``foreign.input_state``: an edit made while the job was queued, or a run started outside MACE), the record
    the edited text gives (``foreign.ensure_sidecar``, nothing written) and its printed line. ``StoreRefused``
    when that input cannot be read as a run."""
    from mace.codes.qe import foreign
    inp = Path(out).with_suffix(".pwi")
    try:
        if not inp.is_file() or foreign.input_state(inp, sidecar) != foreign.HAND_EDITED:
            return sidecar, None
        rebuilt, _ = foreign.ensure_sidecar(inp, write=False)
    except (OSError, ValueError) as exc:
        raise StoreRefused("%s: %s" % (inp.name, exc)) from None
    return rebuilt, foreign.edit_line(inp, rebuilt)
