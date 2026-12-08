"""The LAMMPS store path (contracts/LAMMPS.md L13 LK34, LK35; the L10 key/unit table): a LAMMPS run into
materials.db.

``extract`` gives the run's L10 keys from the one LAMMPS reader (``read.facts`` and the dynamics facet): the
force-field energy per input cell and its parts, the forces, the 3D pressure and stress (2D: the in-plane stress
per area), the supercell and UFF types, the minimization stop, the final and input structures (SP, OPT), and for
an MD run the ``thermo`` derived property's averages (``mace.properties.defs.thermo``, run through
``registry.run_derived``: the one computation of the MD values) with the whole thermo series as one blob
(``md_thermo_series``). Units are the reader's (LAMMPS metal units, energies divided by the supercell's copies);
keys, units and categories are ``mace.utils.property_keys``'s.

``store`` writes the final files beside the run (``<name>.final.extxyz`` and, for 3D, ``<name>.final.cif``;
an MD run's ``<name>_traj.extxyz``), then in one transaction the property rows (``extractor_script``
"lammps_property_extractor.py"), the provenance row, the six run columns, the ranks in ``settings_json`` and the
run's ``files`` rows (the trajectory with its sha256). The run record is the caller's, else the run's sidecar
``<name>.mace.json``; a run without a sidecar is refused (RF1).

Standard library at import; the reader, the registries and ASE are imported inside the functions.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

EXTRACTOR_SCRIPT = "lammps_property_extractor.py"   # the L10 key/unit table's header (backend.extractor_script())
SIDECAR_SCHEMA = 1                                  # write.py: {"schema": 1, "run": ..., "lammps": ..., ...}
RUN_COLUMNS = ("code", "code_version", "method_json", "method_fingerprint", "geometry_source_calc_id",
               "flags_json")                        # materials.CALC_COLUMNS_117, RunRecord.to_columns()
CODE = "lammps"
# the MSER settings: mace.calculations.deviations is the single source of their defaults; the third value is only
# the fallback for a registry without them (test_codes_lammps_extract checks that both agree)
_MSER = (("_md_mser_batch", "md.analysis.mser_batch", 5), ("_md_mser_min_batches", "md.analysis.mser_min_batches", 4))
_TIME_TOL_PS = 1e-9                                 # a dump frame and its thermo row (PLX-19)


class StoreRefused(Exception):
    """A run ``store`` does not write; ``reason`` is the sentence to show. Nothing was written."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


def extractor_script() -> str:
    """The ``extractor_script`` of every LAMMPS property row."""
    return EXTRACTOR_SCRIPT


def find_sibling(out: Path, kind: str) -> Optional[Path]:
    """None for every kind: a LAMMPS run has no properties siblings in 1.1.7 (as QE)."""
    return None


def record_from_sidecar(data: Mapping[str, Any], calc_type: str, out: Path):
    """The ``RunRecord`` of a sidecar (write.py's schema: ``run`` holds the six columns and the settings_json
    additions, ``material_id`` the material); ``StoreRefused`` when it is not one."""
    from mace.core.run import RunRecord
    name = Path(out).stem + ".mace.json"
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


def _vnorm(v) -> float:
    return math.sqrt(sum(x * x for x in v))


def _cross(a, b) -> List[float]:
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]


def _angle(a, b) -> float:
    c = sum(x * y for x, y in zip(a, b)) / (_vnorm(a) * _vnorm(b))
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def structural(prefix: str, structure, masses: Mapping[str, float]) -> Dict[str, Any]:
    """The lattice and structural keys of one geometry, with QE's formulas (``qe/read.py`` ``_structural``):
    lengths and angles on periodic axes, the volume (3D), area (2D) or length (1D), the density (3D, from the
    run record's masses), the atom count and the positions (label = element)."""
    from mace.constants import AVOGADRO_PER_MOL         # g per atomic mass unit = 1 / N_A, as qe/read.py
    from mace.utils.formula import ELEMENTS
    out: Dict[str, Any] = {}
    rows = list(structure.lattice)
    pbc = tuple(r is not None for r in rows)
    for i, n in enumerate(("a", "b", "c")):
        out["%sprimitive_%s" % (prefix, n)] = _vnorm(rows[i]) if rows[i] is not None else None
    for n, (i, j) in (("alpha", (1, 2)), ("beta", (0, 2)), ("gamma", (0, 1))):
        out["%sprimitive_%s" % (prefix, n)] = _angle(rows[i], rows[j]) if rows[i] and rows[j] else None
    dim = sum(pbc)
    vol = abs(sum(x * y for x, y in zip(rows[0], _cross(rows[1], rows[2])))) if dim == 3 else None
    out["%sprimitive_cell_volume" % prefix] = vol
    out["%sprimitive_cell_area" % prefix] = _vnorm(_cross(rows[0], rows[1])) if pbc == (True, True, False) else None
    out["%sprimitive_cell_length" % prefix] = _vnorm(rows[0]) if pbc == (True, False, False) else None
    labels = [ELEMENTS[z - 1] for z in structure.numbers]
    mass = [masses.get(l) for l in labels]
    out["%sdensity" % prefix] = (sum(mass) / AVOGADRO_PER_MOL / (vol * 1e-24)
                                 if vol and mass and None not in mass else None)
    out["atoms_in_unit_cell" if not prefix else "initial_atoms_count"] = len(labels)
    out["%satomic_positions" % prefix] = [{"element": l, "label": l, "x": p[0], "y": p[1], "z": p[2]}
                                          for l, p in zip(labels, structure.positions)]
    return out


def _handle(out: Path, material_id: Optional[str]):
    from mace.core.run import RunHandle
    out = Path(out)
    return RunHandle(material_id=material_id or out.stem, code=CODE, work_dir=str(out.parent), job_name=out.stem)


def md_inputs(sidecar: Mapping[str, Any], options: Mapping[str, Any]) -> Tuple[Dict[str, Any], List[str]]:
    """The ``thermo`` definition's private inputs (the supercell's copies and input atoms from the sidecar; the
    two MSER settings from the run record's options, the user's values, else their registered defaults) and
    how each MSER setting was taken (``md.analysis.mser_batch=5 (default)``)."""
    from mace.calculations.deviations import deviation_for
    lk = sidecar.get("lammps") or {}
    n = [int(x) for x in lk.get("supercell") or (1, 1, 1)]
    got: Dict[str, Any] = {"_md_cell_copies": int(lk.get("multiplicity") or n[0] * n[1] * n[2]),
                           "_md_input_atoms": int(lk["n_input_atoms"]),
                           # the run's thermostat (its intent, as run_subtype reads it); None for none
                           "_md_thermostat": ((sidecar.get("run") or {}).get("md") or {}).get("thermostat")}
    said = []
    for name, key, fallback in _MSER:
        entry = options.get(key)
        value = entry.get("value") if isinstance(entry, Mapping) else None
        if value is None:
            dev = deviation_for(key, "MD")
            value = dev.value if dev is not None and dev.value is not None else fallback
            said.append("%s=%s (default)" % (key, value))
        else:
            said.append("%s=%s" % (key, value))
        got[name] = value
    return got, said


def _collect(out: Path, record, sidecar: Mapping[str, Any], calc_id: Optional[str]):
    """(values, facts, report, notes) of a run: every L10 key (None where it does not apply)."""
    from mace.codes.lammps import read
    from mace.codes.lammps.read import thermo_series        # a module function, not a facet call (CODES B1)
    from mace.core.identity import canonical_json
    from mace.properties import registry
    out = Path(out)
    facts = read.facts(out)
    raw = facts.raw or {}
    lk = sidecar.get("lammps") or {}
    kind = facts.calc_kind
    terms = raw.get("per_term_ev") or {}
    values: Dict[str, Any] = {
        "ff_total_energy_ev": facts.energy_ev,
        "ff_energy_per_atom_ev": raw.get("energy_per_atom_ev"),
        "ff_bond_energy_ev": terms.get("bond"), "ff_angle_energy_ev": terms.get("angle"),
        "ff_torsion_energy_ev": terms.get("torsion"), "ff_inversion_energy_ev": terms.get("inversion"),
        "ff_vdw_energy_ev": terms.get("vdw"),
        "ff_max_force_ev_per_a": raw.get("fmax_atom_ev_per_a"),
        "ff_forces_ev_per_a": raw.get("forces_ev_per_a"),
        "ff_copy_force_spread_ev_per_a": raw.get("copy_force_spread_ev_per_a"),
        "ff_fold_deviation_a": raw.get("fold_deviation_a"),
        "ff_box_relax_max_dev_bar": raw.get("box_relax_max_dev_bar"),
        "ff_pressure_gpa": raw.get("pressure_gpa"), "ff_stress_gpa": raw.get("stress_gpa"),
        "ff_stress_2d_gpa_a": raw.get("stress_2d_gpa_a"),
        "ff_supercell": " ".join(str(int(x)) for x in raw["supercell"]) if raw.get("supercell") else None,
        "ff_atom_types": dict((lk.get("typing") or {}).get("atom_types") or {}) or None,
        "wall_time_s": raw.get("wall_time_s"),
    }
    notes: List[str] = []
    if kind == "OPT":
        values["optimization_converged"] = facts.error_class == "MIN_CONVERGED" or (
            facts.error_class == "MIN_LINESEARCH" and facts.outcome.value == "completed")
        values["optimization_cycles"] = raw.get("iterations")
        values["lammps_stop_criterion"] = raw.get("stop_criterion")
    if kind in ("SP", "OPT"):
        masses = {t["element"]: float(t["mass"]) for t in lk.get("type_map") or () if "mass" in t}
        if facts.final_structure is not None:
            values.update(structural("", facts.final_structure, masses))
        else:
            notes.append("%s wrote no final structure: %s.final.extxyz is not written" % (out.stem, out.stem))
        try:
            values.update(structural("initial_", read.input_structure(out.with_suffix(".lmp")), masses))
        except (OSError, ValueError) as exc:
            notes.append("the input structure is not read: %s" % exc)
    options = record.settings.get("options") if record is not None else None
    inputs, said = md_inputs(sidecar, options if isinstance(options, Mapping) else {})
    derived, report = registry.run_derived(out, "", inputs, calc_type=kind, code=CODE, calc_id=calc_id,
                                           material_id=record.material_id if record is not None else None)
    if "thermo" in report and report["thermo"].get("inputs") is not None:
        report["thermo"]["inputs"] = list(report["thermo"]["inputs"]) + said
    values.update(derived)
    if kind == "MD":
        try:
            values["md_thermo_series"] = canonical_json(thermo_series(_handle(out, None)).to_dict())
        except ValueError as exc:
            notes.append(str(exc))
    provenance = registry.provenance(report, out)
    provenance["extractor"] = EXTRACTOR_SCRIPT
    values["extraction_provenance"] = provenance
    return values, facts, report, notes


def _sidecar(out: Path) -> Dict[str, Any]:
    """The run's record; the one the edited text gives (``runtime._sidecar``, nothing written) when the ``.lmp``
    or ``.data`` beside ``out`` changed after MACE wrote them (an edit made while the job was queued, work order D6)."""
    from mace.codes.lammps import read, runtime
    from mace.codes.qe import foreign
    try:
        data = read.sidecar_of(Path(out))
        inp = Path(out).with_suffix(".lmp")
        if inp.is_file() and foreign.input_state(inp, data) == foreign.HAND_EDITED:
            data = runtime._sidecar(inp)
    except (OSError, ValueError) as exc:
        raise StoreRefused(str(exc)) from None
    return data


def extract(out: Path, material_id: str, calc_id: str, *, run_record=None) -> Dict[str, Any]:
    """The L10 keys of a LAMMPS run (``None`` where a key does not apply); no file and no DB row. The run
    record is ``run_record``, else the sidecar's; ``StoreRefused`` without a sidecar."""
    side = _sidecar(out)
    record = run_record
    if record is None:
        from mace.codes.lammps import read
        record = record_from_sidecar(side, read.Run(Path(out)).kind or "SP", out)
    return _collect(out, record, side, calc_id)[0]


def _thermo_rows(times):
    """The thermo row of a frame's time ``t``: the first row whose time is within ``_TIME_TOL_PS`` of it, as
    ``next((k for k, x in enumerate(times) if abs(x - t) <= _TIME_TOL_PS), None)`` gives it, by a sorted map built
    once (the rows within the tolerance of ``t`` lie next to each other in time order)."""
    import bisect
    pairs = sorted((x, k) for k, x in enumerate(times) if math.isfinite(x))
    xs = [x for x, _ in pairs]

    def row(t):
        i = bisect.bisect_left(xs, t)
        found = []
        j = i
        while j < len(xs) and abs(xs[j] - t) <= _TIME_TOL_PS:
            found.append(pairs[j][1])
            j += 1
        j = i - 1
        while j >= 0 and abs(xs[j] - t) <= _TIME_TOL_PS:
            found.append(pairs[j][1])
            j -= 1
        return min(found) if found else None
    return row


def write_final_files(out: Path, values: Mapping[str, Any], facts) -> Tuple[List[str], List[str]]:
    """The run's final files beside ``out`` (([written paths], [notes])): an MD run's ``<name>_traj.extxyz``
    (every dump frame, its step, time, potential energy and temperature), else ``<name>.final.extxyz`` (the final
    structure, its energy and, folded, its forces per input atom) and for a 3D structure ``<name>.final.cif``
    (ASE). A file that cannot be written is left out and a note says why."""
    from mace.codes.lammps import read
    from mace.codes.lammps.read import thermo_series, trajectory_of   # module functions (CODES B1)
    from mace.core.trajectory import frame as core_frame
    out = Path(out)
    raw = facts.raw or {}
    written: List[str] = []
    notes: List[str] = []
    if facts.calc_kind == "MD":
        traj = out.with_name(out.stem + "_traj.extxyz")
        handle = _handle(out, None)
        try:                                    # one index of the dump: the ref and every frame read through it
            index = read.dump_index(read._run_of(handle).path(".lammpstrj"))
        except OSError:
            index = None
        ref = trajectory_of(handle, index)
        if ref is None:
            return [], ["no trajectory in the run: %s is not written" % traj.name]
        dt = read.timestep_ps(read.read_text(out.with_suffix(".lmp")))
        try:
            summary = thermo_series(handle)
        except ValueError:
            summary = None
        row_of = _thermo_rows(summary.time_ps) if summary is not None else None

        def written_frames(dumped):
            for i, (dumped_frame, structure) in enumerate(dumped):
                step = dumped_frame["timestep"]
                t = step * dt
                info: Dict[str, Any] = {"step": step, "time_ps": t}
                row = row_of(t) if row_of is not None else None
                if row is not None:
                    for key, series in (("energy", "potential_energy_ev"), ("temperature_k", "temperature_k")):
                        if series in summary.series:
                            info[key] = summary.series[series][row]
                yield core_frame(ref, i, lambda _ref, k: structure), info
        part = traj.with_name(traj.name + ".part")
        try:                                    # the frames one at a time from one read of the dump, written as read
            read.write_extxyz(written_frames(read.dump_frames_of(Path(ref.path), index=index, stream=True)), part)
            part.replace(traj)
        except (OSError, ValueError) as exc:
            return [], ["%s is not written: %s" % (traj.name, exc)]
        finally:
            if part.exists():
                part.unlink()
        return [str(traj)], notes
    s = facts.final_structure
    if s is None:
        return [], notes                    # _collect's note: no final structure
    folded = not (raw.get("flags") or {}).get("supercell_not_folded")
    xyz = out.with_suffix(".final.extxyz")
    energy = facts.energy_ev if folded else (
        facts.energy_ev * raw["multiplicity"] if facts.energy_ev is not None else None)
    info = {"energy": energy}
    if folded and raw.get("forces_ev_per_a") is not None:
        info["forces"] = raw["forces_ev_per_a"]
    read.write_extxyz([s], xyz, info_per_frame=[info])
    written.append(str(xyz))
    if all(s.pbc):
        cif = out.with_suffix(".final.cif")
        try:
            import ase.io
            atoms = s.to_ase()
        except ImportError:
            notes.append("ASE is not installed: %s is not written" % cif.name)
        else:
            try:
                ase.io.write(str(cif), atoms, format="cif", wrap=False)
                written.append(str(cif))
            except (OSError, ValueError) as exc:
                notes.append("%s is not written: %s" % (cif.name, exc))
    return written, notes


#: (ensemble, thermostat) of an MD run's intent -> its calc_subtype (the LAMMPS contract, LK34)
MD_SUBTYPES = {("nvt", "langevin"): "nvt-langevin", ("nvt", "nose-hoover"): "nvt-nose-hoover"}


def run_subtype(kind: Optional[str], side: Mapping[str, Any]) -> Optional[str]:
    """A LAMMPS row's ``calc_subtype`` from the run's own intent (its sidecar's run record; LK34): ``run0`` for an
    SP, ``minimize`` or ``minimize+box_relax`` (``lammps.box_relax``) for an OPT, ``nvt-langevin`` or
    ``nvt-nose-hoover`` for an MD run by its ensemble and thermostat; None for any other intent."""
    run = side.get("run") or {}
    if kind == "SP":
        return "run0"
    if kind == "OPT":
        box = ((run.get("options") or {}).get("lammps.box_relax") or {}).get("value")
        return "minimize+box_relax" if box is True else "minimize"
    if kind == "MD":
        md = run.get("md") or {}
        return MD_SUBTYPES.get((md.get("ensemble"), md.get("thermostat")))
    return None


def _file_rows(out: Path, base: Path, written: List[str]) -> List[Tuple[str, Path, Optional[str]]]:
    """(file_type, path, checksum) of each existing run file (LK34; CORE T4: the trajectory with its sha256);
    the run's own files in ``base`` (the input's folder), the files ``store`` wrote where it wrote them."""
    from mace.core.trajectory import sha256_file
    stem = Path(out).stem
    rows = [("input", stem + ".lmp"), ("input", stem + ".data"), ("input", stem + ".mace.json"),
            ("output", stem + ".log"), ("output", stem + "_final.data"), ("output", stem + "_final.lammpstrj"),
            ("trajectory", stem + ".lammpstrj")]
    paths = [(t, base / name) for t, name in rows] + [("property", Path(p)) for p in written]
    return [(t, path, sha256_file(path) if t == "trajectory" else None) for t, path in paths if path.is_file()]


def dump_blocks(out: Path):
    """The frame blocks of the run's dump ``<name>.lammpstrj`` beside ``out``, read one block at a time (the dump is
    never held whole): every complete frame in order, each one ``read.dump_frames``'s record made the supercell
    ``Structure`` by ``read.frame_structure``, with its time and log energy as ``read.dump_frames_of`` gives them.
    Yields ``mace.database.arrays.store_frames``'s blocks (block 0 also carries the atomic numbers and the
    trajectory's attributes); nothing when the run has no dump. ``ValueError`` when the run record does not match
    the dump."""
    import itertools
    import math
    import numpy as np
    from mace.codes.lammps import read
    from mace.database import arrays
    out = Path(out)
    dump = out.with_name(out.stem + ".lammpstrj")
    if not dump.is_file():
        return
    run = read.Run(out)
    run.frame                                       # the record first: no frame without its element names
    inp = run.lmp or run.log
    dt = read.timestep_ps(inp)
    units = read._UNITS.search(inp or "")
    pe: Dict[int, float] = {}
    if units and units.group(1) == "metal":         # eV, as dump_frames_of: any other style has no energy
        for block in run.blocks():
            if "step" in block["columns"] and "pe" in block["columns"]:
                for st, e in zip(read.column(block, "step"), read.column(block, "pe")):
                    pe.setdefault(int(st), e)
    kind = run.kind
    nan = [math.nan] * 3
    rows: Dict[str, list] = {name: [] for name in arrays.TRAJ_ARRAYS}
    per, count, head = None, 0, {}

    def block():
        got = {name: np.asarray(v, dtype=np.int64 if name == "traj_steps" else float) for name, v in rows.items()}
        for v in rows.values():
            v.clear()
        return {**got, **head}
    with open(dump, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.strip() != "ITEM: TIMESTEP":
                continue
            lines = [line] + list(itertools.islice(fh, 8))
            try:
                natoms = int(lines[3].split()[0])
            except (IndexError, ValueError):
                break
            got = read.dump_frames("".join(lines + list(itertools.islice(fh, natoms))))
            if not got:
                break
            f = got[0]
            run.checked(f["atoms"], dump.name)
            s = read.frame_structure(run, f)
            if per is None:
                per = arrays.frames_per_block(len(s.numbers))
                head = {"traj_numbers": list(s.numbers),
                        "_attrs": {"file": dump.name, "reader": "dump", "kind": kind,
                                   "pbc": [bool(x) for x in s.pbc]}}
            rows["traj_positions"].append([list(r) for r in s.positions])
            rows["traj_cells"].append([list(r) if r is not None else nan for r in s.lattice])
            e = pe.get(f["timestep"])
            rows["traj_energies"].append(math.nan if e is None else e)
            rows["traj_times"].append(f["timestep"] * dt)
            rows["traj_steps"].append(f["timestep"])
            count += 1
            if count % per == 0:
                yield block()
                head = {}
    if rows["traj_positions"]:
        yield block()


def store(db, out: Path, *, material_id: Optional[str] = None, calc_id: str, run_record=None) -> Dict[str, Any]:
    """Store LAMMPS run ``out`` (``<name>.log``) on calculations row ``calc_id`` of ``db`` (a
    ``MaterialDatabase``).

    The run record is ``run_record``, else the run's sidecar; ``material_id``, when given, must be the record's.
    The final files first, then in one transaction: one property row per L10 key with a value (replacing the
    row's earlier value), the provenance row, the six run columns, the ranks in ``settings_json`` and the
    ``files`` rows not recorded yet. Returns ``{"material_id", "calc_id", "stored": [keys], "columns": {...},
    "files": [paths written], "notes": [...]}``. ``StoreRefused`` (nothing written) when LAMMPS is not stored
    (``codes.submission_refusal``), the row is missing, there is no sidecar, the record is another code's, or
    the material differs."""
    from mace import codes
    from mace.codes.qe import foreign
    from mace.core.identity import canonical_json
    from mace.utils import property_keys
    out = Path(out)
    refusal = codes.submission_refusal(CODE)
    if refusal is not None:
        raise StoreRefused(refusal.reason)
    row = db.get_calculation(calc_id)
    if row is None:
        raise StoreRefused("there is no calculation %s in %s to store %s on" % (calc_id, db.db_path.name, out.name))
    side = _sidecar(out)
    record = run_record if run_record is not None else record_from_sidecar(side, row["calc_type"], out)
    if record.code != CODE:
        raise StoreRefused("%s is a %s run record, not a LAMMPS one" % (out.name, record.code))
    for other, what in ((material_id, "the caller"), (row["material_id"], "calculation %s" % calc_id)):
        if other is not None and other != record.material_id:
            raise StoreRefused("%s belongs to material %s, not %s (%s)" % (out.name, record.material_id, other, what))
    values, facts, _, notes = _collect(out, record, side, calc_id)
    raw = facts.raw or {}
    columns = dict(record.to_columns())
    columns["code"] = CODE
    if raw.get("version"):
        columns["code_version"] = raw["version"]
    flags = json.loads(columns["flags_json"] or "{}")
    flags.update(raw.get("flags") or {})
    columns["flags_json"] = canonical_json(flags)
    written, file_notes = write_final_files(out, values, facts)
    notes += file_notes
    inp = row.get("input_file")
    if inp:
        inp = Path(inp) if Path(inp).is_absolute() else Path(row.get("work_dir") or ".") / inp
    base = inp.parent if inp else out.parent
    try:
        settings = json.loads(row.get("settings_json") or "{}")
    except ValueError:
        settings = {}
    if not isinstance(settings, dict) or not settings:
        settings = {k: v for k, v in (side.get("run") or {}).items() if k not in RUN_COLUMNS}
    elif run_record is None and foreign.hand_edited(side):     # the edited text's record over the registered one
        settings.update({k: v for k, v in (side.get("run") or {}).items() if k not in RUN_COLUMNS})
    lmp_settings = dict(settings.get("lammps") or {})
    lmp_settings["ranks"] = raw.get("ranks")
    settings["lammps"] = lmp_settings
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
        db.store_run_columns(calc_id, **columns)
        db.update_calculation_settings(calc_id, settings)
        with db._get_connection() as conn:
            conn.execute("UPDATE calculations SET calc_subtype = ? WHERE calc_id = ?",
                         (run_subtype(facts.calc_kind or record.calc_type, side), calc_id))
            if facts.final_structure is not None and "geometry" in classes:     # the final geometry's arrays
                arrays.store_entries(conn, record.material_id, calc_id,
                                     arrays.structure_entries(facts.final_structure, {"file": out.name}))
            have = {r[0] for r in conn.execute("SELECT file_path FROM files WHERE calc_id = ?", (calc_id,))}
        for file_type, path, checksum in _file_rows(out, base, written):
            if str(path) not in have:
                db.add_file_record(calc_id=calc_id, file_type=file_type, file_name=path.name, file_path=str(path),
                                   checksum=checksum)
    # the trajectory after the run's rows: block by block, each in a short transaction of its own
    trajectory = {"frames": 0, "blocks": 0}
    if "trajectory" in classes:
        try:
            trajectory = arrays.store_frames(db, record.material_id, calc_id, dump_blocks(out), None)
        except (OSError, ValueError) as exc:
            notes.append("the trajectory is not stored in the database: %s" % exc)
    from mace.codes.lammps import runtime
    return {"material_id": record.material_id, "calc_id": calc_id, "stored": stored, "columns": columns,
            "files": written, "notes": notes, "trajectory": trajectory,
            "input_edit": runtime.edit_line(out.with_suffix(".lmp"), side)}
