"""Reading a finished LAMMPS run (PL-C; LAMMPS.md L10 LK26-LK29, L4 LK10, L6 LK16-LK17).

A run folder holds ``<name>.lmp``, ``<name>.data``, ``<name>.mace.json`` (the writer's record, LK4-LK5), and after
the run ``<name>.log``, ``<name>.screen``, ``<name>.lammpstrj`` (the OPT path or the MD trajectory),
``<name>_final.lammpstrj``, ``<name>_final.data`` and the job log ``<name>-<jobid>.o``. Everything here is read
from those files in the run folder (the copied-back files, LC7), never from the scratch run directory.

Back to MACE's frame (LK10): positions ``x = Rᵀ · (x_file + (img + W) · L)`` (img from the image flags, W the
writer's per-atom wrap, L the box rows of the file), forces ``f = Rᵀ · f_L``, the pressure tensor
``P = Rᵀ · P_L · R``, the lattice ``Rᵀ · L``, then the tilt reduction U and the flip of c undone. Values are per
input cell (LK16): energies / M, forces the mean over the M copies, pressure intensive; SP/OPT structures are
folded to the input cell when every copy matches copy 0 within ``FOLD_TOL`` (LK17). MD frames and thermo series
are the simulated supercell. Unit conversions are only here (U2): bar to GPa with ``core.units.bar_to_gpa``,
ps to fs with ``PS_TO_FS``.

Standard library only at import (CODES L6, LK26): numpy is imported inside the column build of a frame shown on
demand (``columns``), and never ASE.
"""
import glob
import json
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from mace.codes.lammps import capabilities as caps
from mace.core.units import PS_TO_FS, bar_to_gpa

CODE = "lammps"
FOLD_TOL = 1e-3                     # Å (LK17)
MAX_WARNINGS = 20                   # LK30 "Flags": unique, at most 20
METAL_TIMESTEP_PS = 0.001           # doc timestep: the default for units metal
TRAJ_FMT = "lammps-dump"

# LK26: LAMMPS's default header names for the thermo keywords MACE writes, used only when a header does not
# show the colname names (src/thermo.cpp of stable_2Aug2023_update2, Thermo::parse_fields, the addfield calls).
DEFAULT_NAMES = {"step": "Step", "time": "Time", "temp": "Temp", "press": "Press", "pe": "PotEng", "ke": "KinEng",
                 "etotal": "TotEng", "evdwl": "E_vdwl", "ebond": "E_bond", "eangle": "E_angle",
                 "edihed": "E_dihed", "eimp": "E_impro", "vol": "Volume", "density": "Density", "pxx": "Pxx",
                 "pyy": "Pyy", "pzz": "Pzz", "pxy": "Pxy", "pxz": "Pxz", "pyz": "Pyz", "fmax": "Fmax",
                 "fnorm": "Fnorm"}

# per-term energies: the thermo keyword -> the term's name (L10 key/unit table)
TERMS = (("ebond", "bond"), ("eangle", "angle"), ("edihed", "torsion"), ("eimp", "inversion"), ("evdwl", "vdw"))

_BANNER = re.compile(r"(?m)^LAMMPS \(\d{1,2} [A-Z][a-z]{2} \d{4}")
_VERSION_BANNER = re.compile(r"LAMMPS \((\d{1,2}) ([A-Z][a-z]{2}) (\d{4})(?: - Update (\d+))?\)")
_VERSION_MODULE = re.compile(r"LAMMPS/(\d{1,2}[A-Z][a-z]{2}\d{4}(?:_update\d+)?)")
_LOOP = re.compile(r"^Loop time of \S+ on (\d+) procs for (\d+) steps with (\d+) atoms")
_CRITERION = re.compile(r"(?m)^\s*Stopping criterion = (.+?)\s*$")
_ITERATIONS = re.compile(r"(?m)^\s*Iterations, force evaluations = (\d+) (\d+)")
_WALL = re.compile(r"(?m)^Total wall time: (\d+):(\d\d):(\d\d)")
#: each run block's own time: "Loop time of 0.790275 on 4 procs for ..." (seconds)
_LOOP_TIME = re.compile(r"(?m)^Loop time of (\S+) on ")
_WARNING = re.compile(r"(?m)^WARNING: (.*?)\s*$")
_ERROR = re.compile(r"(?m)^ERROR(?: on proc \d+)?: .*?$")
_BOX_DEV = re.compile(r"(?m)^MACE box relax: max deviation (\S+) bar")
_STYLE = re.compile(r"(?m)^[ \t]*thermo_style[ \t]+custom[ \t]+(.+?)[ \t]*$")
_MINIMIZE = re.compile(r"(?m)^[ \t]*minimize[ \t]+(\S+)[ \t]+(\S+)[ \t]+(\S+)[ \t]+(\S+)")
_RUN = re.compile(r"(?m)^[ \t]*run[ \t]+(\d+)")
_TIMESTEP = re.compile(r"(?m)^[ \t]*timestep[ \t]+(\S+)")
_DUMP = re.compile(r"(?m)^[ \t]*dump[ \t]+\S+[ \t]+\S+[ \t]+custom[ \t]+(\d+)[ \t]+(\S+)")
_BOX_TOL = re.compile(r"(?m)^[ \t]*if[ \t]+\"\$\{mace_dev\} > (\S+)\"")
_LANGEVIN = re.compile(r"(?m)^[ \t]*fix[ \t]+\S+[ \t]+\S+[ \t]+langevin[ \t]+(\S+)[ \t]+(\S+)[ \t]+(\S+)")
_NVT = re.compile(r"(?m)^[ \t]*fix[ \t]+\S+[ \t]+\S+[ \t]+nvt[ \t]+temp[ \t]+(\S+)[ \t]+(\S+)[ \t]+(\S+)")


# --- small vector helpers (stdlib) ------------------------------------------------------------------------------

def _rt(R, v) -> List[float]:
    """Rᵀ · v (R by rows: the writer's e1, e2, e3)."""
    return [R[0][k] * v[0] + R[1][k] * v[1] + R[2][k] * v[2] for k in range(3)]


def _norm(v) -> float:
    return math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])


def _inv3(m) -> List[List[float]]:
    a, b, c = m
    det = (a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0])
           + a[2] * (b[0] * c[1] - b[1] * c[0]))
    if det == 0:
        raise ValueError("a singular 3 x 3 matrix")
    cof = [[b[1] * c[2] - b[2] * c[1], a[2] * c[1] - a[1] * c[2], a[1] * b[2] - a[2] * b[1]],
           [b[2] * c[0] - b[0] * c[2], a[0] * c[2] - a[2] * c[0], a[2] * b[0] - a[0] * b[2]],
           [b[0] * c[1] - b[1] * c[0], a[1] * c[0] - a[0] * c[1], a[0] * b[1] - a[1] * b[0]]]
    return [[cof[i][j] / det for j in range(3)] for i in range(3)]


def _rows_times(m, rows) -> List[List[float]]:
    """``m · rows`` (``rows`` a 3 x 3 matrix by rows)."""
    return [[sum(m[i][k] * rows[k][j] for k in range(3)) for j in range(3)] for i in range(3)]


# --- files ------------------------------------------------------------------------------------------------------

def read_text(path: Optional[Path]) -> Optional[str]:
    """The file's text (undecodable bytes replaced), or None when it cannot be read."""
    if path is None:
        return None
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            return fh.read()
    except (OSError, ValueError, TypeError):
        return None


def job_log(out: Path) -> Optional[Path]:
    """The newest ``<stem>-<digits>.o`` beside ``out`` (the exact stem, digits only; PL-E's ``-o <job>-%J.o``)."""
    out = Path(out)
    pattern = re.compile(re.escape(out.stem) + r"-(\d+)\.o")
    found = []
    try:
        for p in out.parent.glob(glob.escape(out.stem) + "-*.o"):
            m = pattern.fullmatch(p.name)
            if m and p.is_file():
                found.append((p.stat().st_mtime, int(m.group(1)), p))
    except OSError:
        return None
    return max(found)[2] if found else None


def sidecar_of(path: Path) -> Dict[str, Any]:
    """The run record ``<stem>.mace.json`` beside ``path``; ``ValueError`` with RF1's text when it is missing or
    unreadable (LK38)."""
    path = Path(path)
    side = path.with_name(path.stem + ".mace.json")
    try:
        with open(side, encoding="utf-8") as fh:
            record = json.load(fh)
    except (OSError, ValueError):
        raise ValueError(caps.rf1(path.stem)) from None
    if not isinstance(record, dict) or not isinstance(record.get("lammps"), dict):
        raise ValueError(caps.rf1(path.stem))
    return record


def detect_version(text: str) -> Optional[str]:
    """LK27: ``LAMMPS (2 Aug 2023 - Update 2)`` -> ``"2Aug2023_update2"``; or the version in a module name
    (``LAMMPS/2Aug2023_update2-foss-2023a-kokkos``)."""
    if not isinstance(text, str):
        return None
    m = _VERSION_BANNER.search(text)
    if m:
        return "%s%s%s" % (int(m.group(1)), m.group(2), m.group(3)) + ("_update%s" % m.group(4) if m.group(4) else "")
    m = _VERSION_MODULE.search(text)
    return m.group(1) if m else None


def _upto_end(text: str) -> str:
    """The log up to the end of its ``Total wall time:`` line: the template's trailer lines after it (PL-E's
    ``MACE: <n> files in <dir>``, ``submitlammps.sh``) are never read as LAMMPS output (§1.2)."""
    m = _WALL.search(text)
    if not m:
        return text
    end = text.find("\n", m.end())
    return text if end < 0 else text[:end + 1]


# --- the input script -------------------------------------------------------------------------------------------

def thermo_styles(text: str) -> List[Tuple[str, ...]]:
    """The ``thermo_style custom`` keyword lists of an input script (or of a log's echoed commands), in order."""
    return [tuple(m.group(1).split()) for m in _STYLE.finditer(text or "")]


def ftol_of(lmp: str) -> Optional[float]:
    """The force tolerance of the run's own ``minimize etol ftol maxiter maxeval`` line (the user's value)."""
    m = _MINIMIZE.search(lmp or "")
    return float(m.group(2)) if m else None


def run_steps(lmp: str) -> Optional[int]:
    """The MD ``run N`` (N > 0) of the input script."""
    steps = [int(m.group(1)) for m in _RUN.finditer(lmp or "")]
    positive = [n for n in steps if n > 0]
    return positive[0] if positive else None


def timestep_ps(lmp: str) -> float:
    m = _TIMESTEP.search(lmp or "")
    return float(m.group(1)) if m else METAL_TIMESTEP_PS


def dump_stride(lmp: str) -> Optional[int]:
    m = _DUMP.search(lmp or "")
    return int(m.group(1)) if m else None


def box_relax_tol_bar(lmp: str) -> Optional[float]:
    """The box-relaxation threshold of the writer's ``if "${mace_dev} > <tol>"`` line (bar; B5 "c")."""
    m = _BOX_TOL.search(lmp or "")
    return float(m.group(1)) if m else None


def kind_of(lmp: Optional[str], log: Optional[str]) -> Optional[str]:
    from mace.codes.lammps.backend import _kind_of_commands
    for text in (lmp, log):
        if text:
            kind = _kind_of_commands(text)
            if kind is not None:
                return kind
    return None


# --- the log (LK26) ---------------------------------------------------------------------------------------------

def _numbers(tokens: Sequence[str]) -> Optional[Tuple[float, ...]]:
    try:
        return tuple(float(t) for t in tokens)
    except ValueError:
        return None


def _wall_time_s(wall, text: str):
    """Seconds of "Total wall time: h:mm:ss"; a run under one second prints 0:00:00, and then the sum of its run
    blocks' "Loop time of" seconds; None when the log has no total (it did not end)."""
    if wall is None:
        return None
    total = int(wall.group(1)) * 3600 + int(wall.group(2)) * 60 + int(wall.group(3))
    if total == 0:
        loops = [float(x) for x in _LOOP_TIME.findall(text)]
        if loops:
            return sum(loops)
    return total


def parse_log(text: str, styles: Sequence[Tuple[str, ...]]) -> Dict[str, Any]:
    """Blocks, criterion, iterations, wall time, warnings, ``ERROR`` lines, the box-relaxation lines and the
    version of a LAMMPS log. A block starts at a header equal to one of ``styles`` (the colname names, or
    LAMMPS's default names of the same keywords) and ends at ``Loop time of``; rows are lines of numbers only
    with one value per column; a ``WARNING:`` line inside a block is collected; an unended block (a killed run)
    is kept with ``ended`` False."""
    text = _upto_end(text or "")
    headers = []
    for s, kw in enumerate(styles):
        headers.append((s, list(kw), "colname"))
        headers.append((s, [DEFAULT_NAMES.get(k, k) for k in kw], "default"))
    blocks: List[Dict[str, Any]] = []
    cur: Optional[Dict[str, Any]] = None
    for line in text.splitlines():
        if cur is None:
            tokens = line.split()
            if not tokens:
                continue
            for s, names, how in headers:
                if tokens == names:
                    cur = {"style": s, "columns": tuple(styles[s]), "names": how, "rows": [], "warnings": [],
                           "ended": False, "procs": None, "steps": None}
                    break
            continue
        if line.startswith("Loop time of"):
            m = _LOOP.match(line)
            if m:
                cur["procs"], cur["steps"] = int(m.group(1)), int(m.group(2))
            cur["ended"] = True
            blocks.append(cur)
            cur = None
            continue
        if line.startswith("WARNING:"):
            cur["warnings"].append(line[len("WARNING: "):].strip())
            continue
        tokens = line.split()
        if len(tokens) == len(cur["columns"]):
            row = _numbers(tokens)
            if row is not None:
                cur["rows"].append(row)
    if cur is not None:
        blocks.append(cur)
    warnings: List[str] = []
    for m in _WARNING.finditer(text):
        if m.group(1) not in warnings:
            warnings.append(m.group(1))
    iterations = [(int(m.group(1)), int(m.group(2))) for m in _ITERATIONS.finditer(text)]
    criteria = [m.group(1) for m in _CRITERION.finditer(text)]
    wall = _WALL.search(text)
    procs = [b["procs"] for b in blocks if b["procs"] is not None]
    return {"banner": bool(_BANNER.search(text[:65536])), "version": detect_version(text[:65536]),
            "blocks": blocks, "criteria": criteria, "stop_criterion": criteria[-1] if criteria else None,
            "iterations": sum(i for i, _ in iterations) if iterations else None,
            "force_evaluations": sum(e for _, e in iterations) if iterations else None,
            "wall_time_s": _wall_time_s(wall, text),
            "ended": wall is not None, "warnings": warnings[:MAX_WARNINGS],
            "errors": [m.group(0).strip() for m in _ERROR.finditer(text)],
            "box_relax_dev_bar": [float(m.group(1)) for m in _BOX_DEV.finditer(text)],
            "ranks": procs[-1] if procs else None}


def column(block: Mapping[str, Any], name: str) -> List[float]:
    i = list(block["columns"]).index(name)
    return [row[i] for row in block["rows"]]


def last_value(block: Optional[Mapping[str, Any]], name: str) -> Optional[float]:
    if not block or name not in block["columns"] or not block["rows"]:
        return None
    return block["rows"][-1][list(block["columns"]).index(name)]


# --- dumps and data files ---------------------------------------------------------------------------------------

def _box_rows(lo_hi: Mapping[str, float]) -> List[List[float]]:
    """The box rows L (a, b, c in LAMMPS's frame) from xlo..zhi and the tilts."""
    return [[lo_hi["xhi"] - lo_hi["xlo"], 0.0, 0.0], [lo_hi["xy"], lo_hi["yhi"] - lo_hi["ylo"], 0.0],
            [lo_hi["xz"], lo_hi["yz"], lo_hi["zhi"] - lo_hi["zlo"]]]


def _dump_box(bounds: List[List[float]]) -> Dict[str, float]:
    """LK26: dump bounds to the box (doc Howto_triclinic)."""
    (xlb, xhb, *t1), (ylb, yhb, *t2), (zlb, zhb, *t3) = bounds
    xy, xz, yz = (t1[0] if t1 else 0.0), (t2[0] if t2 else 0.0), (t3[0] if t3 else 0.0)
    return {"xlo": xlb - min(0.0, xy, xz, xy + xz), "xhi": xhb - max(0.0, xy, xz, xy + xz),
            "ylo": ylb - min(0.0, yz), "yhi": yhb - max(0.0, yz), "zlo": zlb, "zhi": zhb,
            "xy": xy, "xz": xz, "yz": yz}


def dump_frames(text: str) -> List[Dict[str, Any]]:
    """Every frame of a LAMMPS ``custom`` dump: ``timestep``, ``box`` (LK26), ``columns``, ``atoms`` (by id: the
    row's values by column name; a dump with no ``id`` column by its row's place, 1 to N, which need not be the same
    atom in another frame)."""
    lines = (text or "").splitlines()
    frames: List[Dict[str, Any]] = []
    i, n = 0, len(lines)
    while i < n:
        if lines[i].strip() != "ITEM: TIMESTEP":
            i += 1
            continue
        try:
            step = int(lines[i + 1].split()[0])
            natoms = int(lines[i + 3].split()[0])
            bounds = [[float(x) for x in lines[i + 5 + k].split()] for k in range(3)]
            columns = lines[i + 8].split()[2:]
        except (IndexError, ValueError):
            break
        atoms: Dict[int, Dict[str, Any]] = {}
        rows = lines[i + 9:i + 9 + natoms]
        if len(rows) < natoms:
            break
        ids = "id" in columns
        for place, row in enumerate(rows, 1):
            values = dict(zip(columns, row.split()))
            atoms[int(values["id"]) if ids else place] = values
        frames.append({"timestep": step, "box": _dump_box(bounds), "columns": columns, "atoms": atoms})
        i += 9 + natoms
    return frames


def dump_timesteps(text: str) -> List[int]:
    """The timesteps of every complete frame of a dump."""
    return [f["timestep"] for f in dump_frames(text)]


_UNITS = re.compile(r"(?m)^[ \t]*units[ \t]+(\S+)")
_BOUNDS = re.compile(r"(?m)^ITEM: BOX BOUNDS(?:[ \t]+xy[ \t]+xz[ \t]+yz)?[ \t]+(\S+)[ \t]+(\S+)[ \t]+(\S+)")
_ATOMS_ITEM = re.compile(r"(?m)^ITEM: ATOMS[ \t]+(.*?)[ \t]*$")


def dump_has_elements(text: str) -> bool:
    """The dump's atoms carry an ``element`` column (and positions): it can be read without the run record."""
    m = _ATOMS_ITEM.search(text or "")
    cols = m.group(1).split() if m else []
    return "element" in cols and (all(c in cols for c in "xyz") or all(c + "u" in cols for c in "xyz"))


def dump_pbc(text: str) -> Tuple[bool, bool, bool]:
    """The periodic directions of a dump, from its first BOX BOUNDS flags (``pp`` periodic; anything else not)."""
    m = _BOUNDS.search(text or "")
    return tuple(m.group(k) == "pp" for k in (1, 2, 3)) if m else (True, True, True)


def frame_structure_alone(frame: Mapping[str, Any], pbc: Sequence[bool]):
    """One dump frame without a run record: the box as LAMMPS wrote it, the element names of the dump's own
    ``element`` column, positions unwrapped by the image flags where the dump has them. ``ValueError`` without an
    ``element`` column or with a name that is no element."""
    from mace.core.structure import Structure
    from mace.utils.formula import ELEMENTS
    L = _box_rows(frame["box"])
    numbers, positions = [], []
    for i in sorted(frame["atoms"]):
        a = frame["atoms"][i]
        el = a.get("element")
        if el not in ELEMENTS:
            raise ValueError("atom %d of the dump has no element name (%r)" % (i, el))
        numbers.append(ELEMENTS.index(el) + 1)
        x = [float(a["x"]), float(a["y"]), float(a["z"])] if "x" in a else [float(a["xu"]), float(a["yu"]), float(a["zu"])]
        k = [int(a.get("ix", 0)), int(a.get("iy", 0)), int(a.get("iz", 0))] if "x" in a else [0, 0, 0]
        positions.append(tuple(x[c] + k[0] * L[0][c] + k[1] * L[1][c] + k[2] * L[2][c] for c in range(3)))
    cell = [L[i] if pbc[i] else None for i in range(3)]
    return Structure.from_cell(numbers, positions, cell, pbc=tuple(bool(p) for p in pbc))


def dump_frames_alone(text: str, every: int = 1) -> Tuple[List[Dict[str, Any]], List[Any]]:
    """``dump_frames_of`` for a dump with no run record beside it whose atoms carry an ``element`` column: the
    complete frames ``kept_frames`` keeps (every ``every``-th from the first, and the last), with ``index``,
    ``count``, ``kind``, ``time_ps`` and ``energy_ev`` None (the run and its log are not known) and ``record``
    False."""
    from mace.core.trajectory import kept_frames
    allf = dump_frames(text)
    ks = kept_frames(len(allf), every)
    return _alone([allf[k] for k in ks], ks, len(allf), dump_pbc(text))


def _alone(records, ks, count: int, pbc, columns: bool = False) -> Tuple[List[Dict[str, Any]], List[Any]]:
    frames, structures = [], []
    for k, f in zip(ks, records):
        f.update(index=k, count=count, kind=None, time_ps=None, energy_ev=None, record=False)
        frames.append(f)
        s = _columns_structure_alone(f, pbc) if columns else None
        structures.append(s if s is not None else frame_structure_alone(f, pbc))
    return frames, structures


# --- a frame's structure built by its columns (the frames a viewer is sent) -------------------------------------------

def _rows(frame: Mapping[str, Any], ids) -> Optional[List[Mapping[str, Any]]]:
    """The atoms ``ids`` of a ``dump_frames`` record, each with every column its ATOMS line names; None when a row
    has fewer values (the per-atom code reads such a frame)."""
    names = len(set(frame["columns"]))
    rows = [frame["atoms"][i] for i in ids]
    return rows if all(len(a) == names for a in rows) else None


def _unwrapped_columns(frame: Mapping[str, Any], rows, images: bool):
    """x, y, z of ``rows`` (``xu yu zu`` where the dump has no ``x``) as numpy columns, and the image flags (0 where
    the dump has none, with ``xu yu zu``, or with ``images`` False): Python's ``float`` and ``int`` of each value,
    as the per-atom code converts them; None where a column is missing."""
    import numpy as np
    from operator import itemgetter
    cols = frame["columns"]
    names = ("x", "y", "z") if "x" in cols else ("xu", "yu", "zu")
    if not all(c in cols for c in names):
        return None
    x = [np.array(list(map(float, map(itemgetter(c), rows))), dtype=float) for c in names]
    k = []
    for c in ("ix", "iy", "iz"):
        if images and "x" in cols and c in cols:
            v = list(map(int, map(itemgetter(c), rows)))
            if v and max(map(abs, v)) > 2 ** 53:
                return None
            k.append(np.array(v, dtype=np.int64))
        else:
            k.append(np.zeros(len(rows), dtype=np.int64))
    return x, k


def _columns_structure_alone(frame: Mapping[str, Any], pbc: Sequence[bool]):
    """``frame_structure_alone``'s structure built by columns: the same numbers, and each position summed with numpy
    one column at a time in the order the per-atom code sums it (the same floats); None where that code would refuse
    the frame or read it otherwise (it then says why)."""
    import numpy as np
    from mace.core.structure import Structure
    from mace.utils.formula import ELEMENTS
    cols = frame["columns"]
    rows = _rows(frame, sorted(frame["atoms"])) if "element" in cols and frame["atoms"] else None
    if rows is None:
        return None
    names = [a["element"] for a in rows]
    z = {el: ELEMENTS.index(el) + 1 for el in set(names) if el in ELEMENTS}
    if len(z) != len(set(names)):
        return None
    try:
        got = _unwrapped_columns(frame, rows, True)
    except (ValueError, OverflowError):
        return None
    if got is None:
        return None
    (x, k), L = got, _box_rows(frame["box"])
    positions = np.column_stack([x[c] + k[0] * L[0][c] + k[1] * L[1][c] + k[2] * L[2][c] for c in range(3)])
    cell = [L[i] if pbc[i] else None for i in range(3)]
    return Structure.from_cell([z[e] for e in names], [tuple(p) for p in positions.tolist()], cell,
                               pbc=tuple(bool(p) for p in pbc))


def _columns_structure(run: "Run", frame: Mapping[str, Any]):
    """``frame_structure``'s structure built by columns, for a frame ``Run.checked`` passed: the same numbers,
    positions (the unwrap with the writer's wrap, then Rᵀ, each summed with numpy one column at a time in the order
    the per-atom code sums it: the same floats) and lattice; None where that code would read the frame otherwise."""
    import numpy as np
    fr = run.frame
    n = fr.M * fr.N
    if "x" not in frame["columns"] or len(fr.wrap) < n:
        return None
    rows = _rows(frame, range(1, n + 1))
    if rows is None:
        return None
    try:
        numbers = [fr.z_of_type[str(a["type"])] for a in rows]
        got = _unwrapped_columns(frame, rows, True)
    except (KeyError, ValueError, OverflowError):
        return None
    if got is None:
        return None
    (x, k), L = got, _box_rows(frame["box"])
    w = np.array(fr.wrap[:n], dtype=np.int64)
    k = [k[j] + w[:, j] for j in range(3)]
    u = [x[c] + k[0] * L[0][c] + k[1] * L[1][c] + k[2] * L[2][c] for c in range(3)]
    R = fr.R
    positions = np.column_stack([R[0][c] * u[0] + R[1][c] * u[1] + R[2][c] * u[2] for c in range(3)])
    s, _, _ = fr.structure(numbers, positions.tolist(), fr.supercell_lattice(frame["box"]), fold=False)
    return s


# --- the frame index of a dump (one streaming pass; no frame parsed) ------------------------------------------------

DUMP_INDEX_VERSION = 1
_TS = b"ITEM: TIMESTEP"
_ITEM_LINE = re.compile(rb"(?m)^[ \t\r\x0b\x0c]*ITEM:")
_TS_LINE = re.compile(rb"(?m)^[ \t\r\x0b\x0c]*ITEM: TIMESTEP[ \t\r\x0b\x0c]*$")


class DumpChanged(ValueError):
    """A dump's frame is no longer where its index says (the file was rewritten, not appended)."""


class DumpIndex:
    """The frames of a dump as one streaming pass found them, none parsed: per complete frame its byte ``offsets``
    (its ``ITEM: TIMESTEP`` line), its ``steps`` (TIMESTEP) and its ``natoms`` (three ``array('q')``: 24 bytes a
    frame), the first frame's nine header lines (``head``, for ``dump_has_elements`` and ``dump_pbc``), and the file's
    ``size`` and ``mtime_ns`` when it was read. Never written to disk."""

    __slots__ = ("path", "size", "mtime_ns", "offsets", "steps", "natoms", "head")

    def __init__(self, path, size, mtime_ns, offsets, steps, natoms, head):
        self.path, self.size, self.mtime_ns = str(path), size, mtime_ns
        self.offsets, self.steps, self.natoms, self.head = offsets, steps, natoms, head

    def __len__(self) -> int:
        return len(self.offsets)

    @property
    def nbytes(self) -> int:
        """Its size in memory, about (the GUI's parse cache counts it)."""
        return 24 * len(self.offsets) + len(self.head) + 256

    def same_file(self, st) -> bool:
        """``st`` (an ``os.stat`` result) is the file this index was built from: the same size and mtime."""
        return st.st_size == self.size and st.st_mtime_ns == self.mtime_ns


def _take_frame(fh, first: bytes):
    """The frame whose ``ITEM: TIMESTEP`` line ``first`` was just read from the binary ``fh``, read on from there:
    (TIMESTEP, atom count, its 9 + N lines) when it is complete, else None. Complete: its nine header lines and its
    N rows exist and end with a line end; the TIMESTEP, the atom count and the three box rows parse; no line after
    the first is an ``ITEM: TIMESTEP`` line and none of its value lines or rows starts with ``ITEM:`` (a reader
    inside a snapshot's write, or a killed run appended to: such a frame is not a frame, and the frames after it
    are)."""
    import itertools
    head = [first] + list(itertools.islice(fh, 8))
    if len(head) < 9:
        return None
    try:
        step, natoms = int(head[1].split()[0]), int(head[3].split()[0])
        if natoms < 0 or any(len([float(x) for x in head[j].split()]) < 2 for j in (5, 6, 7)):
            return None
    except (IndexError, ValueError):
        return None
    if any(head[j].strip() == _TS for j in (2, 4, 8)) or any(_ITEM_LINE.match(head[j]) for j in (1, 3, 5, 6, 7)):
        return None
    rows = list(itertools.islice(fh, natoms))
    if len(rows) < natoms or not (rows[-1] if rows else head[8]).endswith(b"\n"):
        return None
    if rows and _ITEM_LINE.search(b"".join(rows)):
        return None
    return step, natoms, head + rows


def _frame_at(fh, offset: int):
    """``_take_frame`` of the frame whose ``ITEM: TIMESTEP`` line starts at byte ``offset`` of ``fh``."""
    fh.seek(offset)
    first = fh.readline()
    return _take_frame(fh, first) if first.strip() == _TS else None


def _index_of(fh, path, base: Optional[DumpIndex] = None, start: int = 0) -> DumpIndex:
    """The index of the open binary dump ``fh`` (see ``DumpIndex``): every ``ITEM: TIMESTEP`` line that starts a
    complete frame (``_take_frame``), in the file's order; a frame that is not complete is skipped and the search
    goes on from the line after its first. ``base``: its frames kept as they are and the search begun at byte
    ``start``, the end of its last frame (``_fresh`` on a file that only grew)."""
    import itertools
    import os
    from array import array
    st = os.fstat(fh.fileno())
    offsets, steps, natoms = array("q"), array("q"), array("q")
    head, first_ts = b"", None
    if base is not None:
        offsets.extend(base.offsets)
        steps.extend(base.steps)
        natoms.extend(base.natoms)
        head, first_ts = base.head.encode("utf-8"), base.offsets[0]
    fh.seek(start)
    pos = start
    for line in fh:
        if line.strip() != _TS:
            pos += len(line)
            continue
        if first_ts is None:
            first_ts = pos
        got = _take_frame(fh, line)
        if got is None:                         # not a frame: search again from the line after its first
            pos += len(line)
            fh.seek(pos)
            continue
        offsets.append(pos)
        steps.append(got[0])
        natoms.append(got[1])
        if not head:
            head = b"".join(got[2][:9])
        pos += sum(len(x) for x in got[2])
    if not head and first_ts is not None:       # no complete frame: the first frame's header as far as it goes
        fh.seek(first_ts)
        head = b"".join(itertools.islice(fh, 9))
    if base is not None:
        return DumpIndex(path, st.st_size, st.st_mtime_ns, offsets, steps, natoms, base.head)
    return DumpIndex(path, st.st_size, st.st_mtime_ns, offsets, steps, natoms, head.decode("utf-8", errors="replace"))


def dump_index(path: Path) -> DumpIndex:
    """The frame index of the dump ``path``: one streaming pass in binary mode, no frame parsed. ``OSError`` when
    it cannot be read."""
    with open(path, "rb") as fh:
        return _index_of(fh, path)


def _fresh(fh, path, index: Optional[DumpIndex]) -> DumpIndex:
    """``index`` when it was built from the file ``fh`` holds now (its size and mtime), else a new one: when the file
    only grew and its last indexed frame is still at its offset with its TIMESTEP and atom count (a run appending),
    ``index`` extended from the end of that frame on (the bytes of that frame and of the new ones read); else the
    whole file indexed again (rewritten, cut, or changed in place)."""
    import os
    st = os.fstat(fh.fileno())
    if index is not None and index.same_file(st):
        return index
    if index is not None and len(index) and st.st_size > index.size:
        got = _frame_at(fh, index.offsets[-1])
        if got is not None and got[0] == index.steps[-1] and got[1] == index.natoms[-1]:
            return _index_of(fh, path, index, index.offsets[-1] + sum(len(x) for x in got[2]))
    return _index_of(fh, path)


def refreshed_index(path: Path, index: Optional[DumpIndex]) -> DumpIndex:
    """``_fresh`` of the dump ``path``: ``index`` itself, extended, or a new one. ``OSError`` when it cannot be
    read."""
    with open(path, "rb") as fh:
        return _fresh(fh, path, index)


def _record_at(fh, index: DumpIndex, k: int) -> Dict[str, Any]:
    """Frame ``k`` of the index read from ``fh`` (one seek) and parsed by ``dump_frames``: its record. ``DumpChanged``
    when the file no longer holds that frame there."""
    import itertools
    fh.seek(index.offsets[k])
    lines = list(itertools.islice(fh, 9 + index.natoms[k]))
    try:
        same = lines[0].strip() == _TS and int(lines[1].split()[0]) == index.steps[k]
    except (IndexError, ValueError):
        same = False
    got = dump_frames(b"".join(lines).decode("utf-8", errors="replace")) if same else []
    if not got:
        raise DumpChanged("%s changed while it was read" % Path(index.path).name)
    return got[0]


def _records(fh, path, index: DumpIndex, every: int):
    """(index, kept frames, their records) of the dump ``fh``; a file rewritten under the index is indexed once
    more and read again, then ``DumpChanged`` stands."""
    from mace.core.trajectory import kept_frames
    return _records_at(fh, path, index, lambda n: kept_frames(n, every))


def _records_at(fh, path, index: DumpIndex, which):
    """(index, frames, their records): ``which`` is the frames' list or a function of the frame count giving it."""
    for again in (False, True):
        index = _fresh(fh, path, index)
        ks = which(len(index)) if callable(which) else list(which)
        try:
            return index, ks, [_record_at(fh, index, k) for k in ks]
        except DumpChanged:
            if again:
                raise
            index = _index_of(fh, path)


def dump_last_frame(path: Path) -> Tuple[str, Optional[str]]:
    """(the dump's head, the text of its last complete frame or None), read without the rest of the file: the first
    frame's nine header lines, then the file's end backwards in blocks (64 KiB, doubled while no complete frame is
    found) to the last ``ITEM: TIMESTEP`` line that starts a complete frame (``_frame_at``: the frame the index
    ends with). ``OSError`` when it cannot be read."""
    import itertools
    import os
    with open(path, "rb") as fh:
        size = os.fstat(fh.fileno()).st_size
        block, tried, last = 1 << 16, size + 1, None
        while last is None:
            start = max(0, size - block)
            fh.seek(max(0, start - 1))
            data = fh.read(size - max(0, start - 1))
            lead = 1 if start > 0 else 0       # the byte before the block: a line starts there only after a line end
            for m in reversed(list(_TS_LINE.finditer(data, lead))):
                off = start - lead + m.start()
                if off >= tried or (m.start() > 0 and data[m.start() - 1:m.start()] != b"\n"):
                    continue
                got = _frame_at(fh, off)
                if got is not None:
                    last = got
                    break
            tried = start
            if start == 0:
                break
            block *= 2
        head = _head_of(fh)
    text = None if last is None else b"".join(last[2]).decode("utf-8", errors="replace")
    return head, text


def _head_of(fh) -> str:
    """The nine lines from the first ``ITEM: TIMESTEP`` line of the binary ``fh`` (its first frame's header)."""
    import itertools
    fh.seek(0)
    for line in fh:
        if line.strip() == _TS:
            return b"".join([line] + list(itertools.islice(fh, 8))).decode("utf-8", errors="replace")
    return ""


def dump_head(path: Path) -> str:
    """The dump's first frame's nine header lines (``_head_of``); ``OSError`` when it cannot be read."""
    with open(path, "rb") as fh:
        return _head_of(fh)


def dump_frame(path: Path, k: int = -1, index: Optional[DumpIndex] = None) -> Tuple[str, Optional[Dict[str, Any]]]:
    """(the dump's head, ``dump_frames``'s record of its frame ``k`` or None when it has no complete frame), with
    Python's list semantics for ``k`` (negative counts from the end; ``IndexError`` out of range): the last frame by
    ``dump_last_frame`` (the rest of the file unread), any other through the frame index (``index`` or one pass).
    ``OSError`` when it cannot be read."""
    path = Path(path)
    if k == -1:
        head, text = dump_last_frame(path)
        got = dump_frames(text) if text is not None else []
        return head, (got[0] if got else None)
    with open(path, "rb") as fh:
        idx = _fresh(fh, path, index)
        if not len(idx):
            return idx.head, None
        idx, _, recs = _records_at(fh, path, idx, lambda n: [range(n)[k]])
        return idx.head, recs[0]


def dump_atoms(head: str) -> Optional[int]:
    """The atom count of a dump's head (its first frame's ``NUMBER OF ATOMS``), or None."""
    lines = (head or "").splitlines()
    try:
        return int(lines[3].split()[0])
    except (IndexError, ValueError):
        return None


def dump_run(path: Path) -> "Run":
    """The run of the dump ``path``: ``<name>.log`` beside ``<name>.lammpstrj`` or ``<name>_final.lammpstrj``."""
    path = Path(path)
    stem = path.name[:-len(".lammpstrj")] if path.name.endswith(".lammpstrj") else path.stem
    if stem.endswith("_final"):
        stem = stem[:-len("_final")]
    return Run(path.with_name(stem + ".log"))


def dump_frames_of(path: Path, every: int = 1, *, index: Optional[DumpIndex] = None, stream: bool = False,
                   at: Optional[Sequence[int]] = None, energies=None, columns: bool = False):
    """The frames of a run's dump (``<name>.lammpstrj`` or ``<name>_final.lammpstrj``; the run is ``<name>.log``
    beside it), read once through its frame index (``dump_index``; ``index``: one built before, used while the file
    is the one it was built from): the complete frames ``kept_frames`` keeps (every ``every``-th from the first, and
    the last): (frames, structures). A frame is ``dump_frames``'s record (parsed only when kept) with ``index`` (in
    the file), ``count`` (the file's complete frames), ``kind`` (the run's: SP, OPT, MD), ``time_ps`` (the timestep
    times the input's ``timestep``) and ``energy_ev`` (the log's ``pe`` at that step, the simulated cell, with
    ``units metal``; None where the log has none); a structure is ``frame_structure`` of it (element names from the
    run record). ``stream``: an iterator of (frame, structure), one frame held at a time. ``ValueError`` when the
    run record is missing or does not match the dump; ``OSError`` when the dump cannot be read. ``at``: those frames
    of the file instead (each from 0 to the frame count less one; ``IndexError`` beyond). ``energies``: the run's
    ``run_energies`` read before (the log is then not read). ``columns``: each structure built from the frame's
    columns with numpy where the frame allows it (``_columns_structure``): the same structure."""
    path = Path(path)
    every = max(1, int(every))
    run = dump_run(path)
    if stream:
        return _frames_streamed(path, every, index, run)
    from mace.core.trajectory import kept_frames
    which = (lambda n: kept_frames(n, every)) if at is None else [int(k) for k in at]
    record = run.path(".mace.json").is_file()
    if record:
        run.frame                                   # the record first: no frame without its element names
    with open(path, "rb") as fh:
        idx = _fresh(fh, path, index)
        if not record:
            if dump_has_elements(idx.head):
                # no run record: a dump that names its elements is read alone (no energies, no times)
                idx, ks, recs = _records_at(fh, path, idx, which)
                return _alone(recs, ks, len(idx), dump_pbc(idx.head), columns)
            run.frame                               # any other keeps RF1: no frame without its element names
        idx, ks, frames = _records_at(fh, path, idx, which)
    for k, f in zip(ks, frames):
        f["index"] = k
    return frames, _with_run(frames, run, len(idx), path, energies, columns)


def _with_run(frames, run: "Run", count: int, path: Path, energies=None, columns: bool = False) -> List[Any]:
    """Each kept frame's ``count``, ``kind``, ``time_ps`` and ``energy_ev`` from the run (``energies``: its
    ``run_energies`` read before), checked against its record (``Run.checked``); their structures."""
    pe, dt, kind = energies if energies is not None else _run_energies(run)
    structures = []
    for f in frames:
        f.update(count=count, kind=kind, time_ps=f["timestep"] * dt, energy_ev=pe.get(f["timestep"]))
        run.checked(f["atoms"], path.name)
        s = _columns_structure(run, f) if columns else None
        structures.append(s if s is not None else frame_structure(run, f))
    return structures


def _run_energies(run: "Run"):
    """(the log's ``pe`` by step with ``units metal``, the input's timestep in ps, the run's kind)."""
    inp = run.lmp or run.log
    dt = timestep_ps(inp)
    units = _UNITS.search(inp or "")
    pe: Dict[int, float] = {}
    if units and units.group(1) == "metal":         # eV (doc units); any other style: no energy, not a guess
        for block in run.blocks():
            if "step" in block["columns"] and "pe" in block["columns"]:
                for s, e in zip(column(block, "step"), column(block, "pe")):
                    pe.setdefault(int(s), e)
    return pe, dt, run.kind


def run_energies(run: "Run"):
    """(the log's ``pe`` by step with ``units metal``, the input's timestep in ps, the run's kind): what
    ``dump_frames_of`` gives each frame, read once for many requests (its ``energies``)."""
    return _run_energies(run)


def dump_unwrapped(head: str) -> bool:
    """The positions the reader gives for this dump are unwrapped: its ATOMS line holds image flags beside ``x y z``
    (``ix iy iz``), or unwrapped coordinates (``xu yu zu``) and no ``x``. Else an atom that crossed the box is where
    the box put it back."""
    m = _ATOMS_ITEM.search(head or "")
    cols = m.group(1).split() if m else []
    if "x" in cols:
        return all(c in cols for c in ("ix", "iy", "iz"))
    return all(c in cols for c in ("xu", "yu", "zu"))


def dump_has_ids(head: str) -> bool:
    """The dump's ATOMS line holds an ``id`` column: the same atom can be found in every frame."""
    m = _ATOMS_ITEM.search(head or "")
    return "id" in (m.group(1).split() if m else [])


def atom_ids_key(atoms: Mapping[int, Any]) -> str:
    """A short key of a frame's atom ids (the keys of its ``atoms``): two frames of one dump hold the same atoms when
    their keys are equal (the page compares two frames only then)."""
    import zlib
    return "%08x" % zlib.crc32(",".join(str(int(i)) for i in sorted(atoms)).encode())


def steps_summary(steps: Sequence[int]):
    """A dump's TIMESTEPs for the page: ``{"first", "stride"}`` when they run evenly (one frame: stride 0), else the
    list itself."""
    steps = [int(s) for s in steps]
    if not steps:
        return []
    stride = steps[1] - steps[0] if len(steps) > 1 else 0
    if all(b - a == stride for a, b in zip(steps, steps[1:])) and (stride > 0 or len(steps) == 1):
        return {"first": steps[0], "stride": stride}
    return steps


def nearest_frame(steps: Sequence[int], timestep: int) -> Optional[int]:
    """The frame (from 0) whose TIMESTEP is nearest ``timestep``: a tie goes to the earlier frame, and a TIMESTEP
    that a restarted dump holds twice to the first frame that holds it (the frames are scanned in the file's order);
    None when ``timestep`` lies before the smallest TIMESTEP or after the largest."""
    if not len(steps) or not min(steps) <= timestep <= max(steps):
        return None
    best, gap = 0, abs(int(steps[0]) - timestep)
    for k, s in enumerate(steps):
        d = abs(int(s) - timestep)
        if d < gap:
            best, gap = k, d
    return best


def _frames_streamed(path: Path, every: int, index: Optional[DumpIndex], run: "Run"):
    """``dump_frames_of(stream=True)``: (frame, structure) of each kept frame, read and parsed one at a time."""
    from mace.core.trajectory import kept_frames
    record = run.path(".mace.json").is_file()
    if record:
        run.frame
    with open(path, "rb") as fh:
        idx = _fresh(fh, path, index)
        alone = not record and dump_has_elements(idx.head)
        if alone:
            pbc = dump_pbc(idx.head)
        else:
            run.frame
            pe, dt, kind = _run_energies(run)
        for k in kept_frames(len(idx), every):
            f = _record_at(fh, idx, k)
            if alone:
                frames, structures = _alone([f], [k], len(idx), pbc)
                yield frames[0], structures[0]
                continue
            f.update(index=k, count=len(idx), kind=kind, time_ps=f["timestep"] * dt, energy_ev=pe.get(f["timestep"]))
            run.checked(f["atoms"], path.name)
            yield f, frame_structure(run, f)


def read_data_file(text: str) -> Dict[str, Any]:
    """A data file's box and ``Atoms # full`` lines (``id mol type q x y z [nx ny nz]``, doc read_data)."""
    box = {"xlo": 0.0, "xhi": 0.0, "ylo": 0.0, "yhi": 0.0, "zlo": 0.0, "zhi": 0.0, "xy": 0.0, "xz": 0.0, "yz": 0.0}
    atoms: Dict[int, Dict[str, Any]] = {}
    lines = (text or "").splitlines()
    i = 0
    while i < len(lines):
        tokens = lines[i].split("#")[0].split()
        if len(tokens) == 4 and tokens[2:] in (["xlo", "xhi"], ["ylo", "yhi"], ["zlo", "zhi"]):
            box[tokens[2]], box[tokens[3]] = float(tokens[0]), float(tokens[1])
        elif len(tokens) == 6 and tokens[3:] == ["xy", "xz", "yz"]:
            box["xy"], box["xz"], box["yz"] = (float(t) for t in tokens[:3])
        elif tokens[:1] == ["Atoms"]:
            i += 1
            while i < len(lines) and not lines[i].strip():
                i += 1
            while i < len(lines) and lines[i].strip():
                t = lines[i].split("#")[0].split()
                img = [int(x) for x in t[7:10]] if len(t) >= 10 else [0, 0, 0]
                atoms[int(t[0])] = {"type": t[2], "x": t[4], "y": t[5], "z": t[6],
                                    "ix": img[0], "iy": img[1], "iz": img[2]}
                i += 1
            continue
        i += 1
    return {"box": box, "atoms": atoms}


# --- MACE's frame (LK10) ----------------------------------------------------------------------------------------

class Frame:
    """The writer's record of a run (the sidecar's ``lammps`` object, LK5) and the transform back."""

    def __init__(self, record: Mapping[str, Any]):
        lk = record["lammps"]
        self.periodicity = int(record.get("periodicity", 3))
        self.pbc = tuple(i < self.periodicity for i in range(3))
        self.n = [int(x) for x in lk["supercell"]]
        self.M = int(lk.get("multiplicity") or self.n[0] * self.n[1] * self.n[2])
        self.N = int(lk["n_input_atoms"])
        self.R = [[float(x) for x in row] for row in lk["rotation"]]
        self.U = [[float(x) for x in row] for row in lk["basis"]]
        self.flip_c = bool(lk.get("flip_c"))
        self.wrap = [[int(x) for x in w] for w in lk["wrap"]]
        self.seed = lk.get("seed")
        from mace.utils.formula import ELEMENTS
        self.z_of_type = {str(t["type"]): ELEMENTS.index(t["element"]) + 1 for t in lk["type_map"]}

    def copies(self) -> List[Tuple[int, int, int]]:
        """``ase.Atoms.repeat`` order (LK14): copy c = (c1 n2 + c2) n3 + c3 holds ids c·N + i + 1."""
        n = self.n
        return [(c1, c2, c3) for c1 in range(n[0]) for c2 in range(n[1]) for c3 in range(n[2])]

    def supercell_lattice(self, box: Mapping[str, float]) -> List[List[float]]:
        """The supercell vectors in MACE's frame (``n · input vectors``): Rᵀ · L, then U⁻¹ and the flip undone
        (non-periodic rows are zero)."""
        L = _box_rows(box)
        reduced = [_rt(self.R, L[i]) if self.pbc[i] else [0.0, 0.0, 0.0] for i in range(3)]
        rows = _rows_times(_inv3(self.U), reduced)
        if self.flip_c:
            rows[2] = [-x for x in rows[2]]
        return [rows[i] if self.pbc[i] else [0.0, 0.0, 0.0] for i in range(3)]

    def positions(self, atoms: Mapping[int, Mapping[str, Any]], box: Mapping[str, float]) -> List[List[float]]:
        """Every written atom's position in MACE's frame, unwrapped per atom (LK10), by id order."""
        L = _box_rows(box)
        out = []
        for q in range(self.M * self.N):
            a = atoms[q + 1]
            x = [float(a["x"]), float(a["y"]), float(a["z"])]
            img = [int(a.get("ix", 0)), int(a.get("iy", 0)), int(a.get("iz", 0))]
            w = self.wrap[q]
            k = [img[j] + w[j] for j in range(3)]
            unwrapped = [x[c] + k[0] * L[0][c] + k[1] * L[1][c] + k[2] * L[2][c] for c in range(3)]
            out.append(_rt(self.R, unwrapped))
        return out

    def numbers(self, atoms: Mapping[int, Mapping[str, Any]]) -> List[int]:
        return [self.z_of_type[str(atoms[q + 1]["type"])] for q in range(self.M * self.N)]

    def forces(self, atoms: Mapping[int, Mapping[str, Any]]) -> Optional[List[List[float]]]:
        """Every written atom's force in MACE's frame (f = Rᵀ · f_L), or None when the file has none."""
        if not atoms or "fx" not in next(iter(atoms.values())):
            return None
        return [_rt(self.R, [float(atoms[q + 1][c]) for c in ("fx", "fy", "fz")]) for q in range(self.M * self.N)]

    def fold_deviation(self, positions, lattice) -> float:
        """The largest minimum-image distance between a copy and copy 0 translated by c · A (LK17)."""
        A = [[x / self.n[i] for x in lattice[i]] for i in range(3)]
        basis = [lattice[i] if self.pbc[i] else [1.0 if j == i else 0.0 for j in range(3)] for i in range(3)]
        inv = _inv3(basis)
        worst = 0.0
        for ci, c in enumerate(self.copies()):
            shift = [c[0] * A[0][k] + c[1] * A[1][k] + c[2] * A[2][k] for k in range(3)]
            for i in range(self.N):
                p, p0 = positions[ci * self.N + i], positions[i]
                d = [p[k] - p0[k] - shift[k] for k in range(3)]
                f = [sum(d[k] * inv[k][j] for k in range(3)) for j in range(3)]
                for j in range(3):
                    if self.pbc[j]:
                        r = round(f[j])
                        d = [d[k] - r * lattice[j][k] for k in range(3)]
                worst = max(worst, _norm(d))
        return worst

    def structure(self, numbers, positions, lattice, *, fold: bool):
        """The folded input cell (copy 0, the lattice divided by n) when ``fold`` and every copy matches,
        else the supercell with ``("supercell_copies", "n1 n2 n3")``; (structure, folded?, deviation)."""
        from mace.core.structure import Structure
        deviation = self.fold_deviation(positions, lattice) if fold else None
        if fold and deviation <= FOLD_TOL:
            cell = [[x / self.n[i] for x in lattice[i]] if self.pbc[i] else None for i in range(3)]
            s = Structure.from_cell(numbers[:self.N], [tuple(p) for p in positions[:self.N]], cell, pbc=self.pbc)
            return s, True, deviation
        cell = [lattice[i] if self.pbc[i] else None for i in range(3)]
        s = Structure.from_cell(numbers, [tuple(p) for p in positions], cell, pbc=self.pbc)
        return s.with_provenance(("supercell_copies", " ".join(str(x) for x in self.n))), False, deviation


# --- a run ------------------------------------------------------------------------------------------------------

class Run:
    """The files of one LAMMPS run, read on first use (``out`` = ``<name>.log``)."""

    def __init__(self, out: Path):
        self.out = Path(out)
        self.stem = self.out.stem
        self.folder = self.out.parent
        self._cache: Dict[str, Any] = {}

    def path(self, suffix: str) -> Path:
        return self.folder / (self.stem + suffix)

    def text(self, suffix: str) -> Optional[str]:
        key = "text" + suffix
        if key not in self._cache:
            self._cache[key] = read_text(self.path(suffix))
        return self._cache[key]

    @property
    def log(self) -> str:
        return self.text(".log") or ""

    @property
    def lmp(self) -> Optional[str]:
        return self.text(".lmp")

    @property
    def screen(self) -> str:
        return self.text(".screen") or ""

    @property
    def job_log(self) -> str:
        if "job_log" not in self._cache:
            self._cache["job_log"] = read_text(job_log(self.out)) or ""
        return self._cache["job_log"]

    @property
    def record(self) -> Dict[str, Any]:
        if "record" not in self._cache:
            self._cache["record"] = sidecar_of(self.out)
        return self._cache["record"]

    @property
    def frame(self) -> Frame:
        """The record's ``Frame``; one ``ValueError`` for a record that lacks a key or holds a wrong value (LK30)."""
        if "frame" not in self._cache:
            record = self.record
            try:
                self._cache["frame"] = Frame(record)
            except (KeyError, IndexError, TypeError, ValueError) as exc:
                raise ValueError("%s.mace.json is not a usable LAMMPS run record (%s: %s)"
                                 % (self.stem, type(exc).__name__, exc)) from None
        return self._cache["frame"]

    def checked(self, atoms: Mapping[int, Any], source: str) -> Mapping[int, Any]:
        """``atoms`` when ``source`` holds the record's M · N atoms (ids 1 to M · N), else ``ValueError``."""
        fr = self.frame
        if set(atoms) != set(range(1, fr.M * fr.N + 1)):
            raise ValueError("%s holds %d atoms, but %s.mace.json says %d (%d copies of %d)"
                             % (source, len(atoms), self.stem, fr.M * fr.N, fr.M, fr.N))
        return atoms

    @property
    def styles(self) -> List[Tuple[str, ...]]:
        return thermo_styles(self.lmp) if self.lmp else thermo_styles(self.log)

    @property
    def kind(self) -> Optional[str]:
        return kind_of(self.lmp, self.log)

    @property
    def parsed(self) -> Dict[str, Any]:
        if "parsed" not in self._cache:
            self._cache["parsed"] = parse_log(self.log, self.styles)
        return self._cache["parsed"]

    def blocks(self, style: Optional[int] = None) -> List[Dict[str, Any]]:
        return [b for b in self.parsed["blocks"] if style is None or b["style"] == style]

    def final_block(self) -> Optional[Dict[str, Any]]:
        """The ended block of the script's last ``thermo_style`` (SP, OPT, MD: the final ``run 0``)."""
        styles = self.styles
        if not styles:
            return None
        got = [b for b in self.blocks(len(styles) - 1) if b["ended"] and b["rows"]]
        return got[-1] if got else None

    def run_block(self) -> Optional[Dict[str, Any]]:
        """MD: the block of the first ``thermo_style`` (the ``run N`` block)."""
        if self.kind != "MD" or len(self.styles) < 2:
            return None
        got = self.blocks(0)
        return got[0] if got else None

    def final_atoms(self) -> Optional[Tuple[Dict[int, Dict[str, Any]], Dict[str, float], str]]:
        """(atoms, box, source) of the final structure: ``<name>_final.data`` (image flags), else the last frame of
        ``<name>_final.lammpstrj``; None when the run wrote neither."""
        data = read_text(self.path("_final.data"))
        if data:
            d = read_data_file(data)
            if d["atoms"]:
                return d["atoms"], d["box"], self.stem + "_final.data"
        dump = read_text(self.path("_final.lammpstrj"))
        frames = dump_frames(dump) if dump else []
        if frames:
            return frames[-1]["atoms"], frames[-1]["box"], self.stem + "_final.lammpstrj"
        return None

    def final_forces(self) -> Optional[List[List[float]]]:
        """Every written atom's final force in MACE's frame, from ``<name>_final.lammpstrj``."""
        if "forces" not in self._cache:
            dump = read_text(self.path("_final.lammpstrj"))
            frames = dump_frames(dump) if dump else []
            atoms = self.checked(frames[-1]["atoms"], self.stem + "_final.lammpstrj") if frames else None
            self._cache["forces"] = self.frame.forces(atoms) if frames else None
        return self._cache["forces"]

    def fmax_atom(self) -> Optional[float]:
        """X13: the largest per-atom force norm over every written atom (eV/Å)."""
        forces = self.final_forces()
        return max(_norm(f) for f in forces) if forces else None


# --- the members ------------------------------------------------------------------------------------------------

def final_structure_of(run: Run):
    """(structure or None, folded?, fold deviation, source file)."""
    got = run.final_atoms()
    if got is None:
        return None, False, None, None
    atoms, box, source = got
    fr = run.frame
    positions = fr.positions(run.checked(atoms, source), box)
    s, folded, dev = fr.structure(fr.numbers(atoms), positions, fr.supercell_lattice(box), fold=True)
    return s, folded, dev, source


def final_structure(out: Path):
    """LK27: the final structure in MACE's frame, folded to the input cell (LK17), else the supercell with the
    ``supercell_copies`` pair; None when the run wrote no final structure."""
    return final_structure_of(Run(out))[0]


def input_structure(inp: Path):
    """LK27: ``<name>.data`` + the run record, folded to the input cell."""
    inp = Path(inp)
    record = sidecar_of(inp)
    text = read_text(inp.with_suffix(".data"))
    if not text:
        raise ValueError("%s has no data file %s" % (inp.name, inp.with_suffix(".data").name))
    d = read_data_file(text)
    fr = Frame(record)
    s, _, _ = fr.structure(fr.numbers(d["atoms"]), fr.positions(d["atoms"], d["box"]),
                           fr.supercell_lattice(d["box"]), fold=True)
    return s


def _per_cell(run: Run, block) -> Dict[str, Any]:
    """LK16: energies per input cell, pressure and stress (3D), the 2D stress per area (LC4); both stresses in
    MACE's frame."""
    fr = run.frame
    out: Dict[str, Any] = {"energy_ev": None, "energy_per_atom_ev": None, "per_term_ev": None,
                           "pressure_gpa": None, "stress_gpa": None, "stress_2d_gpa_a": None, "volume_a3": None}
    pe = last_value(block, "pe")
    if pe is None:
        return out
    out["energy_ev"] = pe / fr.M
    out["energy_per_atom_ev"] = pe / (fr.M * fr.N)
    out["per_term_ev"] = {name: last_value(block, kw) / fr.M for kw, name in TERMS
                          if last_value(block, kw) is not None}
    comps = [last_value(block, k) for k in ("pxx", "pyy", "pzz", "pxy", "pxz", "pyz")]
    vol = last_value(block, "vol")
    P = None
    if None not in comps:                       # the pressure tensor in MACE's frame: Rᵀ · P_L · R
        xx, yy, zz, xy, xz, yz = comps
        PL = [[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]]
        R = fr.R
        P = [[sum(R[k][i] * PL[k][m] * R[m][j] for k in range(3) for m in range(3)) for j in range(3)]
             for i in range(3)]
    if fr.periodicity == 3:
        press = last_value(block, "press")
        out["pressure_gpa"] = bar_to_gpa(press) if press is not None else None
        out["volume_a3"] = vol / fr.M if vol is not None else None
        if P is not None:
            out["stress_gpa"] = [[bar_to_gpa(P[i][j]) for j in range(3)] for i in range(3)]
    elif fr.periodicity == 2 and P is not None and vol is not None:
        got = run.final_atoms()
        if got is not None:
            box = got[1]
            area = (box["xhi"] - box["xlo"]) * (box["yhi"] - box["ylo"])
            lz = vol / area
            out["stress_2d_gpa_a"] = [[bar_to_gpa(P[i][j]) * lz for j in range(2)] for i in range(2)]
    return out


def _forces_per_atom(run: Run):
    """(per input atom: the mean over its M copies; the largest copy deviation from the mean)."""
    forces = run.final_forces()
    if forces is None:
        return None, None
    fr = run.frame
    mean, spread = [], 0.0
    for i in range(fr.N):
        copies = [forces[c * fr.N + i] for c in range(fr.M)]
        m = [sum(f[k] for f in copies) / fr.M for k in range(3)]
        mean.append(m)
        spread = max([spread] + [_norm([f[k] - m[k] for k in range(3)]) for f in copies])
    return mean, spread


def facts(out: Path):
    """LK27: ``RunFacts`` of a finished run, with the values PL-G stores in ``raw`` (per input cell, LK16)."""
    from mace.codes.lammps import classify
    from mace.core.run import Outcome, RunFacts
    run = Run(out)
    verdict = classify.analyze(run)
    parsed, fr = run.parsed, run.frame
    values = _per_cell(run, run.final_block())
    structure, folded, deviation, source = final_structure_of(run)
    flags = dict(verdict["flags"])
    if structure is not None and not folded and run.kind in ("SP", "OPT"):
        flags["supercell_not_folded"] = True
    forces, spread = _forces_per_atom(run)
    raw = {"stop_criterion": parsed["stop_criterion"], "iterations": parsed["iterations"],
           "force_evaluations": parsed["force_evaluations"], "fmax_atom_ev_per_a": run.fmax_atom(),
           "multiplicity": fr.M, "supercell": list(fr.n), "n_input_atoms": fr.N, "warnings": parsed["warnings"],
           "copy_force_spread_ev_per_a": spread, "forces_ev_per_a": forces, "ranks": parsed["ranks"],
           "per_term_ev": values["per_term_ev"], "energy_per_atom_ev": values["energy_per_atom_ev"],
           "pressure_gpa": values["pressure_gpa"], "stress_gpa": values["stress_gpa"],
           "stress_2d_gpa_a": values["stress_2d_gpa_a"], "volume_a3": values["volume_a3"],
           "box_relax_max_dev_bar": parsed["box_relax_dev_bar"][-1] if parsed["box_relax_dev_bar"] else None,
           "wall_time_s": parsed["wall_time_s"], "version": parsed["version"], "fold_deviation_a": deviation,
           "final_structure_file": source, "flags": flags}
    return RunFacts(outcome=Outcome(verdict["outcome"]), calc_kind=run.kind, error_class=verdict["error_class"],
                    energy_ev=values["energy_ev"], final_structure=structure, scf_cycles=None, raw=raw)


# --- the dynamics facet (LK27) ----------------------------------------------------------------------------------

def _run_of(handle) -> Run:
    """A ``RunHandle``'s output: ``<work_dir>/<job_name>.log``."""
    return Run(Path(handle.work_dir) / (handle.job_name + ".log"))


def trajectory_of(handle, index: Optional[DumpIndex] = None):
    """``TrajectoryRef`` of an MD run's ``<name>.lammpstrj``; None for SP/OPT or without a dump frame. The frames
    and their TIMESTEPs are the dump's frame index (``index``: one built before, else one pass), no frame parsed."""
    from mace.core.trajectory import TrajectoryRef, sha256_file
    run = _run_of(handle)
    if run.kind != "MD":
        return None
    path = run.path(".lammpstrj")
    try:
        steps = list((index if index is not None else dump_index(path)).steps)
    except OSError:
        return None
    if not steps:
        return None
    dt = timestep_ps(run.lmp)
    # the dump's own spacing when its TIMESTEPs are evenly spaced (a thinned dump keeps every n-th frame), else the
    # input's dump line (REV-P1-A 25)
    gaps = {b - a for a, b in zip(steps, steps[1:])}
    stride = gaps.pop() if len(gaps) == 1 else (dump_stride(run.lmp) or 0)
    return TrajectoryRef(path=str(path), fmt=TRAJ_FMT, sha256=sha256_file(path), n_frames=len(steps),
                         time_ps=(steps[0] * dt, steps[-1] * dt), stride_fs=stride * dt * PS_TO_FS,
                         pbc=run.frame.pbc, variable_cell=False, code=CODE)


def frame_structure(run: Run, frame: Mapping[str, Any]):
    """One dump frame as the supercell ``Structure`` (unwrapped, ``supercell_copies`` always set)."""
    fr = run.frame
    s, _, _ = fr.structure(fr.numbers(frame["atoms"]), fr.positions(frame["atoms"], frame["box"]),
                           fr.supercell_lattice(frame["box"]), fold=False)
    return s


def frame(handle, i: int, index: Optional[DumpIndex] = None):
    """Dump frame ``i`` (T2: ``core.trajectory.frame`` normalizes the index and adds the provenance), the one frame
    read through the dump's frame index (``index``: one built before, else one pass)."""
    from mace.core.trajectory import frame as core_frame
    run = _run_of(handle)
    path = run.path(".lammpstrj")
    if index is None and run.kind == "MD":
        try:
            index = dump_index(path)
        except OSError:
            index = None
    ref = trajectory_of(handle, index)
    if ref is None:
        raise ValueError("LAMMPS run %s has no trajectory" % handle.job_name)

    def reader(_ref, k):
        with open(path, "rb") as fh:
            idx, _, recs = _records_at(fh, path, index, [k])
        return frame_structure(run, recs[0])
    return core_frame(ref, i, reader)


def thermo_series(handle):
    """``FrameSummary`` of the MD run block (the whole simulated system; the final extra row kept)."""
    from mace.core.trajectory import FrameSummary
    run = _run_of(handle)
    block = run.run_block()
    if block is None or not block["rows"]:
        raise ValueError("LAMMPS run %s has no MD thermo block" % handle.job_name)
    keys = [("potential_energy_ev", "pe", None), ("kinetic_energy_ev", "ke", None), ("energy_ev", "etotal", None),
            ("temperature_k", "temp", None)]
    if run.frame.periodicity == 3:
        keys += [("pressure_gpa", "press", bar_to_gpa), ("volume_a3", "vol", None),
                 ("density_g_cm3", "density", None)]
    series = {}
    for key, kw, conv in keys:
        if kw in block["columns"]:
            values = column(block, kw)
            series[key] = tuple(conv(v) if conv else v for v in values)
    return FrameSummary(time_ps=tuple(column(block, "time")), series=series)


def md_intent_from_input(inp: Path):
    """``MDIntent`` from the input script's lines (and the record's MACE seed): Langevin with
    ``friction_per_fs = 1 / (damp_ps · 1000)``, Nosé-Hoover with no friction, as the writer's ``_md_intent``."""
    from mace.core.dynamics import MDIntent
    inp = Path(inp)
    lmp = read_text(inp)
    if not lmp or kind_of(lmp, None) != "MD":
        raise ValueError("%s is not a LAMMPS MD input" % inp.name)
    record = sidecar_of(inp)
    lang, nvt = _LANGEVIN.search(lmp), _NVT.search(lmp)
    if lang:
        thermostat, t, damp = "langevin", float(lang.group(1)), float(lang.group(3))
    elif nvt:
        thermostat, t, damp = "nose-hoover", float(nvt.group(1)), None
    else:
        raise ValueError("%s has no NVT thermostat line" % inp.name)
    seed = record["lammps"].get("seed")
    return MDIntent(ensemble="nvt", thermostat=thermostat, temperature_k=t,
                    timestep_fs=timestep_ps(lmp) * PS_TO_FS, steps=run_steps(lmp), stride=dump_stride(lmp),
                    seed=int(seed) if seed is not None else None,
                    friction_per_fs=1.0 / (damp * PS_TO_FS) if damp is not None else None)


# --- the canonical extxyz writer (LK29) -------------------------------------------------------------------------

def _g(x: float) -> str:
    text = format(float(x), ".15g")
    return "0" if text == "-0" else text


def write_extxyz(frames, path: Path, *, info_per_frame: Optional[Sequence[Mapping[str, Any]]] = None) -> Path:
    """``<name>_traj.extxyz`` (MD) or ``<name>.final.extxyz`` (SP/OPT): per frame the atom count, then
    ``Lattice`` (a non-periodic axis as ``0 0 0``; none for 0D), ``Properties`` (``forces`` only when the frame's
    info holds ``forces``), ``pbc`` and the info keys (``step``, ``time_ps``, ``energy``, ``temperature_k``, as
    given; a text value quoted), then one line per atom in MACE's frame; floats ``%.15g``. ``info_per_frame`` None:
    ``frames`` gives (structure, info) pairs, each written as it comes (the same bytes)."""
    if info_per_frame is not None:
        if len(info_per_frame) != len(frames):
            raise ValueError("write_extxyz: %d frames and %d info entries" % (len(frames), len(info_per_frame)))
        chunks = ["\n".join(_extxyz_lines(s, info)) + "\n" for s, info in zip(frames, info_per_frame)]
    else:
        chunks = ("\n".join(_extxyz_lines(s, info)) + "\n" for s, info in frames)
    path = Path(path)
    wrote = False
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        for chunk in chunks:
            fh.write(chunk)
            wrote = True
        if not wrote:
            fh.write("\n")
    return path


def _extxyz_lines(s, info) -> List[str]:
    """One frame of ``write_extxyz``: its lines."""
    from mace.utils.formula import ELEMENTS
    lines: List[str] = []
    info = dict(info)
    forces = info.pop("forces", None)
    head = []
    if any(s.pbc):
        vectors = [v if v is not None else (0.0, 0.0, 0.0) for v in s.lattice]
        head.append('Lattice="%s"' % " ".join(_g(x) for v in vectors for x in v))
    props = "species:S:1:pos:R:3" + (":forces:R:3" if forces is not None else "")
    head.append("Properties=%s" % props)
    head.append('pbc="%s"' % " ".join("T" if b else "F" for b in s.pbc))
    for key, value in info.items():
        if value is None:
            continue
        if isinstance(value, str):
            head.append('%s="%s"' % (key, value))
        else:
            head.append("%s=%s" % (key, value if isinstance(value, int) and not isinstance(value, bool)
                                   else _g(value)))
    lines.append(str(len(s.numbers)))
    lines.append(" ".join(head))
    for q, (z, p) in enumerate(zip(s.numbers, s.positions)):
        row = [ELEMENTS[z - 1]] + [_g(x) for x in p]
        if forces is not None:
            row += [_g(x) for x in forces[q]]
        lines.append(" ".join(row))
    return lines
