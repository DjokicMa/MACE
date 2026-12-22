"""Carrier concentrations of a molecule in a periodic box (Marcus, round 27 item 14 "c").

A molecule run as a 3D CRYSTAL cell (a box with vacuum around it) gets the
outputs of the derived property ``carrier_concentration`` like any insulator.
They stay stored; the Properties tab of the GUI (``gui/properties_routes``)
and ``mace database --action properties`` both mark them with :data:`NOTE`
when the structure has no periodic axis by the one vacuum rule,
``mace.core.dimensionality.detect`` (at least ``DIM_VACUUM_A``, 5 Å, of empty
space between atom surfaces along every lattice vector; covalent radii of
``mace.preopt.structure_util._covalent``, as ``preopt.core.vacuum_axes`` uses).

A DOSS run stores no lattice or positions, so the structure is read from a
CRYSTAL output: the run's own ``.out`` (the properties header's lattice and
``ATOM N.AT. SHELL X(A) Y(A) Z(A)`` table), else the same material's other
runs (an SCF/OPT output's last ``CARTESIAN COORDINATES - PRIMITIVE CELL``).
No structure, or no ASE for the radii: unknown, nothing is marked.

Standard library at import (the GUI server and ``mace_cli`` import it);
numpy, ASE and the registry are imported inside the functions.
"""
from __future__ import annotations

import os
import re
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

#: the mark both surfaces show beside each carrier value of a molecule in a box (the ruling's words)
NOTE = "molecule in a periodic box: not meaningful"
#: the derived property whose outputs are marked
OWNER = "carrier_concentration"

_NUM = r"[-+]?\d+\.\d*(?:[EeDd][-+]?\d+)?"
_LATTICE = re.compile(r"DIRECT LATTICE VECTORS? (?:CARTESIAN )?COMPONENTS \(ANGSTROM\)[^\n]*\n"
                      r"(?:\s*X\s+Y\s+Z\s*\n)?"
                      rf"((?:\s*{_NUM}\s+{_NUM}\s+{_NUM}\s*\n){{3}})")
# a properties run's header (DOSS, BAND, ...): N.AT. is the atomic number (CRYSTAL's 2xx ECP numbers too)
_PROP_HEAD = re.compile(r"ATOM\s+N\.AT\.\s+SHELL\s+X\(A\)\s+Y\(A\)\s+Z\(A\)")
_PROP_ROW = re.compile(rf"^\s*\d+\s+(\d+)\s+[A-Za-z]{{1,2}}\s+\d+\s+({_NUM})\s+({_NUM})\s+({_NUM})")
# an SCF/OPT run's geometry
_SCF_HEAD = re.compile(r"CARTESIAN COORDINATES - PRIMITIVE CELL")
_SCF_ROW = re.compile(rf"^\s*\d+\s+(\d+)\s+[A-Za-z]{{1,2}}\s+({_NUM})\s+({_NUM})\s+({_NUM})\s*$")

_CACHE: Dict[Tuple[str, int, int], Optional[bool]] = {}


def is_carrier_key(name: str) -> bool:
    """Whether database key ``name`` is an output of ``carrier_concentration``."""
    from mace.properties import registry
    try:
        owner = registry.owner_of(name)
    except Exception:           # boundary: a registry that cannot load marks nothing
        return False
    return bool(owner is not None and owner.name == OWNER)


def _table(lines: List[str], head: re.Pattern, row: re.Pattern) -> Optional[Tuple[List[int], List[List[float]]]]:
    """The last table under ``head``: (atomic numbers, Cartesian rows), skipping the star/header lines."""
    start = None
    for n, line in enumerate(lines):
        if head.search(line):
            start = n
    if start is None:
        return None
    numbers: List[int] = []
    cart: List[List[float]] = []
    for line in lines[start + 1:start + 6]:     # the rows begin within the next few lines (stars, header)
        if row.match(line):
            break
        start += 1
    for line in lines[start + 1:]:
        m = row.match(line)
        if not m:
            break
        numbers.append(int(m.group(1)))
        cart.append([float(m.group(i).replace("D", "E").replace("d", "e")) for i in (2, 3, 4)])
    return (numbers, cart) if numbers else None


def structure_of_output(path) -> Optional[Tuple[List[List[float]], List[List[float]], List[int]]]:
    """(cell, Cartesian positions, atomic numbers) of the CRYSTAL output at ``path`` (Å), else None: the
    last lattice block with the properties header's atom table, or an SCF/OPT output's last Cartesian
    table. Never raises."""
    try:
        with open(path, "r", errors="replace") as fh:
            text = fh.read()
    except (OSError, TypeError, ValueError):
        return None
    cell = None
    for m in _LATTICE.finditer(text):
        cell = [[float(v.replace("D", "E").replace("d", "e")) for v in ln.split()]
                for ln in m.group(1).strip().splitlines()]
    if cell is None:
        return None
    lines = text.splitlines()
    got = _table(lines, _PROP_HEAD, _PROP_ROW) or _table(lines, _SCF_HEAD, _SCF_ROW)
    if got is None:
        return None
    numbers, cart = got
    return cell, cart, numbers


def molecule_in_output(path) -> Optional[bool]:
    """True: the structure of the output at ``path`` has vacuum along all three lattice vectors (a
    molecule in a periodic box); False: it has a periodic axis; None: unknown (no structure, no ASE).
    Cached by (real path, mtime, size)."""
    from mace.utils.recorded_files import may_open
    if not may_open(path):
        return None
    try:
        st = os.stat(path)
        key = (os.path.realpath(path), st.st_mtime_ns, st.st_size)
    except (OSError, TypeError, ValueError):
        return None
    if key in _CACHE:
        return _CACHE[key]
    s = structure_of_output(path)
    out: Optional[bool] = None
    if s is not None:
        cell, cart, numbers = s
        try:
            from mace.core.dimensionality import DIM_VACUUM_A, detect
            from mace.preopt.structure_util import _covalent
            out = not any(detect(cell, cart, _covalent(numbers), DIM_VACUUM_A))
        except ImportError:     # no ASE: no radii, no verdict
            out = None
        except ValueError:      # a singular or malformed cell
            out = None
    _CACHE[key] = out
    return out


def molecule_in_box(paths: Iterable) -> Optional[bool]:
    """The verdict of the first output in ``paths`` that gives one (see :func:`molecule_in_output`)."""
    for p in paths:
        if not p:
            continue
        got = molecule_in_output(p)
        if got is not None:
            return got
    return None


def outputs_of(conn, calc_id, material_id) -> List[str]:
    """The run's own output, then the same material's other runs' outputs (latest first), from a
    materials.db connection."""
    out: List[str] = []
    if calc_id is not None:
        row = conn.execute("SELECT output_file FROM calculations WHERE calc_id = ?", (calc_id,)).fetchone()
        if row and row[0]:
            out.append(row[0])
    if material_id is not None:
        from mace.core.screen_rows import runs_sql      # runs, not machine-learned pre-screens
        for (f,) in conn.execute("SELECT output_file FROM calculations WHERE material_id = ? AND calc_id IS NOT ? "
                                 f"AND {runs_sql(conn)} ORDER BY completed_at DESC, calc_id", (material_id, calc_id)):
            if f and f not in out:
                out.append(f)
    return out


def marks_for(conn, rows: Sequence[Tuple[object, object, str]]) -> Dict[object, Optional[bool]]:
    """{calc_id: molecule in a box?} for the runs among ``rows`` ((calc_id, material_id, property name))
    that hold a carrier value; the other runs are not looked at."""
    verdict: Dict[object, Optional[bool]] = {}
    for calc_id, material_id, name in rows:
        if calc_id in verdict or not is_carrier_key(name):
            continue
        verdict[calc_id] = molecule_in_box(outputs_of(conn, calc_id, material_id))
    return verdict


def note(name: str, molecule: Optional[bool]) -> Optional[str]:
    """:data:`NOTE` for a carrier key of a molecule in a box, else None."""
    return NOTE if molecule and is_carrier_key(name) else None
