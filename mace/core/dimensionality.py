"""Dimensionality labels, the carried-value rule and detection from a geometry (CORE contract §1.6).

``DIM_LABELS`` is the single definition of the stored ``materials.dimensionality`` values
(``mace.core.structure`` re-exports it); ``NEUTRAL_LABELS`` are the code-neutral names shown in new
prompts, the CLI and the GUI. ``periodicity_from`` puts a carried value first (decision 23).

Stdlib only. This module imports nothing from ``mace.core.structure`` (that module imports
``DIM_LABELS`` from here). ``detect`` finds the periodic axes of a geometry from its vacuum (decision 4;
ingestion only).
"""
import math
from typing import Callable, Optional, Tuple

__all__ = ["DIM_LABELS", "NEUTRAL_LABELS", "pbc_for", "periodicity_from", "detect", "gaps", "free_gap",
           "DIM_VACUUM_A"]

# Stored materials.dimensionality values (the only place these literals may appear in mace/core).
DIM_LABELS = {3: "CRYSTAL", 2: "SLAB", 1: "POLYMER", 0: "MOLECULE"}
NEUTRAL_LABELS = {3: "3D", 2: "2D", 1: "1D", 0: "0D"}

_PBC = {3: (True, True, True), 2: (True, True, False), 1: (True, False, False),
        0: (False, False, False)}


def pbc_for(periodicity: int) -> Tuple[bool, bool, bool]:
    """Periodic flags of the canonical frame: 3 -> TTT, 2 -> TTF, 1 -> TFF, 0 -> FFF."""
    if type(periodicity) is not int or periodicity not in _PBC:
        raise ValueError("periodicity must be 0, 1, 2 or 3, got %r" % (periodicity,))
    return _PBC[periodicity]


def periodicity_from(carried: Optional[int], *,
                     read: Optional[Callable[[], Optional[int]]] = None) -> Tuple[Optional[int], str]:
    """``(value, origin)`` with origin ``"carried"``, ``"read"`` or ``"unknown"``.

    A carried value always wins and ``read`` is then never called (decision 23); otherwise ``read()``
    supplies the value, and without a value from either the result is ``(None, "unknown")``.
    """
    if carried is not None:
        pbc_for(carried)
        return carried, "carried"
    if read is not None:
        value = read()
        if value is not None:
            pbc_for(value)
            return value, "read"
    return None, "unknown"


def _vector(v) -> Tuple[float, float, float]:
    if v is None or len(v) != 3:
        raise ValueError("a lattice vector needs three numbers, got %r" % (v,))
    return float(v[0]), float(v[1]), float(v[2])


def _cross(u, v):
    return (u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0])


def _dot(u, v) -> float:
    return u[0] * v[0] + u[1] * v[1] + u[2] * v[2]


# Å of empty space between atom surfaces (the gap minus the covalent radii of the two atoms that bound it)
# that makes an axis non-periodic: 1.1.6's ``mace calc``/``mace preopt`` value (A3, M-1, 2026-10-30).
DIM_VACUUM_A = 5.0
# Å: atoms whose heights along a face normal differ by no more than this lie in one plane (free_gap)
PLANE_TOL_A = 1e-6


def free_gap(x, radii, d: float) -> float:
    """The widest empty slab along one cell face's normal, in Å: the gap between neighboring planes of atoms
    minus how far each plane reaches into it, never below 0. ``x`` holds each atom's height along the normal in
    ``[0, d)``, ``radii`` its radius, ``d`` the cell's height along the normal. Atoms whose heights differ by no
    more than ``PLANE_TOL_A`` form one plane, which reaches out by its largest radius, so the value does not
    depend on the order of atoms at one height (F456-212: an unstable sort's tie order moved it with the numpy
    version and the CPU). The last gap wraps through the cell face. Stdlib only (CORE C1)."""
    x = [float(v) for v in x]
    r = [float(v) for v in radii]
    order = sorted(range(len(x)), key=x.__getitem__)          # sorted() is stable
    heights, reach = [], []
    for h, rad in ((x[i], r[i]) for i in order):
        if heights and h - heights[-1] <= PLANE_TOL_A:
            reach[-1] = max(reach[-1], rad)
        else:
            heights.append(float(h))
            reach.append(float(rad))
    free = [heights[i + 1] - heights[i] - reach[i] - reach[i + 1] for i in range(len(heights) - 1)]
    free.append(heights[0] + d - heights[-1] - reach[0] - reach[-1])
    return float(max(max(free), 0.0))


def detect(cell, positions, radii, vacuum_A: float = DIM_VACUUM_A) -> Tuple[bool, bool, bool]:
    """Periodic flags ``(a, b, c)`` from the vacuum in a geometry (decision 4; ingestion only, never on a
    handoff, CORE I1).

    ``cell``, ``positions`` and ``radii`` as ``gaps`` takes them; axis i is non-periodic when its surface gap
    (``gaps``) is at least ``vacuum_A`` (no rounding): vacuum along one vector is 2D, along two 1D, along all
    three 0D. A ``vacuum_A`` that is not a finite positive number raises ``ValueError``, as does anything
    ``gaps`` refuses.
    """
    try:
        vac = float(vacuum_A)
    except (TypeError, ValueError):
        raise ValueError("vacuum_A must be a finite number > 0, got %r" % (vacuum_A,)) from None
    if not math.isfinite(vac) or vac <= 0:
        raise ValueError("vacuum_A must be a finite number > 0, got %r" % (vacuum_A,))
    ga, gb, gc = gaps(cell, positions, radii)
    return not ga >= vac, not gb >= vac, not gc >= vac


def gaps(cell, positions, radii) -> Tuple[float, float, float]:
    """The surface gap per lattice vector ``(a, b, c)`` in Å: the widest empty width between atom surfaces.

    ``cell`` is three lattice vectors (Å), ``positions`` Cartesian Å (a sequence of rows, possibly empty;
    ``None`` is refused) and ``radii`` one covalent radius per atom (Å; the caller's table, so this module
    holds none). Per lattice vector i, operation for operation with ``mace.preopt.core._gaps``: n is the
    unit normal of the face spanned by the other two vectors and d the cell's height along n; the atoms'
    heights ``(r . n) mod d``, sorted, leave gaps between neighbors and the wrap gap ``x0 + d - xn``; each
    gap's free width is the gap minus the radii of its two bounding atoms, and the axis's surface gap is
    the widest free width, at least 0 (the whole height d when there are no atoms). A missing vector, a
    singular cell (``|det| < 1e-12``), positions that are not rows of three numbers, or ``radii`` not one
    per atom raises ``ValueError``. numpy is imported inside the function (C1).
    """
    if cell is None or len(cell) != 3:
        raise ValueError("cell must be three lattice vectors, got %r" % (cell,))
    try:
        a = tuple(_vector(v) for v in cell)
    except TypeError:
        raise ValueError("cell must be three lattice vectors, got %r" % (cell,)) from None
    det = _dot(a[0], _cross(a[1], a[2]))
    if not math.isfinite(det) or abs(det) < 1e-12:
        raise ValueError("the cell is singular (det %r)" % (det,))
    if positions is None:
        raise ValueError("positions must be a sequence of Cartesian rows (possibly empty), got None")
    try:
        pos = [_vector(p) for p in positions]
        rad = [float(r) for r in radii]
    except TypeError:
        raise ValueError("positions must be rows of three numbers and radii numbers, got %r, %r"
                         % (positions, radii)) from None
    if len(rad) != len(pos):
        raise ValueError("radii must give one radius per atom: %d radii for %d positions" % (len(rad), len(pos)))
    import numpy as np
    cell_a = np.array(a, dtype=float)
    xyz = np.array(pos, dtype=float).reshape(-1, 3)
    rad_a = np.array(rad, dtype=float)
    vol = abs(np.linalg.det(cell_a))
    out = []
    for i in range(3):
        j, k = (i + 1) % 3, (i + 2) % 3
        cr = np.cross(cell_a[j], cell_a[k])
        n = cr / np.linalg.norm(cr)
        d = vol / np.linalg.norm(cr)          # the cell's height along n
        if len(xyz) == 0:
            out.append(float(d))
            continue
        x = (xyz @ n) % d
        out.append(free_gap(x, rad_a, d))
    return out[0], out[1], out[2]
