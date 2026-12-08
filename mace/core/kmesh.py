"""k-point meshes as code-neutral values (CORE §4).

A ``KMesh`` is a Monkhorst-Pack style grid with its shift and, when known, the cell it refers to.
``grid_from_spacing`` turns a reciprocal spacing (1/Å, 2π included) into a grid with the same rule
as the 1.1.6 transport mesh: n_i = ceil(|b_i| / spacing - 1e-9), at least 1 (K2, parity, not
sharing). ``map_kmesh`` carries a parent's mesh to a child's cell (K4). ``POLICIES`` names the
four k-point rules MACE uses; their implementations are registered by the code that owns them.
``scf_density`` is the pure, code-neutral rule of the policy of that name (lengths in, mesh out).

Standard library only; nothing here knows any code's keywords or modules.
"""
from __future__ import annotations

import math
import operator
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

if TYPE_CHECKING:  # annotations only: no run-time import of mace.core.structure
    from mace.core.structure import PBC, Vec3

SAME_CELL_TOL = 1e-5          # Å, per component of every periodic vector (K4)
_SLACK = 1e-9                 # the transport rule's slack (K2); never change it
# A length within this fraction above a grid step counts as that step: the same cell in another basis
# differs by rounding (4e-7 Å, 2e-7 of hBN's 2.5 Å), and two cells that differ by less than
# SAME_CELL_TOL (1e-5 Å, 4e-6 of 2.5 Å) are the same cell; one more k point on an axis needs 1/n more.
_ROUNDING = 1e-6


# ---------------------------------------------------------------------------- validation helpers
def _is_int(x: Any) -> bool:
    return type(x) is int


def _int_triple(value: Any, what: str) -> Tuple[int, int, int]:
    if type(value) is not tuple or len(value) != 3 or not all(_is_int(v) for v in value):
        raise ValueError(f"K1: {what} must be a tuple of three ints, got {value!r}")
    return value


def _check_cell(cell: Any) -> None:
    if cell is None:
        return
    if type(cell) is not tuple or len(cell) != 3:
        raise ValueError(f"K1: cell must be None or a tuple of three rows, got {cell!r}")
    for row in cell:
        if row is None:
            continue
        if (type(row) is not tuple or len(row) != 3 or not all(type(v) is float for v in row)
                or not all(math.isfinite(v) for v in row)):
            raise ValueError(f"K1: each cell row must be None or a tuple of three finite floats, got {row!r}")


def _coerce_cell(cell: Any) -> Optional[Tuple[Optional[Tuple[float, float, float]], ...]]:
    """A cell given as rows (lists, tuples, numpy rows or None) as a tuple of float tuples."""
    if cell is None:
        return None
    rows = list(cell)
    if len(rows) != 3:
        raise ValueError(f"a cell has three rows, got {len(rows)}")
    out = []
    for row in rows:
        if row is None:
            out.append(None)
            continue
        vals = tuple(float(v) for v in row)
        if len(vals) != 3:
            raise ValueError(f"a cell row has three components, got {len(vals)}")
        out.append(vals)
    return tuple(out)


def _coerce_pbc(pbc: Any) -> Tuple[bool, bool, bool]:
    vals = tuple(pbc)
    if len(vals) != 3:
        raise ValueError(f"pbc has three entries, got {vals!r}")
    for v in vals:
        if not isinstance(v, bool) and type(v).__name__ not in ("bool_", "bool"):
            raise ValueError(f"pbc entries are booleans, got {v!r}")
    return tuple(bool(v) for v in vals)


# ---------------------------------------------------------------------------- KMesh
@dataclass(frozen=True)
class KMesh:
    """A k-point grid; hashable (no mapping fields).

    ``grid``: >= 1 on each axis and 1 on every non-periodic axis. ``shift``: 0 Γ-centered, 1 half a
    step; 0 on non-periodic axes. ``cell``: the cell (Å rows, ``None`` for an unknown row) the grid
    refers to. ``spacing``: 1/Å with 2π, max_i |b_i| / n_i over periodic axes. ``gilat``: a
    code-native secondary grid, never carried to another mesh by ``map_kmesh``. ``rule``:
    ``"<code>:<rule>"`` set by the code that built it, or ``"spacing:<x>"``.
    """
    grid: Tuple[int, int, int]
    shift: Tuple[int, int, int] = (0, 0, 0)
    cell: Optional[Tuple[Optional["Vec3"], Optional["Vec3"], Optional["Vec3"]]] = None
    pbc: "PBC" = (True, True, True)
    spacing: Optional[float] = None
    gilat: Optional[int] = None
    rule: str = ""

    def __post_init__(self):
        grid = _int_triple(self.grid, "grid")
        shift = _int_triple(self.shift, "shift")
        if type(self.pbc) is not tuple or len(self.pbc) != 3 or not all(type(p) is bool for p in self.pbc):
            raise ValueError(f"K1: pbc must be a tuple of three bools, got {self.pbc!r}")
        for i, n in enumerate(grid):
            if n < 1:
                raise ValueError(f"K1: grid[{i}] = {n} is below 1")
        for i, s in enumerate(shift):
            if s not in (0, 1):
                raise ValueError(f"K1: shift[{i}] = {s} is not 0 or 1")
        for i, periodic in enumerate(self.pbc):
            if not periodic and grid[i] != 1:
                raise ValueError(f"K1: grid[{i}] = {grid[i]} on a non-periodic axis (must be 1)")
            if not periodic and shift[i] != 0:
                raise ValueError(f"K1: shift[{i}] = {shift[i]} on a non-periodic axis (must be 0)")
        if self.spacing is not None:
            if type(self.spacing) is not float or not math.isfinite(self.spacing) or self.spacing <= 0:
                raise ValueError(f"K1: spacing must be None or a finite float > 0, got {self.spacing!r}")
        if self.gilat is not None and (not _is_int(self.gilat) or self.gilat < 1):
            raise ValueError(f"K1: gilat must be None or an int >= 1, got {self.gilat!r}")
        if type(self.rule) is not str:
            raise ValueError(f"K1: rule must be a str, got {self.rule!r}")
        _check_cell(self.cell)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "grid": list(self.grid),
            "shift": list(self.shift),
            "cell": None if self.cell is None else [None if r is None else list(r) for r in self.cell],
            "pbc": list(self.pbc),
            "spacing": self.spacing,
            "gilat": self.gilat,
            "rule": self.rule,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "KMesh":
        """The inverse of ``to_dict``; numpy scalars and lists are coerced to builtin ints, floats
        and tuples first (C3b)."""
        def ints(v):
            return tuple(_as_int(x) for x in v)
        spacing = data.get("spacing")
        gilat = data.get("gilat")
        return cls(grid=ints(data["grid"]),
                   shift=ints(data.get("shift", (0, 0, 0))),
                   cell=_coerce_cell(data.get("cell")),
                   pbc=_coerce_pbc(data.get("pbc", (True, True, True))),
                   spacing=None if spacing is None else float(spacing),
                   gilat=None if gilat is None else _as_int(gilat),
                   rule=str(data.get("rule", "")))


def _as_int(x: Any) -> int:
    if isinstance(x, bool):
        raise ValueError(f"K1: expected an int, got {x!r}")
    return int(operator.index(x))


# ---------------------------------------------------------------------------- reciprocal lengths
def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _norm(a):
    return math.sqrt(_dot(a, a))


def _unit(a):
    n = _norm(a)
    return (a[0] / n, a[1] / n, a[2] / n)


def _row(row, i) -> Tuple[float, float, float]:
    if row is None:
        raise ValueError(f"reciprocal_lengths: the cell has no vector on periodic axis {i}")
    vals = tuple(float(v) for v in row)
    if len(vals) != 3 or not all(math.isfinite(v) for v in vals):
        raise ValueError(f"reciprocal_lengths: cell row {i} is not three finite numbers: {row!r}")
    return vals


def _completed_cell(cell, pbc: Sequence[bool]) -> List[Tuple[float, float, float]]:
    """The periodic rows of ``cell`` with every non-periodic row replaced by a unit vector orthogonal
    to the periodic ones (and to the other completion vectors)."""
    rows = list(cell) if cell is not None else [None, None, None]
    if len(rows) != 3:
        raise ValueError(f"reciprocal_lengths: a cell has three rows, got {len(rows)}")
    periodic = [i for i in range(3) if pbc[i]]
    vecs: List[Optional[Tuple[float, float, float]]] = [None, None, None]
    for i in periodic:
        vecs[i] = _row(rows[i], i)
        if _norm(vecs[i]) == 0.0:
            raise ValueError(f"reciprocal_lengths: cell row {i} is a zero vector")
    missing = [i for i in range(3) if not pbc[i]]
    if len(periodic) == 2:
        n = _cross(vecs[periodic[0]], vecs[periodic[1]])
        if _norm(n) == 0.0:
            raise ValueError("reciprocal_lengths: the two periodic vectors are parallel")
        vecs[missing[0]] = _unit(n)
    elif len(periodic) == 1:
        a = _unit(vecs[periodic[0]])
        # the Cartesian axis least aligned with a gives a well-conditioned orthogonal direction
        axis = min(range(3), key=lambda k: abs(a[k]))
        e = [0.0, 0.0, 0.0]
        e[axis] = 1.0
        u = _unit(_cross(a, tuple(e)))
        w = _unit(_cross(a, u))
        vecs[missing[0]], vecs[missing[1]] = u, w
    return vecs  # type: ignore[return-value]


def reciprocal_lengths(cell, pbc: "PBC") -> Tuple[float, float, float]:
    """|b_i| = 2π |a_j × a_k| / V (1/Å) on periodic axes, 0.0 elsewhere.

    ``cell`` holds three rows, each a 3-sequence (numpy rows are coerced with ``float()``) or
    ``None``. Rows on non-periodic axes are always ignored and replaced by unit vectors orthogonal to
    the periodic ones, so a 2D or 1D cell gives the reciprocal lengths of its periodic sub-lattice
    (2π |a_j| / area in a plane, 2π / |a| along a chain) whatever its formal out-of-plane rows hold.
    """
    pbc = _coerce_pbc(pbc)
    if not any(pbc):
        return (0.0, 0.0, 0.0)
    a = _completed_cell(cell, pbc)
    vol = abs(_dot(a[0], _cross(a[1], a[2])))
    if not vol > 0.0 or not math.isfinite(vol):
        raise ValueError("reciprocal_lengths: the periodic vectors span no volume")
    out = []
    for i in range(3):
        if pbc[i]:
            j, k = (i + 1) % 3, (i + 2) % 3
            out.append(2.0 * math.pi * _norm(_cross(a[j], a[k])) / vol)
        else:
            out.append(0.0)
    return tuple(out)


# ---------------------------------------------------------------------------- grids
def grid_from_spacing(recip_lengths: Sequence[float], spacing: float, pbc: "PBC") -> Tuple[int, int, int]:
    """n_i = max(1, ceil(|b_i| / spacing - 1e-9)) on periodic axes, 1 elsewhere (K2, K3), where a
    |b_i| / spacing at most 1e-6 of itself above a whole number counts as that number (``_ROUNDING``).

    ``recip_lengths`` are |b_i| in 1/Å with 2π (as ``reciprocal_lengths`` returns them) and
    ``spacing`` the largest allowed distance between k points along each b_i, in the same unit."""
    vals = list(recip_lengths)
    if len(vals) != 3:
        raise ValueError(f"K3: three reciprocal lengths are needed, got {len(vals)}")
    vals = [float(v) for v in vals]
    if not all(math.isfinite(v) for v in vals):
        raise ValueError(f"K3: a reciprocal length is not finite: {vals!r}")
    spacing = float(spacing)
    if not math.isfinite(spacing) or spacing <= 0:
        raise ValueError(f"K3: the spacing must be a finite number > 0, got {spacing!r}")
    pbc = _coerce_pbc(pbc)
    grid = []
    for b, periodic in zip(vals, pbc):
        if not periodic:
            grid.append(1)
            continue
        if b <= 0:
            raise ValueError(f"K3: a periodic reciprocal length must be > 0, got {b!r}")
        grid.append(max(1, int(math.ceil(b / spacing / (1.0 + _ROUNDING) - _SLACK))))
    return tuple(grid)


def spacing_of(mesh: KMesh) -> Optional[float]:
    """max_i |b_i| / n_i over the mesh's periodic axes (1/Å with 2π); None without a cell or a
    periodic axis."""
    if mesh.cell is None or not any(mesh.pbc):
        return None
    recip = reciprocal_lengths(mesh.cell, mesh.pbc)
    return max(recip[i] / mesh.grid[i] for i in range(3) if mesh.pbc[i])


# ---------------------------------------------------------------------------- the scf_density rule
# The real-space window: each periodic axis of length L gets the first factor k of _DENSITY_FACTORS
# with 40 < k * L < 80 Å; L >= 40 Å gets 1; an axis too short for every factor gets 12 (1 on a
# chain's single axis). The same rule as the existing deck writer's, pinned to it on real cells by
# tests/test_core_kmesh_scf_density.py.
_DENSITY_FACTORS = (2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15, 16, 18, 20, 24, 30, 36, 40, 45, 48, 60)
_DENSITY_WINDOW = (40.0, 80.0)        # Å
# Layer groups numbered as MACE's layer-group table (manual Appendix A.2 order: 16 is c2/m11 there,
# 18 in International Tables Vol. E): the centered rectangular ones, and the square and hexagonal ones.
_CENTERED_RECTANGULAR_LAYER_GROUPS = frozenset((10, 13, 16, 22, 26, 35, 36, 47, 48))
_SQUARE_OR_HEXAGONAL_LAYER_GROUPS = frozenset(range(49, 81))


def _density_factor(length: float) -> Optional[int]:
    if length >= _DENSITY_WINDOW[0]:
        return 1
    for k in _DENSITY_FACTORS:
        if _DENSITY_WINDOW[0] < k * length < _DENSITY_WINDOW[1]:
            return k
    return None


def _group_number(value: Any, top: int, what: str) -> Optional[int]:
    if value is not None and not (_is_int(value) and 1 <= value <= top):
        raise ValueError(f"scf_density: {what} must be None or an int from 1 to {top}, got {value!r}")
    return value


def _length(value: Any, axis: int) -> float:
    if isinstance(value, (bool, str)) or value is None:
        raise ValueError(f"scf_density: the length of periodic axis {axis} is not a number: {value!r}")
    v = float(value)
    if not math.isfinite(v) or v <= 0:
        raise ValueError(f"scf_density: the length of periodic axis {axis} must be finite and > 0, "
                         f"got {value!r}")
    return v


def scf_density(lengths: Sequence[Any], pbc: "PBC", space_group: Optional[int] = None,
                layer_group: Optional[int] = None) -> Tuple[int, int, int]:
    """The SCF mesh of the ``scf_density`` policy from the conventional cell's lengths |a_i| (Å).

    Each periodic axis gets its real-space window factor (``_DENSITY_FACTORS``); a non-periodic
    axis gets 1 and its length is ignored (it may be None). Periodicity comes from ``pbc`` only.

    Three periodic axes and ``space_group`` not None or 1: the factors above 1 are averaged
    (Python's ``round``: halves go to even) and raised to the next factor of the window list;
    cubic groups (195-230) take that value on every axis, tetragonal, trigonal and hexagonal ones
    (75-194) on the first two; orthorhombic ones (16-74) keep each axis's own factor.

    Two periodic axes and ``layer_group`` set: when the group's lattice is square, hexagonal or
    centered rectangular and the two in-plane factors differ, both take the larger one, and a
    centered rectangular group at least the factor of its primitive vector length
    sqrt(a² + b²) / 2 (a, b the two in-plane lengths), so directions the group makes equivalent
    never get different factors.

    ``space_group`` (1-230) and ``layer_group`` (1-80) are None or ints; None applies no symmetry
    step. Returns three ints >= 1.
    """
    pbc = _coerce_pbc(pbc)
    vals = list(lengths)
    if len(vals) != 3:
        raise ValueError(f"scf_density: three lengths are needed, got {len(vals)}")
    sg = _group_number(space_group, 230, "space_group")
    lg = _group_number(layer_group, 80, "layer_group")
    periodic = [i for i in range(3) if pbc[i]]
    for i in periodic:
        vals[i] = _length(vals[i], i)
    fallback = 1 if len(periodic) == 1 else 12
    grid = [1, 1, 1]
    for i in periodic:
        k = _density_factor(vals[i])
        grid[i] = fallback if k is None else k

    if len(periodic) == 3 and sg is not None and sg != 1:
        above = [k for k in grid if k > 1]
        if above:
            k_avg = round(sum(above) / len(above))
            k_avg = min([k for k in _DENSITY_FACTORS if k >= k_avg] or [k_avg])
            if 195 <= sg <= 230:
                grid = [k_avg, k_avg, k_avg]
            elif 75 <= sg <= 194:
                grid[0] = grid[1] = k_avg
            elif 16 <= sg <= 74:
                grid = [min([f for f in _DENSITY_FACTORS if f >= k] or [k]) if k > 1 else k
                        for k in grid]
    elif len(periodic) == 2 and lg is not None:
        i, j = periodic
        centered = lg in _CENTERED_RECTANGULAR_LAYER_GROUPS
        if grid[i] != grid[j] and (centered or lg in _SQUARE_OR_HEXAGONAL_LAYER_GROUPS):
            k = max(grid[i], grid[j])
            if centered:
                kp = _density_factor(math.hypot(vals[i], vals[j]) / 2.0)
                k = max(k, 12 if kp is None else kp)
            grid[i] = grid[j] = k
    return tuple(grid)


def _fmt_grid(grid) -> str:
    return "×".join(str(n) for n in grid)


def _same_cell(parent: KMesh, child_cell, child_pbc) -> bool:
    """The child's periodic vectors are periodic in the parent and equal to its vectors within
    SAME_CELL_TOL Å per component. Equal ``pbc`` is the common case; a child periodic on fewer axes
    (a 2D child of a 3D parent with the same in-plane vectors) also copies, with its non-periodic
    axes forced to 1/0."""
    if parent.cell is None or child_cell is None:
        return False
    if any(c and not p for c, p in zip(child_pbc, parent.pbc)):
        return False
    if not any(child_pbc):
        return False
    for i in range(3):
        if not child_pbc[i]:
            continue
        p, c = parent.cell[i], child_cell[i]
        if p is None or c is None:
            return False
        if any(abs(x - y) >= SAME_CELL_TOL for x, y in zip(p, c)):
            return False
    return True


def map_kmesh(parent: KMesh, child_cell, child_pbc: "PBC") -> Tuple[KMesh, List[str]]:
    """The parent's mesh carried to a child's cell (K4), with notes for the GUI and CLI.

    Same cell (every periodic child vector within 1e-5 Å of the parent's, on axes periodic in
    both): the grid and shift are copied, 1 and 0 on the child's non-periodic axes. Otherwise the
    grid is recomputed for the child's cell at the parent's spacing (``parent.spacing``, else
    ``spacing_of(parent)``), Γ-centered. ``gilat`` is never carried over. The notes are never empty.
    """
    child_pbc = _coerce_pbc(child_pbc)
    cell = _coerce_cell(child_cell)
    notes: List[str] = []
    if _same_cell(parent, cell, child_pbc):
        grid = tuple(n if child_pbc[i] else 1 for i, n in enumerate(parent.grid))
        shift = tuple(s if child_pbc[i] else 0 for i, s in enumerate(parent.shift))
        child = KMesh(grid=grid, shift=shift, cell=cell, pbc=child_pbc, spacing=parent.spacing,
                      rule=parent.rule)
        msg = f"k mesh {_fmt_grid(grid)} copied from the parent (same cell)"
        if grid != parent.grid:
            msg += f"; the parent's {_fmt_grid(parent.grid)} is set to 1 on the child's non-periodic axes"
        notes.append(msg)
    else:
        s = parent.spacing or spacing_of(parent)
        if s is None:
            raise ValueError("K4: the parent mesh has no cell or spacing")
        if any(child_pbc):
            recip = reciprocal_lengths(cell, child_pbc)
            grid = grid_from_spacing(recip, s, child_pbc)
        else:
            grid = (1, 1, 1)
        child = KMesh(grid=grid, shift=(0, 0, 0), cell=cell, pbc=child_pbc, spacing=float(s),
                      rule=f"spacing:{float(s)!r}")
        notes.append(f"k mesh {_fmt_grid(grid)} recomputed for the child's cell at the parent's "
                     f"spacing of {float(s):.4g} 1/Å (Γ-centered; the parent's was {_fmt_grid(parent.grid)})")
    if parent.gilat is not None:
        notes.append(f"the parent's secondary grid ({parent.gilat}) is not carried over")
    return child, notes


# ---------------------------------------------------------------------------- policies
@dataclass(frozen=True)
class KPolicy:
    name: str
    summary: str


POLICIES: Mapping[str, KPolicy] = MappingProxyType({p.name: p for p in (
    KPolicy("scf_density", "SCF mesh from a real-space window on the cell lengths"),
    KPolicy("inheritance", "the child reuses the parent's mesh"),
    KPolicy("transport_spacing", "a reciprocal spacing per periodic dimensionality, never coarser than "
                                 "the parent's mesh"),
    KPolicy("dftb", "a real-space density: n = ceil(20 Å / |a_i|) on each periodic axis"),
)})

_POLICY_IMPLS: Dict[str, Callable[..., Any]] = {}


def register_policy_impl(name: str, fn: Callable[..., Any]) -> None:
    """Register the implementation of a policy; called by the owning code at its import.

    An unknown name is a ValueError; so is a second, different function for a name. Registering
    the same function again is a no-op, so a module imported twice (a reload, a test) is harmless.
    """
    if name not in POLICIES:
        raise ValueError(f"unknown k-point policy {name!r} (known: {', '.join(POLICIES)})")
    if not callable(fn):
        raise ValueError(f"the implementation of {name!r} must be callable, got {fn!r}")
    current = _POLICY_IMPLS.get(name)
    if current is not None and current is not fn:
        raise ValueError(f"k-point policy {name!r} already has an implementation ({current!r})")
    _POLICY_IMPLS[name] = fn


def policy_impl(name: str) -> Optional[Callable[..., Any]]:
    """The registered implementation of a policy; None when it is documented only. An unknown name
    is a ValueError."""
    if name not in POLICIES:
        raise ValueError(f"unknown k-point policy {name!r} (known: {', '.join(POLICIES)})")
    return _POLICY_IMPLS.get(name)


def _reset_policy_impls() -> None:
    """Forget every registered implementation. Tests only: the registry is module-global, so a
    test's registration would otherwise leak to later test files in the same worker."""
    _POLICY_IMPLS.clear()
