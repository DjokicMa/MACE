"""The twisted bilayer (moiré) of the code-neutral Builder (BUILDER §15.7, PB-N1b): one 2D layer stacked on a copy of
itself, or two 2D layers of one lattice type, the top one rotated by a commensurate angle that MACE finds itself.

The search (``commensurate``). For a hexagonal lattice (a1, a2 at 60°) the commensurate rotations in (0°, 60°) are
indexed by coprime integers m, r ≥ 1 with cos θ = (3m² + 3mr + r²/2) / (3m² + 3mr + r²), and the moiré cell holds
n = 3m² + 3mr + r² primitive cells when 3 does not divide r and n = m² + mr + r²/3 when it does (J. M. B. Lopes dos
Santos, N. M. R. Peres and A. H. Castro Neto, Phys. Rev. Lett. 99, 256802 (2007); E. J. Mele, Phys. Rev. B 81, 161405
(2010)). For a square lattice the rotations in (0°, 90°) are θ = 2 atan(q/p) for coprime p > q ≥ 1, with n = p² + q²
cells, halved when p and q are both odd. Both are integer enumerations with a closed-form angle (no search over θ);
the bilayer holds n × (atoms per bottom cell + atoms per top cell) atoms. ``tests/test_bld_moire.py`` checks both
against a brute-force search over lattice vectors of equal length.

Two layers: both must be hexagonal or both square (the reduced 2D cell's length ratio and angle, ``LATTICE_TOL``
relative). A layer given in a larger cell (an orthohexagonal one) is reduced to its primitive cell first (spglib's pure
translations), and a cell within ``LATTICE_TOL`` is made exact (the atoms keep their fractional coordinates; the
summary gives the largest move), so both layers are cut on one exact lattice. The top layer is scaled isotropically to the bottom's lattice constant (the strained-commensurate model);
the strain |a_top − a_bottom| / a_bottom is shown in each choice, recorded in the summary, and a pair above
``moire.max_strain`` is refused.

The build (``moire``). The coincidence lattice of a hexagonal (square) lattice and its rotation is hexagonal (square)
itself, so its shortest vectors have length a·√n: the moiré cell is the bottom lattice vector of that length that the
rotation by −θ takes onto the lattice (the smallest polar angle among them) and its 60° (90°) turn. Each layer is cut to
that cell by exact integer arithmetic (one atom per site and cell, no tolerance); the two layers' cell origins are
put on top of each other, the top layer is rotated by +θ about +z through that point and stacked ``moire.interlayer``
above the bottom layer's top atoms. The result is 2D in
MACE's frame (xy in-plane, +z normal, no vacuum: CORE I2-I3) and holds exactly the count its choice lists.

An area module (BK4): numpy, ``mace.core`` and ``mace.builder`` at module level. The search, the choices and the
estimate use numpy and the standard library only (spglib, imported inside ``_primitive``, only for a layer whose cell
is neither hexagonal nor square); a top-layer file is read through MACE's one structure reader
(``mace.builder.cli.read_structure``).
"""
from __future__ import annotations

import functools
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, NamedTuple, Optional, Sequence, Tuple

import numpy as np

from mace.builder.base import GUI_BOX_VACUUM_A, NOCTX, Built, Estimate
from mace.core.refusal import Choice, Refusal, RefusedError
from mace.core.structure import Structure

BUILDER_AREA = True          # BK4: an area module (numpy at module level, ASE inside functions)

# --- refusals (BK104; CODES R-1: one sentence, no trailing period) ---------------------------------------
R_MOIRE_1 = "No commensurate angle up to {n} atoms; raise moire.max_atoms"
R_MOIRE_2 = "The two layers are not both hexagonal or both square; this search covers those lattices"
#: a layer whose cell is neither hexagonal nor square when spglib, which finds a supercell's primitive cell, is
#: missing (provisional)
R_MOIRE_PRIMITIVE = "{layer} is not given in a primitive hexagonal or square cell; install spglib to reduce it"
#: two layers whose lattice constants differ by more than moire.max_strain, named by the field's label (provisional,
#: PB-N1b decision 3)
R_MOIRE_STRAIN = ("The layers' lattice constants differ by {s} %; raise the strain limit (now {max} %) or pick "
                  "layers that match")
#: the summary's note when a layer's cell within LATTICE_TOL of its lattice type is made exact before the cut
IDEAL_NOTE = "{layer} cell made exactly {kind} (atoms moved by up to {d} Å)"
#: a top-layer file that is not one 2D layer (provisional)
R_MOIRE_TOP = "The top layer must be a 2D structure; {name} is {dim}"
#: an angle that is not one of the listed choices, met only by a direct call (the schema refuses it first)
R_MOIRE_ANGLE = "{angle}° is not a commensurate angle of these layers up to {n} atoms"
#: the value of the one grayed entry the angle list shows when the layers are refused (its label and reason are the
#: refusal's text, so the dialog's list says why it offers nothing)
NO_ANGLE = "none"
#: the label of one angle choice (contract §15.7: "θ°, N atoms"; two layers add the strain)
CHOICE_LABEL = "{angle}°, {n:,} atoms"
STRAIN_LABEL = ", strain {s} %"

HEXAGONAL, SQUARE = "hexagonal", "square"
#: the angle between the canonical basis vectors, which is also the range (0°, period) of the distinct rotations
PERIOD = {HEXAGONAL: 60.0, SQUARE: 90.0}
#: relative tolerance on the reduced 2D cell's length ratio and angle that names its lattice (PB-N1b decision 2)
LATTICE_TOL = 1e-3
#: decimals of an angle choice's value: unique for every lattice up to 10,000 cells (the closest two hexagonal angles
#: are 0.006° apart, the square ones 0.008°; tests/test_bld_moire.py::test_angle_values_are_unique), so a value never
#: depends on moire.max_atoms
ANGLE_DECIMALS = 3
#: the most cells any bilayer can hold: moire.max_atoms' upper bound (20,000) over two layers of one atom per cell
MAX_CELLS = 10000
_COORD_TOL = 1e-6            # lattice coordinates: an integer within this
_WRAP_EPS = 1e-9             # fractional coordinates within this below 1 wrap to 0
#: Å: a basis within this of the exact hexagonal or square one is kept as given (an exact layer-group cell builds as
#: before, to the byte); a larger difference is made exact before the cut
EXACT_A = 1e-9
#: Å: spglib's symprec when it looks for the pure translations of a layer's supercell (a design constant)
PRIMITIVE_SYMPREC = 1e-3


class Lattice(NamedTuple):
    kind: Optional[str]          # HEXAGONAL, SQUARE or None
    basis: np.ndarray            # 2 × 2: rows a1, a2 (Å, the layer's xy frame), right-handed, at PERIOD[kind] degrees
    a: float                     # the lattice constant (Å): the mean length of a1 and a2


class Layer(NamedTuple):
    numbers: Tuple[int, ...]
    frac: np.ndarray             # k × 2: the atoms' coordinates in ``lattice.basis``, wrapped into [0, 1)
    z: np.ndarray                # k: the atoms' z (Å)
    lattice: Lattice
    labels: Tuple[str, ...]
    magmoms: Tuple[float, ...]
    name: str
    moved: float = 0.0           # Å: the largest in-plane move of an atom when the cell was made exact (0: as given)


class Pick(NamedTuple):
    angle: float                 # θ in degrees
    value: str                   # the choice's value: θ to ANGLE_DECIMALS
    n_cells: int                 # primitive cells per layer in the moiré cell
    n_atoms: int
    pair: Tuple[int, int]        # (m, r) (hexagonal) or (p, q) (square)


class Plan(NamedTuple):
    bottom: Layer
    top: Layer
    kind: str
    strain: Optional[float]      # None for a homobilayer
    max_atoms: int
    interlayer: float
    picks: Tuple[Pick, ...]      # sorted by atom count, then angle


def _refuse(reason: str, *, axis: str = "", category: str = "setting", value: Any = None) -> RefusedError:
    return RefusedError([Refusal(reason, axis=axis, category=category, value=value)])


def _values(values: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    """The kind's spec defaults, overlaid with the given values that are not None (an estimate may be asked with only
    some values; the kind function gets the resolved ones)."""
    from mace.builder.kinds.moire import KINDS
    out = {s.key: s.default for s in KINDS[0].params}
    out.update({k: v for k, v in dict(values or {}).items() if v is not None})
    return out


def _pct(fraction: float) -> str:
    return f"{100.0 * fraction:.2f}"


# --- the lattice of a 2D cell -----------------------------------------------------------------------------

def lattice_of(cell: Sequence[Sequence[float]]) -> Lattice:
    """The lattice type of a 2D cell (rows a, b; their x and y are read) and its canonical basis: the Lagrange-Gauss
    reduced pair made right-handed, and for a hexagonal lattice the pair at 60° (b → a + b when it is at 120°). The
    kind is None unless the reduced lengths agree and the angle is 60°/120° or 90°, each within ``LATTICE_TOL``
    relative. Integer steps only, so the basis spans the same lattice."""
    a = np.array([float(cell[0][0]), float(cell[0][1])])
    b = np.array([float(cell[1][0]), float(cell[1][1])])
    for _ in range(200):
        if a @ a > (b @ b) * (1.0 + 1e-9):                # equal lengths keep the cell's own order
            a, b = b, a
        mu = int(round(float(a @ b) / float(a @ a)))
        if mu == 0:
            break
        b = b - mu * a
    if a[0] * b[1] - a[1] * b[0] < 0:
        b = -b
    la, lb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    gamma = math.degrees(math.acos(max(-1.0, min(1.0, float(a @ b) / (la * lb)))))
    kind = None
    if abs(lb / la - 1.0) <= LATTICE_TOL:
        if abs(gamma - 120.0) <= LATTICE_TOL * 120.0:
            b, gamma = a + b, 60.0
            kind = HEXAGONAL
        elif abs(gamma - 60.0) <= LATTICE_TOL * 60.0:
            kind = HEXAGONAL
        elif abs(gamma - 90.0) <= LATTICE_TOL * 90.0:
            kind = SQUARE
    lb = float(np.linalg.norm(b))
    return Lattice(kind, np.stack([a, b]), 0.5 * (la + lb))


def _ideal_basis(lat: Lattice) -> np.ndarray:
    """The exact hexagonal (60°) or square basis of lattice constant ``lat.a``, its first vector along the given
    one."""
    a1 = lat.basis[0]
    phi = math.atan2(float(a1[1]), float(a1[0]))
    turn = math.radians(PERIOD[lat.kind])
    return lat.a * np.array([[math.cos(phi), math.sin(phi)], [math.cos(phi + turn), math.sin(phi + turn)]])


def _hnf2(rows: Sequence[Sequence[int]]) -> List[List[int]]:
    """A basis (two integer rows) of the 2D integer lattice the rows generate: Euclid's algorithm on the first
    column, then the gcd of the second."""
    rows = [[int(r[0]), int(r[1])] for r in rows if int(r[0]) or int(r[1])]
    while sum(1 for r in rows if r[0]) > 1:
        rows.sort(key=lambda r: (r[0] == 0, abs(r[0])))
        p = rows[0]
        for r in rows[1:]:
            if r[0]:
                q = r[0] // p[0]
                r[0], r[1] = r[0] - q * p[0], r[1] - q * p[1]
    pivot = next(r for r in rows if r[0])
    g = 0
    for r in rows:
        if not r[0]:
            g = math.gcd(g, abs(r[1]))
    return [pivot, [0, g]]


def _primitive(s: Structure, name: str) -> Optional[Tuple[Lattice, np.ndarray]]:
    """A layer given in a supercell of its 2D lattice (an orthohexagonal cell): the primitive cell its pure
    translations give (``spglib.get_symmetry`` with a vacuum period as the third vector; atoms told apart by
    element, label and moment) and the indices of the atoms kept, at their own positions; None when the cell is
    primitive. Without spglib, R_MOIRE_PRIMITIVE (spglib is imported here only)."""
    try:
        import spglib
    except ImportError:
        who = "The source" if name == "the source" else f"The top layer ({name})"
        raise _refuse(R_MOIRE_PRIMITIVE.format(layer=who), axis="moire.top") from None
    pos = np.asarray(s.positions, float).reshape(-1, 3)
    a, b = (np.array([float(v[0]), float(v[1])]) for v in s.lattice[:2])
    c = float(pos[:, 2].max() - pos[:, 2].min()) + 10.0           # a vacuum period longer than the layer
    cell = np.array([[a[0], a[1], 0.0], [b[0], b[1], 0.0], [0.0, 0.0, c]])
    frac = pos @ np.linalg.inv(cell)
    seen: Dict[Tuple[Any, ...], int] = {}
    types = [seen.setdefault((int(z), s.labels[i] if s.labels else "", s.magmoms[i] if s.magmoms else 0.0),
                             len(seen) + 1) for i, z in enumerate(s.numbers)]
    sym = spglib.get_symmetry((cell, frac % 1.0, types), symprec=PRIMITIVE_SYMPREC)
    if not sym:
        return None
    eye = np.eye(3, dtype=int)
    shifts = [t for r, t in zip(sym["rotations"], sym["translations"])
              if np.array_equal(r, eye) and abs(t[2] - round(t[2])) < 1e-6]
    n = len(shifts)
    if n <= 1:
        return None
    rows = _hnf2([[n, 0], [0, n]] + [[int(round(t[0] * n)), int(round(t[1] * n))] for t in shifts])
    if abs(rows[0][0] * rows[1][1] - rows[0][1] * rows[1][0]) != n:
        return None
    lat = lattice_of(np.array(rows, float) / n @ np.stack([a, b]))
    f = pos[:, :2] @ np.linalg.inv(lat.basis)
    keep: List[int] = []
    for i in range(len(pos)):
        if not any(types[i] == types[j] and abs(pos[i, 2] - pos[j, 2]) <= 10 * PRIMITIVE_SYMPREC and
                   float(np.linalg.norm((f[i] - f[j] - np.rint(f[i] - f[j])) @ lat.basis)) <= 10 * PRIMITIVE_SYMPREC
                   for j in keep):
            keep.append(i)
    if len(keep) * n != len(pos):
        return None
    return lat, np.array(keep, dtype=int)


def _layer(s: Structure, name: str) -> Layer:
    """The layer of ``s``: its lattice type and canonical basis, reduced to the primitive cell first when the cell
    is neither hexagonal nor square (``_primitive``), and made exact (``_ideal_basis``, the atoms keeping their
    fractional coordinates) when it is within LATTICE_TOL of its type but not within EXACT_A, so both layers are cut
    on one exact lattice and the moiré cell has no seam."""
    lat = lattice_of(s.lattice[:2])
    pos = np.asarray(s.positions, float).reshape(-1, 3)
    keep = None
    if lat.kind is None:
        reduced = _primitive(s, name)
        if reduced is not None:
            lat, keep = reduced
            pos = pos[keep]
    frac = pos[:, :2] @ np.linalg.inv(lat.basis)
    frac = frac - np.floor(frac + _WRAP_EPS)
    moved = 0.0
    if lat.kind is not None:
        ideal = _ideal_basis(lat)
        if float(np.abs(ideal - lat.basis).max()) > EXACT_A:
            moved = float(np.linalg.norm(frac @ (ideal - lat.basis), axis=1).max())
            lat = lat._replace(basis=ideal)

    def kept(values: Sequence[Any]) -> Tuple[Any, ...]:
        return tuple(values[i] for i in keep) if keep is not None and values else tuple(values)
    return Layer(tuple(int(z) for z in kept(s.numbers)), frac, pos[:, 2].copy(), lat, kept(s.labels),
                 kept(s.magmoms), name, moved)


def _dim(structure: Structure) -> str:
    from mace.builder import deps
    return deps.period_label(structure.periodicity)


@functools.lru_cache(maxsize=4)
def _read_top(path: str, mtime_ns: int, size: int) -> Structure:
    """The top layer's file through MACE's one reader (cached by path, time and size: the form asks for the
    choices at every change)."""
    from mace.builder import cli
    try:
        return cli.read_structure(Path(path))
    except cli.Refused as exc:
        raise RefusedError([Refusal(r, axis="moire.top", category="input") for r in exc.reasons]) from None


def _top_layer(value: Any) -> Tuple[Structure, str]:
    path = value.get("path") if isinstance(value, Mapping) else value
    p = Path(str(path))
    try:
        st = p.stat()
    except OSError:
        from mace.builder import cli
        raise _refuse(cli.NOT_A_FILE.format(path=p), axis="moire.top", category="input") from None
    return _read_top(str(p), int(st.st_mtime_ns), int(st.st_size)), p.name


# --- the search ---------------------------------------------------------------------------------------------

@functools.lru_cache(maxsize=16)
def commensurate(kind: str, max_cells: int) -> Tuple[Tuple[float, int, Tuple[int, int]], ...]:
    """Every commensurate rotation of a ``kind`` lattice in (0°, PERIOD[kind]) whose moiré cell holds at most
    ``max_cells`` primitive cells, as (θ in degrees, cells, index pair), sorted by cells then θ (module docstring
    for the formulas). Bounds: n ≥ m² and n ≥ r²/3 (hexagonal), n ≥ p²/2 (square)."""
    found: Dict[float, Tuple[float, int, Tuple[int, int]]] = {}
    if max_cells >= 1 and kind == HEXAGONAL:
        for r in range(1, math.isqrt(3 * max_cells) + 2):
            for m in range(1, math.isqrt(max_cells) + 2):
                d = 3 * m * m + 3 * m * r + r * r
                n = d if r % 3 else d // 3
                if n > max_cells:
                    break                                     # n grows with m for a fixed r
                if math.gcd(m, r) != 1:
                    continue
                theta = math.degrees(math.acos((6 * m * m + 6 * m * r + r * r) / (2.0 * d)))
                found.setdefault(round(theta, 6), (theta, n, (m, r)))
    elif max_cells >= 1 and kind == SQUARE:
        for p in range(2, math.isqrt(2 * max_cells) + 2):
            for q in range(1, p):
                if math.gcd(p, q) != 1:
                    continue
                s = p * p + q * q
                n = s // 2 if (p % 2 and q % 2) else s
                if n <= max_cells:
                    theta = math.degrees(2.0 * math.atan2(q, p))
                    found.setdefault(round(theta, 6), (theta, n, (p, q)))
    return tuple(sorted(found.values(), key=lambda t: (t[1], t[0])))


def _angle_value(theta: float) -> str:
    return f"{theta:.{ANGLE_DECIMALS}f}"


def _plan(source: Structure, values: Optional[Mapping[str, Any]]) -> Plan:
    """The two layers, their lattice type and strain, and the listed angles; a top layer that cannot be read or is
    not 2D, R-moire-2, the strain refusal and R-moire-1 raise (in that order)."""
    v = _values(values)
    bottom = _layer(source, "the source")
    top_value = v.get("moire.top")
    if top_value is None:
        top, strain = bottom, None
    else:
        s, name = _top_layer(top_value)
        if s.periodicity != 2:
            raise _refuse(R_MOIRE_TOP.format(name=name, dim=_dim(s)), axis="moire.top", category="input")
        top = _layer(s, name)
        strain = abs(top.lattice.a - bottom.lattice.a) / bottom.lattice.a
    kind = bottom.lattice.kind
    if kind is None or top.lattice.kind != kind:
        raise _refuse(R_MOIRE_2, axis="moire.top")
    max_strain = float(v["moire.max_strain"])
    if strain is not None and strain > max_strain + 1e-12:
        raise _refuse(R_MOIRE_STRAIN.format(s=_pct(strain), max=f"{100.0 * max_strain:g}"), axis="moire.top",
                      value=round(strain, 6))
    max_atoms = int(v["moire.max_atoms"])
    per_cell = len(bottom.numbers) + len(top.numbers)
    picks = tuple(Pick(theta, _angle_value(theta), n, n * per_cell, pair)
                  for theta, n, pair in commensurate(kind, min(MAX_CELLS, max_atoms // per_cell)))
    if not picks:
        raise _refuse(R_MOIRE_1.format(n=max_atoms), axis="moire.max_atoms", value=max_atoms)
    return Plan(bottom, top, kind, strain, max_atoms, float(v["moire.interlayer"]), picks)


def _label(pick: Pick, strain: Optional[float]) -> str:
    text = CHOICE_LABEL.format(angle=pick.value, n=pick.n_atoms)
    return text + (STRAIN_LABEL.format(s=_pct(strain)) if strain is not None else "")


def _pick(plan: Plan, angle: Any) -> Pick:
    """The listed choice of ``angle`` (its value text, or a number read to ``ANGLE_DECIMALS``)."""
    try:
        text = _angle_value(float(angle))
    except (TypeError, ValueError):
        text = str(angle)
    for p in plan.picks:
        if p.value == text:
            return p
    raise _refuse(R_MOIRE_ANGLE.format(angle=angle, n=plan.max_atoms), axis="moire.angle", value=str(angle))


def angle_choices(values, ctx) -> List[Choice]:
    """moire.angle's choices: one per commensurate angle of the source and the top layer up to ``moire.max_atoms``,
    smallest bilayer first (then the smaller angle), valued by θ to ``ANGLE_DECIMALS`` decimals (a dynamic choice's
    values are text) and labeled "θ°, N atoms" (plus the strain for two layers). None without a 2D source; when the
    layers are refused, one grayed entry ``NO_ANGLE`` whose label and reason are the refusal (``check_layers`` gives
    the refusal itself), so every surface's list says why it offers no angle."""
    source = getattr(ctx, "structure", None)
    if source is None or source.periodicity != 2:
        return []
    try:
        plan = _plan(source, values)
    except RefusedError as exc:
        reason = exc.refusals[0].reason
        return [Choice(NO_ANGLE, reason, False, reason=reason)]
    except (ValueError, TypeError):
        return []
    return [Choice(p.value, _label(p, plan.strain), True) for p in plan.picks]


def check_layers(values, structure, ctx) -> List[Refusal]:
    """moire.angle's check: why there is no angle to list (R-moire-2, the strain refusal, a top layer that is not 2D
    or cannot be read, R-moire-1), with the axis of the setting to change."""
    if structure is None or getattr(structure, "periodicity", None) != 2:
        return []
    try:
        _plan(structure, values)
    except RefusedError as exc:
        return list(exc.refusals)
    return []


# --- the moiré cell -----------------------------------------------------------------------------------------

def _unit_basis(kind: str) -> np.ndarray:
    if kind == HEXAGONAL:
        return np.array([[1.0, 0.0], [0.5, math.sqrt(3.0) / 2.0]])
    return np.eye(2)


def _rotation(theta_deg: float) -> np.ndarray:
    t = math.radians(theta_deg)
    return np.array([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]])


def cell_matrices(kind: str, n: int, theta: float) -> Tuple[np.ndarray, np.ndarray]:
    """(M_b, M_t): the moiré cell's two vectors as integer rows in the bottom lattice's canonical basis and, rotated
    by −θ, in the top lattice's. Its first vector is the bottom lattice vector of length a·√n (the norm equation
    i² + ij + j² = n, or i² + j² = n) that the rotation by −θ takes onto the lattice, the one with the smallest polar
    angle; the second is its 60° (90°) turn. Both determinants are n (checked)."""
    unit = _unit_basis(kind)
    inv = np.linalg.inv(unit)
    q = unit @ _rotation(-theta).T @ inv               # row coordinates -> the coordinates of the rotated vector
    lim = math.isqrt(4 * n) + 2
    ii, jj = np.meshgrid(np.arange(-lim, lim + 1), np.arange(-lim, lim + 1), indexing="ij")
    ij = np.stack([ii.ravel(), jj.ravel()], axis=1).astype(np.int64)
    norm = ij[:, 0] ** 2 + ij[:, 1] ** 2 + (ij[:, 0] * ij[:, 1] if kind == HEXAGONAL else 0)
    cand = ij[norm == n]
    turned = cand @ q
    ok = np.all(np.abs(turned - np.rint(turned)) < _COORD_TOL, axis=1)
    cand = cand[ok]
    if not len(cand):
        raise RuntimeError(f"no coincidence vector of length sqrt({n}) at {theta}°")
    xy = cand @ unit
    polar = np.round(np.degrees(np.arctan2(xy[:, 1], xy[:, 0])) % 360.0, 9) % 360.0
    v1 = cand[int(np.lexsort((cand[:, 1], cand[:, 0], polar))[0])]
    i, j = int(v1[0]), int(v1[1])
    v2 = np.array([-j, i + j] if kind == HEXAGONAL else [-j, i], dtype=np.int64)
    mb = np.stack([v1, v2]).astype(np.int64)
    mt = np.rint(mb @ q).astype(np.int64)
    for m in (mb, mt):
        if int(round(np.linalg.det(m))) != n:
            raise RuntimeError(f"the moiré cell at {theta}° holds {np.linalg.det(m):.6g} cells, not {n}")
    return mb, mt


def translations(m: np.ndarray) -> np.ndarray:
    """The lattice translations t (integer rows) with t·M⁻¹ in [0, 1)²: one per primitive cell of the cell M (exact
    integer arithmetic: t·adj(M) in [0, det M)²), in lexicographic order."""
    det = int(round(np.linalg.det(m)))
    adj = np.array([[m[1, 1], -m[0, 1]], [-m[1, 0], m[0, 0]]], dtype=np.int64)
    corners = np.array([[0, 0], m[0], m[1], m[0] + m[1]])
    lo, hi = corners.min(axis=0), corners.max(axis=0)
    ii, jj = np.meshgrid(np.arange(lo[0], hi[0] + 1), np.arange(lo[1], hi[1] + 1), indexing="ij")
    t = np.stack([ii.ravel(), jj.ravel()], axis=1).astype(np.int64)
    s = t @ adj
    keep = np.all((s >= 0) & (s < det), axis=1)
    out = t[keep]
    if len(out) != det:
        raise RuntimeError(f"{len(out)} translations for a cell of {det}")
    return out


def _canonical_cell(lattice: np.ndarray) -> Tuple[Tuple[float, float, float], Tuple[float, float, float]]:
    """The 2D cell ``Structure.from_cell`` makes of the in-plane rows (a along +x, b in xy with b.y > 0)."""
    a, b = lattice[0], lattice[1]
    na = float(math.hypot(a[0], a[1]))
    e1 = (a[0] / na, a[1] / na)
    bx = b[0] * e1[0] + b[1] * e1[1]
    by = math.hypot(b[0] - bx * e1[0], b[1] - bx * e1[1])
    return (na, 0.0, 0.0), (bx, by, 0.0)


def _cell(plan: Plan, pick: Pick) -> np.ndarray:
    """The moiré cell's in-plane rows (Å) in the source's frame."""
    mb, _ = cell_matrices(plan.kind, pick.n_cells, pick.angle)
    return mb.astype(float) @ plan.bottom.lattice.basis


def _thickness(plan: Plan) -> float:
    zb, zt = plan.bottom.z, plan.top.z
    return float(zb.max() - zb.min()) + plan.interlayer + float(zt.max() - zt.min())


# --- the estimate (BK15) and the build ----------------------------------------------------------------------

def estimate(source, values) -> Estimate:
    """surface.moire's estimate: the chosen angle's count and the moiré cell (in MACE's 2D frame, with the box
    ``Structure.to_ase(vacuum=GUI_BOX_VACUUM_A)`` makes along z), numpy only; ``Estimate(None)`` before a 2D source
    and an angle are given."""
    if source is None or getattr(source, "periodicity", None) != 2 or (values or {}).get("moire.angle") is None:
        return Estimate(None)
    plan = _plan(source, values)
    pick = _pick(plan, values["moire.angle"])
    a, b = _canonical_cell(_cell(plan, pick))
    return Estimate(n_atoms=pick.n_atoms, cell=(a, b, (0.0, 0.0, _thickness(plan) + GUI_BOX_VACUUM_A)),
                    summary=_label(pick, plan.strain))


def _cut(layer: Layer, m: np.ndarray, basis: np.ndarray, rotation: np.ndarray, cell_inv: np.ndarray,
         cell: np.ndarray) -> np.ndarray:
    """The layer's in-plane positions in the moiré cell: each atom in each of its cells (``translations``),
    rotated, then wrapped into the cell (by moiré lattice vectors, a lattice of both layers)."""
    t = translations(m)
    frac = (t[:, None, :].astype(float) + layer.frac[None, :, :]).reshape(-1, 2)
    xy = frac @ basis @ rotation.T
    s = xy @ cell_inv
    s = s - np.floor(s + _WRAP_EPS)
    return s @ cell


def moire(source, values, *, ctx=NOCTX, seed=None) -> Built:
    """surface.moire: the bottom layer (the source) in the moiré cell, the top layer (``moire.top``, or a copy of the
    source) scaled to the bottom's lattice constant, rotated by the chosen angle and stacked ``moire.interlayer``
    above it; 2D in MACE's frame, no vacuum."""
    plan = _plan(source, values)
    pick = _pick(plan, (values or {}).get("moire.angle"))
    ctx.check()
    mb, mt = cell_matrices(plan.kind, pick.n_cells, pick.angle)
    basis = plan.bottom.lattice.basis
    cell = mb.astype(float) @ basis
    cell_inv = np.linalg.inv(cell)
    bottom_xy = _cut(plan.bottom, mb, basis, np.eye(2), cell_inv, cell)
    top_xy = _cut(plan.top, mt, basis, _rotation(pick.angle), cell_inv, cell)
    k = pick.n_cells
    zb = np.tile(plan.bottom.z, k)
    zt = np.tile(plan.top.z - plan.top.z.min(), k) + float(plan.bottom.z.max()) + plan.interlayer
    positions = np.concatenate([np.column_stack([bottom_xy, zb]), np.column_stack([top_xy, zt])])
    numbers = list(plan.bottom.numbers) * k + list(plan.top.numbers) * k
    if len(numbers) != pick.n_atoms:
        raise RuntimeError(f"built {len(numbers)} atoms, the choice lists {pick.n_atoms}")
    fields: Dict[str, Any] = {}
    for name in ("labels", "magmoms"):
        lo, hi = getattr(plan.bottom, name), getattr(plan.top, name)
        if lo and hi:
            fields[name] = list(lo) * k + list(hi) * k
    rows = [[float(cell[0, 0]), float(cell[0, 1]), 0.0], [float(cell[1, 0]), float(cell[1, 1]), 0.0], None]
    s = Structure.from_cell(numbers, positions.tolist(), rows, pbc=(True, True, False), **fields)
    from mace.utils.formula import ELEMENTS, count_symbols, format_formula
    formula = format_formula(count_symbols(ELEMENTS[z - 1] for z in numbers), "hill")
    text = f"{pick.value}° twisted bilayer, {formula}, {pick.n_atoms:,} atoms"
    if plan.strain is not None:
        text += f", the top layer ({plan.top.name}) scaled by {plan.bottom.lattice.a / plan.top.lattice.a:.5f} " \
                f"(strain {_pct(plan.strain)} %)"
    for whose, layer in (("the source's", plan.bottom), ("the top layer's", plan.top)):
        if layer.moved and (whose == "the source's" or layer is not plan.bottom):     # a homobilayer: once
            text += ", " + IDEAL_NOTE.format(layer=whose, kind=plan.kind, d=f"{layer.moved:.2g}")
    return Built(structure=s, summary=text)
