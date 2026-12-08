"""Multi-element nanostructures: a particle carved from any crystal (``nano.carve``), a tube rolled from any 2D sheet
(``nano.roll``), a composition set on a particle, wire or tube (``nano.compose``) and the ordered arrangements of two
or three elements over its shells (``nano.orderings``).

Carving. The atoms of the infinite crystal within ``carve.radius`` of the center (a sphere), or on the inner side of
every facet plane (h k l): r·n ≤ d with n the unit normal of the reciprocal vector h a* + k b* + l c*; with
``carve.symmetric`` each line stands for its whole form {hkl}, the normals turned by the Cartesian rotations of the
crystal's point group (spglib). A facet set must enclose the center (the normals' convex hull holds the origin inside,
``scipy.spatial.ConvexHull``), else R-nano-10. The particle is 0D with its center at the origin and the crystal's
orientation. ``carve.min_neighbors`` removes the atoms with fewer bonded neighbors (the viewer's bond rule,
``mace.gui.structures.bond_pairs``) until none is left; ``carve.stoichiometric`` then removes, element by element, the
farthest surplus atoms (ties by index) until the counts are a whole multiple of the cell's formula; the two repeat
until neither removes an atom.

Rolling. The rolling vector C = n a + m b and the tube's period T, the shortest lattice vector perpendicular to C
(within ``moire.LATTICE_TOL`` of 90°, up to ``roll.max_period`` cells along each vector). For a hexagonal sheet
(``moire.lattice_of``) a and b are the standard pair of the chiral indices: a = a1 and b = a1 - a2 of that function's
right-handed 60° pair (a1, a2), which is a2 at 60° clockwise from a1 as in R. Saito, G. Dresselhaus and M. S.
Dresselhaus, *Physical Properties of Carbon Nanotubes* (Imperial College Press, 1998), ch. 3, so (n, n) is the armchair
and (n, 0) the zigzag tube in any cell the file has, and (8, 4) of graphene is ASE's ``nanotube(8, 4)``, not its
mirror image. Any other sheet uses its own a and b. The atoms of the C × T supercell, at fractional (u, v) and height
z, go to radius R + (z - z₀) (``roll.inside`` "top": R - (z - z₀)), angle 2πu and axial coordinate v|T|, with R =
|C|/2π and z₀ the sheet's mid-plane; T's sign makes (C, T, outer normal) right-handed, so the map from the sheet to
the tube is a proper isometry and a chiral sheet keeps its handedness. The tube is 1D along +x. R-nano-12 refuses a
tube on which two atoms come closer than 0.8 × the sum of their bond radii (the bond rule's) when they are not that
close in the flat sheet.

Two groupings (``nano.compose``, ``nano.orderings``):
- **Layers** (what Core-shell coats): the reference coordination of an element is the highest number of bonded
  neighbors (the bond rule) any of its atoms has. Layer 1 is every atom below its element's reference; those atoms are
  removed, the neighbors counted again in what is left, and the rule repeats until nothing is left or no atom is below
  its reference (the rest is the innermost layer). The table numbers layers from the center outward; Core-shell
  counts ``compose.shell_layers`` from the surface. ASE's Mackay icosahedra of 13, 55 and 147 atoms have layers of 1,
  12; 1, 12, 42; 1, 12, 42, 92 atoms. A single-wall tube, all of whose atoms have one coordination, is one layer.
- **Shells** (the Shells table, By shell, ``nano.orderings``): atoms of one element, one layer and one coordination
  whose distances from the center (a particle's centroid, a wire's or tube's axis) agree within the tolerance (each
  within it of the shell's nearest atom), numbered from the center outward. For the particles ASE builds a shell is a
  union of symmetry orbits. A Mackay layer is several shells: 55 atoms give shells of 1, 12, 30 and 12 atoms, 147 atoms
  1, 12, 30, 12, 20, 60 and 12.

Compositions. Fractions become counts by the largest remainder (ties in the elements' alphabetical order); Random
alloy shuffles the taking-part atoms with the seed (``random.Random``) and gives them out in the elements' alphabetical
order; Janus sorts them along ``compose.direction`` (ties within the tolerance shuffled with the seed) and gives the
lowest ones to the first element; Ordered layers groups them into planes along the direction (within the tolerance)
and gives plane k the k-th element of the sequence, repeated.

An area module (BK4): numpy, ``mace.core`` and ``mace.builder`` at module level; ASE, spglib and scipy inside
functions (scipy is a core requirement but kept out of the Builder's import set).
"""
from __future__ import annotations

import itertools
import math
import random
import re
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from mace.builder import deps
from mace.builder.base import GUI_BOX_VACUUM_A, NOCTX, Built, Estimate
from mace.builder.cell import MAX_BUILD_ATOMS
from mace.builder.nano import SIZE_TEXT, check_size
from mace.core.refusal import Refusal, RefusedError
from mace.core.structure import Structure

BUILDER_AREA = True          # BK4: an area module (numpy at module level, ASE inside functions)

__all__ = ["SIZE_TEXT", "carve", "roll", "compose", "orderings", "ordering", "layers_of", "shells_of",
           "largest_remainder"]

# --- refusals (BK104; CODES R-1: one sentence, no trailing period) ---------------------------------------
R_NANO_8 = "The shape leaves no atom"
R_NANO_9 = "Facet line {n}: write h k l: distance in Å"
R_NANO_10 = "The facets do not close the particle; add a facet or a radius"
R_NANO_11 = ("No tube period up to {k} cells is perpendicular to ({n}, {m}) in this lattice; raise the limit or choose "
             "another (n, m)")
R_NANO_12 = ("({n}, {m}) makes a tube of {r} Å radius, too tight for a sheet {t} Å thick; the smallest is about "
             "({n_min}, {m_min})")
R_NANO_13 = "The fractions sum to {s}; they must sum to 1"
R_NANO_14 = "{el} is not in this structure"
R_NANO_15 = "Shell line {n}: write a shell number from 1 to {k} and an element"
R_NANO_16 = "Select the atoms to change first"
R_NANO_17 = "The direction must be perpendicular to the wire's axis"
R_NANO_18 = "This structure has one layer; choose By thickness or another mode"
#: roll.m's check: the rolling vector (0, 0) has no length
ROLL_ZERO = "The rolling vector (n, m) cannot be (0, 0)"
#: compose.ratio's check: a token that is not an element and a fraction
RATIO_TEXT = "Write each element and its fraction, such as Au=0.5, Pd=0.5"
#: compose.sequence's check: a token that is not an element symbol
SEQUENCE_TEXT = "Write the elements of successive planes, such as Cu Au"
#: Janus and Ordered layers: a zero direction has no plane
DIRECTION_ZERO = "The direction must not be zero"
#: orderings.fraction_max's check
WINDOW_TEXT = "The lowest fraction must not be above the highest"
#: a direct call of nano.compose or nano.orderings on a crystal or a slab (the registry refuses it by ``accepts``)
COMPOSE_INPUT = "This takes a particle, wire or tube (0D or 1D)"

RATIO_TOL = 1e-3             # the fractions' sum may differ from 1 by this much (0.333 + 0.333 + 0.334)
TIGHT = 0.8                  # R-nano-12: two atoms closer than this × the sum of their bond radii
_PLANE_EPS = 1e-6            # Å: an atom on a facet plane (or the sphere) is inside
_FRAC_EPS = 1e-9             # fractional coordinates within this below 1 wrap to 0
_AXIS_EPS = 1e-6             # |cos| of a Janus direction against a 1D axis that still counts as perpendicular
_SMALLEST_MAX = 100          # R-nano-12 names the smallest multiple k(n, m) with k up to this


# --- shared helpers --------------------------------------------------------------------------------------

def _values(kind_id: str, values: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    """The kind's spec defaults, overlaid with the given values that are not None."""
    from mace.builder.kinds.nano_multi import KINDS
    kind = next(k for k in KINDS if k.id == kind_id)
    out = {s.key: s.default for s in kind.params}
    out.update({k: v for k, v in dict(values or {}).items() if v is not None})
    return out


def _refuse(reason: str, *, axis: str = "", category: str = "setting", value: Any = None) -> RefusedError:
    return RefusedError([Refusal(reason, axis=axis, category=category, value=value)])


def _symbol(value: Any) -> Optional[str]:
    if value is None:
        return None
    if isinstance(value, str):
        return value
    items = list(value)
    return str(items[0]) if items else None


#: the kinds' titles (their manifests'), for BK82's refusal of ASE's plain imports (``deps.load``), as nano._TITLES
_TITLES = {"carve": "Nanoparticle from a crystal", "roll": "Nanotube from a 2D sheet", "compose": "Set composition",
           "orderings": "Enumerate ordered arrangements"}


def _z(symbol: str, kind: str) -> int:
    return int(deps.load("ase.data", _TITLES[kind]).atomic_numbers[symbol])


def _symbols(numbers: Sequence[int], kind: str) -> List[str]:
    chemical_symbols = deps.load("ase.data", _TITLES[kind]).chemical_symbols
    return [chemical_symbols[int(z)] for z in numbers]


def _formula(numbers: Sequence[int], kind: str) -> str:
    from mace.builder.nano import _formula as formula      # PB-N2's (alphabetical, plain digits)
    return formula(numbers, _TITLES[kind])


def _reduced(numbers: Sequence[int]) -> str:
    """The formula of the smallest whole ratio (Cl4Na4 → ClNa)."""
    counts = _counts(numbers, "carve")
    g = 0
    for c in counts.values():
        g = math.gcd(g, c)
    return "".join(f"{el}{c // g if c // g > 1 else ''}" for el, c in counts.items())


def _counts(numbers: Sequence[int], kind: str) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for s in _symbols(numbers, kind):
        out[s] = out.get(s, 0) + 1
    return dict(sorted(out.items()))


def _box(positions: np.ndarray, period: Optional[float] = None):
    from mace.builder.nano import _box as box                # the outline cell of PB-N2's kinds (BK15)
    return box(positions, period)


def _bond_cell(s: Structure, pos: np.ndarray) -> np.ndarray:
    """A cell for the bond search: the periodic vectors, and on each other axis the extent plus the GUI box's vacuum
    (positions unmoved; the search takes no image along it)."""
    cell = np.zeros((3, 3))
    ext = (pos.max(axis=0) - pos.min(axis=0)) if len(pos) else np.zeros(3)
    for i, v in enumerate(s.lattice):
        if v is not None:
            cell[i] = v
        else:
            cell[i, i] = float(ext[i]) + GUI_BOX_VACUUM_A
    return cell


def neighbors(s: Structure, pos: Optional[np.ndarray] = None, numbers: Optional[Sequence[int]] = None
              ) -> List[List[int]]:
    """Each atom's bonded neighbors (with repeats for a bond to two images) by the viewer's bond rule
    (``mace.gui.structures.bond_pairs``: 1.15 × the bond radii; metal-metal bonds in a structure of metals only)."""
    from mace.gui.structures import bond_pairs
    p = np.asarray(s.positions if pos is None else pos, float).reshape(-1, 3)
    nums = list(s.numbers if numbers is None else numbers)
    out: List[List[int]] = [[] for _ in nums]
    if not nums:
        return out
    for i, j, _ in bond_pairs(_bond_cell(s, p), p, nums, s.pbc):
        out[i].append(j)
        out[j].append(i)
    return out


def _structure(source: Structure, numbers: Sequence[int], changed: Sequence[int], kind: str) -> Structure:
    """``source`` with new atomic numbers (positions, cell and periodicity unchanged); a changed atom's site label
    becomes its new element's symbol."""
    labels = list(source.labels)
    if labels:
        syms = _symbols(numbers, kind)
        for i in changed:
            labels[i] = syms[i]
    return Structure.from_cell([int(z) for z in numbers], [list(p) for p in source.positions], source.lattice,
                               pbc=source.pbc, labels=labels, magmoms=list(source.magmoms),
                               groups=list(source.groups), charge=int(source.charge),
                               velocities=[list(v) for v in source.velocities])


# --- nano.carve ------------------------------------------------------------------------------------------

def _lines(text: Any) -> List[str]:
    """The entries of a list field: one per line or between semicolons (the GUI's field is one line)."""
    return re.split(r"[;\n\r]+", str(text or ""))


def parse_facets(text: Any) -> List[Tuple[Tuple[int, int, int], float]]:
    """The entries ``h k l: d`` of ``carve.facets`` (lines or semicolons; blank ones skipped); R-nano-9 names the
    first bad one by its place."""
    out = []
    for n, line in enumerate((x for x in _lines(text) if x.strip()), start=1):
        head, sep, tail = line.partition(":")
        try:
            hkl = tuple(int(x) for x in head.replace(",", " ").split())
            d = float(tail)
        except ValueError:
            hkl, d = (), float("nan")
        if not sep or len(hkl) != 3 or not any(hkl) or not (math.isfinite(d) and d > 0):
            raise _refuse(R_NANO_9.format(n=n), axis="carve.facets")
        out.append((hkl, d))
    return out


def check_facets(values, structure, ctx):
    """carve.facets' check (R-nano-9): every line is ``h k l: d`` with d > 0 Å."""
    if (values or {}).get("carve.shape") != "facets" or not (values or {}).get("carve.facets"):
        return []
    try:
        parse_facets(values["carve.facets"])
    except RefusedError as exc:
        return list(exc.refusals)
    return []


def _rotations(source: Structure) -> List[np.ndarray]:
    """The Cartesian rotations of the crystal's point group (spglib, the cell's own setting), as matrices M acting on
    row vectors (r' = r M)."""
    import spglib
    lat = np.asarray(source.lattice, float)
    frac = np.asarray(source.positions, float) @ np.linalg.inv(lat)
    sym = spglib.get_symmetry((lat, frac % 1.0, list(source.numbers)), symprec=1e-3) or {}
    inv = np.linalg.inv(lat)
    out: List[np.ndarray] = []
    for w in sym.get("rotations", [np.eye(3, dtype=int)]):
        m = inv @ np.asarray(w, float).T @ lat
        if not any(np.allclose(m, x, atol=1e-6) for x in out):
            out.append(m)
    return out or [np.eye(3)]


def _planes(source: Structure, facets, symmetric: bool) -> Tuple[np.ndarray, np.ndarray]:
    """(unit normals, distances) of the facet planes, each form expanded under the point group when ``symmetric``;
    a plane given twice keeps the nearer distance."""
    lat = np.asarray(source.lattice, float)
    recip = np.linalg.inv(lat).T                     # rows a*, b*, c* (without 2π)
    rots = _rotations(source) if symmetric else [np.eye(3)]
    normals: List[np.ndarray] = []
    dist: List[float] = []
    for hkl, d in facets:
        g = np.asarray(hkl, float) @ recip
        n0 = g / np.linalg.norm(g)
        for m in rots:
            n = n0 @ m
            hit = next((k for k, x in enumerate(normals) if np.allclose(x, n, atol=1e-6)), None)
            if hit is None:
                normals.append(n)
                dist.append(float(d))
            else:
                dist[hit] = min(dist[hit], float(d))
    return np.array(normals), np.array(dist)


def _closed(normals: np.ndarray) -> bool:
    """The planes r·n ≤ d (d > 0) bound a polyhedron exactly when the origin is inside the normals' convex hull."""
    if len(normals) < 4 or np.linalg.matrix_rank(normals, tol=1e-8) < 3:
        return False
    from scipy.spatial import ConvexHull, QhullError
    try:
        hull = ConvexHull(normals)
    except QhullError:                               # a flat or degenerate set of normals
        return False
    return bool(np.all(hull.equations[:, -1] < -1e-9))


def _reach(normals: np.ndarray, dist: np.ndarray) -> float:
    """The largest distance from the center of the closed polyhedron's vertices (each three planes that meet, on the
    inner side of every plane)."""
    best = 0.0
    for i, j, k in itertools.combinations(range(len(normals)), 3):
        a = normals[[i, j, k]]
        if abs(np.linalg.det(a)) < 1e-9:
            continue
        x = np.linalg.solve(a, dist[[i, j, k]])
        if np.all(normals @ x <= dist + 1e-7):
            best = max(best, float(np.linalg.norm(x)))
    return best


def _center(source: Structure, v: Mapping[str, Any]) -> np.ndarray:
    lat = np.asarray(source.lattice, float)
    how = str(v["carve.center"])
    if how == "cell":
        return np.array([0.5, 0.5, 0.5]) @ lat
    if how == "position":
        if v.get("carve.position") is None:
            raise _refuse("'carve.position' needs a value", axis="carve.position")
        return np.asarray([float(x) for x in v["carve.position"]]) @ lat
    site = list(v.get("carve.site") or [0])
    i = int(site[0])
    if not 0 <= i < len(source.numbers):
        raise _refuse(f"'carve.site': no atom {i + 1} (the structure has {len(source.numbers)})", axis="carve.site")
    return np.asarray(source.positions[i], float)


def _shape(source: Structure, v: Mapping[str, Any]):
    """(inside(rel) -> bool array, reach Å): the shape's test on positions relative to the center."""
    if str(v["carve.shape"]) == "sphere":
        r = float(v["carve.radius"])
        return (lambda rel: np.einsum("ij,ij->i", rel, rel) <= (r + _PLANE_EPS) ** 2), r
    if not v.get("carve.facets"):
        raise _refuse("'carve.facets' needs a value", axis="carve.facets")
    normals, dist = _planes(source, parse_facets(v["carve.facets"]), bool(v["carve.symmetric"]))
    if not _closed(normals):
        raise _refuse(R_NANO_10, axis="carve.facets")
    return (lambda rel: np.all(rel @ normals.T <= dist + _PLANE_EPS, axis=1)), _reach(normals, dist)


def _carve_sites(source: Structure, values, ctx=NOCTX) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(positions relative to the center, source atom index, translation) of every crystal atom inside the shape,
    in the order of the atom index, then the translation (lexicographic)."""
    v = _values("nano.carve", values)
    center = _center(source, v)
    inside, reach = _shape(source, v)
    lat = np.asarray(source.lattice, float)
    xyz = np.asarray(source.positions, float).reshape(-1, 3)
    far = reach + _PLANE_EPS + float(np.max(np.linalg.norm(xyz - center, axis=1)))
    inv = np.linalg.inv(lat)
    lim = [int(math.ceil(far * float(np.linalg.norm(inv[:, k])))) + 1 for k in range(3)]
    # the whole lattice box is enumerated once; a box far above the build limit is refused by its volume first
    approx = (4.0 / 3.0) * math.pi * reach ** 3 / abs(float(np.linalg.det(lat))) * len(xyz)
    if approx > 8 * MAX_BUILD_ATOMS:
        check_size(int(approx))
    grid = np.stack(np.meshgrid(*[np.arange(-x, x + 1) for x in lim], indexing="ij"), axis=-1).reshape(-1, 3)
    shift = grid @ lat
    pos, idx, cells = [], [], []
    for a in range(len(xyz)):
        ctx.check()
        rel = xyz[a] - center + shift
        keep = inside(rel)
        if keep.any():
            pos.append(rel[keep])
            idx.append(np.full(int(keep.sum()), a))
            cells.append(grid[keep])
    if not pos:
        raise _refuse(R_NANO_8, axis="carve.shape")
    return np.concatenate(pos), np.concatenate(idx), np.concatenate(cells)


def _stoichiometric(numbers: np.ndarray, dist: np.ndarray, alive: np.ndarray, cell_counts: Mapping[int, int]
                    ) -> np.ndarray:
    """``alive`` less the fewest atoms that make the counts a whole multiple of the cell's reduced formula: per
    element, the farthest surplus atoms (ties by index)."""
    g = 0
    for c in cell_counts.values():
        g = math.gcd(g, int(c))
    unit = {z: int(c) // g for z, c in cell_counts.items()}
    have = {z: int(np.sum(alive & (numbers == z))) for z in unit}
    k = min(have[z] // unit[z] for z in unit)
    out = alive.copy()
    for z, u in unit.items():
        surplus = have[z] - k * u
        if surplus <= 0:
            continue
        cand = np.flatnonzero(alive & (numbers == z))
        order = sorted(cand, key=lambda i: (-dist[i], i))
        out[order[:surplus]] = False
    return out


def _prune(s: Structure, pos: np.ndarray, numbers: np.ndarray, alive: np.ndarray, k: int) -> np.ndarray:
    """``alive`` less the atoms with fewer than ``k`` bonded neighbors among the alive ones, repeated until none."""
    if k <= 0:
        return alive
    nb = neighbors(s, pos, numbers)
    out = alive.copy()
    while True:
        low = [i for i in np.flatnonzero(out) if sum(1 for j in nb[i] if out[j]) < k]
        if not low:
            return out
        out[low] = False


def _carve(source: Structure, values, ctx=NOCTX):
    v = _values("nano.carve", values)
    rel, idx, _ = _carve_sites(source, v, ctx)
    numbers = np.asarray(source.numbers, int)[idx]
    alive = np.ones(len(rel), bool)
    k = int(v["carve.min_neighbors"])
    stoich = bool(v["carve.stoichiometric"])
    if k > 0 or stoich:
        check_size(len(rel))
        probe = Structure.from_cell([1], [[0.0, 0.0, 0.0]], None, pbc=(False, False, False))
        dist = np.linalg.norm(rel, axis=1)
        cell_counts: Dict[int, int] = {}
        for z in source.numbers:
            cell_counts[int(z)] = cell_counts.get(int(z), 0) + 1
        while True:
            ctx.check()
            before = int(alive.sum())
            alive = _prune(probe, rel, numbers, alive, k)
            if stoich:
                alive = _stoichiometric(numbers, dist, alive, cell_counts)
            if int(alive.sum()) == before or not alive.any():
                break
    if not alive.any():
        raise _refuse(R_NANO_8, axis="carve.shape")
    check_size(int(alive.sum()))
    return rel[alive], idx[alive], v


def carve(source, values, *, ctx=NOCTX, seed=None) -> Built:
    """nano.carve: the crystal's atoms inside the sphere or the facets (module docstring), 0D, centered."""
    rel, idx, v = _carve(source, values, ctx)
    fields: Dict[str, Any] = {}
    for name in ("labels", "groups", "magmoms"):
        got = getattr(source, name, ())
        if got:
            fields[name] = [got[i] for i in idx]
    numbers = [int(source.numbers[i]) for i in idx]
    s = Structure.from_cell(numbers, rel.tolist(), None, pbc=(False, False, False), **fields)
    diameter = 2.0 * float(np.max(np.linalg.norm(rel, axis=1))) if len(rel) else 0.0
    # the clauses after the first ";" are the GUI readout's lines (builder_routes._readout)
    text = (f"{_formula(numbers, 'carve')}, {len(numbers):,} atoms; {diameter:.2f} Å across; the crystal's ratio is "
            f"{_reduced(source.numbers)}")
    return Built(structure=s, summary=text)


def carve_estimate(source, values) -> Estimate:
    """nano.carve's estimate: the carved count (the atoms are only counted, nothing is built) and its box."""
    if source is None or getattr(source, "periodicity", None) != 3:
        return Estimate(None)
    rel, _, _ = _carve(source, values)
    return Estimate(n_atoms=len(rel), cell=_box(rel))


# --- nano.roll -------------------------------------------------------------------------------------------

def check_roll(values, structure, ctx):
    """roll.m's check: the rolling vector is not (0, 0)."""
    v = values or {}
    if v.get("roll.n") is not None and int(v.get("roll.n") or 0) == 0 and int(v.get("roll.m") or 0) == 0:
        return [Refusal(ROLL_ZERO, axis="roll.m", category="setting")]
    return []


def roll_basis(source: Structure) -> Tuple[np.ndarray, bool]:
    """The 2 × 2 basis (rows a, b in the sheet's xy) the indices (n, m) are on, and whether the sheet is hexagonal:
    the standard chiral pair (a1, a1 - a2) of ``moire.lattice_of``'s 60° pair for a hexagonal sheet, else the sheet's
    own vectors."""
    from mace.builder.moire import HEXAGONAL, lattice_of
    lat = lattice_of(source.lattice[:2])
    if lat.kind == HEXAGONAL:
        a1, a2 = lat.basis
        return np.stack([a1, a1 - a2]), True
    return np.array([[float(source.lattice[0][0]), float(source.lattice[0][1])],
                     [float(source.lattice[1][0]), float(source.lattice[1][1])]]), False


def _period(basis: np.ndarray, n: int, m: int, kmax: int, sign: int) -> Optional[Tuple[int, int]]:
    """The shortest T = p a + q b (|p|, |q| ≤ kmax) perpendicular to C = n a + m b within the angle tolerance, with
    sign(C × T) = ``sign``; ties: the smaller (|p|, |q|, p, q)."""
    from mace.builder.moire import LATTICE_TOL
    c = n * basis[0] + m * basis[1]
    r = np.arange(-kmax, kmax + 1)
    p, q = (x.ravel() for x in np.meshgrid(r, r, indexing="ij"))
    t = np.outer(p, basis[0]) + np.outer(q, basis[1])
    lt = np.linalg.norm(t, axis=1)
    lc = float(np.linalg.norm(c))
    ok = lt > 1e-9
    cos = np.zeros_like(lt)
    cos[ok] = (t[ok] @ c) / (lt[ok] * lc)
    cross = c[0] * t[:, 1] - c[1] * t[:, 0]
    tol = math.sin(math.radians(LATTICE_TOL * 90.0))
    hit = np.flatnonzero(ok & (np.abs(cos) <= tol) & (np.sign(cross) == sign))
    if not len(hit):
        return None
    best = min(hit, key=lambda i: (round(float(lt[i]), 9), abs(int(p[i])), abs(int(q[i])), int(p[i]), int(q[i])))
    return int(p[best]), int(q[best])


def _tube_sites(source: Structure, basis: np.ndarray, n: int, m: int, pq: Tuple[int, int]) -> np.ndarray:
    """(u, v, z) of each atom of the C × T supercell (u along C, v along T, both in [0, 1)), in the order of the
    sheet's atoms, then the cell (lexicographic)."""
    p, q = pq
    mat = np.array([[n, m], [p, q]], float)
    inv = np.linalg.inv(mat)
    pos = np.asarray(source.positions, float).reshape(-1, 3)
    frac = pos[:, :2] @ np.linalg.inv(basis)
    frac = frac - np.floor(frac + _FRAC_EPS)
    corners = np.array([[0, 0], [n, m], [p, q], [n + p, m + q]])
    lo, hi = corners.min(axis=0) - 1, corners.max(axis=0) + 1
    ii, jj = np.meshgrid(np.arange(lo[0], hi[0] + 1), np.arange(lo[1], hi[1] + 1), indexing="ij")
    grid = np.stack([ii.ravel(), jj.ravel()], axis=1)
    out = []
    for a in range(len(pos)):
        uv = (frac[a] + grid) @ inv
        keep = np.all((uv >= -_FRAC_EPS) & (uv < 1.0 - _FRAC_EPS), axis=1)
        uv = uv[keep]
        uv = uv - np.floor(uv + _FRAC_EPS)
        out.append(np.column_stack([uv, np.full(len(uv), pos[a, 2]), np.full(len(uv), a)]))
    return np.concatenate(out)


def _roll_plan(source: Structure, values):
    v = _values("nano.roll", values)
    n, m = int(v["roll.n"]), int(v["roll.m"])
    if n == 0 and m == 0:
        raise _refuse(ROLL_ZERO, axis="roll.m")
    basis, hexagonal = roll_basis(source)
    inside = str(v["roll.inside"])
    kmax = int(v["roll.max_period"])
    pq = _period(basis, n, m, kmax, 1 if inside == "bottom" else -1)
    if pq is None:
        raise _refuse(R_NANO_11.format(k=kmax, n=n, m=m), axis="roll.max_period", value=kmax)
    cells = abs(n * pq[1] - m * pq[0])
    per = cells * len(source.numbers)
    length = int(v["roll.length"])
    check_size(per * length)
    return v, n, m, basis, pq, per, length, inside, hexagonal


def _rolled(source: Structure, basis, n, m, pq, inside) -> Tuple[np.ndarray, np.ndarray, float, float, float]:
    """(positions of one period, the sheet atom of each, |T|, R, sheet thickness): the tube along +x."""
    sites = _tube_sites(source, basis, n, m, pq)
    c = n * basis[0] + m * basis[1]
    t = pq[0] * basis[0] + pq[1] * basis[1]
    big_r = float(np.linalg.norm(c)) / (2.0 * math.pi)
    lt = float(np.linalg.norm(t))
    z = np.asarray(source.positions, float)[:, 2]
    z0 = 0.5 * (float(z.max()) + float(z.min()))
    h = sites[:, 2] - z0
    r = big_r + (h if inside == "bottom" else -h)
    phi = 2.0 * math.pi * sites[:, 0]
    pos = np.column_stack([sites[:, 1] * lt, r * np.cos(phi), r * np.sin(phi)])
    return pos, sites[:, 3].astype(int), lt, big_r, float(z.max() - z.min())


def _closest(pos: np.ndarray, numbers: Sequence[int], pbc, cell) -> float:
    """The smallest d / (R_i + R_j) over atom pairs (bond radii; images along the periodic axes), inf for none
    within twice the largest radius."""
    Atoms = deps.load("ase", _TITLES["roll"]).Atoms
    neighbor_list = deps.load("ase.neighborlist", _TITLES["roll"]).neighbor_list
    from mace.gui.structures import _bond_radii                  # the bond rule's radii
    rad = np.asarray(_bond_radii(list(numbers)), float)
    cut = TIGHT * 2.0 * float(rad.max())
    i, j, d = neighbor_list("ijd", Atoms(positions=pos, cell=cell, pbc=pbc), cut)
    if not len(i):
        return math.inf
    return float(np.min(d / (rad[i] + rad[j])))


def _too_tight(source: Structure, pos: np.ndarray, idx: np.ndarray, lt: float) -> bool:
    numbers = [int(source.numbers[k]) for k in idx]
    ext = pos.max(axis=0) - pos.min(axis=0)
    tube = _closest(pos, numbers, (True, False, False),
                    np.diag([lt, ext[1] + GUI_BOX_VACUUM_A, ext[2] + GUI_BOX_VACUUM_A]))
    if tube >= TIGHT:
        return False
    sp = np.asarray(source.positions, float)
    cell = np.array([list(source.lattice[0]), list(source.lattice[1]),
                     [0.0, 0.0, float(sp[:, 2].max() - sp[:, 2].min()) + GUI_BOX_VACUUM_A]])
    flat = _closest(sp, list(source.numbers), (True, True, False), cell)
    return tube < flat - 1e-9


def _check_tight(source: Structure, v, n, m, basis, pq, inside):
    pos, idx, lt, big_r, thick = _rolled(source, basis, n, m, pq, inside)
    if not _too_tight(source, pos, idx, lt):
        return pos, idx, lt
    kmax = int(v["roll.max_period"])
    sign = 1 if inside == "bottom" else -1
    big = (0, 0)
    for k in range(2, _SMALLEST_MAX + 1):
        if max(abs(k * n), abs(k * m)) > 100:
            break
        pk = _period(basis, k * n, k * m, kmax, sign)
        if pk is None:
            continue
        p2, i2, l2, _, _ = _rolled(source, basis, k * n, k * m, pk, inside)
        if not _too_tight(source, p2, i2, l2):
            big = (k * n, k * m)
            break
    raise _refuse(R_NANO_12.format(n=n, m=m, r=f"{big_r:.2f}", t=f"{thick:.2f}", n_min=big[0], m_min=big[1]),
                  axis="roll.n", value=n)


def roll(source, values, *, ctx=NOCTX, seed=None) -> Built:
    """nano.roll: the sheet rolled along (n, m) into a single-wall tube (module docstring), 1D along +x."""
    v, n, m, basis, pq, per, length, inside, hexagonal = _roll_plan(source, values)
    pos, idx, lt = _check_tight(source, v, n, m, basis, pq, inside)
    ctx.check()
    allpos = np.concatenate([pos + np.array([k * lt, 0.0, 0.0]) for k in range(length)])
    allidx = np.tile(idx, length)
    fields: Dict[str, Any] = {}
    for name in ("labels", "groups", "magmoms"):
        got = getattr(source, name, ())
        if got:
            fields[name] = [got[i] for i in allidx]
    numbers = [int(source.numbers[i]) for i in allidx]
    s = Structure.from_cell(numbers, allpos.tolist(), ((length * lt, 0.0, 0.0), None, None),
                            pbc=(True, False, False), **fields)
    radius = float(np.max(np.hypot(pos[:, 1], pos[:, 2])))
    kind = ""
    if hexagonal and n == m:
        kind = "armchair "
    elif hexagonal and (n == 0 or m == 0):
        kind = "zigzag "
    basis_text = "(n, m) as chiral indices" if hexagonal else "(n, m) on the sheet's a and b"
    text = (f"{_formula(numbers, 'roll')}, {len(numbers):,} atoms, period {lt:.3f} Å; ({n}, {m}) {kind}tube, "
            f"{basis_text}; {2 * radius:.2f} Å across")
    return Built(structure=s, summary=text)


def roll_estimate(source, values) -> Estimate:
    """nano.roll's estimate: |det [C; T]| sheet cells × the sheet's atoms × ``roll.length``, and the tube's box."""
    if source is None or getattr(source, "periodicity", None) != 2:
        return Estimate(None)
    v, n, m, basis, pq, per, length, inside, _ = _roll_plan(source, values)
    big_r = float(np.linalg.norm(n * basis[0] + m * basis[1])) / (2.0 * math.pi)
    z = np.asarray(source.positions, float)[:, 2]
    side = 2.0 * big_r + float(z.max() - z.min()) + GUI_BOX_VACUUM_A
    lt = float(np.linalg.norm(pq[0] * basis[0] + pq[1] * basis[1]))
    return Estimate(n_atoms=per * length, cell=((lt * length, 0.0, 0.0), (0.0, side, 0.0), (0.0, 0.0, side)))


# --- the groupings: layers and shells --------------------------------------------------------------------

def coordination(nb: Sequence[Sequence[int]], alive: Optional[set] = None) -> List[int]:
    if alive is None:
        return [len(x) for x in nb]
    return [sum(1 for j in x if j in alive) if i in alive else 0 for i, x in enumerate(nb)]


def layers_of(s: Structure, nb: Optional[Sequence[Sequence[int]]] = None) -> List[int]:
    """Each atom's layer (module docstring): 1 for the innermost, the count for the surface."""
    nb = neighbors(s) if nb is None else nb
    numbers = list(s.numbers)
    full = coordination(nb)
    ref: Dict[int, int] = {}
    for z, c in zip(numbers, full):
        ref[z] = max(ref.get(z, 0), c)
    alive = set(range(len(numbers)))
    peeled: List[List[int]] = []
    while alive:
        c = coordination(nb, alive)
        low = sorted(i for i in alive if c[i] < ref[numbers[i]])
        if not low or len(low) == len(alive):
            peeled.append(sorted(alive))
            break
        peeled.append(low)
        alive -= set(low)
    out = [0] * len(numbers)
    for k, layer in enumerate(peeled):
        for i in layer:
            out[i] = len(peeled) - k
    return out


def _distances(s: Structure) -> np.ndarray:
    """Each atom's distance from the center: a particle's centroid, or a wire's or tube's axis (the line along x
    through the mean y and z)."""
    pos = np.asarray(s.positions, float).reshape(-1, 3)
    if s.periodicity == 1:
        yz = pos[:, 1:] - pos[:, 1:].mean(axis=0)
        return np.hypot(yz[:, 0], yz[:, 1])
    return np.linalg.norm(pos - pos.mean(axis=0), axis=1)


def shells_of(s: Structure, tolerance: float, nb: Optional[Sequence[Sequence[int]]] = None,
              layers: Optional[Sequence[int]] = None, kind: str = "orderings") -> List[Dict[str, Any]]:
    """The shells (module docstring), from the center outward: each {number, layer, atoms, indices, distance,
    coordination, element}."""
    nb = neighbors(s) if nb is None else nb
    layers = layers_of(s, nb) if layers is None else layers
    coord = coordination(nb)
    dist = _distances(s)
    numbers = list(s.numbers)
    groups: Dict[Tuple[int, int, int], List[int]] = {}
    for i in range(len(numbers)):
        groups.setdefault((numbers[i], layers[i], coord[i]), []).append(i)
    shells: List[List[int]] = []
    for key in sorted(groups):
        members = sorted(groups[key], key=lambda i: (dist[i], i))
        cur = [members[0]]
        for i in members[1:]:
            if dist[i] - dist[cur[0]] <= tolerance:
                cur.append(i)
            else:
                shells.append(cur)
                cur = [i]
        shells.append(cur)
    shells.sort(key=lambda sh: (round(float(np.mean(dist[sh])), 6), layers[sh[0]], coord[sh[0]], numbers[sh[0]], sh[0]))
    syms = _symbols(numbers, kind)
    return [{"number": k + 1, "layer": int(layers[sh[0]]), "atoms": len(sh), "indices": sorted(int(i) for i in sh),
             "distance": round(float(np.mean(dist[sh])), 4), "coordination": int(coord[sh[0]]),
             "element": syms[sh[0]]} for k, sh in enumerate(shells)]


def _report(s: Structure, tolerance: float) -> Dict[str, Any]:
    nb = neighbors(s)
    layers = layers_of(s, nb)
    shells = shells_of(s, tolerance, nb, layers, kind="compose")
    n_layers = max(layers) if layers else 0
    return {"shells": shells,
            "layers": [{"number": k, "atoms": sum(1 for x in layers if x == k)} for k in range(1, n_layers + 1)]}


# --- nano.compose ----------------------------------------------------------------------------------------

def parse_ratio(text: Any) -> Dict[str, float]:
    """``compose.ratio``'s ``El=fraction`` pairs (commas or spaces between them); RATIO_TEXT for a bad token."""
    atomic_numbers = deps.load("ase.data", _TITLES["compose"]).atomic_numbers
    out: Dict[str, float] = {}
    for token in str(text or "").replace(",", " ").replace(";", " ").split():
        el, sep, val = token.partition("=")
        try:
            x = float(val)
        except ValueError:
            x = float("nan")
        if not sep or el not in atomic_numbers or el in out or not (math.isfinite(x) and x >= 0):
            raise _refuse(RATIO_TEXT, axis="compose.ratio")
        out[el] = x
    if not out:
        raise _refuse(RATIO_TEXT, axis="compose.ratio")
    return out


def check_ratio(values, structure, ctx):
    """compose.ratio's check: El=fraction pairs (RATIO_TEXT) summing to 1 (R-nano-13)."""
    text = (values or {}).get("compose.ratio")
    if not text or (values or {}).get("compose.mode") not in ("random", "janus"):
        return []
    try:
        ratio = parse_ratio(text)
    except RefusedError as exc:
        return list(exc.refusals)
    s = sum(ratio.values())
    if abs(s - 1.0) > RATIO_TOL + 1e-12:
        return [Refusal(R_NANO_13.format(s=f"{s:g}"), axis="compose.ratio", category="setting")]
    return []


def check_replace(values, structure, ctx):
    """compose.replace's and orderings.replace's check (R-nano-14): each element is in the structure."""
    if structure is None:
        return []
    kind = "orderings" if any(str(k).startswith("orderings.") for k in (values or {})) else "compose"
    have = set(_symbols(structure.numbers, kind))
    out = []
    for key in ("compose.replace", "orderings.replace"):
        for el in (values or {}).get(key) or ():
            if el not in have:
                out.append(Refusal(R_NANO_14.format(el=el), axis=key, category="setting", value=el))
                break
    return out


def parse_sequence(text: Any) -> List[str]:
    atomic_numbers = deps.load("ase.data", _TITLES["compose"]).atomic_numbers
    items = str(text or "").replace(",", " ").split()
    if not items or any(x not in atomic_numbers or x == "X" for x in items):
        raise _refuse(SEQUENCE_TEXT, axis="compose.sequence")
    return items


def check_sequence(values, structure, ctx):
    """compose.sequence's check: element symbols only."""
    if (values or {}).get("compose.mode") != "layers" or not (values or {}).get("compose.sequence"):
        return []
    try:
        parse_sequence(values["compose.sequence"])
    except RefusedError as exc:
        return list(exc.refusals)
    return []


def largest_remainder(fractions: Mapping[str, float], n: int) -> Dict[str, int]:
    """Whole counts summing to ``n`` nearest ``fractions`` × n (the fractions scaled to sum 1): the floors, then one
    more for the largest remainders (ties in the elements' alphabetical order)."""
    els = sorted(fractions)
    total = sum(float(fractions[e]) for e in els)
    exact = [float(fractions[e]) / total * n if total > 0 else 0.0 for e in els]
    counts = [int(math.floor(x + 1e-12)) for x in exact]
    rest = n - sum(counts)
    order = sorted(range(len(els)), key=lambda k: (-(exact[k] - counts[k]), els[k]))
    for k in order[:rest]:
        counts[k] += 1
    return dict(zip(els, counts))


def _taking_part(s: Structure, replace: Any, kind: str) -> List[int]:
    if not replace:
        return list(range(len(s.numbers)))
    want = {_z(el, kind) for el in replace}
    return [i for i, z in enumerate(s.numbers) if int(z) in want]


def _direction(s: Structure, v) -> np.ndarray:
    d = np.asarray([float(x) for x in v["compose.direction"]], float)
    norm = float(np.linalg.norm(d))
    if norm < 1e-12:
        raise _refuse(DIRECTION_ZERO, axis="compose.direction")
    d = d / norm
    if s.periodicity == 1 and v["compose.mode"] == "janus" and abs(float(d[0])) > _AXIS_EPS:
        raise _refuse(R_NANO_17, axis="compose.direction")
    return d


def _ties(order: List[int], key: np.ndarray, tol: float, rng: random.Random) -> List[int]:
    """``order`` (sorted by ``key``) with each run of keys within ``tol`` of its first shuffled by ``rng``."""
    out: List[int] = []
    k = 0
    while k < len(order):
        j = k + 1
        while j < len(order) and key[order[j]] - key[order[k]] <= tol:
            j += 1
        run = order[k:j]
        if len(run) > 1:
            rng.shuffle(run)
        out.extend(run)
        k = j
    return out


def _deal(order: Sequence[int], counts: Mapping[str, int]) -> Dict[int, int]:
    out: Dict[int, int] = {}
    k = 0
    for el in sorted(counts):
        z = _z(el, "compose")
        for i in order[k:k + counts[el]]:
            out[int(i)] = z
        k += counts[el]
    return out


def _surface_depth(s: Structure, part: Sequence[int]) -> np.ndarray:
    """Each atom's depth below the surface: a particle's distance inside its convex hull, a wire's or tube's
    distance inside its outer radius."""
    if s.periodicity == 1:
        d = _distances(s)
        return float(d.max()) - d
    pos = np.asarray(s.positions, float).reshape(-1, 3)
    if len(pos) < 4 or np.linalg.matrix_rank(pos - pos.mean(axis=0), tol=1e-6) < 3:
        return np.zeros(len(pos))
    from scipy.spatial import ConvexHull
    hull = ConvexHull(pos)
    depth = -(pos @ hull.equations[:, :3].T + hull.equations[:, 3])
    return np.clip(depth.min(axis=1), 0.0, None)


def _assign(s: Structure, v, seed, report) -> Dict[int, int]:
    """atom index -> its new atomic number, for the mode's atoms."""
    mode = str(v["compose.mode"])
    part = _taking_part(s, v.get("compose.replace"), "compose")
    tol = float(v["compose.tolerance"])
    rng = random.Random(0 if seed is None else int(seed))
    if mode in ("random", "janus"):
        if not v.get("compose.ratio"):
            raise _refuse("'compose.ratio' needs a value", axis="compose.ratio")
        problems = check_ratio(v, s, None)
        if problems:
            raise RefusedError(problems)
        counts = largest_remainder(parse_ratio(v["compose.ratio"]), len(part))
        if mode == "random":
            order = list(part)
            rng.shuffle(order)
            return _deal(order, counts)
        d = _direction(s, v)
        pos = np.asarray(s.positions, float).reshape(-1, 3)
        proj = (pos - pos.mean(axis=0)) @ d
        order = sorted(part, key=lambda i: (proj[i], i))
        return _deal(_ties(order, proj, tol, rng), counts)
    if mode == "core_shell":
        core, shell = _symbol(v.get("compose.core")), _symbol(v.get("compose.shell"))
        if core is None or shell is None:
            raise _refuse("'compose.core' needs a value" if core is None else "'compose.shell' needs a value",
                          axis="compose.core" if core is None else "compose.shell")
        if str(v["compose.shell_by"]) == "layers":
            layers = _layer_list(report, len(s.numbers))
            top = max(layers) if layers else 0
            if top <= 1:
                raise _refuse(R_NANO_18, axis="compose.shell_by")
            k = int(v["compose.shell_layers"])
            outer = {i for i in part if layers[i] > top - k}
        else:
            depth = _surface_depth(s, part)
            t = float(v["compose.shell_thickness"])
            outer = {i for i in part if depth[i] <= t + 1e-9}
        return {i: _z(shell, "compose") if i in outer else _z(core, "compose") for i in part}
    if mode == "layers":
        if not v.get("compose.sequence"):
            raise _refuse("'compose.sequence' needs a value", axis="compose.sequence")
        seq = parse_sequence(v["compose.sequence"])
        d = _direction(s, v)
        pos = np.asarray(s.positions, float).reshape(-1, 3)
        proj = pos @ d
        order = sorted(part, key=lambda i: (proj[i], i))
        out: Dict[int, int] = {}
        plane, first = 0, None
        for i in order:
            if first is None:
                first = proj[i]
            elif proj[i] - first > tol:
                plane += 1
                first = proj[i]
            out[i] = _z(seq[plane % len(seq)], "compose")
        return out
    if mode == "shells":
        shells = report["shells"]
        named = parse_assign(v.get("compose.assign"), len(shells))
        allowed = set(part)
        out = {}
        for number, el in named.items():
            for i in shells[number - 1]["indices"]:
                if i in allowed:
                    out[i] = _z(el, "compose")
        return out
    # picked atoms
    picked = [int(i) for i in (v.get("compose.atoms") or ())]
    if not picked:
        raise _refuse(R_NANO_16, axis="compose.atoms")
    el = _symbol(v.get("compose.element"))
    if el is None:
        raise _refuse("'compose.element' needs a value", axis="compose.element")
    n = len(s.numbers)
    bad = [i for i in picked if not 0 <= i < n]
    if bad:
        raise _refuse(f"'compose.atoms': no atom {bad[0] + 1} (the structure has {n})", axis="compose.atoms")
    allowed = set(part)
    return {i: _z(el, "compose") for i in picked if i in allowed}


def _layer_list(report, n) -> List[int]:
    out = [0] * n
    for sh in report["shells"]:
        for i in sh["indices"]:
            out[i] = sh["layer"]
    return out


def parse_assign(text: Any, k: int) -> Dict[int, str]:
    """``compose.assign``'s entries ``<shell>: <El>`` (lines or semicolons; blank ones skipped); R-nano-15 names the
    first bad one by its place."""
    atomic_numbers = deps.load("ase.data", _TITLES["compose"]).atomic_numbers
    out: Dict[int, str] = {}
    for n, line in enumerate((x for x in _lines(text) if x.strip()), start=1):
        head, sep, tail = line.partition(":")
        el = tail.strip()
        try:
            number = int(head.strip())
        except ValueError:
            number = 0
        if not sep or not 1 <= number <= k or el not in atomic_numbers or el == "X":
            raise _refuse(R_NANO_15.format(n=n, k=k), axis="compose.assign")
        out[number] = el
    if not out:
        raise _refuse(R_NANO_15.format(n=1, k=k), axis="compose.assign")
    return out


def _check_source(source) -> None:
    if source is None or getattr(source, "periodicity", None) not in (0, 1):
        raise _refuse(COMPOSE_INPUT, axis="source", category="structure")


def compose(source, values, *, ctx=NOCTX, seed=None) -> Built:
    """nano.compose: the mode's atoms get their new elements (module docstring); the periodicity, positions and cell
    stay. ``info`` holds the shells and layers of the source (the panel's Shells table)."""
    _check_source(source)
    v = _values("nano.compose", values)
    problems = check_replace(v, source, ctx)
    if problems:
        raise RefusedError(problems)
    report = _report(source, float(v["compose.tolerance"]))
    ctx.check()
    new = _assign(source, v, seed, report)
    numbers = list(source.numbers)
    changed = []
    for i, z in sorted(new.items()):
        if numbers[i] != z:
            numbers[i] = z
            changed.append(i)
    s = _structure(source, numbers, changed, "compose")
    syms = _symbols(numbers, "compose")
    for sh in report["shells"]:
        els = sorted({syms[i] for i in sh["indices"]})
        sh["now"] = " ".join(els)
    counts = _counts(numbers, "compose")
    n = len(numbers)
    parts = ", ".join(f"{el} {c:,} ({100.0 * c / n:.1f} %)" for el, c in counts.items())
    text = f"{_formula(numbers, 'compose')}, {n:,} atoms; {parts}; {len(changed):,} atoms changed"
    return Built(structure=s, summary=text, info={"shells": report["shells"], "layers": report["layers"],
                                                  "counts": counts, "changed": len(changed)})


def compose_estimate(source, values) -> Estimate:
    """nano.compose's estimate: the source's own count and box (the atoms only change element)."""
    if source is None or getattr(source, "periodicity", None) not in (0, 1):
        return Estimate(None)
    pos = np.asarray(source.positions, float).reshape(-1, 3)
    period = float(source.lattice[0][0]) if source.periodicity == 1 else None
    return Estimate(n_atoms=len(pos), cell=_box(pos, period))


# --- nano.orderings --------------------------------------------------------------------------------------

def check_window(values, structure, ctx):
    """orderings.fraction_max's check: the window is not empty."""
    v = values or {}
    lo, hi = v.get("orderings.fraction_min"), v.get("orderings.fraction_max")
    if lo is not None and hi is not None and float(lo) > float(hi):
        return [Refusal(WINDOW_TEXT, axis="orderings.fraction_max", category="setting")]
    return []


def _ordering_plan(source, values):
    _check_source(source)
    v = _values("nano.orderings", values)
    problems = check_replace(v, source, None) + check_window(v, source, None)
    if problems:
        raise RefusedError(problems)
    elements = [str(x) for x in (v.get("orderings.elements") or ())]
    if len(elements) < 2:
        raise _refuse("'orderings.elements' needs two or three elements", axis="orderings.elements")
    part = set(_taking_part(source, v.get("orderings.replace"), "orderings"))
    shells = [sh for sh in shells_of(source, float(v["orderings.tolerance"]), kind="orderings")
              if sh["indices"][0] in part]
    return v, elements, shells, len(part)


def _apply(source: Structure, shells, choice: Sequence[str]) -> Structure:
    numbers = list(source.numbers)
    changed = []
    for sh, el in zip(shells, choice):
        z = _z(el, "orderings")
        for i in sh["indices"]:
            if numbers[i] != z:
                numbers[i] = z
                changed.append(i)
    return _structure(source, numbers, sorted(changed), "orderings")


def _fraction(shells, choice, first: str, total: int) -> float:
    return sum(sh["atoms"] for sh, el in zip(shells, choice) if el == first) / total if total else 0.0


def orderings(source, values, *, ctx=NOCTX, seed=None) -> Iterator[Tuple[Structure, Dict[str, Any]]]:
    """nano.orderings: every assignment of the elements to whole shells, in the product order of the elements as
    given (shell 1 first), those whose first element's fraction lies in the window; each yielded as
    ``(Structure, {"shells": "<El per shell>", "label": "<formula>-<k>"})``, k counting every assignment from 1."""
    v, elements, shells, total = _ordering_plan(source, values)
    lo, hi = float(v["orderings.fraction_min"]), float(v["orderings.fraction_max"])
    for k, choice in enumerate(itertools.product(elements, repeat=len(shells)), start=1):
        ctx.check()
        f = _fraction(shells, choice, elements[0], total)
        if not lo - 1e-12 <= f <= hi + 1e-12:
            continue
        s = _apply(source, shells, choice)
        yield s, {"shells": " ".join(choice), "label": f"{_formula(s.numbers, 'orderings')}-{k}"}


def ordering(source, values, variant) -> Structure:
    """BK39: one candidate of ``nano.orderings`` built again from its variant's shells."""
    _, _, shells, _ = _ordering_plan(source, values)
    choice = str(variant.get("shells") or "").split()
    if len(choice) != len(shells):
        raise _refuse(f"the variant names {len(choice)} shells; this structure has {len(shells)}", category="input")
    return _apply(source, shells, choice)


def orderings_estimate(source, values) -> Estimate:
    """nano.orderings' estimate: elements ** shells assignments (a bound when the window can drop some)."""
    if source is None or getattr(source, "periodicity", None) not in (0, 1):
        return Estimate(None)
    v, elements, shells, _ = _ordering_plan(source, values)
    count = len(elements) ** len(shells)
    window = float(v["orderings.fraction_min"]) > 0.0 or float(v["orderings.fraction_max"]) < 1.0
    text = (f"{count:,} arrangements of {len(elements)} elements on {len(shells)} shell"
            f"{'s' if len(shells) != 1 else ''}{' before the fraction window' if window else ''}")
    pos = np.asarray(source.positions, float).reshape(-1, 3)
    period = float(source.lattice[0][0]) if source.periodicity == 1 else None
    return Estimate(n_atoms=len(pos), cell=_box(pos, period), count=count, count_is_bound=window, summary=text)
