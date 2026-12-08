"""Build Crystal and Reduce Symmetry (P5-B PB-C1): a crystal from a space group, its lattice and the asymmetric unit
(``crystal.build``), the special positions and subgroups of a space group (``crystal.positions``), and a 3D structure
described in a subgroup of its space group, or in P1 (``crystal.reduce``).

The special positions are computed, not tabulated (neither spglib nor ASE exposes a Wyckoff table, and no data file
is added). A group's operations are ASE's (``ase.spacegroup.Spacegroup(number, setting).get_symop()``: the operations
``ase.spacegroup.crystal`` expands with and ``mace.preopt.cifout.write`` writes). Every point of the ``GRID``³ grid of
the cell gets its site-symmetry set, the operations (R, t) with R·x + t ≡ x (mod 1), in exact integer arithmetic (the
operations map the grid onto itself: their rotations are integer in the cell's basis and their translations
multiples of 1/24). Points are grouped by that set up to the group's own conjugation (the set of g·x is g S g⁻¹), and
each class is one special position: multiplicity = operations / the set's size, dimension = 3 − the rank of the
stacked (R − I), the free directions from the null space, written as International Tables writes coordinates
("x, 0, 0", "x, x, z"). The site-symmetry symbol and the Wyckoff letter come from spglib on a probe structure (the
position's orbit plus three generic orbits of other elements, which fixes the group to exactly this one, checked:
the number and an identity transformation), the way ``mace.builder.cell._wyckoff_of`` labels an empty site; a letter
spglib cannot vouch for is left out, never guessed.

Subgroups (one rule for Build Crystal and for loaded structures): of the operation sets ASE builds (every group, its
setting 1 and, where it exists, 2), those that are a subset of the given operations as they stand in this cell (the
same integer rotations; translations equal modulo 1 within ``OP_TOL``, or for a loaded structure within the tolerance
its operations were found at, ``translation_tol``); index = given operations / the subgroup's.
Those are the rows "in this cell" (the rule ``"cell"``). The rule ``"all"`` (``SUBGROUP_RULE``, the one place that
choice is made) adds every other subgroup that contains the cell's translations: the subgroups are enumerated from
the operations (``_enumerate``), grouped into classes of conjugates, and a class with no member in ASE's form in this
cell is one more row, reached by a change of cell, origin or axes that spglib names for a probe structure
(``cell_change``); the changed structure must then show the group as a row "in this cell", or the row is refused.

A Builder file of a built or reduced crystal (its hint's ``source`` in ``FILE_SOURCES``) is written in its space group
through ``mace.preopt.cifout.write`` (``file_cif``, called by ``mace.builder.store``), or in P1 with the reason, which
the result's summary then ends with (``file_note``).

An area module (BK4): numpy, ``mace.core`` and ``mace.builder`` at module level; ASE and spglib inside functions.
"""
from __future__ import annotations

import functools
import math
import re
from fractions import Fraction
from typing import Any, Dict, List, Mapping, NamedTuple, Optional, Sequence, Tuple

import numpy as np

from mace.builder.base import NOCTX, Built, Estimate
from mace.core.refusal import Choice, Refusal, RefusedError
from mace.core.structure import Structure, SymmetryHint

BUILDER_AREA = True          # BK4: an area module (numpy at module level, ASE and spglib inside functions)

# --- refusals (BK104; CODES R-1: one sentence, no trailing period) ---------------------------------------------------
R_CRY_1 = "Site line {n}: write an element and three fractional coordinates, El x y z"
R_CRY_2 = "{symbol} is not an element (site line {n})"
R_CRY_3 = "{system} cells need {what}"
R_CRY_4 = "Sites {i} and {j} generate the same position; remove one of them or move it"
R_CRY_5 = "Space group {g} has one setting"
R_CRY_6 = "{symbol} (No. {n}, setting {s}) is not a subgroup here in this cell; choose one from the list"
#: a lattice value the crystal system fixes, given with another value (named by the field, B9)
R_CRY_FIXED = "{system} cells fix {name} {rule}; leave it empty"
#: three angles that make no cell (the metric's determinant is not positive)
R_CRY_ANGLES = "α, β and γ make no cell: each angle must be smaller than the sum of the other two"
#: R456-D-4: the space group put two atoms closer than the overlap limit (``fragments.overlap``, F456-58's rule;
#: ``crystal.overlap``), named with the typed site each came from
R_CRY_OVERLAP = ("Atoms {i} ({a}, site {si}) and {j} ({b}, site {sj}) are {d} Å apart, under the overlap limit {limit} "
                 "× the sum of their bond radii ({cut} Å); use a special position, a larger merge distance or a "
                 "lower limit")
#: Build Crystal's hints while the dialog is empty (the panel's, the same texts on every surface)
HINT_GROUP = "Choose a space group"
HINT_ATOMS = "Add an atom to see the crystal"
#: what a subgroup list holds, said under it: the report of ``crystal.positions`` (Build Crystal's list and the CLI)
SUBGROUP_NOTE_BUILD = ("Rows marked new cell, new origin or new axes move the structure into the subgroup's standard "
                       "cell.")
#: and Reduce Symmetry's list, which follows its Repeat field
SUBGROUP_NOTE = SUBGROUP_NOTE_BUILD + " Subgroups with a larger cell appear after a repeat."
#: the rule the subgroup lists follow when a lattice is given: "all" = every subgroup that contains the cell's
#: translations, the ones that need another cell, origin or axes included; "cell" = only the groups ASE builds in
#: the current cell. The one place the choice is made (``_subgroup_rows``)
SUBGROUP_RULE = "all"

GRID = 24                    # the special positions' fixed coordinates are multiples of 1/24 (halves to eighths)
OP_TOL = 1e-4                # fractional: two translations equal modulo 1 (cifout.MATCH_TOL's size)
TRANSLATION_TOL_MAX = 0.01   # fractional: below half of 1/24, the closest two of ASE's translations come
SITE_TOL = 1e-4              # fractional: a site on a special position, as typed (1/3 as 0.3333 is on it)
SITE_MERGE = 1e-3            # fractional: ase.spacegroup.crystal's smallest merge distance (editor.new_cell's floor)

#: (system, first group, last group): International Tables A's crystal systems
SYSTEMS: Tuple[Tuple[str, int, int], ...] = (
    ("Triclinic", 1, 2), ("Monoclinic", 3, 15), ("Orthorhombic", 16, 74), ("Tetragonal", 75, 142),
    ("Trigonal", 143, 167), ("Hexagonal", 168, 194), ("Cubic", 195, 230))
#: the rhombohedral groups: setting 2 is rhombohedral axes, setting 1 hexagonal axes
RHOMBOHEDRAL = frozenset({146, 148, 155, 160, 161, 166, 167})
LATTICE_KEYS = ("crystal.a", "crystal.b", "crystal.c", "crystal.alpha", "crystal.beta", "crystal.gamma")
_NAMES = {"crystal.a": "a", "crystal.b": "b", "crystal.c": "c", "crystal.alpha": "α", "crystal.beta": "β",
          "crystal.gamma": "γ"}
_SUB = str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉")
_UNSUB = str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789")


def _refuse(reason: str, *, axis: str = "", category: str = "setting", value: Any = None) -> RefusedError:
    return RefusedError([Refusal(reason, axis=axis, category=category, value=value)])


# --- groups ----------------------------------------------------------------------------------------------------------

def system_of(group: int) -> str:
    return next(name for name, lo, hi in SYSTEMS if lo <= int(group) <= hi)


def hm_symbol(ase_symbol: str) -> str:
    """ASE's spaced Hermann-Mauguin symbol ("P 21/c", "P 63/m m c") in its short printed form with real subscripts
    ("P2₁/c", "P6₃/mmc"); a screw axis n_k is two digits in one token, k < n."""
    out = []
    for tok in ase_symbol.split():
        out.append(re.sub(r"([2346])([1-5])", lambda m: m.group(1) + m.group(2).translate(_SUB)
                          if int(m.group(2)) < int(m.group(1)) else m.group(0), tok))
    return "".join(out)


def plain_symbol(symbol: str) -> str:
    """A symbol for matching what a user types: no spaces, underscores or subscripts, lower case ("p21/c")."""
    return symbol.translate(_UNSUB).replace("_", "").replace(" ", "").lower()


class Group(NamedTuple):
    number: int
    setting: int
    symbol: str                  # short Hermann-Mauguin, real subscripts
    rotations: np.ndarray        # k × 3 × 3 int: every operation in the conventional cell, centering included
    translations: np.ndarray     # k × 3 float, in [0, 1)
    system: str


def settings_of(group: int) -> Tuple[int, ...]:
    """(1,) or (1, 2): ASE's settings of a group (origin choice 2, or rhombohedral axes)."""
    return _settings(int(group))


@functools.lru_cache(maxsize=None)
def _settings(group: int) -> Tuple[int, ...]:
    from ase.spacegroup import Spacegroup
    from ase.spacegroup.spacegroup import SpacegroupNotFoundError
    try:
        Spacegroup(group, 2)
    except SpacegroupNotFoundError:                        # ASE's data has no second setting of this group
        return (1,)
    return (1, 2)


@functools.lru_cache(maxsize=None)
def group(number: int, setting: int = 1) -> Group:
    """A group's operations as ``Spacegroup(number, setting).get_symop()`` gives them (cached per process)."""
    from ase.spacegroup import Spacegroup
    number, setting = int(number), int(setting)
    if not 1 <= number <= 230:
        raise ValueError(f"space group {number} is not 1-230")
    if setting not in _settings(number):
        raise _refuse(R_CRY_5.format(g=number), axis="crystal.setting", value=setting)
    sg = Spacegroup(number, setting)
    ops = sg.get_symop()
    rot = np.array([np.rint(r) for r, _ in ops], dtype=np.int64)
    tr = np.array([t for _, t in ops], dtype=float) % 1.0
    tr[np.abs(tr - 1.0) < 1e-9] = 0.0
    return Group(number, setting, hm_symbol(sg.symbol), rot, tr, system_of(number))


def group_label(number: int) -> str:
    """The list label of a group, "225 · Fm-3m" (setting 1's symbol; a group's settings share it)."""
    return f"{number} · {group(number, 1).symbol}"


# --- the special positions -------------------------------------------------------------------------------------------

def _grid_images(g: Group) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(images, fixed, keys) on the grid: the index of each operation's image of each grid point (k × N, exact
    integers), which operations fix each point (k × N), and each point's site-symmetry set as bytes: those operations
    and the lattice translation each needs (an affine set: 4a and 4b of Fm-3m have the same operations modulo the
    lattice, not the same translations)."""
    n = GRID
    t24 = g.translations * n
    if np.max(np.abs(t24 - np.rint(t24))) > 1e-6:
        raise RuntimeError(f"group {g.number}: a translation is not a multiple of 1/{n}")
    t24 = np.rint(t24).astype(np.int32)
    pts = _grid_points()
    raw = (np.matmul(g.rotations.astype(np.int32), pts.T).transpose(0, 2, 1) + t24[:, None, :])   # k × N × 3
    img = raw % n
    fixed = np.all(img == pts[None, :, :], axis=2)                              # k × N
    lattice = np.where(fixed[..., None], (pts[None, :, :] - raw) // n, 0)       # the translation that closes it
    keys = np.concatenate([np.packbits(fixed.T, axis=1), lattice.transpose(1, 0, 2).reshape(len(pts), -1)
                           .astype(np.int8).view(np.uint8)], axis=1)
    return img[..., 0] * n * n + img[..., 1] * n + img[..., 2], fixed, keys


def _grid_points() -> np.ndarray:
    n = GRID
    idx = np.arange(n ** 3)
    return np.stack([idx // (n * n), (idx // n) % n, idx % n], axis=1).astype(np.int32)    # N × 3, x slowest


def _wrapped(point: Sequence[float], tol: float) -> np.ndarray:
    p = np.asarray(point, float) % 1.0
    p[p > 1.0 - tol] = 0.0
    return p


def _point_key(g: Group, point: Sequence[float], tol: float) -> bytes:
    """A fractional point's site-symmetry set as ``_grid_images`` writes it (the point wrapped into [0, 1) first, as
    every grid point is)."""
    p = _wrapped(point, tol)
    raw = np.einsum("kij,j->ki", g.rotations, p) + g.translations
    d = p - raw
    near = np.rint(d)
    fixed = np.all(np.abs(d - near) < tol, axis=1)
    lattice = np.where(fixed[:, None], near, 0).astype(np.int8)
    return np.packbits(fixed).tobytes() + lattice.view(np.uint8).tobytes()


def _integer_steps(basis: np.ndarray) -> List[np.ndarray]:
    """The free directions as the shortest integer vectors (a step of one grid spacing each)."""
    out = []
    for j in range(basis.shape[1]):
        fr = [Fraction(float(x)).limit_denominator(12) for x in basis[:, j]]
        den = math.lcm(*[f.denominator for f in fr])
        v = np.array([int(f * den) for f in fr], dtype=np.int64)
        gcd = math.gcd(*[abs(int(x)) for x in v]) or 1
        out.append(v // gcd)
    return out


def _fixed_space(rot: np.ndarray) -> np.ndarray:
    """The null space of the stacked (R − I): 3 × d, columns in reduced row echelon form (pivots first)."""
    a = (rot - np.eye(3, dtype=np.int64)).reshape(-1, 3).astype(float)
    _, s, vt = np.linalg.svd(a)
    rank = int(np.sum(s > 1e-8))
    basis = vt[rank:].T                                    # 3 × d
    if basis.shape[1] == 0:
        return basis
    # reduced row echelon form of basis.T (rows = directions), so each direction has a pivot coordinate
    m = basis.T.copy()
    row = 0
    for col in range(3):
        if row >= m.shape[0]:
            break
        piv = row + int(np.argmax(np.abs(m[row:, col])))
        if abs(m[piv, col]) < 1e-8:
            continue
        m[[row, piv]] = m[[piv, row]]
        m[row] /= m[row, col]
        for r in range(m.shape[0]):
            if r != row:
                m[r] -= m[r, col] * m[row]
        row += 1
    m[np.abs(m) < 1e-10] = 0.0
    return m.T


def _frac_text(v: float) -> str:
    f = Fraction(v).limit_denominator(48)
    return "0" if f == 0 else str(f)


def _coordinate_text(point: np.ndarray, basis: np.ndarray) -> str:
    """International Tables' coordinate triplet of the variety through ``point`` along ``basis`` ("x, x, 1/4")."""
    names = "xyz"
    pivots = []
    for j in range(basis.shape[1]):
        pivots.append(int(next(i for i in range(3) if abs(basis[i, j] - 1.0) < 1e-9)))
    const = point - basis @ np.array([point[p] for p in pivots]) if pivots else point
    const = np.asarray(const, float) % 1.0
    out = []
    for i in range(3):
        terms = []
        for j, p in enumerate(pivots):
            c = basis[i, j]
            if abs(c) < 1e-9:
                continue
            f = Fraction(c).limit_denominator(12)
            coef = "" if f == 1 else "-" if f == -1 else str(f)
            terms.append(f"{coef}{names[p]}")
        k = Fraction(float(const[i])).limit_denominator(48) % 1
        if terms:
            text = "+".join(terms).replace("+-", "-")
            if k:
                text += f"+{k}"
        else:
            text = _frac_text(float(k))
        out.append(text)
    return ", ".join(out)


class Position(NamedTuple):
    multiplicity: int
    dimension: int               # 0 a point, 1 a line, 2 a plane, 3 the general position
    representative: Tuple[float, float, float]
    coordinates: str             # "x, 0, 0"
    directions: Tuple[Tuple[float, ...], ...]    # the free directions (fractional), pivot form
    keys: frozenset              # the site-symmetry sets (packed bytes) of the class's points
    stabilizer: Tuple[int, ...]  # the operation indices fixing the representative
    letter: str = ""
    site_symmetry: str = ""


def _class_order(pos: Position) -> Tuple:
    return (pos.dimension, pos.multiplicity, pos.representative)


def _components(labels: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Connected components of the graph on ``labels``' nodes with edges (a, b): the smallest node of each."""
    lab = np.arange(int(labels.max()) + 1)
    while True:
        m = np.minimum(lab[a], lab[b])
        new = lab.copy()
        np.minimum.at(new, a, m)
        np.minimum.at(new, b, m)
        new = new[new]
        if np.array_equal(new, lab):
            return lab
        lab = new


@functools.lru_cache(maxsize=None)
def _positions(number: int, setting: int) -> Tuple[Position, ...]:
    g = group(number, setting)
    k = len(g.rotations)
    n = GRID
    img, fixed, affine = _grid_images(g)                   # k × N, k × N, N × bytes
    pts = _grid_points()
    masks = np.packbits(fixed.T, axis=1)
    index: Dict[bytes, int] = {}
    mask_of = np.array([index.setdefault(row.tobytes(), len(index)) for row in masks], dtype=np.int64)
    akeys: Dict[bytes, int] = {}
    key_of = np.array([akeys.setdefault(row.tobytes(), len(akeys)) for row in affine], dtype=np.int64)
    # a Wyckoff position: the points whose site-symmetry sets are conjugate in the group. Linked: a point and its
    # images (the set of g·x is g S g⁻¹), and two neighbors one grid step apart along a free direction with the same
    # operations (one variety; the step that crosses the cell's edge links the lattice translate of a set)
    first_of = {m: int(i) for i, m in reversed(list(enumerate(mask_of.tolist())))}
    bases = {m: _fixed_space(g.rotations[np.nonzero(fixed[:, i])[0]]) for m, i in first_of.items()}
    ea, eb = [np.repeat(key_of[None, :], k, axis=0).ravel()], [key_of[img].ravel()]
    for m, basis in bases.items():
        sel = np.nonzero(mask_of == m)[0]
        for step in _integer_steps(basis):
            q = (pts[sel] + step[None, :]) % n
            qi = q[:, 0] * n * n + q[:, 1] * n + q[:, 2]
            ok = mask_of[qi] == m
            ea.append(key_of[sel[ok]])
            eb.append(key_of[qi[ok]])
    a, b = np.concatenate(ea), np.concatenate(eb)
    nk = len(akeys)
    pairs = np.unique(a * nk + b)
    comp = _components(key_of, pairs // nk, pairs % nk)
    cls = comp[key_of]
    out = []
    for r in np.unique(cls):
        members = np.nonzero(cls == r)[0]
        # the representative: the variety with the earliest free coordinates, then its lowest grid point
        best = None
        for m in np.unique(mask_of[members]):
            first = int(members[np.argmax(mask_of[members] == m)])          # members are in grid order
            basis = bases[int(m)]
            pivots = tuple(int(next(i for i in range(3) if abs(basis[i, j] - 1.0) < 1e-9))
                           for j in range(basis.shape[1]))
            p = pts[first].astype(float) / n
            const = tuple(np.round(p - basis @ np.array([p[q] for q in pivots]), 9) % 1.0) if pivots else ()
            rank = (pivots, const, tuple(p))
            if best is None or rank < best[0]:
                best = (rank, p, np.nonzero(fixed[:, first])[0], basis)
        _, p, stab, basis = best
        dim = int(basis.shape[1])
        out.append(Position(
            multiplicity=k // len(stab), dimension=dim, representative=tuple(float(x) for x in p),
            coordinates=_coordinate_text(p, basis),
            directions=tuple(tuple(float(x) for x in basis[:, j]) for j in range(dim)),
            keys=frozenset(affine[i].tobytes() for i in members),
            stabilizer=tuple(int(i) for i in stab)))
    out.sort(key=_class_order)
    return tuple(_labeled(g, out))


def _probe_lattice(g: Group) -> np.ndarray:
    from ase.geometry import cellpar_to_cell
    s = g.system
    if g.number in RHOMBOHEDRAL and g.setting == 2:
        par = (6.0, 6.0, 6.0, 75.0, 75.0, 75.0)
    elif s == "Cubic":
        par = (7.0, 7.0, 7.0, 90.0, 90.0, 90.0)
    elif s in ("Hexagonal", "Trigonal"):
        par = (6.0, 6.0, 8.0, 90.0, 90.0, 120.0)
    elif s == "Tetragonal":
        par = (6.0, 6.0, 8.0, 90.0, 90.0, 90.0)
    elif s == "Orthorhombic":
        par = (5.0, 6.0, 7.0, 90.0, 90.0, 90.0)
    elif s == "Monoclinic":
        par = (5.0, 6.0, 7.0, 90.0, 100.0, 90.0)
    else:
        par = (5.0, 6.0, 7.0, 95.0, 100.0, 105.0)     # all obtuse: spglib keeps this reduced cell as it is
    return np.asarray(cellpar_to_cell(par), float)


_GENERIC = ((0.1123, 0.2347, 0.3571), (0.4129, 0.0731, 0.2903), (0.2711, 0.3833, 0.0617))


def orbit(g: Group, point: Sequence[float], tol: float = OP_TOL) -> np.ndarray:
    """The distinct images of a fractional point under the group's operations, wrapped into [0, 1)."""
    p = np.asarray(point, float)
    pts = (np.einsum("kij,j->ki", g.rotations, p) + g.translations) % 1.0
    pts[np.abs(pts - 1.0) < tol] = 0.0
    cells = np.rint(pts / tol).astype(np.int64) % int(round(1.0 / tol))
    _, first = np.unique(cells, axis=0, return_index=True)
    return pts[np.sort(first)]


def unique_axis(g: Group) -> Optional[int]:
    """A monoclinic group's unique axis (0 a, 1 b, 2 c): the axis of its two-fold rotation or the normal of its
    mirror; None for any other system."""
    if g.system != "Monoclinic":
        return None
    for r in g.rotations:
        if not np.array_equal(r, np.eye(3, dtype=np.int64)) and abs(int(np.trace(r))) == 1:
            d = r if int(round(np.linalg.det(r))) == 1 else -r                # the rotation part of the two-fold
            for axis in range(3):
                e = np.zeros(3, dtype=np.int64)
                e[axis] = 1
                if np.array_equal(d @ e, e):
                    return axis
    return None


@functools.lru_cache(maxsize=1)
def _hall_table() -> Dict[int, List[Tuple[int, frozenset]]]:
    """group number -> [(Hall number, its operations)] from spglib's database (read once per process)."""
    import spglib
    from mace.codes.crystal.d12.spglib_compat import attribute_dataset
    out: Dict[int, List[Tuple[int, frozenset]]] = {}
    for h in range(1, 531):
        db = spglib.get_symmetry_from_database(h)
        ops = frozenset(_op_key(r, t) for r, t in zip(db["rotations"], db["translations"]))
        out.setdefault(int(attribute_dataset(spglib.get_spacegroup_type(h)).number), []).append((h, ops))
    return out


@functools.lru_cache(maxsize=None)
def hall_number(number: int, setting: int) -> Optional[int]:
    """spglib's Hall number whose operations are exactly ASE's for (number, setting), or None."""
    g = group(number, setting)
    keys = frozenset(_op_key(r, t) for r, t in zip(g.rotations, g.translations))
    return next((h for h, ops in _hall_table().get(g.number, ()) if ops == keys), None)


def _labeled(g: Group, positions: List[Position]) -> List[Position]:
    """Each position with spglib's Wyckoff letter and site-symmetry symbol, from a probe structure (the position's
    orbit and three generic orbits of other elements) that spglib finds in exactly this group, in this frame: the
    standardization asked for the Hall setting whose operations are ASE's, the number equal, an identity
    transformation and an origin shift that is one of the group's own lattice translations. A letter nobody vouches
    for is left out, never guessed."""
    try:
        import spglib
    except ImportError:
        return positions
    from mace.codes.crystal.d12.spglib_compat import attribute_dataset
    hall = hall_number(g.number, g.setting)
    if hall is None:
        return positions
    lat = _probe_lattice(g)
    generic = [orbit(g, p) for p in _GENERIC]
    if any(len(o) != len(g.rotations) for o in generic):
        return positions
    pure = g.translations[np.all(g.rotations == np.eye(3, dtype=np.int64), axis=(1, 2))]
    out = []
    for pos in positions:
        cand = orbit(g, pos.representative)
        frac = np.vstack([cand] + generic)
        nums = [1] * len(cand) + [2] * len(generic[0]) + [3] * len(generic[1]) + [4] * len(generic[2])
        letter = site = ""
        try:
            ds = attribute_dataset(spglib.get_symmetry_dataset((lat, frac, nums), symprec=1e-5, hall_number=hall))
        except (TypeError, ValueError):                    # spglib's check of a cell it cannot read; its own
            ds = None                                      # failure is a None answer
        if (ds is not None and int(ds.number) == g.number
                and np.allclose(np.asarray(ds.transformation_matrix, float), np.eye(3), atol=1e-8)):
            # an origin shift that is not one of the group's lattice translations is an equivalent description
            # (the group's normalizer), which may rename the letter but keeps the site's oriented symmetry
            site = str(ds.site_symmetry_symbols[0])
            if any(np.all(np.abs(((np.asarray(ds.origin_shift) - t) + 0.5) % 1.0 - 0.5) < 1e-6) for t in pure):
                letter = str(ds.wyckoffs[0])
        out.append(pos._replace(letter=letter, site_symmetry=site))
    letters = [p.letter for p in out if p.letter]
    if len(set(letters)) != len(letters):                  # two positions one letter: none of them is vouched for
        out = [p._replace(letter="") for p in out]
    if g.system == "Monoclinic" and g.setting == 2:
        # International Tables letters the positions of each monoclinic cell choice separately; for three of ASE's
        # second settings (12, 14, 15) spglib's letters and a transcription of the tables differ, so none is shown
        out = [p._replace(letter="") for p in out]
    return out


def _centering(g: Group) -> int:
    """The lattice points per cell: the pure translations among the operations."""
    return int(np.sum(np.all(g.rotations == np.eye(3, dtype=np.int64), axis=(1, 2))))


def special_positions(number: int, setting: int = 1) -> Tuple[Position, ...]:
    """The group's special positions and its general position, ordered by dimension then multiplicity (the general
    position last); cached per (group, setting) in the process."""
    return _positions(int(number), int(setting))


def stabilizer_of(g: Group, point: Sequence[float], tol: float = SITE_TOL) -> np.ndarray:
    """The indices of the operations that fix a fractional point (modulo 1, within ``tol``)."""
    p = np.asarray(point, float)
    d = np.einsum("kij,j->ki", g.rotations, p) + g.translations - p
    d = (d + 0.5) % 1.0 - 0.5
    return np.nonzero(np.all(np.abs(d) < tol, axis=1))[0]


def position_of(number: int, setting: int, point: Sequence[float], tol: float = SITE_TOL) -> Optional[int]:
    """The index (in ``special_positions``) of the position a fractional point sits on, or None when its site-symmetry
    set is not one the grid realizes (a coordinate off the 1/24 lattice on a special variety: never on the general
    position, which every generic point shares)."""
    g = group(number, setting)
    key = _point_key(g, point, tol)
    for i, pos in enumerate(special_positions(number, setting)):
        if key in pos.keys:
            return i
    return None


# --- subgroups (decision 5) ------------------------------------------------------------------------------------------

@functools.lru_cache(maxsize=1)
def _all_sets() -> Tuple[Tuple[int, int, frozenset], ...]:
    """Every (number, setting, operations) ASE builds, each operation as (rotation bytes, translation in 1/GRID units
    when it is one, else rounded): built once per process."""
    out = []
    for n in range(1, 231):
        for s in _settings(n):
            g = group(n, s)
            out.append((n, s, frozenset(_op_key(r, t) for r, t in zip(g.rotations, g.translations))))
    return tuple(out)


def _op_key(rot: np.ndarray, t: np.ndarray) -> Tuple[bytes, Tuple[int, int, int]]:
    tt = np.rint((np.asarray(t, float) % 1.0) * 1e4).astype(np.int64) % 10000
    return (np.asarray(rot, np.int64).tobytes(), tuple(int(x) for x in tt))


class CellChange(NamedTuple):
    """A row's way into its subgroup's standard cell: the new fractional coordinates are x′ = matrix·x + shift."""
    matrix: Tuple[Tuple[float, float, float], ...]
    shift: Tuple[float, float, float]
    ratio: float                 # atoms after / atoms before (1 / the matrix's determinant)
    kind: str                    # "cell" (the vectors change), "origin" (only the origin moves), "axes" (relabeled)
    text: str                    # "a′ = ½a − ½b, b′ = ½a + ½b, c′ = c; origin 0, 0, 0"


class Subgroup(NamedTuple):
    number: int
    setting: int
    symbol: str
    index: int
    settings: Tuple[int, ...]    # every setting of this number whose operations fit (the list shows one row)
    key: str = ""                # the row's name in a list: "139", or "166.2" for a second row of that number
    change: Optional[CellChange] = None      # None: the group is in ASE's form in this cell (a row "in this cell")
    variants: int = 1            # the row's class size: the same subgroup in the structure's equivalent orientations


def subgroups_of(rotations: np.ndarray, translations: np.ndarray, tol: float = OP_TOL) -> Tuple[Subgroup, ...]:
    """The groups whose operations (as ASE builds them) are a subset of the given operations in this cell, the
    largest first (index ascending, then the higher number), P1 last; two settings with the same operations once.
    ``tol``: how far (fractional) a given translation may be from ASE's, for operations spglib found at a tolerance
    (ASE's translations are multiples of 1/24, so any ``tol`` below ``TRANSLATION_TOL_MAX`` tells them apart)."""
    rot = np.asarray(rotations, np.int64).reshape(-1, 3, 3)
    tr = np.asarray(translations, float).reshape(-1, 3) % 1.0
    given: Dict[bytes, List[np.ndarray]] = {}
    for r, t in zip(rot, tr):
        given.setdefault(r.tobytes(), []).append(t)
    m = len(rot)

    def has(rbytes: bytes, t: np.ndarray) -> bool:
        for u in given.get(rbytes, ()):
            d = ((u - t) + 0.5) % 1.0 - 0.5
            if np.all(np.abs(d) < tol):
                return True
        return False

    seen: Dict[frozenset, int] = {}
    rows: Dict[int, Dict[str, Any]] = {}
    for n, s, ops in _all_sets():
        if len(ops) > m or m % len(ops):
            continue
        g = group(n, s)
        if not all(r.tobytes() in given for r in g.rotations):
            continue
        if not all(has(r.tobytes(), t) for r, t in zip(g.rotations, g.translations)):
            continue
        if ops in seen:
            continue
        seen[ops] = n
        if n in rows and rows[n]["index"] == m // len(ops):
            rows[n]["settings"].append(s)
            continue
        rows.setdefault(n, {"number": n, "setting": s, "index": m // len(ops), "settings": [s]})
    out = [Subgroup(r["number"], r["setting"], group(r["number"], r["setting"]).symbol, r["index"],
                    tuple(r["settings"])) for r in rows.values()]
    out.sort(key=lambda x: (x.index, -x.number))
    return tuple(out)


def _subgroup_rows(rotations: np.ndarray, translations: np.ndarray, tol: float = OP_TOL, lattice=None,
                   rule: Optional[str] = None, setting: int = 1) -> Tuple[Subgroup, ...]:
    """The subgroup list every surface shows. Without a lattice, or by the rule ``"cell"``: the groups in ASE's form
    in this cell (``subgroups_of``). By the rule ``"all"`` (``SUBGROUP_RULE``) with the cell's lattice: those rows
    and, at each index after them, one row per class of subgroups that has no member among them (``listed``)."""
    rule = SUBGROUP_RULE if rule is None else rule
    if rule not in ("cell", "all"):
        raise RuntimeError(f"unknown subgroup rule {rule!r}")
    if lattice is None or rule == "cell":
        return subgroups_of(rotations, translations, tol)
    return listed(rotations, translations, tol, lattice, setting).rows


def translation_tol(symprec: float, cell: np.ndarray) -> float:
    """The fractional tolerance on the translations of operations spglib found at ``symprec`` Å in ``cell``: its
    translations of a structure that is symmetric only within ``symprec`` are off by up to about that much."""
    longest = float(max(np.linalg.norm(np.asarray(cell, float), axis=1)))
    return min(TRANSLATION_TOL_MAX, max(OP_TOL, float(symprec) / longest))


def fits(rows: Sequence[Subgroup], number: int, setting: int) -> bool:
    """This group, in this setting, is in ASE's form in this cell (a row that changes the cell never answers)."""
    return any(r.change is None and r.number == int(number) and int(setting) in r.settings for r in rows)


# --- subgroups that need another cell, origin or axes ----------------------------------------------------------------
# Every subgroup that contains the cell's translations is found from the operations alone; spglib names the type and
# the standard cell of each class through a probe structure; no table of subgroups is shipped.

#: the rule "all" runs up to this many operations in the cell (a 2 × 2 × 2 repeat of a primitive cubic cell); above
#: it the list is the cell's own rows and ``SUBGROUP_NOTE_LIMIT`` says so: a guard on the time the list takes
ALL_OPS_MAX = 384
SUBGROUP_NOTE_LIMIT = ("This cell has {m} symmetry operations: only subgroups in this cell are listed. Choose "
                       "Primitive or a smaller cell for the others.")
#: the same where the cell was made by a repeat (``reduce.repeat``)
SUBGROUP_NOTE_LIMIT_REPEAT = ("This cell has {m} symmetry operations: only subgroups in this cell are listed. Choose "
                              "Primitive or a smaller repeat for the others.")
#: the note's ending when a class's probe gave no answer (a structure symmetric only within the tolerance)
SUBGROUP_NOTE_LEFT = " {k} subgroup{s} need{v} a symmetrized structure."
R_CRY_7 = ("The cell of {symbol} (No. {n}) does not hold a whole number of this structure's atoms at {tol:g} Å; "
           "symmetrize the structure first")
R_CRY_8 = "{symbol} (No. {n}) has {k} orientations here; choose 1 to {k}"
R_CRY_9 = ("The symmetry operations found at {tol:g} Å do not form a group; lower the tolerance or symmetrize the "
           "structure first")
#: the tags of a row that changes the cell (its ``CellChange.kind``), as every surface writes them
CHANGE_TAGS = {"cell": "new cell", "origin": "new origin", "axes": "new axes"}
_TABLE_BYTES = 32 * 1024 * 1024      # the multiplication table's working memory per block of rows


class NotAGroup(ValueError):
    """The operations do not close under multiplication within the tolerance (R-cry-9)."""


def _table(rot: np.ndarray, tr: np.ndarray, tol: float) -> np.ndarray:
    """The multiplication table of the operations modulo the cell, N × N: [a, b] is the index of a·b, the operation
    with the rotation R_a·R_b and the translation nearest to R_a·t_b + t_a modulo 1, which must lie within ``tol``
    (no grid is assumed: a loaded structure's origin is arbitrary). ``NotAGroup`` when a product has no match."""
    n = len(rot)
    flat = rot.reshape(n, 9)
    uniq, rid = np.unique(flat, axis=0, return_inverse=True)
    rid = np.asarray(rid).reshape(-1)
    h = len(uniq)
    if n % h or np.any(np.bincount(rid, minlength=h) != n // h):
        raise NotAGroup("the rotations do not come with the same translations")
    m = n // h
    by = np.argsort(rid, kind="stable").reshape(h, m)                  # the operations of each rotation
    urot = uniq.reshape(h, 3, 3)
    index = {u.tobytes(): i for i, u in enumerate(uniq)}
    try:
        pt = np.array([index[p.tobytes()] for p in np.einsum("aij,bjk->abik", urot, urot).reshape(h * h, 9)],
                      dtype=np.int64).reshape(h, h)
    except KeyError:
        raise NotAGroup("the rotations do not close") from None
    out = np.empty((n, n), dtype=np.int64)
    step = max(1, _TABLE_BYTES // (n * m * 3 * 8))
    for lo in range(0, n, step):
        a = slice(lo, min(n, lo + step))
        want = np.einsum("aij,bj->abi", rot[a], tr) + tr[a, None, :]    # R_a·t_b + t_a
        cand = by[pt[rid[a, None], rid[None, :]]]                       # block × N × m
        d = np.abs((tr[cand] - want[:, :, None, :] + 0.5) % 1.0 - 0.5).max(axis=3)
        j = d.argmin(axis=2)
        if float(np.take_along_axis(d, j[..., None], axis=2).max()) >= tol:
            raise NotAGroup("a product of two operations is not among them")
        out[a] = np.take_along_axis(cand, j[..., None], axis=2)[..., 0]
    return out


def _closure(gens: Sequence[int], table: List[List[int]], limit: int) -> Optional[frozenset]:
    """The set the elements generate under the table (every product of them: in a finite group that is the group
    they generate), or None once it is larger than ``limit``."""
    have = set(gens)
    frontier = list(have)
    while frontier:
        new = []
        for a in frontier:
            ta = table[a]
            for g in gens:
                c = ta[g]
                if c not in have:
                    have.add(c)
                    new.append(c)
        if len(have) > limit:
            return None
        frontier = new
    return frozenset(have)


def _extensions(start: int, elements: Sequence[int], table: List[List[int]], limit: int) -> Dict[frozenset, tuple]:
    """Every subgroup of a small group with a set of its generators, by repeated extension with one element (an
    element of the coset g·H gives the same group as g, so one per coset is tried)."""
    subs: Dict[frozenset, tuple] = {frozenset([start]): (start,)}
    layer = list(subs)
    while layer:
        nxt = []
        for sub in layer:
            tried: set = set()
            for g in elements:
                if g in sub or g in tried:
                    continue
                tg = table[g]
                tried.update(tg[x] for x in sub)
                gens = subs[sub] + (g,)
                k = _closure(gens, table, limit)
                if k not in subs:
                    subs[k] = gens
                    nxt.append(k)
        layer = nxt
    return subs


def _enumerate(rot: np.ndarray, table: np.ndarray) -> List[frozenset]:
    """Every subgroup of the operations modulo the cell (each a set of operation indices): for each subgroup P′ of
    the point group, each subgroup B of the cell's pure translations and each choice of one operation per generator
    of P′ (one per coset of B), the set they generate, kept when it has exactly |P′|·|B| operations."""
    import itertools
    n = len(rot)
    tab = table.tolist()
    keys = [r.tobytes() for r in rot]
    uniq = sorted(set(keys))
    h = len(uniq)
    by_rot: Dict[bytes, List[int]] = {u: [] for u in uniq}
    for i, u in enumerate(keys):
        by_rot[u].append(i)
    eye = np.eye(3, dtype=np.int64).tobytes()
    pure = by_rot[eye]
    ident = next(a for a in pure if all(tab[a][b] == b for b in pure))
    reps = [by_rot[u][0] for u in uniq]
    ridx = {u: i for i, u in enumerate(uniq)}
    ptab = [[ridx[keys[tab[a][b]]] for b in reps] for a in reps]
    pid = ridx[eye]
    psubs = _extensions(pid, range(h), ptab, h)
    asubs = _extensions(ident, pure, tab, len(pure))
    found = set()
    for pp, pgens in psubs.items():
        gens = [g for g in pgens if g != pid]
        for b, bgens in asubs.items():
            lifts = []
            for g in gens:
                cosets, seen = [], set()
                for i in by_rot[uniq[g]]:
                    if i in seen:
                        continue
                    cosets.append(i)
                    seen.update(tab[t][i] for t in b)
                lifts.append(cosets)
            want = len(pp) * len(b)
            for choice in itertools.product(*lifts):
                sub = _closure(bgens + choice, tab, want)
                if sub is not None and len(sub) == want:
                    found.add(sub)
    return list(found)


class Classes(NamedTuple):
    """The subgroups of a cell's operations, in classes of conjugates."""
    members: Tuple[Tuple[Tuple[int, ...], ...], ...]   # per class: its members (sorted operation indices), in order
    order: Tuple[Tuple[int, ...], ...]                 # per class: its first member's sorted operation ranks
    where: Dict[frozenset, int]                        # a member's operation indices -> its class


def _ops_bytes(rot: np.ndarray, tr: np.ndarray) -> Tuple[bytes, bytes, int]:
    return (np.ascontiguousarray(rot, np.int64).tobytes(), np.ascontiguousarray(tr, float).tobytes(), len(rot))


def _ops_arrays(rot_b: bytes, tr_b: bytes, n: int) -> Tuple[np.ndarray, np.ndarray]:
    return (np.frombuffer(rot_b, np.int64).reshape(n, 3, 3), np.frombuffer(tr_b, float).reshape(n, 3))


@functools.lru_cache(maxsize=8)
def _classes_cached(rot_b: bytes, tr_b: bytes, n: int, tol: float) -> Classes:
    rot, tr = _ops_arrays(rot_b, tr_b, n)
    table = _table(rot, tr, 4.0 * tol)                     # a product carries the error of both of its factors
    subs = _enumerate(rot, table)
    pure = [a for a in range(n) if np.array_equal(rot[a], np.eye(3, dtype=np.int64))]
    ident = next(a for a in pure if all(table[a, b] == b for b in pure))
    inv = np.argmax(table == ident, axis=1)
    conj = table[table, inv[:, None]]                      # [g, x] = g·x·g⁻¹
    # a member's place among its conjugates: by its operations' sorted keys as they stand in this cell (the rank of
    # an operation among all of them, by ``_op_key``), so no order spglib returned the operations in reaches it
    opk = [_op_key(r, t) for r, t in zip(rot, tr)]
    rank = np.empty(n, dtype=np.int64)
    rank[sorted(range(n), key=lambda i: opk[i])] = np.arange(n)
    back = np.argsort(rank)
    seen: set = set()
    out = []
    for sub in sorted(subs, key=lambda x: (-len(x), sorted(rank[sorted(x)].tolist()))):
        if sub in seen:
            continue
        images = np.unique(np.sort(rank[conj[:, sorted(sub)]], axis=1), axis=0)      # rows in lexicographic order
        members = tuple(tuple(sorted(int(i) for i in back[row])) for row in images)
        seen.update(frozenset(m) for m in members)
        out.append((members, tuple(int(x) for x in images[0])))
    where = {frozenset(m): c for c, (members, _) in enumerate(out) for m in members}
    return Classes(tuple(m for m, _ in out), tuple(k for _, k in out), where)


def classes_of(rotations: np.ndarray, translations: np.ndarray, tol: float = OP_TOL) -> Classes:
    """Every subgroup that contains the cell's translations, in classes of conjugates under the given operations
    (cached). A class's members are ordered by their operations' sorted keys (``_op_key``) as they stand in this
    cell, never by the order the operations came in. ``NotAGroup`` when the operations do not close within ``tol``."""
    rot = np.asarray(rotations, np.int64).reshape(-1, 3, 3)
    tr = np.asarray(translations, float).reshape(-1, 3) % 1.0
    return _classes_cached(*_ops_bytes(rot, tr), float(tol))


def _matched(rot: np.ndarray, tr: np.ndarray, g: Group, tol: float) -> Optional[frozenset]:
    """The indices of the given operations that are a group's (the same rotation, the nearest translation within
    ``tol``), or None when one of the group's operations is not among them."""
    by: Dict[bytes, List[int]] = {}
    for i, r in enumerate(rot):
        by.setdefault(r.tobytes(), []).append(i)
    out = set()
    for r, t in zip(g.rotations, g.translations):
        cand = by.get(r.tobytes())
        if not cand:
            return None
        d = np.abs((tr[cand] - t + 0.5) % 1.0 - 0.5).max(axis=1)
        j = int(np.argmin(d))
        if d[j] >= tol:
            return None
        out.add(cand[j])
    return frozenset(out)


def _probe(lattice: np.ndarray, rot: np.ndarray, tr: np.ndarray, member: Sequence[int], symprec: float,
           hall: Optional[int] = None):
    """spglib's dataset of a probe structure that has exactly the member's operations: the cell's own lattice with
    three generic orbits of distinct elements, standardized to the Hall setting ``hall`` when one is named. None
    when spglib gives no answer or finds another number of operations (the row is then left out, never guessed)."""
    import spglib
    from mace.codes.crystal.d12.spglib_compat import attribute_dataset
    idx = list(member)
    pts = [(np.einsum("nij,j->ni", rot[idx], np.asarray(p)) + tr[idx]) % 1.0 for p in _GENERIC]
    nums = [z + 1 for z, q in enumerate(pts) for _ in q]
    kw = {} if hall is None else {"hall_number": int(hall)}
    try:
        ds = attribute_dataset(spglib.get_symmetry_dataset((np.asarray(lattice, float), np.vstack(pts), nums),
                                                           symprec=symprec, **kw))
    except (TypeError, ValueError, RuntimeError):          # a cell spglib cannot read: no answer, as its None
        return None
    if ds is None or len(ds.rotations) != len(idx):
        return None
    return ds


_GLYPHS = {Fraction(1, 2): "½", Fraction(1, 3): "⅓", Fraction(2, 3): "⅔", Fraction(1, 4): "¼", Fraction(3, 4): "¾",
           Fraction(1, 6): "⅙", Fraction(5, 6): "⅚", Fraction(1, 8): "⅛", Fraction(3, 8): "⅜", Fraction(5, 8): "⅝",
           Fraction(7, 8): "⅞"}


def _number_text(x: float) -> str:
    """A coefficient or a coordinate: an integer, a fraction (½, 3/2) when it is one, else four decimals."""
    f = Fraction(float(x)).limit_denominator(48)
    if abs(float(f) - float(x)) > 1e-6:
        return f"{float(x):.4f}".replace("-", "−")
    sign = "−" if f < 0 else ""
    f = abs(f)
    if f.denominator == 1:
        return sign + str(f.numerator)
    whole, part = divmod(f, 1)
    if part in _GLYPHS and not whole:
        return sign + _GLYPHS[part]
    return f"{sign}{f.numerator}/{f.denominator}"


def _vector_text(coef: Sequence[float]) -> str:
    """A new cell vector in the old ones: "½a − ½b", "c"."""
    parts = []
    for c, name in zip(coef, "abc"):
        if abs(c) < 1e-6:
            continue
        t = _number_text(abs(c))
        parts.append(("−" if c < 0 else "+", ("" if t == "1" else t) + name))
    if not parts:
        return "0"
    text = ("−" if parts[0][0] == "−" else "") + parts[0][1]
    return text + "".join(f" {sign} {term}" for sign, term in parts[1:])


def _rational(m: np.ndarray) -> np.ndarray:
    """The values that are fractions within 1e-8 as those fractions (spglib's transformation of a cell onto a
    standard one is rational), the others as they are."""
    out = np.array(m, float)
    for i, x in np.ndenumerate(out):
        if not math.isfinite(x):
            continue
        f = float(Fraction(float(x)).limit_denominator(48))
        if abs(f - x) < 1e-8:
            out[i] = f
    return out


def cell_change(matrix, shift) -> CellChange:
    """The change of cell x′ = matrix·x + shift, described: its atom ratio, its kind and its text. The new vectors
    are the old ones recombined (a′, b′, c′ = the columns of the matrix's inverse); the origin is the new origin in
    the old cell's fractional coordinates. ``ValueError`` for a matrix that is no change of cell."""
    try:
        p = _rational(np.asarray(matrix, float).reshape(3, 3))
        np.asarray(shift, float).reshape(3)
    except (TypeError, ValueError):
        raise ValueError("the matrix is 3 × 3 numbers and the shift three") from None
    s = _rational(np.asarray(shift, float).reshape(3))
    if not (np.all(np.isfinite(p)) and np.all(np.isfinite(s))):
        raise ValueError("the matrix and the shift must be numbers")
    det = float(np.linalg.det(p))
    if not 1.0 / ALL_OPS_MAX <= det <= ALL_OPS_MAX:
        raise ValueError("the matrix must have a positive determinant")
    inv = np.linalg.inv(p)
    if np.allclose(p, np.eye(3), atol=1e-8):
        kind = "origin"
    elif (np.allclose(np.abs(p), np.rint(np.abs(p)), atol=1e-8) and np.all(np.rint(np.abs(p)).sum(axis=0) == 1)
          and np.all(np.rint(np.abs(p)).sum(axis=1) == 1)):
        kind = "axes"
    else:
        kind = "cell"
    origin = (-inv @ s) % 1.0
    origin[np.abs(origin - 1.0) < 1e-6] = 0.0
    text = ", ".join(f"{name}′ = {_vector_text(inv[:, j])}" for j, name in enumerate("abc"))
    text += "; origin " + ", ".join(_number_text(x) for x in origin)
    return CellChange(tuple(tuple(float(x) for x in row) for row in p), tuple(float(x) for x in s), 1.0 / det, kind,
                      text)


def change_cell(lattice, frac, numbers, matrix, shift, tol: float = 1e-3) -> Tuple[np.ndarray, np.ndarray, List[int]]:
    """A structure in the cell a change names: (the new vectors as rows, the new fractional coordinates in [0, 1),
    the numbers). The new vectors are the structure's own recombined (no idealizing, no rotation), so every atom
    keeps its place apart from the rigid shift of the origin. The atoms are gathered from the neighboring cells,
    wrapped into the new cell and merged: a smaller cell's vectors are translations of the structure, not of its
    old lattice, so two old atoms can be one atom of the new cell; they are one when they are of one element and
    within ``tol`` Å, and the first is kept as it is. ``ValueError`` when that does not leave N / det atoms, or
    when an atom of the old cell is none of them."""
    ch = cell_change(matrix, shift)
    p, s = np.array(ch.matrix, float), np.array(ch.shift, float)
    lat = np.asarray(lattice, float).reshape(3, 3)
    f = np.asarray(frac, float).reshape(-1, 3)
    f = f - np.floor(f)
    nums = np.asarray(numbers, dtype=np.int64)
    inv = np.linalg.inv(p)
    new_lat = inv.T @ lat
    # a margin of ``tol`` around the new cell, in its fractional coordinates
    margin = float(tol) * np.linalg.norm(np.linalg.inv(new_lat), axis=0) + 1e-9
    # the old-cell coordinates the new cell covers: x = inv·(x′ − shift) for x′ in the unit cube
    lo = np.minimum(inv, 0.0).sum(axis=1) - inv @ s
    hi = np.maximum(inv, 0.0).sum(axis=1) - inv @ s
    ranges = [range(int(math.floor(lo[i])) - 1, int(math.ceil(hi[i])) + 2) for i in range(3)]
    out, outz = [], []
    for i in ranges[0]:
        for j in ranges[1]:
            for k in ranges[2]:
                x = (f + np.array([i, j, k], float)) @ p.T + s
                inside = np.all((x >= -margin) & (x < 1.0 + margin), axis=1)
                if np.any(inside):
                    out.append(x[inside])
                    outz.append(nums[inside])
    want = len(f) * ch.ratio
    if not out or abs(want - round(want)) > 1e-6:
        raise ValueError(f"the new cell does not hold a whole number of atoms ({want:g})")
    x = np.vstack(out)
    x = x - np.floor(x)
    z = np.concatenate(outz)
    keep = np.ones(len(x), dtype=bool)
    for a in range(0, len(x), 256):                        # an atom is kept when no earlier one is the same atom
        d = x[a:a + 256, None, :] - x[None, :, :]
        d = (d - np.rint(d)) @ new_lat
        same = (np.einsum("abi,abi->ab", d, d) < float(tol) ** 2) & (z[a:a + 256, None] == z[None, :])
        keep[a:a + 256] = np.argmax(same, axis=1) >= np.arange(a, min(len(x), a + 256))
    x, z = x[keep], z[keep]
    if len(x) != int(round(want)):
        raise ValueError(f"the new cell holds {len(x)} atoms, not {want:g}")
    # every atom of the old cell is one of the new cell's atoms, or the new vectors are no translations of it
    y = f @ p.T + s
    for a in range(0, len(y), 256):
        d = y[a:a + 256, None, :] - x[None, :, :]
        d = (d - np.rint(d)) @ new_lat
        same = (np.einsum("abi,abi->ab", d, d) < float(tol) ** 2) & (nums[a:a + 256, None] == z[None, :])
        if not np.all(np.any(same, axis=1)):
            raise ValueError("the new cell's vectors are not translations of this structure")
    x[x > 1.0 - 1e-9] = 0.0
    return new_lat, x, [int(v) for v in z]


class Listed(NamedTuple):
    rows: Tuple[Subgroup, ...]
    members: Dict[str, Tuple[Tuple[int, ...], ...]]    # a changing row's key -> its class's members, in order
    limited: bool                # more than ALL_OPS_MAX operations: the cell's own rows only
    operations: int
    left_out: int                # classes whose probe gave no answer


def _row_key(row: Subgroup) -> str:
    return row.key or str(row.number)


def _row_of(rows: Sequence[Subgroup], key: Any) -> Optional[Subgroup]:
    """The row a key names ("139", "166.2"), or None. The one place row keys are read."""
    text = str(key).strip()
    return next((r for r in rows if _row_key(r) == text), None)


def _key_number(key: Any) -> Optional[int]:
    """The group number a row key starts with, or None when it is no key."""
    m = re.match(r"^(\d{1,3})(\.\d{1,4})?$", str(key).strip())
    return int(m.group(1)) if m and 1 <= int(m.group(1)) <= 230 else None


@functools.lru_cache(maxsize=8)
def _typed_cached(rot_b: bytes, tr_b: bytes, n: int, tol: float, lat_b: bytes):
    """Per class: None when a row "in this cell" stands for it, else (the type's number, spglib's Hall number of the
    probe's answer, its transformation and shift), or () when the probe gave no answer; with the cell's own rows."""
    rot, tr = _ops_arrays(rot_b, tr_b, n)
    lat = np.frombuffer(lat_b, float).reshape(3, 3)
    base = subgroups_of(rot, tr, tol)
    cls = classes_of(rot, tr, tol)
    incell: Dict[int, int] = {}                            # class -> the number of the row that stands for it
    variants: Dict[int, int] = {}
    for row in base:
        for s in row.settings:
            m = _matched(rot, tr, group(row.number, s), tol)
            c = cls.where.get(m) if m is not None else None
            if c is None:
                raise RuntimeError(f"group {row.number} (setting {s}) is not among the cell's subgroups")
            incell[c] = row.number
            variants.setdefault(row.number, len(cls.members[c]))
    symprec = max(1e-5, tol * float(max(np.linalg.norm(lat, axis=1)))) if tol > OP_TOL else 1e-5
    out = []
    for c, members in enumerate(cls.members):
        if c in incell:
            out.append(None)
            continue
        ds = _probe(lat, rot, tr, members[0], symprec)
        out.append(() if ds is None else (int(ds.number), int(ds.hall_number),
                                         np.asarray(ds.transformation_matrix, float).tobytes(),
                                         np.asarray(ds.origin_shift, float).tobytes()))
    return base, tuple(out), variants, symprec


@functools.lru_cache(maxsize=16)
def _listed_cached(rot_b: bytes, tr_b: bytes, n: int, tol: float, lat_b: bytes, setting: int) -> Listed:
    rot, tr = _ops_arrays(rot_b, tr_b, n)
    if n > ALL_OPS_MAX:
        return Listed(subgroups_of(rot, tr, tol), {}, True, n, 0)
    lat = np.frombuffer(lat_b, float).reshape(3, 3)
    base, typed, variants, symprec = _typed_cached(rot_b, tr_b, n, tol, lat_b)
    cls = classes_of(rot, tr, tol)
    rows = [r._replace(key=str(r.number), variants=variants.get(r.number, 1)) for r in base]
    left = 0
    new = []                                               # (index, class size, first member's keys, class, row)
    for c, t in enumerate(typed):
        if t is None:
            continue
        if not t:
            left += 1
            continue
        number, hall, p_b, s_b = t
        use = setting if setting in _settings(number) else 1
        want = hall_number(number, use)
        if want is None:
            left += 1
            continue
        if want == hall:
            p, s = np.frombuffer(p_b, float).reshape(3, 3), np.frombuffer(s_b, float)
        else:
            ds = _probe(lat, rot, tr, cls.members[c][0], symprec, hall=want)
            if ds is None or int(ds.number) != number:
                left += 1
                continue
            p, s = np.asarray(ds.transformation_matrix, float), np.asarray(ds.origin_shift, float)
        try:
            change = cell_change(p, s)
        except ValueError:
            left += 1
            continue
        size = len(cls.members[c])
        row = Subgroup(number, use, group(number, use).symbol, n // len(cls.members[c][0]), _settings(number), "",
                       change, size)
        new.append((row.index, size, cls.order[c], c, row))
    new.sort(key=lambda x: x[:3])
    taken = {r.number: 1 for r in rows}
    members: Dict[str, Tuple[Tuple[int, ...], ...]] = {}
    for index, size, order, c, row in new:
        k = taken.get(row.number, 0) + 1
        taken[row.number] = k
        key = str(row.number) if k == 1 else f"{row.number}.{k}"
        members[key] = cls.members[c]
        rows.append(row._replace(key=key))
    # index ascending, the rows in this cell first, then the higher number; rows of one number in key order
    position = {_row_key(r): i for i, r in enumerate(rows)}
    rows.sort(key=lambda r: (r.index, r.change is not None, -r.number, position[_row_key(r)]))
    return Listed(tuple(rows), members, False, n, left)


def listed(rotations: np.ndarray, translations: np.ndarray, tol: float, lattice, setting: int = 1) -> Listed:
    """The rule "all": the cell's own rows (``subgroups_of``, each with its key, the group number as text, and its
    class size) and one row per class of subgroups that has no member among them, with its ``CellChange`` in the
    setting asked for (setting 1 where the type has no such setting). Keys, order and members come from the
    operations in this cell; a row's matrix, shift and text are spglib's choice among equivalent ones and are no
    part of either. Above ``ALL_OPS_MAX`` operations: the cell's own rows, ``limited``. Cached."""
    rot = np.asarray(rotations, np.int64).reshape(-1, 3, 3)
    tr = np.asarray(translations, float).reshape(-1, 3) % 1.0
    lat = np.ascontiguousarray(np.asarray(lattice, float).reshape(3, 3))
    return _listed_cached(*_ops_bytes(rot, tr), float(tol), lat.tobytes(), int(setting))


def subgroup_note(found: Listed, rule: str = "all", repeated: bool = False) -> str:
    """The muted line under a subgroup list (``repeated``: the cell was made by a repeat)."""
    if found.limited:
        return (SUBGROUP_NOTE_LIMIT_REPEAT if repeated else SUBGROUP_NOTE_LIMIT).format(m=found.operations)
    text = SUBGROUP_NOTE
    if found.left_out:
        k = found.left_out
        text += SUBGROUP_NOTE_LEFT.format(k=k, s="" if k == 1 else "s", v="s" if k == 1 else "")
    return text


# --- the lattice -----------------------------------------------------------------------------------------------------

def lattice_rules(number: int, setting: int = 1) -> Tuple[str, Dict[str, Tuple[str, Any, str]]]:
    """(the system's name, key -> rule) for a group's lattice: ("free", None, ""), ("same", <key>, reason) or
    ("value", <number>, reason); the reasons are what a read-only field shows ("= a (cubic)", "90° (cubic)")."""
    g = group(number, setting)
    name = "Rhombohedral" if (g.number in RHOMBOHEDRAL and g.setting == 2) else g.system
    low = "rhombohedral axes" if name == "Rhombohedral" else name.lower()
    free = lambda: ("free", None, "")                                       # noqa: E731
    same = lambda k: ("same", k, f"= {_NAMES[k]} ({low})")                  # noqa: E731
    val = lambda x: ("value", x, f"{x:g}° ({low})")                         # noqa: E731
    a, b, c, al, be, ga = LATTICE_KEYS
    if name == "Rhombohedral":
        rules = {a: free(), b: same(a), c: same(a), al: free(), be: same(al), ga: same(al)}
    elif name == "Cubic":
        rules = {a: free(), b: same(a), c: same(a), al: val(90), be: val(90), ga: val(90)}
    elif name == "Tetragonal":
        rules = {a: free(), b: same(a), c: free(), al: val(90), be: val(90), ga: val(90)}
    elif name in ("Hexagonal", "Trigonal"):
        rules = {a: free(), b: same(a), c: free(), al: val(90), be: val(90), ga: val(120)}
    elif name == "Orthorhombic":
        rules = {a: free(), b: free(), c: free(), al: val(90), be: val(90), ga: val(90)}
    elif name == "Monoclinic":
        axis = unique_axis(g)
        rules = {a: free(), b: free(), c: free(), al: val(90), be: val(90), ga: val(90)}
        rules[(al, be, ga)[1 if axis is None else axis]] = free()
    else:
        rules = {k: free() for k in LATTICE_KEYS}
    return name, rules


def _join(names: Sequence[str]) -> str:
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def _lattice_problems(values: Mapping[str, Any]) -> List[Refusal]:
    number, setting = values.get("crystal.group"), values.get("crystal.setting") or 1
    if number is None or int(setting) not in settings_of(int(number)):
        return []
    name, rules = lattice_rules(int(number), int(setting))
    free = [k for k in LATTICE_KEYS if rules[k][0] == "free"]
    missing = [k for k in free if values.get(k) is None]
    if missing:
        return [Refusal(R_CRY_3.format(system=name, what=_join([_NAMES[k] for k in free])), axis=missing[0],
                        category="setting")]
    out = []
    for k in LATTICE_KEYS:
        kind, ref, reason = rules[k]
        given = values.get(k)
        if kind == "free" or given is None:
            continue
        want = float(values[ref]) if kind == "same" else float(ref)
        if abs(float(given) - want) > 1e-9:
            rule = reason.split(" (")[0] if kind == "same" else "= " + reason.split(" (")[0]
            out.append(Refusal(R_CRY_FIXED.format(system=name, name=_NAMES[k], rule=rule), axis=k,
                               category="setting", value=float(given)))
    if out:
        return out
    par = cellpar_of(values)
    ca, cb, cg = (math.cos(math.radians(x)) for x in par[3:])
    if 1 - ca * ca - cb * cb - cg * cg + 2 * ca * cb * cg <= 1e-9:
        return [Refusal(R_CRY_ANGLES, axis="crystal.alpha", category="setting")]
    return []


def cellpar_of(values: Mapping[str, Any]) -> Tuple[float, ...]:
    """a, b, c, α, β, γ with the system's fixed values filled in (the values checked first)."""
    name, rules = lattice_rules(int(values["crystal.group"]), int(values.get("crystal.setting") or 1))
    out: Dict[str, float] = {}
    for k in LATTICE_KEYS:
        kind, ref, _ = rules[k]
        out[k] = float(values[k]) if kind == "free" else float(out[ref]) if kind == "same" else float(ref)
    return tuple(out[k] for k in LATTICE_KEYS)


def check_lattice(values, structure, ctx) -> List[Refusal]:
    """crystal.a's check: the lengths and angles the crystal system leaves free are given (R-cry-3), the ones it fixes
    are empty or equal to the fixed value (named by the field), and the angles make a cell."""
    try:
        return _lattice_problems(values or {})
    except (TypeError, ValueError):
        return []


def check_setting(values, structure, ctx) -> List[Refusal]:
    """crystal.group's check: setting 2 only for a group that has one (R-cry-5)."""
    v = values or {}
    number, setting = v.get("crystal.group"), v.get("crystal.setting") or 1
    if number is not None and int(setting) not in settings_of(int(number)):
        return [Refusal(R_CRY_5.format(g=int(number)), axis="crystal.setting", category="setting", value=int(setting))]
    return []


# --- the sites -------------------------------------------------------------------------------------------------------

class Site(NamedTuple):
    line: int                    # 1-based, counting the lines that hold a site
    element: str
    frac: Tuple[float, float, float]


def _number(text: str) -> float:
    if "/" in text:
        num, _, den = text.partition("/")
        return float(Fraction(int(num), int(den)))
    return float(text)


def parse_sites(text: str) -> List[Site]:
    """The asymmetric unit, one "El x y z" per line or per ``;``-separated part (a ``#`` starts a comment, the
    coordinates may be fractions such as 1/3); R-cry-1 or R-cry-2 with the site line's number."""
    from ase.data import atomic_numbers
    out: List[Site] = []
    parts = [p.split("#", 1)[0].strip() for chunk in str(text or "").split("\n") for p in chunk.split(";")]
    for raw in parts:
        if not raw:
            continue
        n = len(out) + 1
        tok = re.split(r"[\s,]+", raw)
        if len(tok) != 4 or not re.match(r"^[A-Za-z]{1,3}$", tok[0]):
            raise _refuse(R_CRY_1.format(n=n), axis="crystal.sites", category="input")
        if tok[0] not in atomic_numbers or tok[0] == "X":
            raise _refuse(R_CRY_2.format(symbol=tok[0], n=n), axis="crystal.sites", category="input")
        try:
            frac = tuple(_number(t) for t in tok[1:])
        except (ValueError, ZeroDivisionError):
            raise _refuse(R_CRY_1.format(n=n), axis="crystal.sites", category="input") from None
        if not all(math.isfinite(x) for x in frac):
            raise _refuse(R_CRY_1.format(n=n), axis="crystal.sites", category="input")
        out.append(Site(n, tok[0], frac))
    return out


def _frac_tol(values: Mapping[str, Any], cellpar: Sequence[float]) -> float:
    """crystal.symprec (Å) as the fractional distance ``ase.spacegroup.crystal`` compares (over the longest edge)."""
    return float(values.get("crystal.symprec") or 0.001) / max(cellpar[:3])


def _duplicates(g: Group, sites: Sequence[Site], tol: float) -> Optional[Tuple[int, int]]:
    """The first two sites whose orbits meet (R-cry-4), as ASE finds them (within ``tol`` per coordinate, at least
    ``SITE_MERGE``): each site's point against the earlier sites' orbits, through a hash of cells of that size."""
    tol = max(tol, SITE_MERGE)
    scale = 1.0 / tol
    cells: Dict[Tuple[int, int, int], List[Tuple[int, np.ndarray]]] = {}
    for j, site in enumerate(sites):
        p = _wrapped(site.frac, 1e-12)
        key = tuple(int(math.floor(x * scale)) for x in p)
        top = int(math.floor(scale))
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    k = ((key[0] + dx) % (top + 1), (key[1] + dy) % (top + 1), (key[2] + dz) % (top + 1))
                    for i, q in cells.get(k, ()):
                        if np.all(np.abs(((q - p) + 0.5) % 1.0 - 0.5) < tol):
                            return sites[i].line, site.line
        for q in orbit(g, site.frac, tol=1e-9):
            q = _wrapped(q, 1e-12)
            cells.setdefault(tuple(int(math.floor(x * scale)) % (top + 1) for x in q), []).append((j, q))
    return None


def check_sites(values, structure, ctx) -> List[Refusal]:
    """crystal.sites' check: every line reads (R-cry-1, R-cry-2) and no two sites generate the same position
    (R-cry-4)."""
    v = values or {}
    if not v.get("crystal.sites"):
        return []
    try:
        sites = parse_sites(v["crystal.sites"])
        if v.get("crystal.group") is None or check_setting(v, None, None) or _lattice_problems(v):
            return []
        g = group(int(v["crystal.group"]), int(v.get("crystal.setting") or 1))
        tol = _frac_tol(v, cellpar_of(v))
        from mace.builder.cell import MAX_BUILD_ATOMS
        if sum(len(orbit(g, s.frac, tol=max(tol, SITE_MERGE))) for s in sites) > MAX_BUILD_ATOMS:
            return []                                      # the build's size refusal says it first
        dup = _duplicates(g, sites, tol)
    except RefusedError as exc:
        return list(exc.refusals)
    if dup:
        return [Refusal(R_CRY_4.format(i=dup[0], j=dup[1]), axis="crystal.sites", category="input")]
    return []


def coordinate_text(x: float) -> str:
    """A fractional coordinate as a site line writes it: an exact fraction (1/3, 0.5 as 1/2) when it is one, else
    its decimal to ten digits."""
    f = Fraction(float(x)).limit_denominator(48)
    if abs(float(f) - float(x)) < 1e-9:
        return "0" if f == 0 else str(f) if f.denominator > 2 or f.numerator != 1 else "0.5"
    return f"{float(x):.10g}"


def site_line(element: str, frac: Sequence[float]) -> str:
    return " ".join([element] + [coordinate_text(x) for x in frac])


# --- subgroup descriptions -------------------------------------------------------------------------------------------

def orbit_representatives(frac: np.ndarray, numbers: Sequence[int], g: Group, tol: float) -> List[List[int]]:
    """The atoms' orbits under a group's operations (one list of atom indices per orbit, the lowest first): the
    description of a structure in that group, one representative per orbit."""
    frac = np.asarray(frac, float) % 1.0
    numbers = np.asarray(numbers)
    seen = np.full(len(frac), -1)
    out: List[List[int]] = []
    for i in range(len(frac)):
        if seen[i] >= 0:
            continue
        imgs = (np.einsum("kij,j->ki", g.rotations, frac[i]) + g.translations) % 1.0
        d = (frac[None, :, :] - imgs[:, None, :] + 0.5) % 1.0 - 0.5
        hit = np.any(np.all(np.abs(d) < tol, axis=2), axis=0) & (numbers == numbers[i]) & (seen < 0)
        members = sorted(set(np.nonzero(hit)[0].tolist()) | {i})
        seen[members] = len(out)
        out.append(members)
    return out


def maps_onto_itself(frac: np.ndarray, numbers: Sequence[int], g: Group, tol: float) -> bool:
    """Every operation of the group takes every atom onto an atom of its element (within ``tol``)."""
    frac = np.asarray(frac, float) % 1.0
    numbers = np.asarray(numbers)
    for r, t in zip(g.rotations, g.translations):
        imgs = (frac @ r.T + t) % 1.0
        d = (frac[None, :, :] - imgs[:, None, :] + 0.5) % 1.0 - 0.5
        close = np.all(np.abs(d) < tol, axis=2) & (numbers[None, :] == numbers[:, None])
        if not np.all(np.any(close, axis=1)):
            return False
    return True


def _subgroup_refusal(number: int, setting: int, key: str, value: Any = None) -> RefusedError:
    """R-cry-6 for a group (and setting) that is no row of the list; ``value``: the row key that was asked for."""
    sym = group(number, 1).symbol
    return _refuse(R_CRY_6.format(symbol=sym, n=number, s=setting), axis=key,
                   value=number if value is None else value)


# --- the file of a built or reduced crystal (decision 6) -------------------------------------------------------------

#: the hint sources whose space group a Builder file is written in
FILE_SOURCES = ("crystal.build", "crystal.reduce")
#: why such a file is P1 although the structure carries a group: its atoms are not symmetric at the file's tolerance
P1_LOOSE = ("its atoms have {symbol} (No. {n}) only at a looser tolerance than {tol:g} Å; symmetrize the structure "
            "first")


def file_group(structure: Structure, atoms) -> Optional[Tuple[Any, Optional[List[int]], Optional[str]]]:
    """The space group a Builder file of ``structure`` (``atoms``: its ASE atoms, as the store writes them) is written
    in: None when its hint is not a group of ``FILE_SOURCES`` above P1 (the file is written as before); else
    (``Spacegroup(n, s)``, each atom's orbit index, None) for the first setting whose operations map the atoms onto
    themselves within ``cifout.MATCH_TOL``, or (None, None, the reason the file is P1)."""
    hint = structure.symmetry
    if (structure.periodicity != 3 or hint is None or hint.source not in FILE_SOURCES
            or not hint.space_group or int(hint.space_group) <= 1):
        return None
    from ase.spacegroup import Spacegroup
    from mace.preopt.cifout import MATCH_TOL
    n = int(hint.space_group)
    frac = atoms.get_scaled_positions(wrap=True)
    tol = MATCH_TOL / (3.0 * float(max(np.linalg.norm(atoms.cell.array, axis=1))))   # fractional: ≤ MATCH_TOL in Å
    for s in settings_of(n):
        g = group(n, s)
        if maps_onto_itself(frac, atoms.numbers, g, tol):
            kinds = [0] * len(atoms)
            for k, members in enumerate(orbit_representatives(frac, atoms.numbers, g, tol)):
                for i in members:
                    kinds[i] = k
            return Spacegroup(n, s), kinds, None
    return None, None, P1_LOOSE.format(symbol=group(n, 1).symbol, n=n, tol=MATCH_TOL)


def file_cif(structure: Structure, atoms) -> Optional[Tuple[bytes, Optional[str]]]:
    """Decision 6: the CIF of a structure ``file_group`` gives a group, written by ``mace.preopt.cifout.write`` (the
    asymmetric unit, read back atom for atom; P1 with the reason otherwise; the data block named by the formula):
    (bytes, None) in the group, (bytes, the reason) in P1; None for every other structure (the store writes it as
    before)."""
    got = file_group(structure, atoms)
    if got is None:
        return None
    import tempfile
    from pathlib import Path
    from mace.preopt import cifout
    sg, kinds, reason = got
    with tempfile.TemporaryDirectory(prefix="mace-cif-") as d:
        path = Path(d) / "structure.cif"
        res = cifout.write(path, atoms, name=_formula(atoms.numbers), header=[], spacegroup=sg, kinds=kinds,
                           p1_reason=reason)
        return path.read_bytes(), res["reason"]


def file_note(structure: Structure) -> str:
    """A result's summary ending when its file falls back to P1 ("; written in P1: <reason>", the reason the CLI
    then prints), else "": the store's own call (``file_cif``) on the atoms the store writes."""
    if structure.symmetry is None or structure.symmetry.source not in FILE_SOURCES:
        return ""
    from ase import Atoms
    a = structure.to_ase(vacuum=None)
    atoms = Atoms(numbers=list(a.numbers), positions=a.positions, cell=a.cell[:], pbc=list(structure.pbc))
    got = file_cif(structure, atoms)
    if got is None or got[1] is None:
        return ""
    return f"; written in P1: {got[1]}"


# --- crystal.positions -------------------------------------------------------------------------------------------------

def _guides(g: Group, pos: Position) -> List[Dict[str, Any]]:
    """A line's or a plane's images: one (point, directions) per distinct variety the operations make of it (the
    preview draws them as guides through the cell)."""
    if pos.dimension not in (1, 2):
        return []
    p = np.asarray(pos.representative, float)
    dirs = np.asarray(pos.directions, float).T                          # 3 × d
    out: List[Dict[str, Any]] = []
    seen: List[Tuple[np.ndarray, np.ndarray]] = []
    for r, t in zip(g.rotations, g.translations):
        q = (r @ p + t) % 1.0
        d = r @ dirs
        span = d @ np.linalg.pinv(d)                                     # the projector onto the directions
        if any(np.allclose(span, s2, atol=1e-8) and np.allclose((((q - q2) - span @ (q - q2)) + 0.5) % 1.0 - 0.5, 0,
                                                              atol=1e-6) for s2, q2 in seen):
            continue
        seen.append((span, q))
        out.append({"point": [round(float(x), 10) for x in q], "directions": [[float(x) for x in col] for col in d.T]})
    return out


def _position_row(g: Group, pos: Position) -> Dict[str, Any]:
    return {"multiplicity": pos.multiplicity, "letter": pos.letter, "site_symmetry": pos.site_symmetry,
            "coordinates": pos.coordinates, "dimension": pos.dimension,
            "representative": [float(x) for x in pos.representative],
            "directions": [list(d) for d in pos.directions],
            "orbit": [[round(float(x), 10) for x in p] for p in orbit(g, pos.representative)],
            "guides": _guides(g, pos)}


def _rules_json(number: int, setting: int) -> Dict[str, Any]:
    name, rules = lattice_rules(number, setting)
    return {"system": name, "fields": {k: {"rule": r[0], "ref": r[1], "reason": r[2]} for k, r in rules.items()}}


def system_boxes() -> List[Dict[str, Any]]:
    """Each crystal system's plain box (group 1 with the system's fixed lengths and angles): the panel's first entry
    of each group list, and its lattice rules, taken from the system's first group."""
    return [{"system": name, "label": f"{name}, no symmetry (P1)", **_rules_json(lo, 1)} for name, lo, _ in SYSTEMS]


def _subgroup_row(s: Subgroup) -> Dict[str, Any]:
    """A report's subgroup row; ``cell`` is "same" for a group in this cell, else the change that reaches it."""
    ch = s.change
    cell: Any = "same" if ch is None else {"matrix": [list(r) for r in ch.matrix], "shift": list(ch.shift),
                                           "kind": ch.kind, "text": ch.text, "atoms_ratio": ch.ratio}
    return {"group": s.number, "symbol": s.symbol, "setting": s.setting, "index": s.index,
            "settings": list(s.settings), "key": _row_key(s), "variants": s.variants, "cell": cell}


def _report_lattice(g: Group) -> np.ndarray:
    """A lattice of the group's system for its subgroup rows: ``_probe_lattice``, with the oblique angle on the
    unique axis of a monoclinic setting whose axis is not b."""
    axis = unique_axis(g)
    if axis is None or axis == 1:
        return _probe_lattice(g)
    from ase.geometry import cellpar_to_cell
    angles = [90.0, 90.0, 90.0]
    angles[axis] = 100.0
    return np.asarray(cellpar_to_cell((5.0, 6.0, 7.0, *angles)), float)


def positions_report(number: int, setting: int = 1, *, subgroups: bool = False) -> Dict[str, Any]:
    """crystal.positions' report: the group, its operations' count, every special position and the general one
    (dimension, then multiplicity), and with ``subgroups`` its subgroups: those in this cell and those that need
    another cell, origin or axes (each row says which, ``cell``), on a lattice of the group's system."""
    g = group(number, setting)
    rep: Dict[str, Any] = {"group": g.number, "symbol": g.symbol, "setting": g.setting, "system": g.system,
                           "operations": len(g.rotations), "settings": list(settings_of(number)),
                           "lattice": _rules_json(number, setting),
                           "positions": [_position_row(g, p) for p in special_positions(number, setting)]}
    if subgroups:
        rep["subgroups"] = [_subgroup_row(s) for s in
                            _subgroup_rows(g.rotations, g.translations, OP_TOL, lattice=_report_lattice(g))]
        rep["subgroup_note"] = SUBGROUP_NOTE_BUILD
    return rep


def positions_estimate(source, values) -> Estimate:
    """crystal.positions' estimate: a report makes no atoms, and it is computed inline (BK15)."""
    return Estimate(n_atoms=0)


def positions(source, values, *, ctx=NOCTX, seed=None) -> Built:
    """crystal.positions: the report of ``positions_report``."""
    v = dict(values or {})
    number, setting = int(v["crystal.group"]), int(v.get("crystal.setting") or 1)
    rep = positions_report(number, setting, subgroups=bool(v.get("crystal.subgroups")))
    rep["boxes"] = system_boxes()
    n_pos = len(rep["positions"])
    text = f"{rep['symbol']} (No. {number}): {n_pos - 1} special position{'' if n_pos == 2 else 's'} and the " \
           f"general position ({rep['operations']} operations)"
    if "subgroups" in rep:
        same = sum(1 for r in rep["subgroups"] if r["cell"] == "same")
        text += f"; {same} subgroups in this cell"
        if len(rep["subgroups"]) > same:
            text += f", {len(rep['subgroups']) - same} more with a new cell, origin or axes"
    return Built(structure=None, summary=text, report=rep)


# --- a row's orientations, and a structure moved into a row's cell ---------------------------------------------------

class NoOrientation(ValueError):
    """A row has no such orientation (R-cry-8); ``count``: how many it has."""

    def __init__(self, count: int):
        super().__init__(count)
        self.count = int(count)


class Changed(NamedTuple):
    """A structure moved into a row's cell, after the check that the group is in ASE's form there."""
    cell: np.ndarray
    frac: np.ndarray
    numbers: Tuple[int, ...]
    change: Optional[CellChange] = None      # the change that was made


def _probe_symprec(tol: float, lattice: np.ndarray) -> float:
    """The tolerance (Å) a probe structure is read at for operations matched at ``tol`` (as the list's probes)."""
    return max(1e-5, tol * float(max(np.linalg.norm(np.asarray(lattice, float), axis=1)))) if tol > OP_TOL else 1e-5


def row_members(rotations, translations, tol: float, lattice, row: Subgroup, setting: int = 1) \
        -> Tuple[Tuple[int, ...], ...]:
    """A row's orientations: the members of its class (each the sorted indices of its operations), in the order
    they are counted from 1. A row that changes the cell: its class as ``listed`` orders it, so the first is the
    row's own. A row in this cell: the member ASE builds in ``setting`` first, then those it builds in the row's
    other settings, then the rest of that member's class in the same order. Empty for a row of a list that has no
    classes (the rule "cell", a cell above ``ALL_OPS_MAX``) and for a setting the row does not have here."""
    rot = np.asarray(rotations, np.int64).reshape(-1, 3, 3)
    tr = np.asarray(translations, float).reshape(-1, 3) % 1.0
    if not row.key:
        return ()
    if row.change is not None:
        return listed(rot, tr, tol, lattice, row.setting).members.get(row.key, ())
    if int(setting) not in row.settings:
        return ()
    cls = classes_of(rot, tr, tol)
    first = _matched(rot, tr, group(row.number, int(setting)), tol)
    c = cls.where.get(first) if first is not None else None
    if c is None:
        return ()
    head = [tuple(sorted(first))]
    for s in row.settings:
        m = _matched(rot, tr, group(row.number, s), tol)
        if m is not None and cls.where.get(m) == c and tuple(sorted(m)) not in head:
            head.append(tuple(sorted(m)))
    return tuple(head + [m for m in cls.members[c] if m not in head])


def variant_change(rotations, translations, tol: float, lattice, row: Subgroup, setting: int, variant: int) \
        -> Optional[CellChange]:
    """The change of cell that reaches a row's ``variant``-th orientation in ``setting``: for the first one the
    row's own (None for a row in this cell); for another the matrix and shift spglib names for a probe structure
    with that member's operations, as a row that changes the cell gets its own. ``NoOrientation`` when the row
    has no such orientation; ``LookupError`` when the probe gives no answer (never a guess)."""
    members = row_members(rotations, translations, tol, lattice, row, setting)
    count = max(len(members), 1)
    try:
        k = int(variant)
    except (TypeError, ValueError):
        raise NoOrientation(count) from None
    if not 1 <= k <= count:
        raise NoOrientation(count)
    if k == 1:
        return row.change
    rot = np.asarray(rotations, np.int64).reshape(-1, 3, 3)
    tr = np.asarray(translations, float).reshape(-1, 3) % 1.0
    lat = np.asarray(lattice, float).reshape(3, 3)
    hall = hall_number(row.number, int(setting))
    ds = None if hall is None else _probe(lat, rot, tr, members[k - 1], _probe_symprec(tol, lat), hall=hall)
    if ds is None or int(ds.number) != row.number:
        raise LookupError(f"no standard cell for orientation {k} of group {row.number}")
    try:
        return cell_change(ds.transformation_matrix, ds.origin_shift)
    except ValueError:
        raise LookupError(f"no change of cell for orientation {k} of group {row.number}") from None


def _row_change(rot, tr, tol: float, lattice, row: Subgroup, setting: int, variant: int,
                axes: Tuple[str, str]) -> Optional[CellChange]:
    """``variant_change`` with its refusals: R-cry-8 on the orientation's field, R-cry-6 on the group's."""
    try:
        return variant_change(rot, tr, tol, lattice, row, setting, variant)
    except NoOrientation as exc:
        raise _refuse(R_CRY_8.format(symbol=row.symbol, n=row.number, k=exc.count), axis=axes[1],
                      value=variant) from None
    except LookupError:
        raise _subgroup_refusal(row.number, setting, axes[0], _row_key(row)) from None


def _moved(lattice, frac, numbers, change: CellChange, row: Subgroup, setting: int, symprec: float,
           axis: str) -> Changed:
    """A structure moved by a change of cell, then checked: the new cell must hold a whole number of the atoms
    (R-cry-7), and the group must be one of the new structure's rows "in this cell", in this setting (R-cry-6
    names it otherwise)."""
    import spglib
    try:
        lat, f, nums = change_cell(lattice, frac, numbers, change.matrix, change.shift, tol=symprec)
    except ValueError:
        raise _refuse(R_CRY_7.format(symbol=row.symbol, n=row.number, tol=symprec), axis=axis,
                      value=_row_key(row)) from None
    sym = spglib.get_symmetry((lat, f, nums), symprec=symprec)
    if sym is None or not fits(_subgroup_rows(np.asarray(sym["rotations"], np.int64),
                                              np.asarray(sym["translations"], float) % 1.0,
                                              translation_tol(symprec, lat)), row.number, setting):
        raise _subgroup_refusal(row.number, setting, axis, _row_key(row))
    return Changed(lat, f, tuple(nums), change)


def _whole(value: Any, default: int = 1) -> int:
    """A count as given (None: the default); a value that is no whole number is 0, which no row or orientation is."""
    if value is None:
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def _change_info(change: CellChange, before: int, after: int) -> Dict[str, Any]:
    """A result's ``info.cell_change``."""
    return {"matrix": [list(r) for r in change.matrix], "shift": list(change.shift), "kind": change.kind,
            "text": change.text, "atoms": [before, after]}


# --- crystal.build ---------------------------------------------------------------------------------------------------

def _formula(numbers: Sequence[int]) -> str:
    from mace.utils.formula import ELEMENTS, count_symbols, format_formula
    return format_formula(count_symbols(ELEMENTS[int(z) - 1] for z in numbers), "hill")


def _raise(refusals: Sequence[Refusal]) -> None:
    if refusals:
        raise RefusedError(list(refusals))


def _plan_build(values: Mapping[str, Any]) -> Tuple[Group, Tuple[float, ...], List[Site], float, List[int]]:
    v = values
    if v.get("crystal.group") is None:
        raise _refuse(HINT_GROUP, axis="crystal.group")
    _raise(check_setting(v, None, None))
    g = group(int(v["crystal.group"]), int(v.get("crystal.setting") or 1))
    _raise(_lattice_problems(v))
    cellpar = cellpar_of(v)
    sites = parse_sites(v.get("crystal.sites") or "")
    if not sites:
        raise _refuse(HINT_ATOMS, axis="crystal.sites")
    tol = _frac_tol(v, cellpar)
    mults = [len(orbit(g, s.frac, tol=max(tol, SITE_MERGE))) for s in sites]
    _check_size(int(sum(mults)))
    dup = _duplicates(g, sites, tol)
    if dup:
        raise _refuse(R_CRY_4.format(i=dup[0], j=dup[1]), axis="crystal.sites", category="input")
    return g, cellpar, sites, tol, mults


def _check_size(n: int) -> None:
    from mace.builder.cell import MAX_BUILD_ATOMS
    from mace.builder.nano import SIZE_TEXT
    if n > MAX_BUILD_ATOMS:
        raise _refuse(SIZE_TEXT.format(n=n, max=MAX_BUILD_ATOMS), category="input")


def _site_row(g: Group, s: Site, mult: int) -> Dict[str, Any]:
    i = position_of(g.number, g.setting, s.frac)
    pos = special_positions(g.number, g.setting)[i] if i is not None else None
    return {"line": s.line, "element": s.element, "frac": list(s.frac), "multiplicity": mult,
            "letter": pos.letter if pos else "", "site_symmetry": pos.site_symmetry if pos else "",
            "position": i}


def build_estimate(source, values) -> Estimate:
    """crystal.build's estimate: the atoms (the sum of the sites' multiplicities) and the cell, inline (BK15);
    ``Estimate(None)`` until the group, the lattice and a site are given."""
    try:
        g, cellpar, sites, tol, mults = _plan_build(dict(values or {}))
    except (RefusedError, ValueError, TypeError, KeyError):
        return Estimate(None)
    from ase.geometry import cellpar_to_cell
    cell = tuple(tuple(float(x) for x in row) for row in cellpar_to_cell(cellpar))
    return Estimate(n_atoms=int(sum(mults)), cell=cell, summary=f"{sum(mults):,} atoms, {g.symbol} (No. {g.number})")


def _as_key(values: Mapping[str, Any]) -> Tuple[int, int, int, int, str]:
    """What ``crystal.as_group`` and the three values beside it ask for: (the subgroup's number, its setting, which
    row of that number, which orientation, the row's key: "139", or "166.2" for the second row of 166)."""
    n = int(values["crystal.as_group"])
    pick = _whole(values.get("crystal.as_pick"))
    return (n, int(values.get("crystal.as_setting") or 1), pick, _whole(values.get("crystal.as_variant")),
            str(n) if pick == 1 else f"{n}.{pick}")


def _as_in_cell(values: Mapping[str, Any], g: Group) -> bool:
    """``crystal.as_group`` names a group ASE builds in this cell, in the chosen setting, and nothing more is asked
    (the first row of that number, its first orientation): the crystal is described in it as it stands."""
    n, s, pick, variant, _ = _as_key(values)
    return pick == 1 and variant == 1 and fits(_subgroup_rows(g.rotations, g.translations), n, s)


def _as_row(values: Mapping[str, Any], g: Group, lattice) -> Tuple[Subgroup, Optional[CellChange]]:
    """The row ``crystal.as_group`` names in the space group's subgroup list on this lattice (every subgroup that
    contains the cell's translations, the rows ``crystal.positions`` reports) and the change of cell that reaches
    it (None for a row in this cell in its first orientation): R-cry-6 for a key that names no row or a setting the
    row does not have here, R-cry-8 for an orientation it does not have."""
    n, s, pick, variant, key = _as_key(values)
    rows = _subgroup_rows(g.rotations, g.translations, OP_TOL, lattice=lattice, setting=s)
    row = _row_of(rows, key)
    if row is None or (row.change is None and s not in row.settings):
        raise _subgroup_refusal(n, s, "crystal.as_group", None if pick == 1 else key)
    return row, _row_change(g.rotations, g.translations, OP_TOL, lattice, row, s, variant,
                            ("crystal.as_group", "crystal.as_variant"))


def _lattice_as(lattice, number: int, setting: int) -> List[float]:
    """a, b, c, α, β, γ of a cell as the fields of a group's crystal take them: a value the crystal system fixes
    is written as the system writes it (b = a, 90°) where the cell agrees with it."""
    from ase.geometry import cell_to_cellpar
    par = [float(x) for x in cell_to_cellpar(np.asarray(lattice, float))]
    rules = lattice_rules(number, setting)[1]
    for i, k in enumerate(LATTICE_KEYS):
        kind, ref, _ = rules[k]
        want = par[LATTICE_KEYS.index(ref)] if kind == "same" else float(ref) if kind == "value" else None
        if want is not None and abs(par[i] - want) <= 1e-6 * max(1.0, abs(want)):
            par[i] = want
    return par


def check_as_group(values, structure, ctx) -> List[Refusal]:
    """crystal.as_group's check: a group with the chosen setting (R-cry-5) that is a row of the space group's
    subgroup list in its cell (R-cry-6), in an orientation the row has (R-cry-8)."""
    v = values or {}
    n = v.get("crystal.as_group")
    if n is None or v.get("crystal.group") is None or check_setting(v, None, None):
        return []
    s = int(v.get("crystal.as_setting") or 1)
    if s not in settings_of(int(n)):
        return [Refusal(R_CRY_5.format(g=int(n)), axis="crystal.as_setting", category="setting", value=s)]
    g = group(int(v["crystal.group"]), int(v.get("crystal.setting") or 1))
    if _as_in_cell(v, g):
        return []
    try:
        if _lattice_problems(v):
            return []                                      # the lattice's own check answers first
        from ase.geometry import cellpar_to_cell
        _as_row(v, g, np.asarray(cellpar_to_cell(cellpar_of(v)), float))
    except RefusedError as exc:
        return list(exc.refusals)
    except (TypeError, ValueError, KeyError):
        return []
    return []


def check_group(values, structure, ctx) -> List[Refusal]:
    """crystal.build's crystal.group check: the settings (R-cry-5) and the subgroup to describe the crystal in
    (``check_as_group``)."""
    return check_setting(values, structure, ctx) or check_as_group(values, structure, ctx)


def _no_overlap(atoms, values: Mapping[str, Any]) -> None:
    """R456-D-4: the expanded crystal passes F456-58's overlap rule (``fragments.overlap`` at ``crystal.overlap``,
    0 = off), else R-cry-overlap with the two atoms, the typed sites they came from (ASE's ``spacegroup_kinds``),
    the distance and the limit."""
    from .fragments import overlap
    from mace.builder.kinds.crystal import OVERLAP_LIMIT
    limit = values.get("crystal.overlap")
    limit = float(OVERLAP_LIMIT if limit is None else limit)
    hit = overlap(Structure.from_ase(atoms, pbc=(True, True, True)), limit)
    if hit is None:
        return
    i, j, d, cut = hit
    kinds = atoms.arrays.get("spacegroup_kinds")
    site = (lambda k: int(kinds[k]) + 1) if kinds is not None else (lambda k: k + 1)
    sym = atoms.get_chemical_symbols()
    raise _refuse(R_CRY_OVERLAP.format(i=i + 1, a=sym[i], si=site(i), j=j + 1, b=sym[j], sj=site(j), d=f"{d:.2f}",
                                       limit=f"{limit:g}", cut=f"{cut:.2f}"),
                  axis="crystal.overlap", category="structure", value=limit)


def build(source, values, *, ctx=NOCTX, seed=None) -> Built:
    """crystal.build: the conventional cell of the chosen group and setting with every atom, built by the function
    File › New Structure… uses (``mace.gui.editor.new_cell``); with ``crystal.as_group`` described in that subgroup:
    the same atoms and the subgroup's site list for a subgroup in this cell, else the crystal moved into the
    subgroup's standard cell (``crystal.as_pick``: which row of that number; ``crystal.as_variant``: which of its
    orientations), with that cell's lengths and angles (``lattice_as``) and its site list."""
    v = dict(values or {})
    g, cellpar, sites, tol, mults = _plan_build(v)
    _raise(check_as_group(v, None, None))
    ctx.check()
    from mace.gui import editor
    try:
        atoms = editor.new_cell(cellpar, [{"element": s.element, "frac": list(s.frac)} for s in sites],
                                spacegroup=g.number, setting=g.setting, symprec=tol)
    except editor.EditError as exc:
        raise _refuse(str(exc), axis="crystal.sites", category="input") from None
    _no_overlap(atoms, v)
    info: Dict[str, Any] = {"group": g.number, "symbol": g.symbol, "setting": g.setting, "system": g.system,
                            "sites": [_site_row(g, s, m) for s, m in zip(sites, mults)]}
    hint, shown, moved = g.number, g, None
    if v.get("crystal.as_group") is not None:
        n_as, s_as, pick, variant, key = _as_key(v)
        sub = group(n_as, s_as)
        row, change = (None, None) if _as_in_cell(v, g) else _as_row(v, g, np.asarray(atoms.cell.array, float))
        from ase.data import chemical_symbols
        if change is None:
            frac, numbers = atoms.get_scaled_positions(), atoms.numbers
            orbits = orbit_representatives(frac, numbers, sub, max(tol, 1e-4))
        else:
            _check_size(_atoms_after(len(atoms), change))
            symprec = float(v.get("crystal.symprec") or 0.001)
            moved = _moved(atoms.cell.array, atoms.get_scaled_positions(), atoms.numbers, change, row, s_as, symprec,
                           "crystal.as_group")
            frac, numbers = moved.frac, moved.numbers
            orbits = orbit_representatives(frac, numbers, sub,
                                           max(symprec / float(max(np.linalg.norm(moved.cell, axis=1))), 1e-4))
        info.update(as_group=sub.number, as_symbol=sub.symbol, as_setting=sub.setting,
                    sites_as=[site_line(chemical_symbols[int(numbers[o[0]])], frac[o[0]]) for o in orbits],
                    index=len(g.rotations) // len(sub.rotations) if row is None else row.index)
        if row is not None:
            info.update(as_key=key, as_variant=variant)
        if moved is not None:
            info.update(lattice_as=_lattice_as(moved.cell, sub.number, sub.setting),
                        cell_change=_change_info(change, len(atoms), len(numbers)))
        hint, shown = sub.number, sub
    symmetry = SymmetryHint(space_group=hint, source="crystal.build")
    if moved is None:
        structure = Structure.from_ase(atoms, pbc=(True, True, True), symmetry=symmetry)
        numbers = atoms.numbers
    else:
        structure = Structure.from_cell(list(moved.numbers), (moved.frac @ moved.cell).tolist(), moved.cell.tolist(),
                                        pbc=(True, True, True), symmetry=symmetry)
    n = len(numbers)
    text = f"{_formula(numbers)}, {n:,} atoms, {shown.symbol} (No. {shown.number})"
    if shown is not g:
        text += f", described in this subgroup of {g.symbol} (No. {g.number}) with {len(info['sites_as'])} sites"
    if moved is not None:
        text += f", {CHANGE_TAGS[change.kind]}: {change.text} ({len(atoms):,} -> {n:,} atoms)"
    text += file_note(structure)
    return Built(structure=structure, summary=text, info=info)


# --- crystal.reduce --------------------------------------------------------------------------------------------------

class ReducePlan(NamedTuple):
    cell: np.ndarray
    frac: np.ndarray
    numbers: Tuple[int, ...]
    rows: Tuple[Subgroup, ...]
    found: Tuple[int, str]       # spglib's group of the structure in this cell (number, symbol)
    found_sites: int
    rotations: np.ndarray
    translations: np.ndarray
    cell_kind: str
    symprec: float
    note: str = SUBGROUP_NOTE    # the muted line under the list
    problem: str = ""            # why the rows that change the cell are missing (R-cry-9), or ""
    key: Tuple = ()              # the plan's own cache key (``_changed_cached`` finds the plan by it)
    repeat: Optional[Tuple[Tuple[int, ...], ...]] = None     # the repeat that made this cell, or None
    atoms_before: int = 0        # the atoms of the chosen cell before the repeat


def _repeat_of(values: Mapping[str, Any]) -> Optional[Tuple[Tuple[int, ...], ...]]:
    """``reduce.repeat`` as rows of integers (the rules of ``supercell.matrix``), None when it is not set or
    repeats nothing (the identity)."""
    raw = values.get("reduce.repeat")
    if raw is None:
        return None
    from mace.builder import cell as cellmod
    try:
        m = cellmod.check_matrix(raw)
    except ValueError as exc:
        raise _refuse(str(exc), axis="reduce.repeat") from None
    if np.array_equal(m, np.eye(3, dtype=np.int64)):
        return None
    return tuple(tuple(int(x) for x in row) for row in m)


def _repeat_text(repeat: Sequence[Sequence[int]]) -> str:
    """"2 × 2 × 2" for a diagonal repeat, else its rows."""
    m = np.asarray(repeat, dtype=np.int64)
    if np.count_nonzero(m - np.diag(np.diag(m))) == 0:
        return " × ".join(str(int(x)) for x in np.diag(m))
    return "; ".join(" ".join(str(int(x)).replace("-", "−") for x in row) for row in m)


def _reduce_plan(source: Structure, values: Mapping[str, Any]) -> ReducePlan:
    v = values or {}
    try:
        setting = int(v.get("reduce.setting") or 1)
    except (TypeError, ValueError):
        setting = 1
    rule = str(v.get("reduce.subgroups") or SUBGROUP_RULE)
    key = (tuple(source.numbers), tuple(map(tuple, source.positions)),
           tuple(None if r is None else tuple(r) for r in source.lattice),
           str(v.get("reduce.cell") or "keep"), float(v.get("reduce.symprec") or 0.001),
           rule if rule in ("all", "cell") else SUBGROUP_RULE, setting if setting in (1, 2) else 1, _repeat_of(v))
    return _reduce_cached(key)


@functools.lru_cache(maxsize=16)
def _reduce_cached(key) -> ReducePlan:
    import spglib
    from mace.builder import cell as cellmod
    from mace.codes.crystal.d12.spglib_compat import attribute_dataset
    numbers, positions, lattice, cell_kind, symprec, rule, setting, repeat = key
    lat = np.array(lattice, float)
    frac = np.array(positions, float) @ np.linalg.inv(lat)
    nums = [int(z) for z in numbers]
    if cell_kind in ("primitive", "conventional"):
        try:
            res = cellmod.standardize(cell=lat, frac=frac, numbers=nums, kind=cell_kind, symprec=symprec)
        except ValueError as exc:
            raise _refuse(str(exc), axis="reduce.cell") from None
        lat, frac, nums = np.asarray(res["cell"], float), np.asarray(res["frac"], float), [int(z) for z in res["numbers"]]
    before = len(nums)
    if repeat is not None:
        # the cell is repeated after the cell choice and before the list is made, as Build › Supercell… repeats it
        _check_size(before * int(round(np.linalg.det(np.array(repeat, float)))))
        try:
            res = cellmod.supercell(cell=lat, frac=frac, numbers=nums, matrix=repeat)
        except ValueError as exc:
            raise _refuse(str(exc), axis="reduce.repeat") from None
        lat, frac, nums = np.asarray(res["cell"], float), np.asarray(res["frac"], float), [int(z) for z in res["numbers"]]
    sym = spglib.get_symmetry((lat, frac % 1.0, nums), symprec=symprec)
    if sym is None:
        raise _refuse(f"spglib finds no symmetry of this structure at {symprec:g} Å", axis="reduce.symprec")
    rot = np.asarray(sym["rotations"], np.int64)
    tr = np.asarray(sym["translations"], float) % 1.0
    ds = attribute_dataset(spglib.get_symmetry_dataset((lat, frac % 1.0, nums), symprec=symprec))
    found = (int(ds.number), hm_symbol(str(ds.international).replace("_", ""))) if ds is not None else (1, "P1")
    found_symbol = group(found[0], 1).symbol if ds is not None else "P1"
    k = len(set(np.asarray(sym["equivalent_atoms"]).tolist()))
    tol = translation_tol(symprec, lat)
    note, problem = SUBGROUP_NOTE, ""
    if rule == "cell":
        rows = _subgroup_rows(rot, tr, tol)
    else:
        try:
            found_rows = listed(rot, tr, tol, lat, setting)
            rows, note = found_rows.rows, subgroup_note(found_rows, repeated=repeat is not None)
        except NotAGroup:
            # the cell's own rows need no closure; the others are missing, and the note and a refusal say why
            rows, problem = _subgroup_rows(rot, tr, tol), R_CRY_9.format(tol=symprec)
            note = problem + "."
    return ReducePlan(lat, frac, tuple(nums), rows, (found[0], found_symbol), k, rot, tr,
                      cell_kind, symprec, note, problem, key, repeat, before)


def _reduce_label(row: Subgroup, atoms: Optional[int] = None) -> str:
    text = f"{row.number} · {row.symbol} (index {row.index})"
    if row.change is None:
        if row.settings == (2,):
            text += " (setting 2)"
        return text
    text += f", {CHANGE_TAGS[row.change.kind]}"
    if row.change.kind == "cell" and atoms is not None:
        text += f", {_atoms_after(atoms, row.change):,} atoms"
    return text


def _atoms_after(n: int, change: CellChange) -> int:
    return int(round(n * change.ratio))


def reduce_choices(values, ctx) -> List[Choice]:
    """reduce.group's choices: the subgroups of the source in the chosen cell (``reduce.subgroups``: all of them, or
    those in this cell), the group found first, P1 last, valued by the row's key (the group number as text, "166.2"
    for a second row of that number); none without a 3D source."""
    source = getattr(ctx, "structure", None)
    if source is None or source.periodicity != 3:
        return []
    try:
        plan = _reduce_plan(source, values)
    except RefusedError as exc:
        reason = exc.refusals[0].reason
        return [Choice("1", reason, False, reason=reason)]
    return [Choice(_row_key(r), _reduce_label(r, len(plan.numbers)), True) for r in plan.rows]


@functools.lru_cache(maxsize=32)
def _changed_cached(plan_key: Tuple, row_key: str, variant: int = 1, setting: int = 0) -> Changed:
    """The plan's structure in a row's cell: moved by the matrix and shift of the row's ``variant``-th orientation
    (the row's own for the first; ``setting``: the setting asked of a row in this cell, whose other orientations
    are reached the same way), then checked: the group must be one of the new structure's rows "in this cell", in
    that setting (R-cry-6 names it otherwise), and the new cell must hold a whole number of the atoms (R-cry-7)."""
    plan = _reduce_cached(plan_key)
    row = _row_of(plan.rows, row_key)
    use = row.setting if row.change is not None or not setting else int(setting)
    change = _row_change(plan.rotations, plan.translations, translation_tol(plan.symprec, plan.cell), plan.cell, row,
                         use, variant, ("reduce.group", "reduce.variant"))
    if change is None:
        return Changed(plan.cell, plan.frac, plan.numbers, None)
    return _moved(plan.cell, plan.frac, plan.numbers, change, row, use, plan.symprec, "reduce.group")


def _changed(plan: ReducePlan, row: Subgroup, variant: int = 1, setting: int = 0) -> Changed:
    """``_changed_cached`` behind the size guard a build has (a result can be larger than its source: Fm-3m from a
    primitive cell); every orientation of a row has the row's atom count."""
    n = len(plan.numbers)
    _check_size(n if row.change is None else _atoms_after(n, row.change))
    return _changed_cached(plan.key, _row_key(row), int(variant), int(setting))


def _orientations(plan: ReducePlan, row: Subgroup, setting: int) -> int:
    """How many orientations a row has in this cell (``reduce.variant`` counts them from 1)."""
    members = row_members(plan.rotations, plan.translations, translation_tol(plan.symprec, plan.cell), plan.cell,
                          row, setting)
    return len(members) or row.variants


def _reduce_row(values: Mapping[str, Any], plan: ReducePlan) -> Tuple[Optional[Subgroup], Optional[int], int]:
    """(the row ``reduce.group`` names or None, the group number its key starts with or None, the setting)."""
    key = str(values.get("reduce.group") or "1")
    return _row_of(plan.rows, key), _key_number(key), int(values.get("reduce.setting") or 1)


def check_reduce(values, structure, ctx) -> List[Refusal]:
    """reduce.group's check: the repeat makes a cell, the key names a row of the list in the chosen setting (R-cry-6,
    R-cry-5) and ``reduce.variant`` one of its orientations (R-cry-8); a row that changes the cell, and another
    orientation of any row, also passes its change (R-cry-6 for that setting, R-cry-7, the size guard)."""
    if structure is None or getattr(structure, "periodicity", None) != 3:
        return []
    v = values or {}
    key = str(v.get("reduce.group") or "1")
    number = _key_number(key)
    try:
        setting = int(v.get("reduce.setting") or 1)
    except (TypeError, ValueError):
        return []
    if number is None:
        return []
    if setting not in settings_of(number):
        return [Refusal(R_CRY_5.format(g=number), axis="reduce.setting", category="setting", value=setting)]
    try:
        plan = _reduce_plan(structure, v)
    except RefusedError as exc:
        return list(exc.refusals)
    row = _row_of(plan.rows, key)
    if row is None:
        if plan.problem:
            return [Refusal(plan.problem, axis="reduce.symprec", category="setting", value=plan.symprec)]
        return list(_subgroup_refusal(number, setting, "reduce.group", key).refusals)
    variant = _whole(v.get("reduce.variant"))
    if row.change is None:
        if not fits(plan.rows, number, setting):
            return list(_subgroup_refusal(number, setting, "reduce.group", key).refusals)
        if variant == 1:
            return []
    try:
        _changed(plan, row, variant, setting)
    except RefusedError as exc:
        return list(exc.refusals)
    return []


def reduce_estimate(source, values) -> Estimate:
    """crystal.reduce's estimate: the atoms and the cell of the result (the chosen cell, or the subgroup's own for a
    row that changes it), inline (BK15)."""
    if source is None or getattr(source, "periodicity", None) != 3:
        return Estimate(None)
    try:
        plan = _reduce_plan(source, values)
        row, _, setting = _reduce_row(values or {}, plan)
        variant = _whole((values or {}).get("reduce.variant"))
        if row is not None and (row.change is not None or variant != 1):
            ch = _changed(plan, row, variant, setting)
            return Estimate(n_atoms=len(ch.numbers), cell=tuple(tuple(float(x) for x in r) for r in ch.cell))
    except (RefusedError, TypeError, ValueError):
        return Estimate(None)
    return Estimate(n_atoms=len(plan.numbers), cell=tuple(tuple(float(x) for x in r) for r in plan.cell))


def _list_rows(plan: ReducePlan) -> List[Dict[str, Any]]:
    """The list's rows in its order, for a panel: each row's key and, where it has more than one, its orientations;
    for a row that changes the cell also what its second line shows (the choice labels carry the rest)."""
    n = len(plan.numbers)
    return [({"key": _row_key(r), "variants": r.variants} if r.variants > 1 else {"key": _row_key(r)})
            if r.change is None else
            {"key": _row_key(r), "kind": r.change.kind, "text": r.change.text, "atoms": _atoms_after(n, r.change),
             "variants": r.variants} for r in plan.rows]


def reduce(source, values, *, ctx=NOCTX, seed=None) -> Built:
    """crystal.reduce: every atom of the chosen cell (spglib's standard cell for Primitive or Conventional, as
    Transform Cell makes it; then repeated by ``reduce.repeat``, as Build › Supercell… repeats it), positions
    unchanged in that cell, described in the chosen subgroup; for a row that changes the cell, and for another
    orientation of any row (``reduce.variant``), every atom of the subgroup's standard cell (the structure's own
    vectors recombined, the atoms moved rigidly by the origin shift and nothing else)."""
    import dataclasses
    v = dict(values or {})
    plan = _reduce_plan(source, v)
    _raise(check_reduce(v, source, None))
    row, number, setting = _reduce_row(v, plan)
    variant = _whole(v.get("reduce.variant"))
    sub = group(number, setting)
    ctx.check()
    hint = SymmetryHint(space_group=number, source="crystal.reduce")
    changed = _changed(plan, row, variant, setting) if row.change is not None or variant != 1 else None
    if changed is not None and changed.change is None:
        changed = None
    cell, frac, numbers = (plan.cell, plan.frac, plan.numbers) if changed is None else changed[:3]
    tol = max(plan.symprec / max(np.linalg.norm(cell, axis=1)), 1e-6)
    orbits = orbit_representatives(frac, numbers, sub, max(tol, OP_TOL))
    if changed is None and plan.cell_kind == "keep" and plan.repeat is None:
        structure = dataclasses.replace(source, symmetry=hint, origin=None)
    else:
        structure = Structure.from_cell(list(numbers), (frac @ cell).tolist(), cell.tolist(),
                                        pbc=(True, True, True), symmetry=hint)
    from ase.data import chemical_symbols
    lines = [site_line(chemical_symbols[numbers[o[0]]], frac[o[0]] % 1.0) for o in orbits]
    found_n, found_sym = plan.found
    index = len(plan.rotations) // len(sub.rotations) if row.change is None else row.index
    mods = [f"symmetry reduced to {sub.symbol} (No. {number}) from {found_sym} (No. {found_n}), at {plan.symprec:g} Å"]
    n0, n = len(plan.numbers), len(numbers)
    was = f"was {found_sym}, {plan.found_sites} sites"
    if plan.repeat is not None:
        mods.append(f"cell repeated: {_repeat_text(plan.repeat)}, {plan.atoms_before:,} -> {n0:,} atoms")
    if changed is not None:
        mods.append(f"cell changed: {changed.change.text}, {n0:,} -> {n:,} atoms")
    if changed is not None or plan.repeat is not None:
        was += f", {plan.atoms_before if plan.repeat is not None else n0:,} atoms"
    text = f"{n:,} atoms, {sub.symbol} (No. {number}), {len(lines)} sites ({was})"
    if found_n == 1:
        text += "; spglib finds P1 already"
    text += file_note(structure)
    info = {"group": number, "symbol": sub.symbol, "setting": setting, "index": index, "sites": lines,
            "found": {"group": found_n, "symbol": found_sym, "sites": plan.found_sites}, "cell": plan.cell_kind,
            "subgroup_note": plan.note, "key": _row_key(row), "variants": _orientations(plan, row, setting),
            "rows": _list_rows(plan), "variant": variant,
            "repeat": None if plan.repeat is None else [list(r) for r in plan.repeat]}
    if changed is not None:
        info["cell_change"] = _change_info(changed.change, n0, n)
    return Built(structure=structure, summary=text, modifications=tuple(mods), info=info)
