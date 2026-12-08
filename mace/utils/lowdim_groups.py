"""Point groups of molecules and rod groups of chains, as CRYSTAL numbers them (new in MACE 1.2.0).

CRYSTAL's MOLECULE and POLYMER geometry records carry a group number (the manual's Appendix A.4: 47 point
groups; A.3: 99 rod groups) and only the symmetry-unique atoms. This module holds

* the operations of every numbered group in CRYSTAL's own Cartesian frame (``point_group_operations``,
  ``rod_group_operations``), built from the Hall entry of the space group the manual names and used only
  for the numbers a CRYSTAL run has proved (``POINT_GROUP_PROVED``, ``ROD_GROUP_PROVED``);
* the finder (``find``): the exact symmetry operations of a molecule or of a chain, the CRYSTAL group they
  are, the rigid move onto CRYSTAL's axes and the symmetry-unique atoms;
* ``expand`` (the unique atoms back to every atom) and ``proof`` (the unique atoms expanded give the
  structure), which a deck writer runs before it writes a group above 1 and a deck reader uses to read one;
* the operations of CRYSTAL's 80 layer groups (``layer_group_operations``, ``expand_layer``), which a SLAB
  deck reader uses for the numbers a CRYSTAL output has proved (``LAYER_GROUP_PROVED``).

numpy only at import; spglib (its Hall table) is imported inside the table builder.
"""
from __future__ import annotations

import contextvars
import math
from contextlib import contextmanager
from fractions import Fraction
from functools import lru_cache
from typing import Any, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np

# The GUI Explorer's details show a file's space group only; while it reads them the rod and point group search
# is skipped (it was half of a cold listing, U-434) and find() answers ValueError, as for a structure it cannot read.
# Per thread and task (a context variable): every other caller searches as before.
_SKIPPED = contextvars.ContextVar("lowdim_groups_skipped", default=False)


@contextmanager
def search_skipped():
    """Within the block, find() raises ValueError instead of searching."""
    token = _SKIPPED.set(True)
    try:
        yield
    finally:
        _SKIPPED.reset(token)

# What a converter does with the group it finds when the user names none, by the deck's kind: "NONE" writes
# group 1 (every atom), "AUTO" writes the group found. One constant, read by the routes that offer the
# option (`low_dim_symmetry`).
LOW_DIM_SYMMETRY_DEFAULT = {"MOLECULE": "AUTO", "POLYMER": "NONE"}

DEFAULT_TOLERANCE = 1e-5        # Å; the converter's own symmetry tolerance
NEAREST_TOLERANCE = 1e-3        # Å; where "the nearest group" is looked for when none is exact
MERGE_TOLERANCE = 7.5e-5        # Å; images of one record closer than this are one atom (see ``expand``)
_MAX_ORDER = 12                 # the highest order of a rotation the finder snaps to

# --------------------------------------------------------------------------------------------------------
# The tables. Each row: the symbol, the Schoenflies symbol, the Hall number (spglib's table) of the space
# group setting CRYSTAL names for the group ("CORRESPONDING SPACE GROUP" in its output; the manual's fourth
# column of A.3). The operations of that Hall entry are taken as Cartesian matrices (a hexagonal cell with
# b on y, as CRYSTAL sets it) and, for a rod group, turned by 90 degrees about y so the chain runs along x
# (x' = z, y' = y, z' = -x). Point groups 46 and 47 have no space group: their generators are CRYSTAL's.
# --------------------------------------------------------------------------------------------------------
# number: (Hermann-Mauguin symbol, Schoenflies symbol, axis variant, Hall number)
_POINT_ROWS = {
    1: ("1", "C_1", "", 1), 2: ("-1", "C_i", "", 2),
    3: ("2", "C_2", "x", 5), 4: ("2", "C_2", "y", 3), 5: ("2", "C_2", "z", 4),
    6: ("m", "C_s", "x", 20), 7: ("m", "C_s", "y", 18), 8: ("m", "C_s", "z", 19),
    9: ("2/m", "C_2h", "x", 59), 10: ("2/m", "C_2h", "y", 57), 11: ("2/m", "C_2h", "z", 58),
    12: ("222", "D_2", "", 108),
    13: ("2mm", "C_2v", "x", 126), 14: ("m2m", "C_2v", "y", 127), 15: ("mm2", "C_2v", "z", 125),
    16: ("mmm", "D_2h", "", 227),
    17: ("4", "C_4", "", 349), 18: ("-4", "S_4", "", 355), 19: ("4/m", "C_4h", "", 357),
    20: ("422", "D_4", "", 366), 21: ("4mm", "C_4v", "", 376), 22: ("-42m", "D_2d", "", 388),
    23: ("-4m2", "D_2d", "", 392), 24: ("4/mmm", "D_4h", "", 400),
    25: ("3", "C_3", "", 430), 26: ("-3", "C_3i", "", 435), 27: ("321", "D_3", "", 439),
    28: ("312", "D_3", "", 438), 29: ("3m1", "C_3v", "", 446), 30: ("31m", "C_3v", "", 447),
    31: ("-3m1", "D_3d", "", 456), 32: ("-31m", "D_3d", "", 454),
    33: ("6", "C_6", "", 462), 34: ("-6", "C_3h", "", 468), 35: ("6/m", "C_6h", "", 469),
    36: ("622", "D_6", "", 471), 37: ("6mm", "C_6v", "", 477), 38: ("-6m2", "D_3h", "", 481),
    39: ("-62m", "D_3h", "", 483), 40: ("6/mmm", "D_6h", "", 485),
    41: ("23", "T", "", 489), 42: ("m-3", "T_h", "", 494), 43: ("432", "O", "", 503),
    44: ("-43m", "T_d", "", 511), 45: ("m-3m", "O_h", "", 517),
    46: ("235", "I", "", None), 47: ("m-3-5", "I_h", "", None),
}

# number: ("polymer" symbol along x as CRYSTAL prints it, Schoenflies symbol, Hall number)
_ROD_ROWS = {
    1: ("P 1", "C_1", 1), 2: ("P -1", "C_i", 2), 3: ("P 2 1 1", "C_2", 4), 4: ("P 21 1 1", "C_2", 7),
    5: ("P 1 2 1", "C_2", 3), 6: ("P 1 1 2", "C_2", 5), 7: ("P m 1 1", "C_s", 19), 8: ("P 1 m 1", "C_s", 18),
    9: ("P 1 a 1", "C_s", 21), 10: ("P 1 1 m", "C_s", 20), 11: ("P 1 1 a", "C_s", 29),
    12: ("P 2/m 1 1", "C_2h", 58), 13: ("P 21/m 1 1", "C_2h", 61), 14: ("P 1 2/m 1", "C_2h", 57),
    15: ("P 1 2/a 1", "C_2h", 72), 16: ("P 1 1 2/m", "C_2h", 59), 17: ("P 1 1 2/a", "C_2h", 80),
    18: ("P 2 2 2", "D_2", 108), 19: ("P 21 2 2", "D_2", 109), 20: ("P 2 m m", "C_2v", 125),
    21: ("P 21 a m", "C_2v", 128), 22: ("P 21 m a", "C_2v", 129), 23: ("P 2 a a", "C_2v", 134),
    24: ("P m 2 m", "C_2v", 127), 25: ("P m 2 a", "C_2v", 141), 26: ("P m m 2", "C_2v", 126),
    27: ("P m a 2", "C_2v", 140), 28: ("P 2/m 2/m 2/m", "D_2h", 227), 29: ("P 2/m 2/a 2/a", "D_2h", 230),
    30: ("P 21/m 2/m 2/a", "D_2h", 242), 31: ("P 21/m 2/a 2/m", "D_2h", 243),
    32: ("P 4", "C_4", 349), 33: ("P 41", "C_4", 350), 34: ("P 42", "C_4", 351), 35: ("P 43", "C_4", 352),
    36: ("P -4", "S_4", 355), 37: ("P 4/m", "C_4h", 357), 38: ("P 42/m", "C_4h", 358),
    39: ("P 4 2 2", "D_4", 366), 40: ("P 41 2 2", "D_4", 368), 41: ("P 42 2 2", "D_4", 370),
    42: ("P 43 2 2", "D_4", 372), 43: ("P 4 m m", "C_4v", 376), 44: ("P 42 a m", "C_4v", 378),
    45: ("P 4 a a", "C_4v", 380), 46: ("P 42 m a", "C_4v", 382), 47: ("P -4 2 m", "D_2d", 388),
    48: ("P -4 2 a", "D_2d", 389), 49: ("P -4 m 2", "D_2d", 392), 50: ("P -4 a 2", "D_2d", 393),
    51: ("P 4/m 2/m 2/m", "D_4h", 400), 52: ("P 4/m 2/a 2/a", "D_4h", 401),
    53: ("P 42/m 2/m 2/a", "D_4h", 412), 54: ("P 42/m 2/a 2/m", "D_4h", 413),
    55: ("P 3", "C_3", 430), 56: ("P 31", "C_3", 431), 57: ("P 32", "C_3", 432), 58: ("P -3", "C_3i", 435),
    59: ("P 3 1 2", "D_3", 438), 60: ("P 31 1 2", "D_3", 440), 61: ("P 32 1 2", "D_3", 442),
    62: ("P 3 2 1", "D_3", 439), 63: ("P 31 2 1", "D_3", 441), 64: ("P 32 2 1", "D_3", 443),
    65: ("P 3 m 1", "C_3v", 446), 66: ("P 3 a 1", "C_3v", 448), 67: ("P 3 1 m", "C_3v", 447),
    68: ("P 3 1 a", "C_3v", 449), 69: ("P -3 1 m", "D_3d", 454), 70: ("P -3 1 a", "D_3d", 455),
    71: ("P -3 m 1", "D_3d", 456), 72: ("P -3 a 1", "D_3d", 457),
    73: ("P 6", "C_6", 462), 74: ("P 61", "C_6", 463), 75: ("P 65", "C_6", 464), 76: ("P 62", "C_6", 465),
    77: ("P 64", "C_6", 466), 78: ("P 63", "C_6", 467), 79: ("P -6", "C_3h", 468), 80: ("P 6/m", "C_6h", 469),
    81: ("P 63/m", "C_6h", 470), 82: ("P 6 2 2", "D_6", 471), 83: ("P 61 2 2", "D_6", 472),
    84: ("P 65 2 2", "D_6", 473), 85: ("P 62 2 2", "D_6", 474), 86: ("P 64 2 2", "D_6", 475),
    87: ("P 63 2 2", "D_6", 476), 88: ("P 6 m m", "C_6v", 477), 89: ("P 6 a a", "C_6v", 478),
    90: ("P 63 a m", "C_6v", 479), 91: ("P 63 m a", "C_6v", 480), 92: ("P -6 m 2", "D_3h", 481),
    93: ("P -6 a 2", "D_3h", 482), 94: ("P -6 2 m", "D_3h", 483), 95: ("P -6 2 a", "D_3h", 484),
    96: ("P 6/m 2/m 2/m", "D_6h", 485), 97: ("P 6/m 2/a 2/a", "D_6h", 486),
    98: ("P 63/m 2/a 2/m", "D_6h", 487), 99: ("P 63/m 2/m 2/a", "D_6h", 488),
}

# The groups whose operations, built as above, are the ones CRYSTAL applied in a geometry-test run of a
# deck with three species at general positions (every image of every atom compared at 1e-5 Å, and ``find``
# on CRYSTAL's printed atoms returning the same number with no move). A group outside these sets is not
# written and not read: MACE falls back to group 1 or refuses, with the reason.
# Source: tests/data/lowdim_groups/crystal/ (runs rp_01 … rp_47 and rr_01 … rr_99, proved.json).
PROVED_WITH = "CRYSTAL23 public 1.0.1 (October 2022)"
POINT_GROUP_PROVED = frozenset(range(1, 48))
ROD_GROUP_PROVED = frozenset(range(1, 100))

# The icosahedral groups are in CRYSTAL's table without an orientation in its manual; a converter uses them
# only when the user names them.
POINT_GROUPS_ONLY_WHEN_NAMED = frozenset({46, 47})

_S3 = math.sqrt(3.0) / 2.0
_HEXAGONAL = np.array([[_S3, -0.5, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])    # rows a, b, c
_TURN = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])         # the chain axis z -> x


def _rotation(axis: Sequence[float], angle: float) -> np.ndarray:
    """The rotation by ``angle`` (radians) about ``axis`` (Rodrigues)."""
    u = np.asarray(axis, float)
    u = u / np.linalg.norm(u)
    k = np.array([[0.0, -u[2], u[1]], [u[2], 0.0, -u[0]], [-u[1], u[0], 0.0]])
    return np.eye(3) + math.sin(angle) * k + (1.0 - math.cos(angle)) * (k @ k)


def _closure(generators: Sequence[np.ndarray], limit: int = 200) -> List[np.ndarray]:
    ops = [np.eye(3)]
    grew = True
    while grew:
        grew = False
        for a in list(ops):
            for g in generators:
                c = a @ g
                if not any(np.abs(c - o).max() < 1e-9 for o in ops):
                    ops.append(c)
                    grew = True
                    if len(ops) > limit:
                        raise ValueError("generators do not close")
    return ops


@lru_cache(maxsize=None)
def _hall_cartesian(hall: int) -> Tuple[Tuple[np.ndarray, np.ndarray], ...]:
    """The operations of a Hall entry as Cartesian matrices and fractional translations (a, b, c)."""
    import spglib
    data = spglib.get_symmetry_from_database(hall)
    lat = _HEXAGONAL if 430 <= hall <= 488 else np.eye(3)
    to_cart, back = lat.T, np.linalg.inv(lat.T)
    out = []
    for rot, tr in zip(np.asarray(data["rotations"], float), np.asarray(data["translations"], float)):
        m = to_cart @ rot @ back
        m[np.abs(m) < 1e-12] = 0.0
        out.append((m, np.mod(tr, 1.0)))
    return tuple(out)


@lru_cache(maxsize=None)
def _point_ops(number: int) -> np.ndarray:
    hall = _POINT_ROWS[number][3]
    if hall is None:
        # CRYSTAL's icosahedral frame: one fivefold axis on z, a second in the xz plane at (2, 0, -1) / sqrt 5,
        # a twofold axis on y
        gens = [_rotation((0, 0, 1), 2 * math.pi / 5), _rotation((2, 0, -1), 2 * math.pi / 5)]
        if number == 47:
            gens.append(-np.eye(3))
        ops = np.array(_closure(gens))
    else:
        ops = np.array([m for m, _t in _hall_cartesian(hall)])
    ops.setflags(write=False)
    return ops


@lru_cache(maxsize=None)
def _rod_ops(number: int) -> Tuple[np.ndarray, np.ndarray]:
    mats, shifts = [], []
    for m, tr in _hall_cartesian(_ROD_ROWS[number][2]):
        if abs(tr[0]) > 1e-9 or abs(tr[1]) > 1e-9:
            raise ValueError(f"rod group {number}: its Hall entry has a translation across the chain")
        r = _TURN @ m @ _TURN.T
        r[np.abs(r) < 1e-12] = 0.0
        mats.append(r)
        shifts.append(float(tr[2] % 1.0))
    mats, shifts = np.array(mats), np.array(shifts)
    mats.setflags(write=False)
    shifts.setflags(write=False)
    return mats, shifts


def point_group_operations(number: int) -> np.ndarray:
    """The operations of CRYSTAL's point group ``number`` (1-47): an (order, 3, 3) array of orthogonal
    matrices about the origin, in CRYSTAL's Cartesian frame (x' = R x)."""
    if number not in _POINT_ROWS:
        raise ValueError(f"point group {number}: CRYSTAL numbers point groups 1 to 47")
    return _point_ops(int(number))


def rod_group_operations(number: int) -> Tuple[np.ndarray, np.ndarray]:
    """The operations of CRYSTAL's rod group ``number`` (1-99): (order, 3, 3) matrices and the (order,)
    translations along the chain in fractions of the cell; the chain runs along x through y = z = 0
    (x' = R x + (t a, 0, 0))."""
    if number not in _ROD_ROWS:
        raise ValueError(f"rod group {number}: CRYSTAL numbers rod groups 1 to 99")
    return _rod_ops(int(number))


def group_symbols(kind: str, number: int) -> Tuple[str, str]:
    """(symbol, Schoenflies symbol) of a point group (the Hermann-Mauguin symbol) or of a rod group (the
    symbol along x as CRYSTAL prints it)."""
    if kind == "point":
        row = _POINT_ROWS[int(number)]
        return row[0], row[1]
    row = _ROD_ROWS[int(number)]
    return row[0], row[1]


def group_order(kind: str, number: int) -> int:
    return len(point_group_operations(number)) if kind == "point" else len(rod_group_operations(number)[0])


def is_proved(kind: str, number: int) -> bool:
    proved = {"point": POINT_GROUP_PROVED, "layer": LAYER_GROUP_PROVED}.get(kind, ROD_GROUP_PROVED)
    return int(number) in proved


# --------------------------------------------------------------------------------------------------------
# Layer groups (SLAB decks): x and y fractional in the deck's a and b, z in Å along the layer's normal
# --------------------------------------------------------------------------------------------------------
# The operators CRYSTAL applies for layer group n are those of the Hall entry
# ``mace.utils.setting.LAYER_SETTING_PROVED[n]`` (CRYSTAL23 TESTGEOM runs of all 80 groups,
# tests/data/sym_settings/crystal_layer/). A SLAB deck in group n is read only when n is in
# ``LAYER_GROUP_PROVED``: the groups whose operations give the atoms CRYSTAL built in a TESTGEOM run (the
# recorded runs re3_<n> of every group, tests/test_uxr2_LG_layer_groups.py), the suite's 78 (hBN, P -6 m 2) and
# 80 (graphene, P 6/m m m) also by a deck whose output's first printed geometry is the reader's atoms
# (tests/test_uxr2_LG_proof.py). A SLAB deck in a group taken out of the set is refused as before.
LAYER_GROUP_PROVED = frozenset(range(1, 81))


@lru_cache(maxsize=None)
def _layer_ops(number: int) -> Tuple[np.ndarray, np.ndarray]:
    from mace.utils import setting
    mats, shifts = [], []
    for r, t in setting.operators(setting.LAYER_SETTING_PROVED[number]):
        r = np.asarray(r, float)
        t = np.asarray(t, float) % 1.0
        if abs(r[2, 0]) + abs(r[2, 1]) + abs(r[0, 2]) + abs(r[1, 2]) > 0 or abs(r[2, 2]) != 1.0 \
                or min(t[2], 1.0 - t[2]) > 1e-9:
            raise ValueError(f"layer group {number}: its Hall entry mixes z with the plane or translates along z")
        mats.append(r)
        shifts.append(t[:2])
    mats, shifts = np.array(mats), np.array(shifts)
    mats.setflags(write=False)
    shifts.setflags(write=False)
    return mats, shifts


def layer_group_operations(number: int) -> Tuple[np.ndarray, np.ndarray]:
    """The operations of CRYSTAL's layer group ``number`` (1-80): (order, 3, 3) matrices on (x, y, z) with x and
    y fractional in the deck's a and b and z in Å (z goes to +z or -z alone), and the (order, 2) translations in
    fractions of a and b (x' = R x + (t_a, t_b, 0)). A centered group's operations include the centering."""
    if not 1 <= int(number) <= 80:
        raise ValueError(f"layer group {number}: CRYSTAL numbers layer groups 1 to 80")
    return _layer_ops(int(number))


def _plane_rows(a: float, b: float, gamma: float) -> np.ndarray:
    """The rows a and b (Cartesian Å in the plane, a on x) of a layer's cell."""
    g = math.radians(float(gamma))
    return np.array([[float(a), 0.0], [float(b) * math.cos(g), float(b) * math.sin(g)]])


def expand_layer(number: int, species: Sequence[Any], coords, a: float, b: float, gamma: float,
                 merge: float = MERGE_TOLERANCE):
    """Every atom of a slab's cell from its deck records: (species list, (n, 3) array of x and y fractional in
    [0, 1) and z in Å). ``a``, ``b`` (Å) and ``gamma`` (degrees) are the deck's cell. Images of one record
    closer than ``merge`` (Å, across the cell's edges too) are one atom (an atom on a symmetry element). The
    order is the records' order, each followed by its images in the order of the group's operations."""
    coords = np.asarray(coords, float).reshape(-1, 3)
    mats, shifts = layer_group_operations(number)
    rows = _plane_rows(a, b, gamma)
    cells = [(i, j) for i in (-1, 0, 1) for j in (-1, 0, 1)]
    out_s: List[Any] = []
    out_p: List[np.ndarray] = []
    for s, p in zip(species, coords):
        kept: List[np.ndarray] = []
        for m, t in zip(mats, shifts):
            img = m @ p
            img[:2] = np.mod(img[:2] + t, 1.0)
            img[:2][img[:2] > 1.0 - 1e-12] = 0.0
            for q in kept:
                d = img - q
                d[:2] -= np.round(d[:2])
                near = min(math.hypot(float(np.linalg.norm((d[:2] + c) @ rows)), float(d[2])) for c in cells)
                if near <= merge:
                    break
            else:
                kept.append(img)
        out_s.extend([s] * len(kept))
        out_p.extend(kept)
    return out_s, np.array(out_p).reshape(-1, 3)


# --------------------------------------------------------------------------------------------------------
# The result
# --------------------------------------------------------------------------------------------------------
class Found(NamedTuple):
    """What ``find`` returns.

    ``number`` is CRYSTAL's group number for the structure once moved by ``move`` and ``offset``
    (new = move @ old + offset; the identity and zeros when the structure already sits on CRYSTAL's axes),
    1 when the structure has no symmetry or its group has no row in CRYSTAL's table (``reason`` says which;
    ``schoenflies`` and ``order`` are then still the group MACE found). ``unique`` are the indices of the
    symmetry-unique atoms, the first of each orbit in the given order. ``proved`` says whether CRYSTAL's
    operations for ``number`` were checked against a CRYSTAL run. ``nearest`` is (Schoenflies or rod
    symbol, misfit in Å) of the group found at 1e-3 Å when none is found at the tolerance.
    """
    kind: str
    number: int
    symbol: str
    schoenflies: str
    order: int
    unique: Tuple[int, ...]
    move: np.ndarray
    offset: np.ndarray
    proved: bool
    nearest: Optional[Tuple[str, float]]
    reason: Optional[str]


# --------------------------------------------------------------------------------------------------------
# Shared pieces of the two finders
# --------------------------------------------------------------------------------------------------------
def _species_index(species: Sequence[Any]) -> np.ndarray:
    """One integer per atom; atoms are the same species only when their entries compare equal (a
    conventional atomic number, or a (number, label) pair: another basis, a ghost or an isotope label is
    another species)."""
    seen: dict = {}
    return np.array([seen.setdefault(_key(s), len(seen)) for s in species], dtype=int)


def _key(s: Any) -> Any:
    if isinstance(s, (list, tuple, np.ndarray)):
        return tuple(_key(x) for x in s)
    if isinstance(s, (np.integer, np.floating)):
        return s.item()
    return s


def _match(images: np.ndarray, pos: np.ndarray, groups: List[np.ndarray], tol: float,
           period: Optional[float] = None) -> Optional[np.ndarray]:
    """For each image the atom of its species within ``tol`` (x modulo ``period`` for a chain); None unless
    this is a one-to-one map."""
    perm = np.empty(len(pos), dtype=int)
    for idx in groups:
        target = pos[idx]
        for start in range(0, len(idx), 256):
            block = idx[start:start + 256]
            d = images[block][:, None, :] - target[None, :, :]
            if period:
                d[:, :, 0] -= period * np.round(d[:, :, 0] / period)
            dist = np.sqrt((d * d).sum(axis=2))
            j = dist.argmin(axis=1)
            if (dist[np.arange(len(block)), j] > tol).any():
                return None
            perm[block] = idx[j]
    if len(np.unique(perm)) != len(perm):
        return None
    return perm


def _kabsch(p: np.ndarray, q: np.ndarray, det: float) -> np.ndarray:
    """The orthogonal matrix of determinant ``det`` (+1 or -1) that best maps the rows of p onto q."""
    u, _s, vt = np.linalg.svd(p.T @ q)
    v = vt.T
    d = np.ones(p.shape[1])
    d[-1] = det * (1.0 if np.linalg.det(v @ u.T) > 0 else -1.0)
    return v @ np.diag(d) @ u.T


def _snap(r: np.ndarray) -> Optional[np.ndarray]:
    """``r`` with its rotation angle set to the nearest exact multiple of a turn of order <= 12 (the axis is
    kept); for an improper operation the angle of -r."""
    det = 1.0 if np.linalg.det(r) > 0 else -1.0
    p = det * r
    cos = min(1.0, max(-1.0, (np.trace(p) - 1.0) / 2.0))
    angle = math.acos(cos)
    frac = Fraction(angle / (2.0 * math.pi)).limit_denominator(_MAX_ORDER)
    if frac == 0:
        return det * np.eye(3)
    exact = 2.0 * math.pi * float(frac)
    if abs(exact - angle) > 1e-2:
        return None
    w = np.array([p[2, 1] - p[1, 2], p[0, 2] - p[2, 0], p[1, 0] - p[0, 1]])
    if np.linalg.norm(w) > 1e-6:
        axis = w / np.linalg.norm(w)
    else:                                   # a half turn: the axis is the eigenvector of +1
        vals, vecs = np.linalg.eigh((p + p.T) / 2.0)
        axis = vecs[:, int(np.argmax(vals))]
    return det * _rotation(axis, exact)


def _op_axis(r: np.ndarray) -> Optional[np.ndarray]:
    """The axis of a rotation, or of -r for an improper operation (a mirror's normal); None for the
    identity and the inversion."""
    det = 1.0 if np.linalg.det(r) > 0 else -1.0
    p = det * r
    if np.trace(p) > 3.0 - 1e-6:
        return None
    vals, vecs = np.linalg.eigh((p + p.T) / 2.0)
    return vecs[:, int(np.argmax(vals))]


def _op_kind(r: np.ndarray) -> Tuple[int, float]:
    return (1 if np.linalg.det(r) > 0 else -1, round(float(np.trace(r)), 3))


def _op_order(r: np.ndarray) -> int:
    det = 1 if np.linalg.det(r) > 0 else -1
    p = det * r
    cos = min(1.0, max(-1.0, (np.trace(p) - 1.0) / 2.0))
    q = Fraction(math.acos(cos) / (2.0 * math.pi)).limit_denominator(_MAX_ORDER).denominator
    return q if det > 0 else (q if q % 2 == 0 else 2 * q)


def _minimal_rotation(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The smallest rotation that takes the direction a onto the direction b."""
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    c = float(a @ b)
    if c > 1.0 - 1e-14:
        return np.eye(3)
    if c < -1.0 + 1e-14:
        other = np.eye(3)[int(np.argmin(np.abs(a)))]
        return _rotation(np.cross(a, other), math.pi)
    return _rotation(np.cross(a, b), math.acos(c))


def _frame(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """A right-handed orthonormal frame (columns) with its first axis on a and b in the plane of the
    first two."""
    e1 = a / np.linalg.norm(a)
    e2 = b - (b @ e1) * e1
    e2 = e2 / np.linalg.norm(e2)
    return np.column_stack([e1, e2, np.cross(e1, e2)])


def _in(op: np.ndarray, ops: Sequence[np.ndarray], tol: float = 1e-3) -> bool:
    return any(np.abs(op - o).max() < tol for o in ops)


def _prune_matrices(ops: List[np.ndarray]) -> List[np.ndarray]:
    """``_prune_to_group`` for plain matrices, in one array operation per pass."""
    arr = np.array(ops)
    while True:
        prod = np.einsum("aij,bjk->abik", arr, arr)
        found = (np.abs(prod[:, :, None] - arr[None, None]).max(axis=(3, 4)) < 1e-3).any(axis=2)
        keep = found.all(axis=1) & found.all(axis=0)
        if keep.all():
            return list(arr)
        arr = arr[keep]


def _prune_to_group(ops: List[Any], product, same) -> List[Any]:
    """Drop operations until the set is closed under ``product`` (a finite closed set holding the identity
    is a group)."""
    ops = list(ops)
    while True:
        keep = [a for a in ops if all(any(same(product(a, b), c) for c in ops) and
                                      any(same(product(b, a), c) for c in ops) for b in ops)]
        if len(keep) == len(ops):
            return ops
        ops = keep


# --------------------------------------------------------------------------------------------------------
# Molecules
# --------------------------------------------------------------------------------------------------------
def _molecule_operations(pos: np.ndarray, keys: np.ndarray, tol: float):
    """(center, operations about it, largest misfit in Å, linear?) of a molecule.

    The center is the centroid. A and B are the atom farthest from it and the atom farthest from the line
    through the center and A; an operation is fixed by where it sends that pair and by its handedness. Each
    candidate is matched on every atom at a tolerance scaled by the lever arm, refitted over all atoms
    (Kabsch), snapped to the exact angle of its order and kept only if it then maps every atom onto its
    match within ``tol``."""
    center = pos.mean(axis=0)
    r = pos - center
    dist = np.linalg.norm(r, axis=1)
    groups = [np.flatnonzero(keys == k) for k in np.unique(keys)]
    ia = int(np.argmax(dist))
    if dist[ia] <= tol:
        return center, [np.eye(3)], 0.0, False
    lever = np.linalg.norm(np.cross(r, r[ia] / dist[ia]), axis=1)
    ib = int(np.argmax(lever))
    if lever[ib] <= max(tol, 1e-8):
        return center, [np.eye(3)], 0.0, True
    first = min(0.1, 4.0 * tol * (1.0 + dist[ia] / lever[ib]))
    class_a = [j for j in groups[_group_of(groups, ia)] if abs(dist[j] - dist[ia]) <= first]
    class_b = [j for j in groups[_group_of(groups, ib)] if abs(dist[j] - dist[ib]) <= first]
    gap = float(np.linalg.norm(r[ia] - r[ib]))
    f0 = _frame(r[ia], r[ib])
    ops: List[np.ndarray] = []
    worst = 0.0
    for a2 in class_a:
        for b2 in class_b:
            if a2 == b2 or abs(np.linalg.norm(r[a2] - r[b2]) - gap) > 2.0 * first:
                continue
            f1 = _frame(r[a2], r[b2])
            for det in (1.0, -1.0):
                cand = f1 @ np.diag([1.0, 1.0, det]) @ f0.T
                if _in(cand, ops, 1e-2):
                    continue
                perm = _match(r @ cand.T, r, groups, first)
                if perm is None:
                    continue
                exact = _snap(_kabsch(r, r[perm], det))
                if exact is None:
                    continue
                miss = float(np.abs(np.linalg.norm(r @ exact.T - r[perm], axis=1)).max())
                if miss <= tol and not _in(exact, ops):
                    ops.append(exact)
                    worst = max(worst, miss)
    if not _in(np.eye(3), ops):
        ops.insert(0, np.eye(3))
    ops = _prune_matrices(ops)
    ops.sort(key=lambda o: not np.abs(o - np.eye(3)).max() < 1e-9)
    return center, ops, worst, False


def _group_of(groups: List[np.ndarray], atom: int) -> int:
    for i, idx in enumerate(groups):
        if atom in idx:
            return i
    raise ValueError(atom)


def schoenflies(ops: Sequence[np.ndarray]) -> str:
    """The Schoenflies symbol of a finite point group given as matrices (any orientation)."""
    n_ops = len(ops)
    proper = [o for o in ops if np.linalg.det(o) > 0]
    improper = [o for o in ops if np.linalg.det(o) < 0]
    has_i = _in(-np.eye(3), ops)
    orders = [(_op_order(o), o) for o in proper]
    n = max(k for k, _o in orders)
    if n == 1:
        return "C_1" if n_ops == 1 else ("C_i" if has_i else "C_s")
    axes: List[np.ndarray] = []
    for k, o in orders:
        if k == n:
            ax = _op_axis(o)
            if not any(abs(abs(ax @ b) - 1.0) < 1e-4 for b in axes):
                axes.append(ax)
    if n >= 3 and len(axes) > 1:
        if len(proper) == 60:
            return "I_h" if improper else "I"
        if len(proper) == 24:
            return "O_h" if improper else "O"
        return "T_h" if has_i else ("T_d" if improper else "T")
    twofold = []
    for k, o in orders:
        if k == 2:
            ax = _op_axis(o)
            if not any(abs(abs(ax @ b) - 1.0) < 1e-4 for b in twofold):
                twofold.append(ax)
    mirrors = [_op_axis(o) for o in improper if abs(np.trace(o) - 1.0) < 1e-4]
    if n == 2 and len(twofold) == 3:
        if has_i:
            return "D_2h"
        return "D_2d" if mirrors else "D_2"
    z = axes[0]
    perpendicular = [a for a in twofold if abs(a @ z) < 1e-4]
    sigma_h = any(abs(abs(m @ z) - 1.0) < 1e-4 for m in mirrors)
    if perpendicular:
        return f"D_{n}h" if sigma_h else (f"D_{n}d" if mirrors else f"D_{n}")
    if sigma_h:
        return f"C_{n}h"
    if mirrors:
        return f"C_{n}v"
    if improper:
        return "C_3i" if n == 3 else f"S_{2 * n}"
    return f"C_{n}"


_POINT_PREFERENCE = sorted(_POINT_ROWS, key=lambda k: (_POINT_ROWS[k][2] in ("x", "y"), k))


def _signature(ops: Sequence[np.ndarray]) -> Tuple:
    return tuple(sorted(_op_kind(o) for o in ops))


@lru_cache(maxsize=None)
def _point_signature(number: int) -> Tuple:
    return _signature(point_group_operations(number))


def _conjugations(ops: Sequence[np.ndarray], entry: np.ndarray) -> List[np.ndarray]:
    """Every rotation Q, found from one or two characteristic axes, with Q G Q^T = the entry's operations."""
    with_axis = [(o, _op_axis(o)) for o in ops]
    with_axis = [(o, a) for o, a in with_axis if a is not None]
    if not with_axis:
        return [np.eye(3)]
    rank = lambda oa: (-_op_order(oa[0]), np.linalg.det(oa[0]) < 0)
    g1, n1 = min(with_axis, key=rank)
    others = [(o, a) for o, a in with_axis if abs(abs(a @ n1) - 1.0) > 1e-4]
    e_axes = [(e, _op_axis(e)) for e in entry]
    e_axes = [(e, a) for e, a in e_axes if a is not None]
    cands: List[np.ndarray] = []
    if not others:
        for e, m1 in e_axes:
            if _op_kind(e) == _op_kind(g1):
                for s in (1.0, -1.0):
                    cands.append(_minimal_rotation(n1, s * m1))
    else:
        g2, n2 = min(others, key=lambda oa: (rank(oa), abs(oa[1] @ n1)))
        cos = float(n1 @ n2)
        f0 = _frame(n1, n2)
        for e1, m1 in e_axes:
            if _op_kind(e1) != _op_kind(g1):
                continue
            for e2, m2 in e_axes:
                if _op_kind(e2) != _op_kind(g2):
                    continue
                for s1 in (1.0, -1.0):
                    for s2 in (1.0, -1.0):
                        if abs(s1 * s2 * float(m1 @ m2) - cos) > 1e-4:
                            continue
                        cands.append(_frame(s1 * m1, s2 * m2) @ f0.T)
    good: List[np.ndarray] = []
    for q in cands:
        if _in(q, good, 1e-6):
            continue
        if all(_in(q @ o @ q.T, entry) for o in ops):
            good.append(q)
    return good


def _pick_rotation(cands: List[np.ndarray]) -> np.ndarray:
    """The smallest turn of the candidates (ties: the first by its rounded matrix), so a structure already
    on CRYSTAL's axes is not turned."""
    return min(cands, key=lambda q: (-round(float(np.trace(q)), 6), tuple(np.round(q, 6).ravel().tolist())))


def _orbits(moved: np.ndarray, keys: np.ndarray, images, tol: float, period: Optional[float] = None):
    """(unique atom indices, the orbit index of every atom) under the images ``images(point) -> points``."""
    n = len(moved)
    orbit = -np.ones(n, dtype=int)
    unique: List[int] = []
    for i in range(n):
        if orbit[i] >= 0:
            continue
        orbit[i] = len(unique)
        same = np.flatnonzero((keys == keys[i]) & (orbit < 0))
        if len(same):
            for img in images(moved[i]):
                d = moved[same] - img
                if period:
                    d[:, 0] -= period * np.round(d[:, 0] / period)
                hit = same[np.linalg.norm(d, axis=1) <= tol]
                orbit[hit] = len(unique)
        unique.append(i)
    return tuple(unique), orbit


def _point_found(pos, keys, tol, center, ops, linear, nearest=None) -> Found:
    n_atoms = len(pos)
    eye, zero = np.eye(3), np.zeros(3)
    everyone = tuple(range(n_atoms))
    if n_atoms == 1:
        return Found("point", 1, "1", "C_1", 1, everyone, eye, zero, True, None,
                     "a single atom is always written without symmetry")
    groups = [np.flatnonzero(keys == k) for k in np.unique(keys)]
    if linear:
        axis = pos[int(np.argmax(np.linalg.norm(pos - center, axis=1)))] - center
        centered = _match(-(pos - center), pos - center, groups, tol) is not None
        number, name = (16, "D_∞h") if centered else (15, "C_∞v")
        entry = point_group_operations(number)
        if all(_match(pos @ e.T, pos, groups, tol) is not None for e in entry):
            move, offset = eye, zero
        else:
            move = _pick_rotation([_minimal_rotation(axis, np.array([0.0, 0.0, s])) for s in (1.0, -1.0)])
            offset = -move @ center
        moved = pos @ move.T + offset
        unique, _ = _orbits(moved, keys, lambda p: entry @ p, 2.0 * tol)
        sym = _POINT_ROWS[number][0]
        return Found("point", number, sym, name, len(entry), unique, move, offset, is_proved("point", number),
                     None, None)
    order = len(ops)
    name = schoenflies(ops)
    if order == 1:
        reason = f"no symmetry at {tol:g} Å"
        if nearest:
            reason += f"; {nearest[0]} within {nearest[1]:.4f} Å: raise `symmetry_tolerance` to use it"
        return Found("point", 1, "1", "C_1", 1, everyone, eye, zero, True, nearest, reason)
    sig = _signature(ops)
    fits = [k for k in _POINT_PREFERENCE if group_order("point", k) == order and _point_signature(k) == sig]
    # 1. the structure as it stands: an entry whose operations, about the origin, are its symmetry
    for k in sorted(fits, key=lambda k: (not is_proved("point", k), k)):
        entry = point_group_operations(k)
        if all(_match(pos @ e.T, pos, groups, tol) is not None for e in entry):
            unique, _ = _orbits(pos, keys, lambda p, entry=entry: entry @ p, 2.0 * tol)
            return Found("point", k, _POINT_ROWS[k][0], name, order, unique, eye, zero, is_proved("point", k),
                         None, None)
    # 2. moved onto CRYSTAL's axes: the z variant and the lower number first, proved entries first
    for k in sorted(fits, key=lambda k: (not is_proved("point", k), _POINT_PREFERENCE.index(k))):
        entry = point_group_operations(k)
        cands = _conjugations(ops, entry)
        if not cands:
            continue
        if name in ("D_2", "D_2h"):
            cands = _d2_rule(cands, pos - center, tol) or cands
        move = _pick_rotation(cands)
        offset = -move @ center
        moved = pos @ move.T + offset
        unique, _ = _orbits(moved, keys, lambda p, entry=entry: entry @ p, 2.0 * tol)
        return Found("point", k, _POINT_ROWS[k][0], name, order, unique, move, offset, is_proved("point", k),
                     None, None)
    return Found("point", 1, "1", name, order, everyone, eye, zero, True, None,
                 f"{name} has no row in CRYSTAL's table of point groups (an axis of order 5 or above 6)")


def _d2_rule(cands: List[np.ndarray], r: np.ndarray, tol: float) -> List[np.ndarray]:
    """D_2 and D_2h have three twofold axes and any may be z: the one through the first atom that lies on
    an axis, for a reproducible deck."""
    for p in r:
        if np.linalg.norm(p) <= tol:
            continue
        on_axis = [q for q in cands if int((np.abs(q @ p) > tol).sum()) == 1]
        if on_axis:
            return [q for q in on_axis if abs((q @ p)[2]) > tol]
    return []


# --------------------------------------------------------------------------------------------------------
# Chains (periodic along x)
# --------------------------------------------------------------------------------------------------------
def _rot2(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s], [s, c]])


def _rod_matrix(sign: float, a2: np.ndarray) -> np.ndarray:
    m = np.zeros((3, 3))
    m[0, 0] = sign
    m[1:, 1:] = a2
    return m


def _wrap(t: float) -> float:
    return t - math.floor(t + 0.5)


def _rod_same(a, b, tol: float = 1e-3) -> bool:
    return np.abs(a[0] - b[0]).max() < tol and abs(_wrap(a[1] - b[1])) < tol


def _rod_product(a, b):
    return (a[0] @ b[0], (a[1] + a[0][0, 0] * b[1]) % 1.0)


def _chain_operations(pos: np.ndarray, keys: np.ndarray, period: float, tol: float):
    """(axis point (0, y, z), operations (matrix, translation in fractions of the cell) about that axis,
    largest misfit in Å) of a chain along x. The axis is the centroid line; candidates come from the images
    of the atom farthest from it (a turn or a mirror in the plane across the chain, x kept or reversed, and
    the translation that follows); each is matched on every atom modulo the cell, refitted over all atoms,
    snapped and kept only if it then maps every atom onto its match within ``tol``."""
    axis = np.array([0.0, pos[:, 1].mean(), pos[:, 2].mean()])
    r = pos - axis
    rho = np.linalg.norm(r[:, 1:], axis=1)
    groups = [np.flatnonzero(keys == k) for k in np.unique(keys)]
    ia = int(np.argmax(rho))
    first = min(0.1, 8.0 * tol)
    cands = []
    if rho[ia] <= tol:           # every atom on the axis: only the four operations that keep y and z axes
        for a2 in (np.eye(2), np.diag([1.0, -1.0]), np.diag([-1.0, 1.0]), -np.eye(2)):
            for j in groups[_group_of(groups, 0)]:
                for sign in (1.0, -1.0):
                    cands.append((sign, a2, (r[j, 0] - sign * r[0, 0]) / period))
    else:
        phi0 = math.atan2(r[ia, 2], r[ia, 1])
        for j in groups[_group_of(groups, ia)]:
            if abs(rho[j] - rho[ia]) > first:
                continue
            phi = math.atan2(r[j, 2], r[j, 1])
            for a2 in (_rot2(phi - phi0), _rot2(phi) @ np.diag([1.0, -1.0]) @ _rot2(-phi0)):
                for sign in (1.0, -1.0):
                    cands.append((sign, a2, (r[j, 0] - sign * r[ia, 0]) / period))
    ops: List[Tuple[np.ndarray, float]] = []
    worst = 0.0
    for sign, a2, t in cands:
        t = t % 1.0
        m = _rod_matrix(sign, a2)
        if any(_rod_same((m, t), o, 1e-2) for o in ops):
            continue
        img = r @ m.T
        img[:, 0] += t * period
        perm = _match(img, r, groups, first, period)
        if perm is None:
            continue
        det2 = 1.0 if np.linalg.det(a2) > 0 else -1.0
        if rho[ia] > tol:
            a2 = _kabsch(r[:, 1:], r[perm][:, 1:], det2)
            if det2 > 0:
                angle = math.atan2(a2[1, 0], a2[0, 0])
                frac = Fraction(angle / (2.0 * math.pi)).limit_denominator(_MAX_ORDER)
                a2 = _rot2(2.0 * math.pi * float(frac))
        resid = (r[perm][:, 0] - sign * r[:, 0]) / period - t
        t = t + float(np.mean(resid - np.round(resid)))
        if sign > 0:             # a screw or glide translation is a fraction of the cell
            t = float(Fraction(t).limit_denominator(_MAX_ORDER))
        t = t % 1.0
        m = _rod_matrix(sign, a2)
        img = r @ m.T
        img[:, 0] += t * period
        d = img - r[perm]
        d[:, 0] -= period * np.round(d[:, 0] / period)
        miss = float(np.linalg.norm(d, axis=1).max())
        if miss <= tol and not any(_rod_same((m, t), o) for o in ops):
            ops.append((m, t))
            worst = max(worst, miss)
    ident = (np.eye(3), 0.0)
    if not any(_rod_same(ident, o) for o in ops):
        ops.insert(0, ident)
    ops = _prune_to_group(ops, _rod_product, _rod_same)
    ops.sort(key=lambda o: not _rod_same(o, ident, 1e-9))
    return axis, ops, worst


def _rod_images(mats: np.ndarray, shifts: np.ndarray, period: float):
    def images(p):
        out = mats @ p
        out[:, 0] += shifts * period
        return out
    return images


def _rod_symmetric(pos, groups, mats, shifts, period, tol) -> bool:
    for m, t in zip(mats, shifts):
        img = pos @ m.T
        img[:, 0] += t * period
        if _match(img, pos, groups, tol, period) is None:
            return False
    return True


def _mirror_angle(a2: np.ndarray) -> float:
    """The direction (0 to pi) of the line a 2 x 2 reflection keeps."""
    return (0.5 * math.atan2(a2[1, 0], a2[0, 0])) % math.pi


def _rod_conjugation(ops, mats, shifts, period):
    """(turn about x, flip, shift along x in Å) that carries the chain's operations onto a table entry's,
    the smallest turn and shift that do; None when none does."""
    entry = list(zip(mats, shifts))
    best = None
    for flip in (False, True):
        f = np.diag([-1.0, -1.0, 1.0]) if flip else np.eye(3)
        g_ops = [(f @ m @ f.T, (-t if flip else t) % 1.0) for m, t in ops]
        mirrors = [(m, t) for m, t in g_ops if np.linalg.det(m[1:, 1:]) < 0]
        angles = {0.0}
        if mirrors:
            m0 = mirrors[0][0]
            beta = _mirror_angle(m0[1:, 1:])
            angles = set()
            for e, _t in entry:
                if np.linalg.det(e[1:, 1:]) < 0 and e[0, 0] == m0[0, 0]:
                    alpha = (_mirror_angle(e[1:, 1:]) - beta) % math.pi
                    angles.add(round(alpha if alpha <= math.pi / 2 + 1e-9 else alpha - math.pi, 12))
        for alpha in sorted(angles, key=abs):
            u = _rod_matrix(1.0, _rot2(alpha))
            turned = [(u @ m @ u.T, t) for m, t in g_ops]
            reversing = [(m, t) for m, t in turned if m[0, 0] < 0]
            shifts_try = {0.0}
            if reversing:
                m0, t0 = reversing[0]
                shifts_try = set()
                for e, te in entry:
                    if np.abs(e - m0).max() < 1e-3:
                        half = _wrap((te - t0) / 2.0)
                        for d in (half, half + 0.5):
                            shifts_try.add(round(_wrap(d), 12))
            for d in sorted(shifts_try, key=abs):
                moved = [(m, (t + (1.0 - m[0, 0]) * d) % 1.0) for m, t in turned]
                if len(moved) == len(entry) and all(any(_rod_same(o, e) for e in entry) for o in moved):
                    cand = (flip, abs(alpha), abs(d), alpha, d)
                    if best is None or cand[:3] < best[:3]:
                        best = cand
        if best is not None:
            break
    if best is None:
        return None
    flip, _a, _d, alpha, d = best
    f = np.diag([-1.0, -1.0, 1.0]) if flip else np.eye(3)
    return _rod_matrix(1.0, _rot2(alpha)) @ f, d * period


def _rod_found(pos, keys, tol, period, pre, nearest=None) -> Found:
    """``pos`` in the frame with the chain along x (``pre`` took the given structure there)."""
    n_atoms = len(pos)
    eye, zero = np.eye(3), np.zeros(3)
    everyone = tuple(range(n_atoms))
    groups = [np.flatnonzero(keys == k) for k in np.unique(keys)]
    axis, ops, _worst = _chain_operations(pos, keys, period, tol)
    order = len(ops)
    kind_of = lambda ops_: tuple(sorted((int(round(m[0, 0])), _op_kind(m)) for m, _t in ops_))
    distinct: List[np.ndarray] = []
    for m, _t in ops:
        if not _in(m, distinct):
            distinct.append(m)
    name = schoenflies(distinct)

    def none(reason, nm=name, od=order):
        return Found("rod", 1, "P 1", nm, od, everyone, eye, zero, True, nearest, reason)
    if order == 1:
        reason = f"no symmetry at {tol:g} Å"
        if nearest:
            reason += f"; {nearest[0]} within {nearest[1]:.4f} Å: raise `symmetry_tolerance` to use it"
        return none(reason, "C_1", 1)
    shorter = [t for m, t in ops if np.abs(m - np.eye(3)).max() < 1e-3 and abs(_wrap(t)) > 1e-6]
    if shorter:
        return none(f"the cell holds {len(shorter) + 1} repeat units of the chain: no rod group is written "
                    "for a cell that is not the shortest one")
    sig = kind_of(ops)
    fits = [k for k in sorted(_ROD_ROWS) if group_order("rod", k) == order
            and kind_of(list(zip(*rod_group_operations(k)))) == sig]
    fits.sort(key=lambda k: (not is_proved("rod", k), k))
    if np.abs(pre - eye).max() < 1e-12:
        for k in fits:
            mats, shifts = rod_group_operations(k)
            if _rod_symmetric(pos, groups, mats, shifts, period, tol):
                unique, _ = _orbits(pos, keys, _rod_images(mats, shifts, period), 2.0 * tol, period)
                return Found("rod", k, _ROD_ROWS[k][0], _ROD_ROWS[k][1], order, unique, eye, zero,
                             is_proved("rod", k), None, None)
    for k in fits:
        mats, shifts = rod_group_operations(k)
        got = _rod_conjugation(ops, mats, shifts, period)
        if got is None:
            continue
        turn, shift = got
        move = turn @ pre
        offset = -turn @ axis + np.array([shift, 0.0, 0.0])
        moved = pos @ turn.T + offset
        unique, _ = _orbits(moved, keys, _rod_images(mats, shifts, period), 2.0 * tol, period)
        return Found("rod", k, _ROD_ROWS[k][0], _ROD_ROWS[k][1], order, unique, move, offset,
                     is_proved("rod", k), None, None)
    return none(f"the chain's {order} operations ({name}) are no row of CRYSTAL's table of rod groups "
                "(a helix or an axis of order 5 or above 6)")


# --------------------------------------------------------------------------------------------------------
# The one finder
# --------------------------------------------------------------------------------------------------------
def find(positions, species, pbc=(False, False, False), cell=None, tolerance: float = DEFAULT_TOLERANCE) -> Found:
    """The point group of a molecule (no periodic direction) or the rod group of a chain (one periodic
    direction), exact within ``tolerance`` (Å), as CRYSTAL numbers it.

    ``positions``: Cartesian Å, (n, 3). ``species``: one entry per atom, compared for equality (conventional
    atomic numbers, or (number, label) pairs). ``cell``: for a chain, the 3 x 3 cell (rows) whose periodic
    vector is the repeat, or the repeat length itself for a chain along x.
    """
    if _SKIPPED.get():
        raise ValueError("the group search is skipped while the file list is read")
    pos = np.asarray(positions, float).reshape(-1, 3)
    keys = _species_index(species)
    if len(keys) != len(pos) or not len(pos):
        raise ValueError("find needs one species per atom and at least one atom")
    periodic = [i for i, p in enumerate(pbc) if p]
    if not periodic:
        center, ops, _worst, linear = _molecule_operations(pos, keys, tolerance)
        nearest = None
        if len(ops) == 1 and not linear and len(pos) > 1 and tolerance < NEAREST_TOLERANCE:
            _c, loose, miss, _l = _molecule_operations(pos, keys, NEAREST_TOLERANCE)
            if len(loose) > 1:
                nearest = (schoenflies(loose), miss)
        return _point_found(pos, keys, tolerance, center, ops, linear, nearest)
    if len(periodic) != 1:
        raise ValueError("find reads molecules (no periodic direction) and chains (one)")
    if cell is None:
        raise ValueError("a chain needs its cell")
    if np.ndim(cell) == 0:
        vector = np.array([float(cell), 0.0, 0.0])
    else:
        vector = np.asarray(cell, float).reshape(3, 3)[periodic[0]]
    period = float(np.linalg.norm(vector))
    pre = _minimal_rotation(vector, np.array([1.0, 0.0, 0.0]))
    turned = pos @ pre.T
    nearest = None
    _axis, ops, _worst = _chain_operations(turned, keys, period, tolerance)
    if len(ops) == 1 and tolerance < NEAREST_TOLERANCE:
        loose = _rod_found(turned, keys, NEAREST_TOLERANCE, period, pre)
        if loose.order > 1:
            _a, _o, miss = _chain_operations(turned, keys, period, NEAREST_TOLERANCE)
            nearest = (loose.symbol if loose.number > 1 else loose.schoenflies, miss)
    return _rod_found(turned, keys, tolerance, period, pre, nearest)


def as_point_group(positions, species, number: int, tolerance: float = DEFAULT_TOLERANCE) -> Optional[Found]:
    """The molecule in CRYSTAL's point group ``number`` when that group is named, or None when its operations
    are not symmetries of the molecule in any frame tried: the group ``find`` gives; the named group's
    operations on the axes of the group found (a subgroup on CRYSTAL's axes), about the molecule's center
    in the file's own axes, and in the file's own frame as it stands; the same group in another of the
    table's orientations (the x and y rows)."""
    number = int(number)
    pos = np.asarray(positions, float).reshape(-1, 3)
    keys = _species_index(species)
    eye, zero = np.eye(3), np.zeros(3)
    symbol, name = group_symbols("point", number)
    if number == 1:
        return Found("point", 1, symbol, name, 1, tuple(range(len(pos))), eye, zero, True, None, None)
    found = find(pos, species, tolerance=tolerance)
    if found.number == number:
        return found
    entry = point_group_operations(number)
    groups = [np.flatnonzero(keys == k) for k in np.unique(keys)]
    center = pos.mean(axis=0)
    frames = [(found.move, found.offset), (eye, -center), (eye, zero)]
    mol_center, ops, _worst, linear = _molecule_operations(pos, keys, tolerance)
    if not linear and len(ops) == len(entry) and _signature(ops) == _point_signature(number):
        cands = _conjugations(ops, entry)
        if cands:
            move = _pick_rotation(cands)
            frames.append((move, -move @ mol_center))
    for move, offset in frames:
        moved = pos @ move.T + offset
        if all(_match(moved @ e.T, moved, groups, tolerance) is not None for e in entry):
            unique, _ = _orbits(moved, keys, lambda p: entry @ p, 2.0 * tolerance)
            return Found("point", number, symbol, name, len(entry), unique, np.array(move, float),
                         np.array(offset, float), is_proved("point", number), None, None)
    return None


def as_rod_group(positions, species, number: int, period: float,
                 tolerance: float = DEFAULT_TOLERANCE) -> Optional[Found]:
    """The chain in CRYSTAL's rod group ``number`` on its axes as it stands (no move: the axis on y = z = 0, x along
    the chain), or None unless every operation of the group sends every atom onto an atom of its species within
    ``tolerance`` (x modulo ``period``). ``unique``: the first atom of each orbit."""
    pos = np.asarray(positions, float).reshape(-1, 3)
    keys = _species_index(species)
    groups = [np.flatnonzero(keys == k) for k in np.unique(keys)]
    mats, shifts = rod_group_operations(int(number))
    if not _rod_symmetric(pos, groups, mats, shifts, float(period), tolerance):
        return None
    unique, _ = _orbits(pos, keys, _rod_images(mats, shifts, float(period)), 2.0 * tolerance, float(period))
    symbol, name = group_symbols("rod", number)
    return Found("rod", int(number), symbol, name, len(mats), unique, np.eye(3), np.zeros(3),
                 is_proved("rod", number), None, None)


def rod_misfit(positions, species, number: int, period: float) -> float:
    """The largest distance (Å) from an image of an atom under rod group ``number``'s operations (on the axes as
    the chain stands) to the nearest atom of its species: 0 for a chain that has the group exactly."""
    pos = np.asarray(positions, float).reshape(-1, 3)
    keys = _species_index(species)
    mats, shifts = rod_group_operations(int(number))
    worst = 0.0
    for m, t in zip(mats, shifts):
        img = pos @ m.T
        img[:, 0] += t * float(period)
        for k in np.unique(keys):
            idx = np.flatnonzero(keys == k)
            d = img[idx][:, None, :] - pos[idx][None, :, :]
            d[:, :, 0] -= float(period) * np.round(d[:, :, 0] / float(period))
            worst = max(worst, float(np.sqrt((d * d).sum(axis=2)).min(axis=1).max()))
    return worst


_FOLD = {2: "twofold", 3: "threefold", 4: "fourfold", 6: "sixfold"}


def point_axes_in_words(number: int, linear: bool = False) -> str:
    """Where CRYSTAL's axes for point group ``number`` have the group's symmetry elements, in words (read
    from the group's operations): "the threefold axis on z, a mirror plane on xz". Empty for groups 1 and 2
    (no axis, no plane). ``linear``: the subgroup a linear molecule is written in."""
    number = int(number)
    if linear:
        return "the molecule's axis on z"
    name = _POINT_ROWS[number][1]
    if name in ("I", "I_h"):
        return "a fivefold axis on z, a twofold axis on y"
    if name in ("T", "T_h", "D_2", "D_2h"):
        return "the three twofold axes on x, y and z"
    if name in ("O", "O_h"):
        return "the three fourfold axes on x, y and z"
    if name == "T_d":
        return "the three S4 axes on x, y and z"
    ops = point_group_operations(number)
    unit = np.eye(3)
    has = lambda m: _in(m, ops, 1e-6)                                       # noqa: E731
    mirror = lambda k: np.eye(3) - 2.0 * np.outer(unit[k], unit[k])         # noqa: E731
    p = "xyz".index(_POINT_ROWS[number][2] or "z")
    fold = next((n for n in (6, 4, 3, 2) if has(_rotation(unit[p], 2.0 * math.pi / n))), 1)
    words = []
    if fold == 2 and has(mirror(p) @ _rotation(unit[p], math.pi / 2.0)):
        words.append(f"the S4 axis on {'xyz'[p]}")
    elif fold > 1:
        words.append(f"the {_FOLD[fold]} axis on {'xyz'[p]}")
    elif has(mirror(p)):
        words.append("the mirror plane on " + "".join(c for i, c in enumerate("xyz") if i != p))
    others = [k for k in range(3) if k != p]
    twofold = next((k for k in others if has(_rotation(unit[k], math.pi))), None)
    if fold > 1 and twofold is not None:
        words.append(f"a twofold axis on {'xyz'[twofold]}")
    elif fold > 1:
        for k in others:                    # the plane through the principal axis and axis k
            normal = next(i for i in others if i != k)
            if has(mirror(normal)):
                words.append("a mirror plane on " + "".join(sorted("xyz"[p] + "xyz"[k])))
                break
    return ", ".join(words)


def rod_axes_in_words(number: int) -> str:
    """Where CRYSTAL's axes for rod group ``number`` have the group's symmetry elements, in words (read from
    the group's operations): the highest rotation or screw axis along the chain (x), then the first twofold
    axis and the first mirror or glide plane through the origin on a coordinate axis or plane ("the 2_1 screw
    axis on x, a twofold axis on y, a mirror plane on xz"). Empty for a group without such an element."""
    mats, shifts = rod_group_operations(int(number))
    along: List[Tuple[int, bool, str]] = []
    across: List[str] = []
    planes: List[str] = []
    for m, t in zip(mats, shifts):
        t = float(t) % 1.0
        at_origin = min(t, 1.0 - t) < 1e-9
        a2 = m[1:, 1:]
        det2 = float(np.linalg.det(a2))
        if m[0, 0] > 0 and det2 > 0:
            angle = math.atan2(a2[1, 0], a2[0, 0])
            if angle < 1e-9:            # the identity, or a turn the other way (the inverse of one counted)
                continue
            n = int(round(2.0 * math.pi / angle))
            words = (f"the {_FOLD.get(n, f'{n}-fold')} axis on x" if at_origin else
                     f"the {n}_{int(round(t * n)) % n} screw axis on x")
            along.append((n, at_origin, words))
        elif det2 < 0:
            kept = _mirror_angle(a2)
            axis = "y" if min(kept, math.pi - kept) < 1e-9 else ("z" if abs(kept - math.pi / 2) < 1e-9 else None)
            if axis is None:
                continue
            if m[0, 0] < 0 and at_origin:
                across.append(f"a twofold axis on {axis}")
            elif m[0, 0] > 0:
                planes.append(f"a {'mirror' if at_origin else 'glide'} plane on x{axis}")
        elif m[0, 0] < 0 and np.abs(a2 - np.eye(2)).max() < 1e-9 and at_origin:
            planes.append("a mirror plane on yz")
    words = []
    if along:
        top = max(n for n, _o, _w in along)
        words.append(sorted((not o, w) for n, o, w in along if n == top)[0][1])
    words.extend(across[:1] + sorted(planes, key=lambda w: ("glide" in w, w))[:1])
    return ", ".join(words)


def moved_positions(found: Found, positions) -> np.ndarray:
    """The positions on CRYSTAL's axes for ``found.number`` (new = move @ old + offset)."""
    return np.asarray(positions, float).reshape(-1, 3) @ found.move.T + found.offset


# --------------------------------------------------------------------------------------------------------
# The unique atoms, their expansion and the proof
# --------------------------------------------------------------------------------------------------------
def _images(kind: str, number: int, period: Optional[float]):
    if kind == "point":
        ops = point_group_operations(number)
        return lambda p: ops @ p
    mats, shifts = rod_group_operations(number)
    return _rod_images(mats, shifts, float(period))


def unique_atoms(found: Found, positions, period: Optional[float] = None,
                 tolerance: float = DEFAULT_TOLERANCE) -> np.ndarray:
    """The coordinates (Å, on CRYSTAL's axes) of ``found.unique``. An atom on a symmetry element is put
    exactly on it (the mean of its images under the operations that keep it), so CRYSTAL sees the special
    position whatever the digits of the file."""
    moved = moved_positions(found, positions)
    images = _images(found.kind, found.number, period)
    out = []
    for i in found.unique:
        img = images(moved[i])
        d = img - moved[i]
        if period:
            d[:, 0] -= period * np.round(d[:, 0] / period)
        stay = np.linalg.norm(d, axis=1) <= 2.0 * tolerance
        out.append(moved[i] + d[stay].mean(axis=0))
    return np.array(out).reshape(-1, 3)


def on_axes(found: Found, positions, species: Sequence[Any], period: Optional[float] = None,
            tolerance: float = DEFAULT_TOLERANCE) -> Found:
    """``found`` with, of each orbit, the atom that lies on a coordinate plane or axis as its unique atom when
    the orbit has one (the atom with the most coordinates at exactly zero on CRYSTAL's axes; the first in the
    given order among equals, so an orbit without such an atom keeps its first atom). CRYSTAL's manual asks
    for it where digits are few (p. 23, note 9), and one CRYSTAL23 frequency run in a point group came out
    wrong with another image listed (tests/data/lowdim_groups/freq/)."""
    if found.number == 1 or not len(found.unique):
        return found
    moved = moved_positions(found, positions)
    keys = _species_index(species)
    images = _images(found.kind, found.number, period)
    _first, orbit = _orbits(moved, keys, images, 2.0 * tolerance, period)
    exact = unique_atoms(found._replace(unique=tuple(range(len(moved)))), positions, period, tolerance)
    zeros = (np.abs(exact[:, 1:] if found.kind == "rod" else exact) < 1e-9).sum(axis=1)
    unique = []
    for k in range(int(orbit.max()) + 1):
        members = np.flatnonzero(orbit == k)
        unique.append(int(members[int(np.argmax(zeros[members]))]))       # argmax: the first of the best
    return found._replace(unique=tuple(unique))


def expand(kind: str, number: int, species: Sequence[Any], coords, period: Optional[float] = None,
           merge: float = MERGE_TOLERANCE):
    """Every atom of a molecule (``kind`` "point") or of a chain's cell ("rod") from its unique atoms:
    (species list, (n, 3) Cartesian Å). Images of one record closer than ``merge`` are one atom (an atom on
    a symmetry element). The order is the records' order, each followed by its images in the order of the
    group's operations."""
    coords = np.asarray(coords, float).reshape(-1, 3)
    images = _images(kind, int(number), period)
    out_s: List[Any] = []
    out_p: List[np.ndarray] = []
    for s, p in zip(species, coords):
        kept: List[np.ndarray] = []
        for img in images(p):
            if period:
                img = img.copy()
                img[0] -= period * math.floor(img[0] / period + 1e-9)
            for q in kept:
                d = img - q
                if period:
                    d[0] -= period * round(d[0] / period)
                if np.linalg.norm(d) <= merge:
                    break
            else:
                kept.append(img)
        out_s.extend([s] * len(kept))
        out_p.extend(kept)
    return out_s, np.array(out_p).reshape(-1, 3)


def proof(found: Found, positions, species: Sequence[Any], period: Optional[float] = None,
          tolerance: float = DEFAULT_TOLERANCE) -> bool:
    """True when the unique atoms, expanded by the operations of ``found.number``, are exactly the moved
    structure: the same number of atoms, the same species, each within ``tolerance``."""
    moved = moved_positions(found, positions)
    keys = _species_index(species)
    coords = unique_atoms(found, positions, period, tolerance)
    got_s, got_p = expand(found.kind, found.number, [int(keys[i]) for i in found.unique], coords, period,
                          merge=max(MERGE_TOLERANCE, 2.0 * tolerance))
    if len(got_p) != len(moved):
        return False
    got_k = np.array(got_s, dtype=int)
    if sorted(got_k.tolist()) != sorted(keys.tolist()):
        return False
    groups = [np.flatnonzero(got_k == k) for k in np.unique(got_k)]
    order = np.concatenate(groups)
    target = np.concatenate([moved[keys == k] for k in np.unique(got_k)])
    tgroups, start = [], 0
    for g in groups:
        tgroups.append(np.arange(start, start + len(g)))
        start += len(g)
    return _match(got_p[order], target, tgroups, 2.0 * tolerance, period) is not None
