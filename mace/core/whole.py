"""A low-dimensional structure made whole across its cell boundary on the axes a run treats as non-periodic.

A CIF gives a molecule, chain or layer in a periodic cell, so its atoms may sit on both sides of a cell face:
water centered on the origin has its O at fractional z 0.008 and its H at 0.969. Read as Cartesian positions
on an axis the run does not repeat, the two halves are a cell length apart. ``whole`` moves atoms by whole
lattice vectors along each such axis so that the largest empty stretch of the axis lies outside the atoms,
the rule ``slab_cartesian_z`` of the CRYSTAL deck writer applies to a layer's periodic z axis. Periodic axes
are never touched.

Only what touches is joined (``rejoin="touching"``, the default): the atoms on the two sides of a cell face are
put together when they are bonded or in contact across it, and are left where the file places them when they
are not (two molecules 20 Å apart inside a 30 Å cell stay 20 Å apart). ``rejoin="nearest"`` always puts the
largest empty stretch outside the atoms, ``rejoin="off"`` moves nothing. Every move and every far side left
alone has its one line.

Stdlib only (C1).
"""
import math
import os
from typing import Any, List, Mapping, NamedTuple, Optional, Sequence, Tuple

__all__ = ["Whole", "whole", "rejoin_setting", "NO_GAP", "BOND_SCALE", "REJOIN", "CONTACT_PAD", "JOINED",
           "NEARER", "ONE_CELL", "FAR", "ENV_REJOIN", "ENV_MARGIN"]

_AXES = "abc"
# two atoms are bonded when their distance is below this many times their covalent radii's sum (the viewer's bond
# tolerance, mace.gui.structures.BOND_TOLERANCE, and mace convert's --fragment-bond-scale default)
BOND_SCALE = 1.15

# one line when an axis the run treats as non-periodic has no empty stretch wider than a bond
NO_GAP = ("the atoms leave no gap wider than a bond along {axes} (not periodic in this run): "
          "they are used as the file places them")


# what is joined across a cell face: only atoms in contact there, always the nearer side, or nothing
REJOIN = ("touching", "nearest", "off")
# two atoms are in contact across a cell face when the stretch between them along the axis is at most their
# covalent radii's sum plus this many Å: 3.12 Å for H···H, 4.02 for C···C, 5.28 for I···I with the radii every
# caller passes (ase.data.covalent_radii: Cordero et al., Dalton Trans. 2008, 2832). A van der Waals radius is
# 0.61 to 1.36 Å larger than the covalent one (ase.data.vdw_alvarez: Alvarez, Dalton Trans. 42, 8617 (2013)),
# so this is a van der Waals contact plus about 0.6 Å.
CONTACT_PAD = 2.5
# the process-wide setting, read by ``rejoin_setting``: the mode and the margin in Å
ENV_REJOIN = "MACE_REJOIN"
ENV_MARGIN = "MACE_REJOIN_MARGIN"

# The lines name what to type: ``mace convert``'s flag, and the environment variable every route reads.
# one line per axis along which atoms moved: joined to what they touch; put on the nearer side (rejoin="nearest",
# nothing touching); brought into the cell of the others (fractions a whole number of cells apart in the file)
JOINED = ("{n} moved by {cells} along {axis} to join atoms {g:.2f} Å apart across the cell boundary "
          "(not periodic in this run; --rejoin off or MACE_REJOIN=off keeps the file's positions)")
NEARER = ("{n} moved by {cells} along {axis} to the nearer side: the atoms on the two sides of the cell boundary "
          "are {g:.2f} Å apart across it and {g_in:.2f} Å apart inside the cell (not periodic in this run; "
          "rejoin is nearest)")
ONE_CELL = ("{n} moved by {cells} along {axis} into the cell of the other atoms (not periodic in this run; "
            "--rejoin off or MACE_REJOIN=off keeps the file's positions)")
# one line per axis whose two sides are left alone
FAR = ("the atoms on the two sides of the cell boundary along {axis} are {g:.2f} Å apart across it and "
       "{g_in:.2f} Å apart inside the cell, too far to touch (not periodic in this run): they are used as the "
       "file places them (--rejoin nearest or MACE_REJOIN=nearest joins them)")


class Whole(NamedTuple):
    """``whole``'s answer: the positions (the input object itself when no atom moved), how many atoms moved,
    the one line about axes with no gap wider than a bond, the lines about what was moved and the lines about
    sides too far apart to touch, which are left as the file places them (one line per axis, several separated
    by a newline); each None when there is none."""
    positions: Any
    moved: int
    note: Optional[str]
    joined: Optional[str] = None
    far: Optional[str] = None


def rejoin_setting(rejoin: Any = None, margin: Any = None, env: Optional[Mapping[str, str]] = None,
                   names: Tuple[str, str] = ("rejoin", "rejoin_margin"),
                   folder: Optional[Mapping[str, Tuple[Any, str]]] = None) -> Tuple[str, float]:
    """(mode, margin in Å) for ``whole``: the values given (a flag, an options file's key), else ``MACE_REJOIN``
    and ``MACE_REJOIN_MARGIN`` of ``env`` (the process's), else the folder file's layer the caller passes
    (``folder``: {"rejoin"|"rejoin_margin": (value, "setup.<key> in <path>")}; every route calls
    ``mace.utils.folder_settings.rejoin_setting``, which passes the file's: CORE C1 keeps core from reading it), else
    ``"touching"`` and ``CONTACT_PAD``. A mode outside ``REJOIN`` or a margin that is not a finite number of at
    least 0 raises ``ValueError`` naming where the value came from (``names``: what the caller calls the two given
    values; a folder value: "setup.rejoin in <path>") and what is allowed."""
    env = os.environ if env is None else env
    folder = folder or {}
    mode, source = rejoin, names[0]
    if mode is None or mode == "":
        mode, source = env.get(ENV_REJOIN), ENV_REJOIN
    if mode is None or mode == "":
        mode, source = folder.get("rejoin") or (REJOIN[0], ENV_REJOIN)
    if not isinstance(mode, str) or mode.strip().lower() not in REJOIN:
        raise ValueError("%s must be %s or %s, got %r" % (source, ", ".join(REJOIN[:-1]), REJOIN[-1], mode))
    pad, source = margin, names[1]
    if pad is None or pad == "":
        pad, source = env.get(ENV_MARGIN), ENV_MARGIN
    if pad is None or pad == "":
        pad, source = folder.get("rejoin_margin") or (CONTACT_PAD, ENV_MARGIN)
    try:
        value = float(pad)
    except (TypeError, ValueError):
        value = float("nan")
    if isinstance(pad, bool) or not math.isfinite(value) or value < 0:
        raise ValueError("%s must be a number of Å of at least 0, got %r" % (source, pad))
    return mode.strip().lower(), value


def _count(n: int) -> str:
    return "1 atom" if n == 1 else "%d atoms" % n


def _row(v) -> List[float]:
    if v is None or len(v) != 3:
        raise ValueError("a lattice vector needs three numbers, got %r" % (v,))
    return [float(v[0]), float(v[1]), float(v[2])]


def _cross(u, v) -> List[float]:
    return [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]]


def _dot(u, v) -> float:
    return u[0] * v[0] + u[1] * v[1] + u[2] * v[2]


def whole(cell, positions, pbc: Sequence[bool], radii: Sequence[float], *, rejoin: str = "touching",
          contact_pad: float = CONTACT_PAD) -> Whole:
    """``positions`` (Cartesian Å, one row per atom) made whole along each axis i with ``pbc[i]`` False.

    ``cell`` is the file's three lattice vectors (Å), ``radii`` one covalent radius per atom (the caller's
    table, as ``dimensionality.detect`` takes it). Per non-periodic axis i: the atoms' fractional coordinates
    along i, taken modulo 1 and sorted, leave gaps between neighbors and the wrap gap; the largest one (the
    first of equal ones) is the empty stretch, and the atoms are unwrapped so that it lies outside them. When
    every atom then sits one common whole number of cells from where it was given, the axis is already whole
    and nothing moves (fractions outside [0, 1) included); otherwise the atoms are moved by whole lattice
    vectors, the ones in the largest group keeping their places. An axis whose largest gap is not wider than
    a bond between its two bounding atoms (at most ``BOND_SCALE`` times their radii's sum) is left as given and
    named in ``note``. When no atom moves the input ``positions`` object itself is returned.

    ``rejoin`` says what a largest gap inside the atoms does. ``"touching"`` (the default): the atoms on its two
    sides are put together only when they are in contact across the cell face, that is when some atom before
    the face and some atom after it are at most their two radii plus ``contact_pad`` Å apart along the axis;
    otherwise no atom moves along that axis and ``far`` says so (``FAR``). ``"nearest"``: they are always put
    together. ``"off"``: no atom moves and nothing is said. Each axis along which atoms moved has its line in
    ``joined``.
    """
    flags = tuple(bool(p) for p in pbc)
    if len(flags) != 3:
        raise ValueError("pbc must give three flags, got %r" % (pbc,))
    if rejoin not in REJOIN:
        raise ValueError("rejoin must be %s or %s, got %r" % (", ".join(REJOIN[:-1]), REJOIN[-1], rejoin))
    pad = float(contact_pad)
    if not math.isfinite(pad) or pad < 0:
        raise ValueError("contact_pad must be a number of Å of at least 0, got %r" % (contact_pad,))
    xyz = [_row(p) for p in positions]
    n = len(xyz)
    if n == 0 or all(flags) or rejoin == "off":
        return Whole(positions, 0, None)
    rad = [float(r) for r in radii]
    if len(rad) != n:
        raise ValueError("radii must give one radius per atom: %d radii for %d positions" % (len(rad), n))
    if cell is None or len(cell) != 3:
        raise ValueError("cell must be three lattice vectors, got %r" % (cell,))
    rows = [_row(v) for v in cell]
    vol = _dot(rows[0], _cross(rows[1], rows[2]))
    if not math.isfinite(vol) or abs(vol) < 1e-12:
        raise ValueError("the cell is singular (det %r)" % (vol,))
    shifts = [[0, 0, 0] for _ in range(n)]
    no_gap, left, lines = [], [], []
    for i in range(3):
        if flags[i]:
            continue
        across = _cross(rows[(i + 1) % 3], rows[(i + 2) % 3])
        height = abs(vol) / math.sqrt(_dot(across, across))
        f = [_dot(p, across) / vol for p in xyz]           # the fractional coordinate along lattice vector i
        w = [x % 1.0 for x in f]
        order = sorted(range(n), key=lambda k: w[k])
        gaps = [w[order[k + 1]] - w[order[k]] for k in range(n - 1)] + [w[order[0]] + 1.0 - w[order[-1]]]
        k = max(range(n), key=lambda m: (gaps[m], -m))
        if gaps[k] * height <= BOND_SCALE * (rad[order[k]] + rad[order[(k + 1) % n]]):
            no_gap.append(_AXES[i])
            continue
        u = list(w)
        if k != n - 1:
            for m in order[:k + 1]:
                u[m] += 1.0            # the atoms before the largest gap follow the ones after it
        cells = [int(round(u[m] - f[m])) for m in range(n)]
        counts = {}
        for c in cells:
            counts[c] = counts.get(c, 0) + 1
        if len(counts) == 1:
            continue
        keep = max(sorted(counts), key=lambda c: counts[c])
        text, g, g_in = ONE_CELL, 0.0, 0.0
        if k != n - 1:
            # the largest gap is inside the atoms: the stretch across the face between its two bounding atoms,
            # and the least distance along the axis between the surfaces of an atom before the face and one
            # after it (it does not depend on the order of atoms at one height)
            g, g_in = gaps[n - 1] * height, gaps[k] * height
            surface = (height + min(w[m] * height - rad[m] for m in order[:k + 1])
                       - max(w[m] * height + rad[m] for m in order[k + 1:]))
            touching = surface <= pad + 1e-9
            if not touching and rejoin == "touching":
                left.append(FAR.format(axis=_AXES[i], g=g, g_in=g_in))
                continue
            text = JOINED if touching else NEARER
        for m in range(n):
            shifts[m][i] = cells[m] - keep
        far = max(abs(c - keep) for c in cells)
        lines.append(text.format(n=_count(n - counts[keep]), cells="one cell" if far == 1 else "whole cells",
                                 axis=_AXES[i], g=g, g_in=g_in))
    note = NO_GAP.format(axes=" and ".join(no_gap)) if no_gap else None
    far = "\n".join(left) if left else None
    moving = [m for m in range(n) if any(shifts[m])]
    if not moving:
        return Whole(positions, 0, note, None, far)
    moved = [[xyz[m][j] + sum(shifts[m][i] * rows[i][j] for i in range(3)) for j in range(3)] for m in range(n)]
    return Whole(moved, len(moving), note, "\n".join(lines), far)
