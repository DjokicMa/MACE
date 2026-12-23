"""Which material a recorded run joins, and whether two decks are one material (only on proof).

``material_for`` asks, in order: 0 a magnetic study that lists the input (``mace.magnetic.study.find``); 1 the
material or parent the caller names, or the parent a deck's lineage record gives; then, for the material of the
run's name (the exact spelling, then every other spelling without case, sorted), 2 the same input (path or
bytes), 3 a continuation (the starting structure is a run's final or printed geometry, the wavefunction of a
properties deck, or a writer's record of the deck's parent) and 4 the same structure in any cell choice. A run
that meets none of them, or that cannot be compared, gets a material of its own (5), after the materials split
off the same name were asked first. It creates nothing: the caller creates the material it is told.

``same_material`` is the proof for two inputs given together: the same structure, a lineage record or a
recorded run of one that ended in the other's structure, or one's finished output beside it that did.

The comparison (``same_structure``) works by dimensionality: a 3D cell, and a slab or chain on its periodic axes
with the other coordinates in Cartesian Å after centering (the vacuum is never compared), each reduced to its
primitive cell (spglib) and matched atom for atom under the lattice's own symmetries and every origin; a
molecule by its sorted interatomic distances. Two cells are one cell when the strain that deforms one reduced
cell into the other is at most ``STRAIN_TOL`` in every direction, whatever the cell's size and orientation.
Atomic numbers are taken modulo 100 (CRYSTAL's 228 is Ni), and
magnetic moments are not read, on purpose: two orderings of one cell are one material.

No clock decides anything: the comparison counts its work (the atoms given, the anchor trials and the full
atom-for-atom checks of one comparison, and those of one question), and a pair past a count is not compared
(``NotCompared``), the same on any machine at any load. A pair not compared is never "not the same": the run gets a
material of its own that records it (``not_compared``), with the counts in force and spglib's version.

Standard library at import; numpy and spglib are imported only when two structures are compared, and a run
whose name the database does not hold (or holds from the same path) reads no structure at all.
"""
import hashlib
import json
import math
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, Iterator, List, NamedTuple, Optional, Tuple

__all__ = ["Join", "Proof", "NotCompared", "material_for", "same_material", "same_structure", "geometry",
           "GIVEN_MAX", "FULL_MAX", "TRIALS_MAX", "FULL_RUN_MAX", "TRIALS_RUN_MAX", "COMPARE_RUN_MAX",
           "NOTE_DIFFERS", "NOTE_DIFFERS_SAME", "NOTE_DIFFERS_PLACED", "NOTE_NOT_COMPARED", "NOTE_NOT_COMPARED_WHY", "NOTE_NOT_OPENED",
           "WHY_DIFFERS", "WHY_NOT_COMPARED", "WHY_NOT_READ", "note_differs", "note_not_compared",
           "not_compared_reason", "not_compared_of"]

# The work counts: their built-in values; ``[naming]`` in site.toml sets each one (``LIMITS``, ``_limits``).
#: atoms in either given structure (read before any library call). The suite's structures have at most 105, the
#: corpus's at most 130; spglib's reduction of a 255-atom vacancy cell takes 0.66 s
GIVEN_MAX = 256
#: full atom-for-atom checks of one comparison: real pairs make at most 1 (the suite's 408 comparisons, the corpus's
#: 322 OPT and follow-up pairs); a turned 64-atom NiO with one antisite pair makes 45
FULL_MAX = 64
#: anchor trials of one comparison: real pairs make at most 192, turned supercells of 128 and 500 atoms 508
TRIALS_MAX = 2048
#: full checks of one question (all its comparisons): the suite's questions make at most 1
FULL_RUN_MAX = 256
#: anchor trials of one question: the suite's questions make at most 233
TRIALS_RUN_MAX = 8192
#: comparisons of one question that reach spglib's reduction: the suite's questions make at most 4
COMPARE_RUN_MAX = 8
#: the site.toml keys of ``[naming]`` that set the counts, and the constants they replace
LIMITS = (("compare_atoms", "GIVEN_MAX"), ("compare_checks", "FULL_MAX"), ("compare_trials", "TRIALS_MAX"),
          ("question_checks", "FULL_RUN_MAX"), ("question_trials", "TRIALS_RUN_MAX"),
          ("question_comparisons", "COMPARE_RUN_MAX"))
#: Å added around a slab or chain on its non-periodic axes before its primitive cell is found (never compared:
#: both sides get the same box for the same atoms)
_PAD = 10.0
#: Å: CRYSTAL prints 500 Å as the length of a slab's or chain's non-periodic axis
_NOT_PERIODIC = 499.0

# T-N6, T-N7
NOTE_DIFFERS = ("Note: {path} is not the structure of the material {name} ({formula}, {n} atoms; here {mine}, "
                "{m} atoms): recorded as {new}")
NOTE_DIFFERS_SAME = ("Note: {path} is not the structure of the material {name} ({formula}, {n} atoms, {theirs}; "
                     "here {mine}): recorded as {new}")
NOTE_DIFFERS_PLACED = ("Note: {path} is not the structure of the material {name} ({formula}, {n} atoms; here the "
                       "same atoms and cell, placed otherwise): recorded as {new}")
NOTE_NOT_COMPARED = "Note: {path} could not be compared with the material {name}: recorded as {new}"
# ... when the comparison stopped at a count: why (``not_compared_reason``)
NOTE_NOT_COMPARED_WHY = "Note: {path} could not be compared with the material {name} ({reason}): recorded as {new}"
# ... when MACE GUI asked and the material's runs lie where it opens no recorded file (reference.may_compare)
NOTE_NOT_OPENED = ("Note: {path} could not be compared with the material {name}, whose runs lie outside the folder that "
                   "MACE has open: recorded as {new} (to keep one material, add a run with mace in a terminal, or open "
                   "the folder that holds all runs first)")
# same_material's why_not
WHY_DIFFERS = "the structures differ and neither run continues the other"
WHY_NOT_COMPARED = "the structures could not be compared: {reason}"
WHY_NOT_READ = "the structure of {path} could not be read"
#: why a pair was not compared: the count it reached against the count in force, by the [naming] key that sets it
NOT_COMPARED_REASON = "{count} {what} where site.toml's [naming] {key} allows {limit}"
#: ... for a record that names no count (one stored before the counts were kept)
NOT_COMPARED_PAST = "more {what} than site.toml's [naming] {key} allows ({limit})"
#: what each [naming] key counts
COUNTED = {"compare_atoms": "atoms", "compare_checks": "full checks in one comparison",
           "compare_trials": "anchor trials in one comparison", "question_checks": "full checks in all its comparisons",
           "question_trials": "anchor trials in all its comparisons", "question_comparisons": "comparisons"}


class Join(NamedTuple):
    """The material a run is recorded under. ``test``: 0 a magnetic study, 1 named by the caller or a lineage
    record, 2 the same input, 3 a continuation, 4 the same structure, 5 a material of its own (``material_id``
    is the run's name when the database holds no material of it; else a new id, with ``line`` and
    ``metadata``). ``line``: None or the one Note to print. ``metadata``: keys to add to the material's
    ``metadata_json`` (``inputs``, ``split_from``)."""
    material_id: str
    test: int
    line: Optional[str] = None
    metadata: Dict[str, Any] = {}


class Proof(NamedTuple):
    """Whether two inputs are one material: ``how`` is "structure", "lineage" or "continues" when ``same``;
    ``why_not`` says why not otherwise (a pair not compared: ``WHY_NOT_COMPARED`` with its reason)."""
    same: bool
    how: Optional[str] = None
    why_not: Optional[str] = None


class NotCompared(Exception):
    """A pair the comparison does not decide: ``why`` is "size" (a given structure of more atoms than
    ``GIVEN_MAX``) or "work" (a comparison or its question past a work count). Never "not the same". ``cap``: the
    [naming] key of the count it met, ``count``: what the pair reached against it."""

    def __init__(self, why: str, cap: Optional[str] = None, count: Optional[int] = None):
        super().__init__(why)
        self.why = why
        self.cap = cap
        self.count = count


def not_compared_reason(record: Dict[str, Any]) -> str:
    """Why a pair was not compared, from its ``not_compared`` record: the count it reached against the count in
    force, and the [naming] key of site.toml that sets it."""
    limits = record.get("limits") or {}
    cap = record.get("cap") or ("compare_atoms" if record.get("why") == "size" else None)
    if cap not in COUNTED:
        return "past a count of site.toml's [naming] table"
    limit = limits.get(cap, globals()[dict(LIMITS)[cap]])
    if record.get("count") is None:
        return NOT_COMPARED_PAST.format(what=COUNTED[cap], key=cap, limit=limit)
    return NOT_COMPARED_REASON.format(count=record["count"], what=COUNTED[cap], key=cap, limit=limit)


def not_compared_of(proof: Proof) -> Optional[str]:
    """The reason of a ``Proof`` whose pair was not compared (``not_compared_reason``'s words), else None."""
    head = WHY_NOT_COMPARED.split("{reason}")[0]
    why = proof.why_not or ""
    return why[len(head):] if why.startswith(head) else None


def note_not_opened(path, name: str, new: str) -> str:
    """The note for a run not joined because MACE GUI opens none of the material's files (``_Material.not_opened``)."""
    return NOTE_NOT_OPENED.format(path=path, name=name, new=new)


def note_not_compared(path, name: str, new: str, clock=None) -> str:
    """T-N7: a run not joined to the material ``name`` because the pair was not compared (with why, from the
    record ``clock`` stores: ``_Clock.record``) or a structure was not read (``clock`` None or not stopped)."""
    if clock is not None and clock.timed_out:
        return NOTE_NOT_COMPARED_WHY.format(path=path, name=name, new=new,
                                            reason=not_compared_reason(clock.record(name)))
    return NOTE_NOT_COMPARED.format(path=path, name=name, new=new)


# --- geometry ---------------------------------------------------------------------------------------------------

class Geom(NamedTuple):
    """Atomic numbers (modulo 100), Cartesian positions (Å) and the periodic lattice vectors (0 to 3)."""
    numbers: Tuple[int, ...]
    positions: Tuple[Tuple[float, float, float], ...]
    vectors: Tuple[Tuple[float, float, float], ...]


def _cell_vectors(cell: Dict[str, float]) -> List[Tuple[float, float, float]]:
    """Vectors of the periodic axes from cell parameters (a along x, b in the xy plane)."""
    ks = [k for k in "abc" if k in cell]
    if not ks:
        return []
    a = cell["a"]
    out = [(a, 0.0, 0.0)]
    if len(ks) >= 2:
        g = math.radians(cell.get("gamma", 90.0))
        out.append((cell["b"] * math.cos(g), cell["b"] * math.sin(g), 0.0))
    if len(ks) == 3:
        al, be, g = (math.radians(cell.get(k, 90.0)) for k in ("alpha", "beta", "gamma"))
        c = cell["c"]
        cx = c * math.cos(be)
        cy = c * (math.cos(al) - math.cos(be) * math.cos(g)) / math.sin(g)
        cz = math.sqrt(max(c * c - cx * cx - cy * cy, 0.0))
        out.append((cx, cy, cz))
    return out


def geometry(obj: Any) -> Optional[Geom]:
    """The comparison's form of a ``mace.core.structure.Structure`` or of a ``run_record`` geometry (a code
    reader's or a printed one: Cartesian with ``vectors``; a stored one: cell parameters with the positions in
    fractions of the periodic axes and Å on the others). None when there is nothing to compare."""
    if obj is None:
        return None
    if hasattr(obj, "lattice") and hasattr(obj, "numbers"):
        vecs = tuple(tuple(float(x) for x in v) for v in obj.lattice if v is not None)
        return Geom(tuple(int(z) % 100 for z in obj.numbers),
                    tuple(tuple(float(x) for x in p) for p in obj.positions), vecs)
    if not isinstance(obj, dict) or not obj.get("numbers"):
        return None
    numbers = tuple(int(z) % 100 for z in obj["numbers"])
    if "vectors" in obj:
        # a non-periodic axis of a printed cell is CRYSTAL's 500 Å placeholder
        vecs = tuple(tuple(float(x) for x in v) for v in obj["vectors"] if len(v) == 3)
        periodic = [k for k in "abc" if (obj.get("cell") or {}).get(k, _NOT_PERIODIC) < _NOT_PERIODIC]
        if len(vecs) < len(periodic):       # a printed geometry without its vectors: no frame to place it in
            return None
        return Geom(numbers, tuple(tuple(float(x) for x in p) for p in obj["positions"]), vecs[:len(periodic)])
    cell = obj.get("cell") or {}
    vecs = _cell_vectors(cell)
    k = len(vecs)
    pos = []
    for p in obj["positions"]:
        f = [float(x) for x in p]
        x = [sum(f[i] * vecs[i][j] for i in range(k)) for j in range(3)]
        for axis in range(k, 3):
            x[axis] += f[axis]
        pos.append(tuple(x))
    return Geom(numbers, tuple(pos), tuple(vecs))


# --- the comparison ---------------------------------------------------------------------------------------------

#: dimensionless: two reduced cells are one cell when the finite strain that deforms one into the other, (FᵀF − I)/2,
#: has no eigenvalue larger than this in absolute value (lengths and angles in one number, the same in any cell size
#: and orientation). Tests 3 and 4 read it only through ``same_structure``, so a continuation and a same structure
#: mean one thing.
STRAIN_TOL = 2e-4


def _tolerances():
    """(strain, position Å): ``STRAIN_TOL`` and ``run_record``'s ``_DISTANCE_TOL`` (``_same_cartesian``'s own)."""
    from mace.database import run_record as R
    return STRAIN_TOL, R._DISTANCE_TOL


def _reduced(numbers) -> Tuple[Tuple[int, int], ...]:
    counts: Dict[int, int] = {}
    for z in numbers:
        counts[z] = counts.get(z, 0) + 1
    g = 0
    for v in counts.values():
        g = math.gcd(g, v)
    return tuple(sorted((z, v // g) for z, v in counts.items()))


def _normals(g: Geom):
    """Unit vectors perpendicular to the periodic axes of a slab (one) or chain (two)."""
    import numpy as np
    vecs = [np.asarray(v, float) for v in g.vectors]
    if len(vecs) == 2:
        n = np.cross(vecs[0], vecs[1])
        return [n / np.linalg.norm(n)]
    e = vecs[0] / np.linalg.norm(vecs[0])
    t = np.array([0.0, 0.0, 1.0]) if abs(e[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    u = np.cross(e, t)
    u /= np.linalg.norm(u)
    w = np.cross(e, u)
    # a chain turned about its axis is the same chain: the normals follow its own principal directions (the
    # box's own symmetries, tried by the match, take care of their signs and order)
    pos = np.asarray(g.positions, float).reshape(-1, 3)
    off = np.stack([pos @ u, pos @ w], axis=1)
    off -= off.mean(axis=0)
    vals, vecs2 = np.linalg.eigh(off.T @ off)
    if vals[1] - vals[0] > 1e-6 * max(vals[1], 1e-12):
        p = vecs2[:, 1]
        u, w = p[0] * u + p[1] * w, -p[1] * u + p[0] * w
    return [u, w]


def _reach(g: Geom) -> float:
    """How far the atoms of a slab or chain reach from their center off the periodic axes (the same in any
    orientation and any choice of the chain's two normals)."""
    import numpy as np
    pos = np.asarray(g.positions, float).reshape(-1, 3)
    off = np.stack([pos @ u for u in _normals(g)], axis=1)
    off -= off.mean(axis=0)
    return float(np.sqrt((off ** 2).sum(axis=1)).max())


def _boxed(g: Geom, size: float):
    """(lattice 3x3, Cartesian positions) of ``g`` as a 3D cell: a slab or chain gets non-periodic axes
    perpendicular to its periodic ones, ``size`` Å long (the same for both sides of a comparison), the atoms'
    center in the middle: the vacuum each side was written with is never compared."""
    import numpy as np
    pos = np.asarray(g.positions, float).reshape(-1, 3)
    vecs = [np.asarray(v, float) for v in g.vectors]
    if len(vecs) == 3:
        return np.array(vecs), pos
    lattice = list(vecs)
    for u in _normals(g):
        c = pos @ u
        pos = pos + np.outer(np.full_like(c, size / 2.0 - float(c.mean())), u)
        lattice.append(u * size)
    return np.array(lattice), pos


class _Cell(NamedTuple):
    lattice: Any       # 3x3, Niggli-reduced
    frac: Any          # n x 3 in [0, 1)
    numbers: Any       # n


def _primitive(g: Geom, symprec: float, size: float) -> _Cell:
    import numpy as np
    import spglib
    lat, pos = _boxed(g, size)
    nums = np.asarray(g.numbers, int)
    frac = np.linalg.solve(lat.T, pos.T).T % 1.0
    cell = (lat, frac, nums)
    from mace.utils.spg import check_cell
    try:
        check_cell(lat, frac)
        prim = spglib.standardize_cell(cell, to_primitive=True, no_idealize=True, symprec=symprec)
    except Exception:  # boundary: spglib's C extension; a cell it cannot reduce is compared as given
        prim = None
    if prim is not None:
        lat, frac, nums = (np.asarray(x) for x in prim)
        pos = frac @ lat
    red = spglib.niggli_reduce(lat, eps=symprec)
    if red is not None:
        lat = np.asarray(red, float)
    frac = np.linalg.solve(lat.T, pos.T).T % 1.0
    return _Cell(lat, frac, np.asarray(nums, int))


_MATS = None


def _unimodular():
    """Every 3x3 matrix with entries -1, 0, 1 and determinant +-1 (the automorphisms of a reduced lattice)."""
    global _MATS
    if _MATS is None:
        import itertools
        import numpy as np
        m = np.array(list(itertools.product((-1, 0, 1), repeat=9)), int).reshape(-1, 3, 3)
        d = np.round(np.linalg.det(m)).astype(int)
        _MATS = m[np.abs(d) == 1]
    return _MATS


def _nearest(cell: _Cell) -> Any:
    """Each atom's distance to its nearest neighbor (the images of the cell's 27 neighbors), sorted."""
    import itertools
    import numpy as np
    pos = cell.frac @ cell.lattice
    shifts = np.array(list(itertools.product((-1, 0, 1), repeat=3)), float) @ cell.lattice
    n = len(pos)
    best = np.full(n, np.inf)
    for s in shifts:
        d = np.linalg.norm(pos[:, None, :] - (pos[None, :, :] + s), axis=2)
        if not s.any():
            d[np.arange(n), np.arange(n)] = np.inf
        best = np.minimum(best, d.min(axis=1))
    return np.sort(best)


def _match(a: _Cell, b: _Cell, strain_tol: float, dist_tol: float, work=None) -> bool:
    """Whether ``b`` placed on ``a`` by a lattice map and an anchor atom puts every atom on one of its kind. Each
    anchor trial and each full check (made when the probe atoms fit) is counted on ``work`` (the question's
    ``_Clock``; anything else counts against a question of its own), which raises ``NotCompared`` past a count."""
    import numpy as np
    if not isinstance(work, _Clock):
        work = _Clock()
    trials = full = 0
    mats = _unimodular()
    cand = np.einsum("kij,jl,kml->kim", mats, b.lattice @ b.lattice.T, mats)        # M G_b M^T
    # the finite strain carrying a's cell onto each transformed b, E = (A^-1 M G_b M^T A^-T - I) / 2, from the
    # metrics alone (no frame). A slab's or chain's box axes are the same on both sides, so E is the strain of
    # its periodic axes. No diagonal element exceeds the largest eigenvalue, so the diagonal filters first.
    ai = np.linalg.inv(a.lattice)
    e = (np.einsum("ij,kjl,ml->kim", ai, cand, ai) - np.eye(3)) / 2
    ok = np.flatnonzero(np.all(np.abs(np.einsum("kii->ki", e)) <= strain_tol, axis=1))
    if len(ok):
        ok = ok[np.abs(np.linalg.eigvalsh(e[ok])).max(axis=1) <= strain_tol]
    mats = mats[ok]
    if not len(mats):
        return False
    species, counts = np.unique(a.numbers, return_counts=True)
    rare = species[np.argmin(counts)]
    a0 = int(np.flatnonzero(a.numbers == rare)[0])
    anchors = np.flatnonzero(b.numbers == rare)
    probe = np.unique(np.concatenate([[a0], np.linspace(0, len(a.numbers) - 1, min(8, len(a.numbers))).astype(int)]))
    same_z = a.numbers[:, None] == b.numbers[None, :]
    for m in mats:
        fb = b.frac @ np.linalg.inv(m.astype(float))
        for j in anchors:
            trials += 1
            work.spend("trials", trials)
            t = a.frac[a0] - fb[j]
            shifted = fb + t
            d = a.frac[probe][:, None, :] - shifted[None, :, :]
            d -= np.round(d)
            dist = np.linalg.norm(d @ a.lattice, axis=2)
            dist[~same_z[probe]] = np.inf
            if not np.all(dist.min(axis=1) <= dist_tol):
                continue
            full += 1
            work.spend("full", full)
            d = a.frac[:, None, :] - shifted[None, :, :]
            d -= np.round(d)
            dist = np.linalg.norm(d @ a.lattice, axis=2)
            dist[~same_z] = np.inf
            if np.all(dist.min(axis=1) <= dist_tol) and np.all(dist.min(axis=0) <= dist_tol):
                return True
    return False


def _pair_distances(g: Geom):
    import numpy as np
    pos = np.asarray(g.positions, float)
    z = np.asarray(g.numbers, int)
    i, j = np.triu_indices(len(z), 1)
    d = np.linalg.norm(pos[i] - pos[j], axis=1)
    keys = np.minimum(z[i], z[j]) * 1000 + np.maximum(z[i], z[j])
    order = np.lexsort((d, keys))
    return keys[order], d[order]


def _ready(a: Any, b: Any) -> Tuple[Geom, Geom]:
    """Two structures in the comparison's form, with what a process makes once (spglib's first import, the lattice
    matrices) made first."""
    ga = a if isinstance(a, Geom) else geometry(a)
    gb = b if isinstance(b, Geom) else geometry(b)
    if ga is None or gb is None:
        raise ValueError("a structure to compare is missing")
    if ga.vectors or gb.vectors:
        import spglib  # noqa: F401
        _unimodular()
    return ga, gb


def same_structure(a: Any, b: Any, *, work=None) -> bool:
    """Whether two structures (``Structure``, a ``run_record`` geometry or a ``Geom``) are the same atom for atom
    in any cell choice, origin and orientation. Raises ``NotCompared`` for a pair it does not decide: "size", a
    given structure of more atoms than ``GIVEN_MAX`` (two formulas still answer False), or "work", past a count of
    ``work`` (the question's ``_Clock``; default: a question of its own)."""
    import numpy as np
    ga, gb = _ready(a, b)
    if work is None:
        work = _Clock()
    strain_tol, dist_tol = _tolerances()
    if _reduced(ga.numbers) != _reduced(gb.numbers):
        return False
    atoms = max(len(ga.numbers), len(gb.numbers))
    if atoms > work.limit("GIVEN_MAX"):
        raise NotCompared("size", "compare_atoms", atoms)
    if len(ga.vectors) != len(gb.vectors) or (len(ga.vectors) == 3 and not _close(
            _measure(ga) / len(ga.numbers), _measure(gb) / len(gb.numbers), 0.0)):
        # a slab, chain or molecule written as a 3D cell with vacuum (a pw.x input without assume_isolated)
        ga, gb = _lowered(ga), _lowered(gb)
    if len(ga.vectors) != len(gb.vectors):
        return False
    if not ga.vectors:
        if len(ga.numbers) != len(gb.numbers):
            return False
        ka, da = _pair_distances(ga)
        kb, db = _pair_distances(gb)
        return bool(np.array_equal(ka, kb) and np.all(np.abs(da - db) <= dist_tol))
    k = len(ga.vectors)
    # volume (area, length) per atom of the given cells: a cheap rejection, loose enough for any cell choice
    if not _close(_measure(ga) / len(ga.numbers), _measure(gb) / len(gb.numbers), dist_tol * k):
        return False
    size = 2 * (max(_reach(ga), _reach(gb)) + _PAD) if k < 3 else 0.0
    work.spend("compared", 1)
    ca = _primitive(ga, dist_tol, size)
    cb = _primitive(gb, dist_tol, size)
    # the cheap rejections reject only what _match rejects too: primitive cells of two sizes are never one cell
    # within the strain, and two atoms each within dist_tol of their places (in a cell strained by at most
    # strain_tol) keep their distance within 2 dist_tol and the strain. No space group: a strain or a move the
    # rule accepts can lower it
    if len(ca.numbers) != len(cb.numbers):
        return False
    na, nb = _nearest(ca), _nearest(cb)
    if np.any(np.abs(na - nb) > 2 * dist_tol + 2 * strain_tol * np.maximum(na, nb)):
        return False
    return _match(ca, cb, strain_tol, dist_tol, work)


def _close(va: float, vb: float, extra: float) -> bool:
    """Volumes (areas, lengths) per atom within 0.1 %: loose enough for any cell choice and printed precision,
    tight against a 0.5 % strain (1.5 % in volume)."""
    return abs(va - vb) <= 1e-3 * max(va, vb) + extra


def _lowered(g: Geom) -> Geom:
    """A 3D cell's periodic axes read from its vacuum (``mace.core.dimensionality.detect``, the covalent radii of
    ``mace.utils.ion_fragments``): the cell itself when every axis is periodic."""
    if len(g.vectors) != 3:
        return g
    from mace.core.dimensionality import detect
    from mace.utils.ion_fragments import COVALENT_RADII, SYMBOLS
    try:
        radii = [COVALENT_RADII[SYMBOLS[z]] for z in g.numbers]
        flags = detect([list(v) for v in g.vectors], [list(p) for p in g.positions], radii)
    except (KeyError, IndexError, ValueError):
        return g
    if all(flags):
        return g
    import numpy as np
    lat = np.asarray(g.vectors, float)
    frac = np.linalg.solve(lat.T, np.asarray(g.positions, float).T).T
    for i, periodic in enumerate(flags):
        if periodic:
            continue
        # the atoms made whole across the cell's face (a box prints a molecule wrapped into it): the cut goes
        # through the widest empty gap along the axis
        f = frac[:, i] % 1.0
        s = np.sort(f)
        widths = np.diff(np.concatenate([s, [s[0] + 1.0]]))
        cut = s[(int(np.argmax(widths)) + 1) % len(s)]
        frac[:, i] = np.where(f < cut, f + 1.0, f)
    pos = frac @ lat
    return Geom(g.numbers, tuple(tuple(float(x) for x in p) for p in pos),
                tuple(v for v, f in zip(g.vectors, flags) if f))


def _measure(g: Geom) -> float:
    v = g.vectors
    if len(v) == 3:
        a, b, c = v
        return abs(a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0])
                   + a[2] * (b[0] * c[1] - b[1] * c[0]))
    if len(v) == 2:
        a, b = v
        x = (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])
        return math.sqrt(sum(t * t for t in x))
    return math.sqrt(sum(t * t for t in v[0]))


# --- reading the structures -------------------------------------------------------------------------------------

def _backend(path: Path, code: Optional[str], output: bool = False):
    from mace import codes
    try:
        if code:
            return codes.get(code)
        return codes.for_output(path) if output else codes.for_input(path)
    except Exception:  # boundary: a code that cannot be loaded reads nothing (the side counts as unreadable)
        return None


_READ: Dict[Tuple[str, str, int, int], Optional[Geom]] = {}


def _read(path: Path, kind: str, code: Optional[str] = None) -> Optional[Geom]:
    """The structure of a file through its code's reader (``kind`` "input": the starting structure; "final":
    the last geometry an output prints; "first": the first geometry a CRYSTAL output prints; "printed": the
    wavefunction's geometry a CRYSTAL properties output prints), read once per file version."""
    try:
        st = os.stat(path)
    except OSError:
        return None
    key = (str(Path(path).resolve()), kind, st.st_size, st.st_mtime_ns)
    if key in _READ:
        return _READ[key]
    got = None
    try:
        if kind == "printed":
            from mace.database import run_record as R
            # a molecule's printed cell is a box around it (read from its vacuum by the comparison, _lowered)
            got = geometry(R._printed_geometry(path))
        elif kind == "first":
            from mace.database import run_record as R
            got = geometry(R._first_geometry(path))
        else:
            backend = _backend(Path(path), code, output=kind == "final")
            if backend is not None:
                got = geometry(backend.input_structure(Path(path)) if kind == "input"
                               else backend.final_structure(Path(path)))
    except Exception:  # boundary: a code's reader is not trusted to be total (the file counts as unreadable)
        got = None
    _READ[key] = got
    return got


def _start(input_path: Optional[Path], output_path: Optional[Path], code: Optional[str]) -> Optional[Geom]:
    """A run's starting structure: its deck's (a strain deck is its parent's geometry; CRYSTAL prints the
    strained cell). Only when the deck cannot be read (a CRYSTAL slab, chain or molecule deck in a group other
    than 1) or is gone, the first geometry its output prints, never the last: an optimization ends elsewhere."""
    got = _read(input_path, "input", code) if input_path is not None else None
    if got is None and output_path is not None:
        got = _read(output_path, "first") or _read(output_path, "printed")
    return got


def _sha256(path) -> Optional[str]:
    try:
        from mace.core.trajectory import sha256_file
        return sha256_file(path)
    except (OSError, TypeError):
        return None


def _resolve(db, path) -> Optional[str]:
    """A recorded file's path; None for one that MACE GUI does not open (``reference.may_compare``): it counts as gone."""
    from mace.database.populate_completed_jobs import _recorded_path
    from mace.properties.reference import may_compare
    found = _recorded_path(db, path)
    return found if found and may_compare(found) else None


class _Material:
    """One material's rows, read once per question: its calculations (minus ``skip``) and its source file."""

    def __init__(self, db, material_id: str, skip=()):
        from mace.core.screen_rows import runs_sql
        self.db, self.id = db, material_id
        with db._get_connection() as conn:
            row = conn.execute("SELECT source_file, formula, metadata_json FROM materials WHERE material_id = ?",
                               (material_id,)).fetchone()
            self.source = row[0] if row else None
            try:
                self.metadata = json.loads(row[2]) if row and row[2] else {}
            except ValueError:
                self.metadata = {}
            cur = conn.execute("SELECT * FROM calculations WHERE material_id = ? AND %s ORDER BY created_at, calc_id"
                               % runs_sql(conn), (material_id,))
            cols = [d[0] for d in cur.description]
            self.calcs = [dict(zip(cols, r)) for r in cur.fetchall()]
        self.calcs = [c for c in self.calcs if c["calc_id"] not in skip]
        if not isinstance(self.metadata, dict):
            self.metadata = {}

    def not_opened(self) -> bool:
        """A file of the material is one that MACE GUI does not open."""
        from mace.database.populate_completed_jobs import _recorded_path
        return any(p and _resolve(self.db, p) is None and _recorded_path(self.db, p)
                   for p in [self.source, *(c.get(k) for c in self.calcs for k in ("input_file", "output_file"))])

    def recorded_inputs(self) -> List[Optional[str]]:
        return [self.source] + [c.get("input_file") for c in self.calcs]

    def files(self, column: str) -> List[str]:
        out = []
        for c in self.calcs:
            p = _resolve(self.db, c.get(column))
            if p and p not in out:
                out.append(p)
        return out

    def stored(self, prefix: str) -> Iterator[Geom]:
        from mace.database import run_record as R
        with self.db._get_connection() as conn:
            got = [geometry(R._stored_geometry(conn, c["calc_id"], prefix)) for c in self.calcs]
        yield from (g for g in got if g is not None)

    def outputs(self, kind: str) -> Iterator[Geom]:
        for c in self.calcs:
            out = _resolve(self.db, c.get("output_file"))
            if out and os.path.isfile(out):
                g = _read(Path(out), kind, c.get("code"))
                if g is not None:
                    yield g

    def ends(self) -> Iterator[Geom]:
        """Test 3's structures: every run's final geometry (stored, then its output's) and printed geometry."""
        yield from self.stored("")
        yield from self.outputs("final")
        yield from self.outputs("printed")

    def others(self) -> Iterator[Geom]:
        """Test 4's further structures: the runs' stored starting geometries, their starting structures (``_start``:
        the deck, else the output's first geometry), the source file."""
        yield from self.stored("initial_")
        for c in self.calcs:
            inp = _resolve(self.db, c.get("input_file"))
            out = _resolve(self.db, c.get("output_file"))
            g = _start(Path(inp) if inp and os.path.isfile(inp) else None,
                       Path(out) if out and os.path.isfile(out) else None, c.get("code"))
            if g is not None:
                yield g
        src = _resolve(self.db, self.source)
        if src and os.path.isfile(src):
            g = _read(Path(src), "input")
            if g is not None:
                yield g


# --- the tests --------------------------------------------------------------------------------------------------

def _same_path(m: _Material, input_path: Path) -> bool:
    from mace.database.populate_completed_jobs import _same_path as same
    return any(r and same(m.db, r, input_path) for r in m.recorded_inputs())


def _same_input(m: _Material, input_path: Path) -> bool:
    """Test 2: the input is (by every recorded spelling) the material's source file or a calculation's input,
    or its bytes equal one of those files that still exists."""
    if _same_path(m, input_path):
        return True
    try:
        size = os.path.getsize(input_path)
    except OSError:
        return False
    mine = None
    for r in m.recorded_inputs():
        p = _resolve(m.db, r)
        if not p or not os.path.isfile(p) or os.path.getsize(p) != size:
            continue
        mine = mine or _sha256(input_path)
        if mine is not None and _sha256(p) == mine:
            return True
    return False


def _record_digests(input_path: Path) -> set:
    """The sha256 of the parent files a writer recorded beside a deck: a displacement set's
    ``mace_phonopy.json`` (``parent_out_sha256``, ``parent_d12_sha256``) and a follow-up deck's parent record
    ``<stem>.handoff/handoff.json`` (its parent's output, ``parent_run.load_record``)."""
    digests = set()
    folder = Path(input_path).parent
    try:
        man = json.loads((folder / "mace_phonopy.json").read_text(encoding="utf-8"))
        if Path(input_path).stem in (man.get("jobs") or []):
            digests |= {man.get("parent_out_sha256"), man.get("parent_d12_sha256")}
    except (OSError, ValueError, AttributeError, TypeError):
        pass
    from mace.codes.parent_run import load_record
    rec = load_record(Path(input_path))
    if rec is not None and isinstance(rec.get("parent"), dict):
        digests.add(rec["parent"].get("sha256"))
    digests.discard(None)
    return digests


def _record_proof(m: _Material, input_path: Path) -> bool:
    """Test 3 by a writer's record: a recorded parent file of the deck is a file of one of the material's runs."""
    digests = _record_digests(input_path)
    return bool(digests) and any(os.path.isfile(p) and _sha256(p) in digests
                                 for p in m.files("output_file") + m.files("input_file"))


def _wavefunction(m: _Material, input_path: Path) -> bool:
    """Test 3 for a properties deck (no geometry of its own): the wavefunction beside it (``<stem>.f9``,
    ``fort.9``) is a recorded run's of the material (``<output stem>.f9`` or ``fort.9`` in its folder)."""
    p = Path(input_path)
    digests = {_sha256(q) for q in (p.with_suffix(".f9"), p.parent / "fort.9") if q.is_file()} - {None}
    if not digests:
        return False
    for out in m.files("output_file"):
        o = Path(out)
        if any(q.is_file() and _sha256(q) in digests for q in (o.with_suffix(".f9"), o.parent / "fort.9")):
            return True
    return False


_WARNED = set()


def _limits() -> Dict[str, int]:
    """The work counts in force: each ``[naming]`` key of ``LIMITS`` in site.toml (a whole number of 1 or more),
    else its constant. A value MACE cannot use is said once on stderr and the constant is used."""
    out = {name: globals()[name] for _key, name in LIMITS}
    try:
        from mace.submission import site
        table = site.load_tables()[0].get("naming")
    except (ValueError, OSError) as exc:        # SiteConfigError is a ValueError: mace site says what is wrong
        table = None
        _warn("naming in site.toml: %s; using the built-in work counts" % exc)
    if not isinstance(table, dict):
        return out
    for key, name in LIMITS:
        v = table.get(key)
        if v is None:
            continue
        if isinstance(v, bool) or not isinstance(v, int) or v < 1:
            _warn("naming %s in site.toml: %r is not a whole number of 1 or more; using %d" % (key, v, out[name]))
            continue
        out[name] = v
    return out


def _warn(text: str) -> None:
    if text not in _WARNED:
        _WARNED.add(text)
        print(text, file=sys.stderr)


def _spglib_version() -> Optional[str]:
    try:
        from importlib.metadata import version
        return version("spglib")
    except (ImportError, ValueError):       # PackageNotFoundError is an ImportError
        return None


#: what one spend counts against: the count of one comparison and the count of the question
_COUNTS = {"trials": ("TRIALS_MAX", "TRIALS_RUN_MAX"), "full": ("FULL_MAX", "FULL_RUN_MAX"),
           "compared": (None, "COMPARE_RUN_MAX")}
#: the [naming] key of each count
_KEYS = {name: key for key, name in LIMITS}


class _Clock:
    """One question's work count over its comparisons (the name is older than the counts: no time is read).
    ``full``, ``trials``: the full checks and anchor trials made; ``compared``: the comparisons that reached
    spglib's reduction. ``timed_out``: a pair was not compared (``why``: "size" or "work"; ``cap``: the [naming] key
    of the count it met, ``count``: what it reached). The counts in force are read once per question (``_limits``)."""

    def __init__(self):
        self.full = self.trials = self.compared = 0
        self.timed_out = False
        self.why = self.cap = self.count = None
        self._in_force = None

    def limit(self, name: str) -> int:
        if self._in_force is None:
            self._in_force = _limits()
        return self._in_force[name]

    def limits(self) -> Dict[str, int]:
        """The counts in force, by their site.toml keys (stored with a pair not compared)."""
        return {key: self.limit(name) for key, name in LIMITS}

    def spend(self, kind: str, here: int) -> None:
        """One more of ``kind`` ("trials", "full" or "compared"), the ``here``-th of its comparison: past the
        comparison's count or the question's, ``NotCompared("work")`` and nothing is spent."""
        per, run = _COUNTS[kind]
        if per is not None and here > self.limit(per):
            raise NotCompared("work", _KEYS[per], here)
        if getattr(self, kind) + 1 > self.limit(run):
            raise NotCompared("work", _KEYS[run], getattr(self, kind) + 1)
        setattr(self, kind, getattr(self, kind) + 1)

    def spent(self) -> bool:
        """No comparison can be made any more in this question."""
        return self._spent_on() is not None

    def _spent_on(self) -> Optional[str]:
        """The kind whose count of the question is spent, or None."""
        return next((kind for kind, (_per, run) in _COUNTS.items() if getattr(self, kind) >= self.limit(run)), None)

    def _stopped(self, why: str, cap: Optional[str], count: Optional[int]) -> None:
        """A pair not compared: the first one's why, cap and count are kept."""
        if not self.timed_out:
            self.why, self.cap, self.count = why, cap, count
        self.timed_out = True

    def same(self, a: Geom, b: Geom) -> bool:
        """Whether ``a`` and ``b`` are the same structure; a pair not compared (or asked when no count is left)
        answers False and sets ``timed_out``: the question goes on to its next structure, as for one unread."""
        kind = self._spent_on()
        if kind is not None:
            self._stopped("work", _KEYS[_COUNTS[kind][1]], getattr(self, kind) + 1)
            return False
        a, b = _ready(a, b)
        try:
            return same_structure(a, b, work=self)
        except NotCompared as exc:
            self._stopped(exc.why, exc.cap, exc.count)
            return False

    def record(self, material: str) -> Dict[str, Any]:
        """``not_compared``, stored with a material made after a pair was not compared: the material it was not
        compared with, why, the counts in force, the count it met (``cap``, its [naming] key) and what it reached
        (``count``), and spglib's version (a stored answer is never asked again)."""
        return {"material": material, "why": self.why, "limits": self.limits(), "cap": self.cap, "count": self.count,
                "spglib": _spglib_version()}


def _ask(m: _Material, input_path: Path, start, clock: _Clock, end=None) -> Optional[int]:
    """Tests 2 to 4 against one material: the number of the first one met, else None. ``start`` reads the
    run's starting structure the first time it is needed, ``end`` its final structure (a finished run)."""
    if _same_input(m, input_path):
        return 2
    if (input_path.suffix.lower() == ".d3" and _wavefunction(m, input_path)) or _record_proof(m, input_path):
        return 3
    g = start()
    e = end() if end is not None else None
    if g is None and e is None:
        return None
    seen: List[Tuple[Geom, Geom]] = []

    def met(x, structures):
        for s in structures:
            if x is None or (x, s) in seen:
                continue
            seen.append((x, s))
            if clock.same(x, s):
                return True
        return False
    if met(g, m.ends()):
        return 3
    # test 3 read from the other end: this finished run ended in a structure of the material, so a run of the
    # material continues it (a parent recorded after its child: the folder build records runs in the order it
    # finds their outputs, and without this an OPT splits from its own SP)
    if e is not None and e != g and (met(e, m.ends()) or met(e, m.others())):
        return 3
    return 4 if met(g, m.others()) else None


def _has_aliases(conn) -> bool:
    return bool(conn.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'material_aliases'")
                .fetchone())


def _spellings(db, name: str) -> List[str]:
    """The materials of ``name``: the exact spelling (through its alias) first, then every other spelling
    without case, sorted (a 1.1.6 database made on Linux can hold ``nio`` and ``NiO``)."""
    from mace.core.names import fold
    exact = db.resolve_material_id(name)
    key = fold(name)
    # lower() folds ASCII only, so an id holding any other character is read and folded here
    like = "lower(%s) = lower(?) OR %s GLOB '*[^ -~]*'"
    with db._get_connection() as conn:
        found = [exact] if conn.execute("SELECT 1 FROM materials WHERE material_id = ?", (exact,)).fetchone() else []
        others = {r[0] for r in conn.execute("SELECT material_id FROM materials WHERE " + like % (("material_id",) * 2),
                                             (name,)) if fold(r[0]) == key}
        if _has_aliases(conn):
            others |= {r[1] for r in conn.execute("SELECT alias, material_id FROM material_aliases WHERE "
                                                  + like % (("alias",) * 2), (name,)) if fold(r[0]) == key}
    return found + sorted(others - set(found))


def _lineage_material(db, input_path: Path) -> Optional[str]:
    """Test 1 for a deck with a parent record (``mace.codes.next.deck_edge``): its parent's material."""
    p = Path(input_path)
    if not (p.parent / (p.stem + ".handoff")).is_dir():      # no record: nothing to import or read
        return None
    from mace.codes.next import deck_edge
    with db._get_connection() as conn:
        edge = deck_edge(p, conn=conn)
    row = db.get_calculation(edge.calc_id) if edge is not None else None
    return row["material_id"] if row else None


def _study_material(db, name: str, input_path: Path, output_path: Optional[Path]) -> Optional[str]:
    """Test 0, MAG-g's rule (``populate_completed_jobs._magnetic_study_material``): the study's material."""
    from mace.magnetic import study
    if study.find(input_path) is None:
        return None
    from mace.database.populate_completed_jobs import _magnetic_study_material
    info = {"input_file": str(input_path), "output_file": str(output_path) if output_path else None}
    return _magnetic_study_material(db, info, db.resolve_material_id(name), db.resolve_material_id, {})


def _taken(db) -> List[str]:
    with db._get_connection() as conn:
        ids = [r[0] for r in conn.execute("SELECT material_id FROM materials")]
        if _has_aliases(conn):
            ids += [r[0] for r in conn.execute("SELECT alias FROM material_aliases")]
    return ids


def _split_offs(db, name: str, input_path: Path) -> List[str]:
    """Before a new id: every material split off ``name`` (``metadata_json.split_from``) and the ids
    ``<name>_<folder>`` in both forms (``_`` kept, as the folder build wrote them before 1.2.0, and the cleaned
    form), sorted."""
    from mace.core import names
    folder = Path(input_path).resolve().parent.name
    forms = {"%s_%s" % (name, re.sub(r"[^A-Za-z0-9_-]+", "_", folder) or "run"),
             "%s_%s" % (name, names._clean(folder) or "run")}
    out = set()
    with db._get_connection() as conn:
        for mid, meta in conn.execute("SELECT material_id, metadata_json FROM materials WHERE metadata_json LIKE ?",
                                      ('%"split_from"%',)):
            try:
                if json.loads(meta).get("split_from") == name:
                    out.add(mid)
            except (ValueError, AttributeError):
                continue
        for f in forms:
            r = db.resolve_material_id(f)
            if conn.execute("SELECT 1 FROM materials WHERE material_id = ?", (r,)).fetchone():
                out.add(r)
    return sorted(out)


def _summary(g: Geom) -> Tuple[str, int]:
    from mace.gui.structures import reduced_formula
    return reduced_formula(list(g.numbers))[0], len(g.numbers)


def note_differs(path, name: str, theirs: Geom, mine: Geom, new: str) -> str:
    """T-N6 for two structures that differ, naming a fact that differs: the formula and the atom count; when
    those agree, the periodic directions (3D, 2D, 1D, 0D); else the cell's lengths; else that the atoms sit
    elsewhere in the same cell."""
    (f, n), (f2, n2) = _summary(theirs), _summary(mine)
    if (f, n) != (f2, n2):
        return NOTE_DIFFERS.format(path=path, name=name, formula=f, n=n, mine=f2, m=n2, new=new)
    a, b = "%dD" % len(theirs.vectors), "%dD" % len(mine.vectors)
    if a == b:
        a, b = ("cell %s Å" % " × ".join("%.4g" % math.sqrt(sum(x * x for x in v)) for v in g.vectors)
                for g in (theirs, mine))
    if a == b:
        return NOTE_DIFFERS_PLACED.format(path=path, name=name, formula=f, n=n, new=new)
    return NOTE_DIFFERS_SAME.format(path=path, name=name, formula=f, n=n, theirs=a, mine=b, new=new)


def _inputs(m: _Material, input_path: Path) -> List[Dict[str, Any]]:
    """The material's ``inputs`` with this one added (its source file first when the list is new)."""
    have = [dict(e) for e in (m.metadata.get("inputs") or []) if isinstance(e, dict)]
    if not have and m.source:
        have.append({"path": m.source, "sha256": _sha256(_resolve(m.db, m.source))})
    entry = {"path": str(input_path), "sha256": _sha256(input_path)}
    return have + ([entry] if all(e.get("path") != entry["path"] for e in have) else [])


def _join(db, name: str, input_path, *, output_path=None, parent=None, material=None, code=None,
          skip=()) -> Join:
    input_path = Path(input_path) if input_path else None
    output_path = Path(output_path) if output_path else None
    if input_path is not None:
        study = _study_material(db, name, input_path, output_path)
        if study is not None:
            return Join(study, 0)
    if material:
        return Join(db.resolve_material_id(material), 1)
    row = db.get_calculation(parent) if parent else None
    if row:
        return Join(row["material_id"], 1)
    lineage = _lineage_material(db, input_path) if input_path is not None else None
    if lineage:
        return Join(lineage, 1)
    cands = _spellings(db, name)
    if not cands:
        return Join(name, 5)
    if input_path is None:
        return Join(cands[0], 2)
    cache: List[Optional[Geom]] = []

    def start():
        if not cache:
            cache.append(_start(input_path, output_path, code))
        return cache[0]

    def end():
        return _read(output_path, "final", code) if output_path is not None else None
    clock = _Clock()
    asked = []
    for mid in cands:
        m = _Material(db, mid, skip)
        asked.append(m)
        t = _ask(m, input_path, start, clock, end)
        if t is not None:
            # a second path joined by its bytes or its structure is listed with the material's inputs
            more = t in (2, 4) and not _same_path(m, input_path)
            return Join(mid, t, None, {"inputs": _inputs(m, input_path)} if more else {})
    for mid in _split_offs(db, name, input_path):
        if mid in cands:
            continue
        t = _ask(_Material(db, mid, skip), input_path, start, clock, end)
        if t is not None:
            return Join(mid, t)
    from mace.core import names
    new = names._distinct([(str(input_path), name)], {names.fold(t) for t in _taken(db)}, True)[0][str(input_path)]
    mine = start()
    first = asked[0]
    theirs = next(first.ends(), None) or next(first.others(), None)
    if theirs is None and first.not_opened():
        line = note_not_opened(input_path, first.id, new)
    elif mine is None or theirs is None or clock.timed_out:
        line = note_not_compared(input_path, first.id, new, clock)
    else:
        line = note_differs(input_path, first.id, theirs, mine, new)
    meta = {"inputs": [{"path": str(input_path), "sha256": _sha256(input_path)}], "split_from": name}
    if clock.timed_out:
        meta["not_compared"] = clock.record(first.id)
    return Join(new, 5, line, meta)


def material_for(db, name: str, input_path, *, output_path=None, parent=None, material=None, code=None) -> Join:
    """The material a recorded run of the name ``name`` (its input ``input_path``, its output ``output_path``
    when it has one) joins; ``parent``: a parent's calc id; ``material``: the material the
    caller names; ``code``: the run's code when the file alone does not say it."""
    return _join(db, name, input_path, output_path=output_path, parent=parent, material=material, code=code)


# --- two inputs given together ----------------------------------------------------------------------------------

def _names_run(recorded: Optional[str], folder: Path, other: Path) -> bool:
    """A recorded parent path (relative to ``folder``) is ``other`` or ``other``'s output beside it."""
    if not recorded:
        return False
    target = Path(os.path.realpath(str(folder / recorded)))
    o = Path(os.path.realpath(str(other)))
    return target == o or (target.parent == o.parent and target.stem == o.stem)


def _lineage_names(a: Path, b: Path) -> bool:
    """``a``'s lineage record (``<stem>.handoff/handoff.json``, or a displacement set's ``mace_phonopy.json``)
    names ``b``'s run."""
    from mace.codes.parent_run import load_record
    rec = load_record(a)
    if rec is not None and isinstance(rec.get("parent"), dict) and _names_run(rec["parent"].get("path"), a.parent, b):
        return True
    try:
        man = json.loads((a.parent / "mace_phonopy.json").read_text(encoding="utf-8"))
        if a.stem in (man.get("jobs") or []):
            return any(_names_run(man.get(k), a.parent, b) for k in ("parent_d12", "parent_out"))
    except (OSError, ValueError, AttributeError, TypeError):
        pass
    return False


def _finished(deck: Path) -> Optional[Path]:
    """A deck's own finished output beside it (``manual_progress.finished_output`` for the deck's type)."""
    try:
        from mace.submission.site import deck_calc_type
        from mace.workflow.manual_progress import finished_output
        kind = deck_calc_type(deck)
        return finished_output(deck, kind) if kind else None
    except Exception:  # boundary: a deck the detection cannot read has no finished output to continue
        return None


def same_material(a, b, *, db=None) -> Proof:
    """Whether two inputs given together are steps of one material: (1) the same starting
    structure ("structure"); (2) a lineage record of one names the other's run, or (with ``db``) a recorded run
    of one ended in the other's structure ("lineage"); (3) one's finished output beside it ended in the other's
    structure ("continues"). A generated follow-up name is never proof on its own."""
    a, b = Path(a), Path(b)
    clock = _Clock()
    ga, gb = _start(a, None, None), _start(b, None, None)
    if ga is not None and gb is not None and clock.same(ga, gb):
        return Proof(True, "structure")
    if _lineage_names(a, b) or _lineage_names(b, a):
        return Proof(True, "lineage")
    if db is not None:
        from mace.database.populate_completed_jobs import _recorded_forms
        for x, gy in ((a, gb), (b, ga)):
            if gy is None:
                continue
            forms = _recorded_forms(db, x)
            with db._get_connection() as conn:
                rows = conn.execute("SELECT calc_id, material_id FROM calculations WHERE input_file IN (%s) "
                                    "ORDER BY created_at, calc_id" % ",".join("?" * len(forms)), forms).fetchall()
            for calc_id, mid in rows:
                m = _Material(db, mid)
                m.calcs = [c for c in m.calcs if c["calc_id"] == calc_id]
                if any(clock.same(gy, s) for s in m.ends()):
                    return Proof(True, "lineage")
    for x, gy in ((a, gb), (b, ga)):
        out = _finished(x) if gy is not None else None
        end = _read(out, "final") if out is not None else None
        if end is not None and clock.same(gy, end):
            return Proof(True, "continues")
    if clock.timed_out:
        return Proof(False, None, WHY_NOT_COMPARED.format(reason=not_compared_reason(clock.record(""))))
    if ga is None or gb is None:
        return Proof(False, None, WHY_NOT_READ.format(path=a if ga is None else b))
    return Proof(False, None, WHY_DIFFERS)
