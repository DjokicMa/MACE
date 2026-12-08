"""The one-line description of an ordering (MAG-SPEC §3.6), the first form that applies, else empty.

1. **Layered.** A lattice plane family (hkl) of the conventional cell, ``|h|, |k|, |l| <= 2``, lowest indices
   first, such that all magnetic sites of one plane have the same sign; the planes of magnetic sites are equally
   spaced and alike (each holds the same number of sites of every orbit of the parent), so that the ordering is a
   stacking of one kind of plane. "ferromagnetic (111) planes, alternating" for the stacking + −, "ferromagnetic
   (001) planes stacked + + − −" for a longer period (written out, at most 8 symbols). The indices printed are the
   preferred member of the family's orbit under the parent's rotations ((001) before (010) before (100)). For a 2D
   structure "ferromagnetic rows along [uv], …" with in-plane indices; for a chain "alternating along the chain" or
   "stacked … along the chain".
2. **Sublattice.** Every orbit (Wyckoff position) of the parent's magnetic atoms has one sign: "Fe (8a) down,
   Fe (16d) up".
3. **Dimer or cluster** (0D, at most 8 magnetic atoms): "Cu1 up, Cu2 down".

The two textbook names, only where they are facts (CM-20): when the parent's lattice is cubic F with one magnetic
atom in the primitive cell, the 2× ordering in P4/mmm gets " (type I)" and the 2× ordering in R-3m " (type II)".

Imports: the standard library at module level; numpy inside the functions.
"""
from __future__ import annotations

import itertools
import math
from fractions import Fraction
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

__all__ = ["describe", "orbits"]

MINUS = "−"
_TOL = 1e-3
_MAX_STACK = 8


def orbits(par) -> List[int]:
    """The orbit id of every parent atom under the parent's operations (the smallest atom of its orbit)."""
    n = len(par.numbers)
    root = list(range(n))

    def find(a):
        while root[a] != a:
            root[a] = root[root[a]]
            a = root[a]
        return a
    for op in par.operations:
        for i, j in enumerate(op.images):
            a, b = find(i), find(j)
            if a != b:
                root[max(a, b)] = min(a, b)
    return [find(i) for i in range(n)]


def _sites(par, ordering):
    from mace.magnetic import cells
    h = cells.hnf(ordering["cell"])
    vecs = cells.box(h)
    out = []
    for r, a in enumerate(par.magnetic):
        for t in vecs:
            out.append((a, [par.fractions[a][k] + t[k] for k in range(3)]))
    return h, out


def _pref(m: Sequence[int]):
    return (sum(abs(x) for x in m), max(abs(x) for x in m), tuple(-abs(x) for x in reversed(m)),
            tuple(-x for x in m))


def _normal(m: Sequence[int]) -> Tuple[int, ...]:
    for x in m:
        if x:
            return tuple(m) if x > 0 else tuple(-y for y in m)
    return tuple(m)


def _candidates(d: int) -> List[Tuple[int, ...]]:
    rng = range(-2, 3)
    out = set()
    for m in itertools.product(rng, repeat=3):
        if not any(m):
            continue
        if d == 2 and m[2] != 0:
            continue
        if d == 1 and (m[1] or m[2]):
            continue
        if math.gcd(math.gcd(abs(m[0]), abs(m[1])), abs(m[2])) != 1:
            continue
        out.add(_normal(m))
    return sorted(out, key=_pref)


def _rational(x: float) -> Fraction:
    return Fraction(x).limit_denominator(96)


def _gcd_fraction(values: Sequence[Fraction]) -> Fraction:
    g = Fraction(0)
    for v in values:
        v = abs(v)
        if v == 0:
            continue
        if g == 0:
            g = v
            continue
        num = math.gcd(g.numerator * v.denominator, v.numerator * g.denominator)
        g = Fraction(num, g.denominator * v.denominator)
    return g


def _conventional(par):
    import numpy as np
    if par.to_conventional is None or par.periodicity < 2:
        return np.eye(3)
    p = np.asarray(par.to_conventional, float)
    if par.periodicity == 2 and (abs(p[2, 2] - 1) > 1e-6 or np.abs(p[2, :2]).max() > 1e-6
                                 or np.abs(p[:2, 2]).max() > 1e-6):
        return np.eye(3)
    return p


def _stacking(signs: Sequence[int]) -> str:
    """The canonical text of a periodic sign sequence: the smallest rotation (+ before −) over both signs."""
    best = None
    for flip in (1, -1):
        seq = [s * flip for s in signs]
        for k in range(len(seq)):
            rot = seq[k:] + seq[:k]
            code = tuple(0 if s > 0 else 1 for s in rot)
            if best is None or code < best:
                best = code
    return " ".join("+" if b == 0 else MINUS for b in best)


#: (id of the parent, h) -> (the parent, the plane partitions of the cell ``h`` that can describe a stacking)
_PLANES: Dict[Any, Any] = {}
#: id of the parent -> (the parent, its orbits)
_ORBITS: Dict[Any, Any] = {}


def _planes(par, h, orbit):
    """For the cell ``h``, in candidate order, every (hkl) whose planes of magnetic sites are 2 to 8 per period,
    equally spaced and alike: (Miller indices, the site indices of each plane). Pattern-independent, computed
    once per cell."""
    import numpy as np
    key = (id(par), h)
    hit = _PLANES.get(key)
    if hit is not None and hit[0] is par:
        return hit[1]
    from mace.magnetic import cells
    vecs = cells.box(h)
    sites = [(a, [par.fractions[a][k] + t[k] for k in range(3)]) for a in par.magnetic for t in vecs]
    frac = np.asarray([f for _, f in sites], float)
    p = _conventional(par)
    out = []
    for m in _candidates(par.periodicity):
        hp = np.asarray(m, float) @ p                       # the covector in the primitive basis
        g = _gcd_fraction([_rational(float(hp @ np.asarray(row, float))) for row in h])
        if g == 0:
            continue
        gf = float(g)
        values = (frac @ hp) % gf
        planes: List[Tuple[float, List[int]]] = []
        for k in np.argsort(values, kind="stable").tolist():
            v = float(values[k])
            if planes and abs(v - planes[-1][0]) < _TOL:
                planes[-1][1].append(k)
            else:
                planes.append((v, [k]))
        if len(planes) > 1 and abs(planes[0][0] + gf - planes[-1][0]) < _TOL:
            first = planes.pop(0)
            planes[-1][1].extend(first[1])
        if len(planes) < 2 or len(planes) > _MAX_STACK:
            continue
        pos = [v for v, _ in planes]
        gaps = [pos[i + 1] - pos[i] for i in range(len(pos) - 1)] + [pos[0] + gf - pos[-1]]
        if max(gaps) - min(gaps) > _TOL:
            continue
        comps = [sorted(orbit[sites[k][0]] for k in ks) for _, ks in planes]
        if any(c != comps[0] for c in comps):
            continue
        out.append((m, [np.asarray(ks, dtype=np.int64) for _, ks in planes]))
    if len(_PLANES) > 512:
        _PLANES.clear()
    _PLANES[key] = (par, out)
    return out


def _orbits(par) -> List[int]:
    hit = _ORBITS.get(id(par))
    if hit is not None and hit[0] is par:
        return hit[1]
    if len(_ORBITS) > 512:
        _ORBITS.clear()
    value = orbits(par)
    _ORBITS[id(par)] = (par, value)
    return value


def _layered(par, ordering, orbit) -> Optional[str]:
    import numpy as np
    from mace.magnetic import cells
    d = par.periodicity
    h = cells.hnf(ordering["cell"])
    signs = np.asarray(ordering["signs"], dtype=np.int64)
    for m, planes in _planes(par, h, orbit):
        seq = []
        for ks in planes:
            s = signs[ks]
            if (s != s[0]).any():
                break
            seq.append(int(s[0]))
        else:
            if len(set(seq)) < 2:
                continue
            stack = _stacking(seq)
            tail = ", alternating" if len(seq) == 2 else " stacked " + stack
            if d == 1:
                return "alternating along the chain" if len(seq) == 2 else "stacked %s along the chain" % stack
            best = _family(par, m, _conventional(par))
            if d == 2:
                u, v = best[1], -best[0]
                u, v = _normal((u, v, 0))[:2]
                return "ferromagnetic rows along [%s]%s" % (_miller((u, v)), tail)
            return "ferromagnetic (%s) planes%s" % (_miller(best), tail)
    return None


def _family(par, m, p) -> Tuple[int, ...]:
    """The preferred member of the orbit of the Miller indices ``m`` under the parent's rotations."""
    import numpy as np
    pinv = np.linalg.inv(p)
    best = tuple(m)
    for rot in par.rotations:
        rc = p @ np.asarray(rot, float) @ pinv
        img = np.asarray(m, float) @ np.linalg.inv(rc)
        if np.abs(img - np.round(img)).max() > 1e-6:
            continue
        cand = _normal(tuple(int(round(x)) for x in img))
        if par.periodicity == 2 and cand[2] != 0:
            continue
        if max(abs(x) for x in cand) <= 2 and _pref(cand) < _pref(best):
            best = cand
    return best


def _miller(m: Sequence[int]) -> str:
    return "".join(str(x) if x >= 0 else MINUS + str(-x) for x in m)


def _sublattice(par, ordering, orbit) -> Optional[str]:
    from mace.magnetic import sites as sites_mod
    import numpy as np
    _, sites = _sites(par, ordering)
    signs = list(ordering["signs"])
    by_orbit: Dict[int, set] = {}
    for (a, _), s in zip(sites, signs):
        by_orbit.setdefault(orbit[a], set()).add(s)
    if any(len(v) != 1 for v in by_orbit.values()) or len(by_orbit) < 2:
        return None
    if len(set(next(iter(v)) for v in by_orbit.values())) < 2:
        return None
    lattice_points = 1
    if par.to_conventional is not None and par.periodicity == 3:
        dp = abs(float(np.linalg.det(np.asarray(par.to_conventional, float))))
        lattice_points = int(round(1.0 / dp)) if dp > 0 else 1
    first_element: Dict[int, int] = {}
    for a in par.magnetic:
        first_element.setdefault(par.numbers[a], len(first_element))
    parts = []
    for o, s in by_orbit.items():
        size = sum(1 for x in orbit if x == o)
        letter = par.wyckoffs[o] if par.wyckoffs else ""
        sym = sites_mod.symbol(par.numbers[o])
        where = " (%d%s)" % (size * lattice_points, letter) if letter else ""
        parts.append(((first_element[par.numbers[o]], letter, o), "%s%s %s" % (sym, where,
                                                                               "up" if s == {1} else "down")))
    return ", ".join(text for _, text in sorted(parts))


def _cluster(par, ordering) -> Optional[str]:
    from mace.magnetic import sites as sites_mod
    if len(par.magnetic) > _MAX_STACK:
        return None
    counter: Dict[str, int] = {}
    names = []
    for i, z in enumerate(par.numbers):
        sym = sites_mod.symbol(z)
        counter[sym] = counter.get(sym, 0) + 1
        names.append(par.labels[i] if par.labels else "%s%d" % (sym, counter[sym]))
    signs = list(ordering["signs"])
    return ", ".join("%s %s" % (names[a], "up" if s > 0 else "down") for a, s in zip(par.magnetic, signs))


def describe(par, ordering: Mapping[str, Any]) -> str:
    """The description of ``ordering`` (an entry of ``orderings.search``: its ``cell``, ``signs``, ``cls``,
    ``multiple`` and ``symmetry``) on the parent ``par``, or ""."""
    if ordering.get("cls") == "ferromagnetic" or all(s > 0 for s in ordering["signs"]):
        return ""
    orbit = _orbits(par)
    if par.periodicity == 0:
        return _cluster(par, ordering) or ""
    text = _layered(par, ordering, orbit) or _sublattice(par, ordering, orbit) or ""
    if text and par.periodicity == 3 and len(par.magnetic) == 1 and ordering.get("multiple") == 2 \
            and par.group is not None and 195 <= par.group[0] <= 230 and par.group[1].startswith("F"):
        number = (ordering.get("symmetry") or {}).get("number")
        if number == 123:
            text += " (type I)"
        elif number == 166:
            text += " (type II)"
    return text
