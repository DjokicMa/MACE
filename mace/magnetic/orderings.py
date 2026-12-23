"""Orderings: what "the same ordering" means, listing, counting, classes and order (MAG-SPEC §3.3 to §3.6).

An ordering gives +1 or -1 to every magnetic atom of the infinite crystal and repeats with the lattice of the cell
it was written on. Two orderings are the same when an operation of the parent's space group, with or without the
global flip, maps one onto the other, whatever cells they were written on. For one ordering ``s``, in its own
magnetic cell and with all operations of the parent:

- its own lattice ``L(s)`` (the parent translations that keep ``s``), whose index is its **multiple** and whose
  Hermite form is ``H(s)``;
- its canonical form ``K(s)``: the smallest pair (Hermite form of ``R L(s)``, the tuple of ``ε (g s)`` on that
  cell's sites) over every operation ``g`` (each rotation with its translation and every parent translation modulo
  the image lattice) and both signs ``ε``, the flattened matrix compared first, then the tuple with + before -;
- ``stab``: the operations modulo ``L(s)`` that keep ``s``; ``compensated`` is "symmetry" when one gives ``-s``,
  else "start".

A tuple is coded as an integer: site 0 is the highest bit and a set bit is "-", so the integer order is the tuple
order with + before -, and the tuples that start with + are the integers below ``2**(N-1)``.

**A sweep cell** lists the tuples whose own lattice is the cell's and that are their own canonical form. **A fixed
cell** first reduces the tuples with the operations that keep its lattice (numpy: every image and its flip packed to
integers, a running minimum), then lists one ordering per distinct ``K`` (the first survivor in tuple order): the
second step merges the orderings that an operation not keeping the cell relates (CM-01).

**Order** (§3.6): multiple ascending, operations descending, the minority sign's site count descending (the
written tuple starts with + and may hold more - than +), the antiparallel fractions of the
first three neighbor shells of the magnetic sublattice descending, then ``K``. The orderings are first sorted with
``stab`` for the operations and cut to ``MAX_LISTED`` per class; ``symmetry.of`` then runs on the listed ones and the
final order uses its value.

Imports: the standard library at module level; numpy and the other modules of this package inside the functions.
"""
from __future__ import annotations

import dataclasses
import hashlib
import itertools
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

__all__ = ["MAX_SITES", "MAX_LISTED", "MAX_WRITE", "Canon", "canonical", "enumerate_cell", "count", "search",
           "Result", "find", "classify", "CLASSES"]

#: magnetic sites in one searched cell
MAX_SITES = 16
#: orderings per class in one answer
MAX_LISTED = 200
#: inputs for one structure in one Write Input or one ``mace convert``
MAX_WRITE = 24

CLASSES = ("ferromagnetic", "antiferromagnetic", "ferrimagnetic")
_PREFIX = {"ferromagnetic": "FM", "antiferromagnetic": "AFM", "ferrimagnetic": "FiM"}
#: μB: a net moment below this is zero (MAG-SPEC §3.5; ``MOMENT_KNOWN_MUB``)
_ZERO_NET = 0.01
_CHUNK = 2048


@dataclasses.dataclass(frozen=True)
class Canon:
    """An ordering in its canonical form: ``H`` (its magnetic cell, Hermite form) and ``signs`` (+1/-1 on that
    cell's magnetic sites), its ``multiple``, ``stab`` and ``compensated`` ("symmetry" or "start")."""
    H: Tuple[Tuple[int, int, int], ...]
    signs: Tuple[int, ...]
    multiple: int
    stab: int
    compensated: str

    @property
    def key(self) -> str:
        """A short string stable across runs: the flattened H and the tuple as + and -."""
        return "%s:%s" % (",".join(str(x) for row in self.H for x in row),
                          "".join("+" if s > 0 else "-" for s in self.signs))


# --- the sites of a cell and the action of an operation -----------------------------------------------------

class _Cell:
    """The magnetic sites of the cell ``h``: (rank of the magnetic parent atom, lattice vector in the box)."""

    def __init__(self, nmag: int, h):
        from mace.magnetic import cells
        self.h = h
        self.vecs = cells.box(h)
        self.n = len(self.vecs)
        self.sites = [(r, t) for r in range(nmag) for t in self.vecs]
        self.translations = None

    def index(self, r: int, t) -> int:
        return r * self.n + (t[0] * self.h[1][1] + t[1]) * self.h[2][2] + t[2]


_CELLS: Dict[Any, _Cell] = {}
#: (id of the parent, h) -> (the parent, its maps): the parent is kept so that its id is not reused
_MAPS: Dict[Any, Any] = {}


def _cell(par, h) -> _Cell:
    key = (len(par.magnetic), h)
    c = _CELLS.get(key)
    if c is None:
        if len(_CELLS) > 4096:
            _CELLS.clear()
        c = _CELLS[key] = _Cell(len(par.magnetic), h)
    return c


def _rank(par) -> Dict[int, int]:
    return {a: r for r, a in enumerate(par.magnetic)}


def _image_map(par, op, src: _Cell, dst_h, u, rank) -> List[int]:
    """For each site k of ``src``, the index in the cell ``dst_h`` (the Hermite form of R L) of its image under
    ``op`` followed by the parent translation ``u``."""
    from mace.magnetic.cells import reduce
    dst = _cell(par, dst_h)
    rot = op.rotation
    out = []
    for r, t in src.sites:
        i = par.magnetic[r]
        s = op.shifts[i]
        v = (s[0] + rot[0][0] * t[0] + rot[0][1] * t[1] + rot[0][2] * t[2] + u[0],
             s[1] + rot[1][0] * t[0] + rot[1][1] * t[1] + rot[1][2] * t[2] + u[1],
             s[2] + rot[2][0] * t[0] + rot[2][1] * t[1] + rot[2][2] * t[2] + u[2])
        out.append(dst.index(rank[op.images[i]], reduce(dst_h, v)))
    return out


def _weights(perms, n):
    import numpy as np
    if not perms:
        return np.zeros((0, n), dtype=np.int64)
    p = np.asarray(perms, dtype=np.int64)
    return np.left_shift(np.int64(1), (n - 1) - p)


def _maps(par, h):
    """For the cell ``h``: (the smallest Hermite form of the lattices R L, the weights of the maps onto it, the
    weights of the maps that keep ``h``, the permutations that keep ``h``). A map's weights turn a tuple's bits
    into the code of its image."""
    from mace.magnetic import cells
    key = (id(par), h)
    hit = _MAPS.get(key)
    if hit is not None and hit[0] is par:
        return hit[1]
    src = _cell(par, h)
    n = len(src.sites)
    if n > 62:
        raise ValueError("a cell with more than 62 magnetic sites cannot be written as one ordering here")
    rank = _rank(par)
    groups: Dict[Any, List[List[int]]] = {}
    for op in par.operations:
        h2 = cells.rotate(op.rotation, h)
        for u in cells.box(h2):
            groups.setdefault(h2, []).append(_image_map(par, op, src, h2, u, rank))
    hmin = min(groups, key=cells.flat)
    keep = groups.get(h, [])
    data = (hmin, _weights(groups[hmin], n), _weights(keep, n), keep)
    if len(_MAPS) > 512:
        _MAPS.clear()
    _MAPS[key] = (par, data)
    return data


def _apply(perm: Sequence[int], signs: Sequence[int]) -> Tuple[int, ...]:
    out = [0] * len(signs)
    for k, p in enumerate(perm):
        out[p] = signs[k]
    return tuple(out)


def _code(signs: Sequence[int]) -> int:
    v = 0
    for s in signs:
        v = (v << 1) | (1 if s < 0 else 0)
    return v


def _signs(code: int, n: int) -> Tuple[int, ...]:
    return tuple(-1 if (code >> (n - 1 - k)) & 1 else 1 for k in range(n))


def _translations(par, h):
    """The cell's own translations other than 0, each with its site permutation (pattern-independent, cached on
    the cell)."""
    import numpy as np
    from mace.magnetic import cells
    src = _cell(par, h)
    if getattr(src, "translations", None) is None:
        out = []
        for u in src.vecs:
            if u == (0, 0, 0):
                continue
            perm = [src.index(r, cells.reduce(h, (t[0] + u[0], t[1] + u[1], t[2] + u[2]))) for r, t in src.sites]
            out.append((u, np.asarray(perm, dtype=np.int64)))
        src.translations = out
    return src.translations


def _own_lattice(par, h, signs):
    """(H(s), the signs of s on the sites of H(s)): the cell's translations that keep ``signs`` join its lattice."""
    import numpy as np
    from mace.magnetic import cells
    s = np.asarray(signs, dtype=np.int64)
    trans = [u for u, perm in _translations(par, h) if (s[perm] == s).all()]
    if not trans:
        return h, tuple(signs)
    src = _cell(par, h)
    hs = cells.hnf(list(h) + [list(u) for u in trans])
    dst = _cell(par, hs)
    return hs, tuple(signs[src.index(r, cells.reduce(h, t))] for r, t in dst.sites)


def canonical(par, h, signs) -> Canon:
    """The canonical form of the ordering ``signs`` written on the cell ``h`` (MAG-SPEC §3.3)."""
    import numpy as np
    from mace.magnetic import cells
    h = cells.hnf(h)
    hs, s = _own_lattice(par, h, tuple(int(x) for x in signs))
    hmin, wmin, wself, _ = _maps(par, hs)
    n = len(s)
    full = (1 << n) - 1
    bits = np.asarray([1 if x < 0 else 0 for x in s], dtype=np.int64)
    codes = wmin @ bits
    kcode = int(min(codes.min(), (codes ^ full).min()))
    own = wself @ bits
    code_s = _code(s)
    stab = int((own == code_s).sum())
    anti = bool((own == (code_s ^ full)).any())
    return Canon(hmin, _signs(kcode, n), cells.det(hmin), stab, "symmetry" if anti else "start")


def _keeping(par, h) -> List[List[int]]:
    """The site permutations of the operations that keep the lattice of ``h``, with every translation of the box."""
    return _maps(par, h)[3]


def _first_pass(par, h) -> List[int]:
    """The tuple codes (starting with +) that are the smallest of their class under the operations keeping ``h``."""
    import numpy as np
    n = len(_cell(par, h).sites)
    if n == 0:
        return []
    w = _maps(par, h)[2]
    total = 1 << (n - 1)
    full = (1 << n) - 1
    shifts = np.arange(n - 1, -1, -1, dtype=np.int64)
    out = []
    for start in range(0, total, _CHUNK):
        codes = np.arange(start, min(total, start + _CHUNK), dtype=np.int64)
        bits = (codes[:, None] >> shifts[None, :]) & 1
        images = bits @ w.T                               # (tuples, maps)
        best = np.minimum(images.min(axis=1), (images ^ full).min(axis=1))
        out.extend(int(c) for c in codes[np.minimum(best, codes) == codes])
    return out


def enumerate_cell(par, h, *, sweep: bool) -> List[Canon]:
    """The orderings of the cell ``h`` (MAG-SPEC §3.4): a sweep cell lists the tuples whose own lattice is ``h``
    and that are their own canonical form; a fixed cell lists one ordering per distinct canonical form, the first
    survivor of the first pass in tuple order."""
    from mace.magnetic import cells
    h = cells.hnf(h)
    n = len(_cell(par, h).sites)
    out: List[Canon] = []
    seen = set()
    for code in _first_pass(par, h):
        s = _signs(code, n)
        c = canonical(par, h, s)
        if sweep:
            if c.H == h and c.signs == s:
                out.append(c)
        elif c.key not in seen:
            seen.add(c.key)
            out.append(c)
    return out


def first_pass_canons(par, h) -> List[Canon]:
    """The canonical forms of every survivor of the first pass (duplicates kept: the test of CM-01)."""
    from mace.magnetic import cells
    h = cells.hnf(h)
    n = len(_cell(par, h).sites)
    return [canonical(par, h, _signs(code, n)) for code in _first_pass(par, h)]


def _cycles(perm: Sequence[int]) -> List[int]:
    seen = set()
    out = []
    for s in range(len(perm)):
        if s in seen:
            continue
        length, t = 0, s
        while t not in seen:
            seen.add(t)
            t = perm[t]
            length += 1
        out.append(length)
    return out


def count(par, h) -> int:
    """Burnside with the flip over the operations that keep the cell (MAG-SPEC §3.4): exact for a sweep cell and a
    fixed cell every rotation keeps, an upper bound otherwise. The ferromagnetic state is counted."""
    from mace.magnetic import cells
    perms = _keeping(par, cells.hnf(h))
    total = 0
    for p in perms:
        cyc = _cycles(p)
        c = len(cyc)
        total += (1 << c) + ((1 << c) if all(x % 2 == 0 for x in cyc) else 0)
    q, rest = divmod(total, 2 * len(perms))
    if rest:
        raise ValueError("the site permutations are not a group")
    return q


# --- classes, order, ids ------------------------------------------------------------------------------------

def _moments(par, h) -> List[float]:
    return [par.moment(par.magnetic[r]) for r, _ in _cell(par, h).sites]


def classify(par, c: Canon) -> Tuple[str, float]:
    """(class, net moment over the magnetic cell in μB)."""
    net = sum(s * m for s, m in zip(c.signs, _moments(par, c.H)))
    if all(s > 0 for s in c.signs):
        return "ferromagnetic", net
    # the moments are rounded to 0.01 μB, so the net is a whole number of hundredths: rounded, 3.00 - 2.99 is
    # 0.01 and not the 0.00999... of floating point
    return ("antiferromagnetic" if abs(round(net, 6)) < _ZERO_NET else "ferrimagnetic"), net


def _reduce_rows(h, v):
    """``cells.reduce`` on every row of the integer array ``v``."""
    import numpy as np
    v = np.array(v, dtype=np.int64)
    for k in (2, 1, 0):
        q = np.floor_divide(v[:, k], h[k][k])
        v -= q[:, None] * np.asarray(h[k], dtype=np.int64)[None, :]
    return v


#: (id of the parent, h) -> (the parent, the (k, j) index arrays of the first three shells)
_PAIRS: Dict[Any, Any] = {}


def _shell_pairs(par, h):
    """The site pairs (k, j) of the first three distance shells of the magnetic sublattice on the cell ``h``,
    one index array pair per shell (pattern-independent: computed once per cell). Each site k of the cell counts
    every neighbor j it has within the shell, as many times as it has it."""
    import numpy as np
    from mace.magnetic import cells
    key = (id(par), h)
    hit = _PAIRS.get(key)
    if hit is not None and hit[0] is par:
        return hit[1]
    lat = np.asarray(par.lattice, float)
    d = par.periodicity
    src = _cell(par, h)
    nmag = len(par.magnetic)
    frac = np.asarray([par.fractions[a] for a in par.magnetic], float)
    u, red = cells.reduced_basis(lat, d)
    inv_red = np.linalg.inv(red)
    recip = inv_red.T
    vecs = np.asarray(src.vecs, dtype=np.int64)
    lengths = [float(np.linalg.norm(red[k])) for k in range(d)]
    radius = 1.05 * max(min(lengths), 1e-6)
    out = None
    for _ in range(40):
        n = [int(np.ceil(radius * np.linalg.norm(recip[k]))) + 1 if k < d else 0 for k in range(3)]
        grid = np.asarray(list(itertools.product(range(-n[0], n[0] + 1), range(-n[1], n[1] + 1),
                                                 range(-n[2], n[2] + 1))), dtype=np.int64)
        ks, js, ds = [], [], []
        for r1 in range(nmag):
            for r2 in range(nmag):
                d0 = (frac[r2] - frac[r1]) @ lat
                s0 = np.zeros(3, dtype=np.int64)
                x = d0 @ inv_red
                s0[:d] = np.round(x[:d]).astype(np.int64)
                vec = (d0 - s0 @ red)[None, :] + grid @ red
                dist = np.linalg.norm(vec, axis=1)
                keep = (dist > 1e-6) & (dist <= radius)
                if not keep.any():
                    continue
                delta = (grid[keep] - s0[None, :]) @ u                       # parent translations t - t0
                dist = dist[keep]
                for t0 in vecs:
                    t = _reduce_rows(h, delta + t0[None, :])
                    j = r2 * src.n + (t[:, 0] * h[1][1] + t[:, 1]) * h[2][2] + t[:, 2]
                    k = r1 * src.n + (t0[0] * h[1][1] + t0[1]) * h[2][2] + t0[2]
                    ks.append(np.full(len(j), k, dtype=np.int64))
                    js.append(j)
                    ds.append(dist)
        if ks:
            kk, jj, dd = np.concatenate(ks), np.concatenate(js), np.concatenate(ds)
            order = np.argsort(dd, kind="stable")
            kk, jj, dd = kk[order], jj[order], dd[order]
            shells = []
            start = 0
            for i in range(1, len(dd) + 1):
                if i == len(dd) or dd[i] - dd[i - 1] > 1e-3:
                    shells.append((kk[start:i], jj[start:i]))
                    start = i
                    if len(shells) == 3:
                        break
            if len(shells) == 3:
                out = shells
                break
        if radius > 1e4:
            out = []
            break
        radius *= 1.5
    if len(_PAIRS) > 512:
        _PAIRS.clear()
    _PAIRS[key] = (par, out)
    return out


def _antiparallel(par, c: Canon) -> Tuple[float, float, float]:
    """The fraction of antiparallel pairs in the first, second and third neighbor shells of the magnetic
    sublattice (a pattern invariant)."""
    import numpy as np
    lat = np.asarray(par.lattice, float)
    src = _cell(par, c.H)
    if not src.sites:
        return (0.0, 0.0, 0.0)
    if par.periodicity == 0:
        pos = np.asarray([[par.fractions[par.magnetic[r]][k] + t[k] for k in range(3)] for r, t in src.sites],
                         float)
        cart = pos @ lat
        dist = np.linalg.norm(cart[:, None, :] - cart[None, :, :], axis=2)
        signs = np.asarray(c.signs)
        off = ~np.eye(len(cart), dtype=bool)
        found = _shells(dist[off], (signs[:, None] * signs[None, :])[off], need=3, partial=True)
        return tuple(found) + (0.0,) * (3 - len(found))
    shells = _shell_pairs(par, c.H)
    if not shells:
        return (0.0, 0.0, 0.0)
    s = np.asarray(c.signs, dtype=np.int64)
    out = [float((s[k] * s[j] < 0).sum()) / float(len(k)) for k, j in shells]
    return tuple(out + [0.0] * (3 - len(out)))


def _shells(dists, prods, need: int = 3, partial: bool = False):
    """The antiparallel fraction of the first ``need`` distance shells (distances clustered within 1e-3 Å); None
    when fewer shells than ``need`` were found."""
    import numpy as np
    if len(dists) == 0:
        return () if partial else None
    order = np.argsort(dists, kind="stable")
    d = dists[order]
    p = prods[order]
    out = []
    start = 0
    for i in range(1, len(d) + 1):
        if i == len(d) or d[i] - d[i - 1] > 1e-3:
            out.append(float((p[start:i] < 0).sum()) / float(i - start))
            start = i
            if len(out) == need:
                return tuple(out)
    return tuple(out) if partial else None


def _sort_key(entry: Mapping[str, Any], ops: int):
    c = entry["canon"]
    return (c.multiple, -ops, -min(entry["up"], entry["down"]), tuple(-round(x, 4) for x in entry["fractions"]),
            (tuple(x for row in c.H for x in row), _code(c.signs)))


def _fingerprint(cls: str, multiple: int, ops: int, per_element: Sequence[Tuple[str, int, int]],
                 fractions: Sequence[float]) -> str:
    text = "|".join([cls, str(multiple), str(ops), ",".join("%s:%d/%d" % e for e in per_element),
                     ",".join("%.4f" % round(x, 4) for x in fractions)])
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:8]


# --- the search ---------------------------------------------------------------------------------------------

@dataclasses.dataclass
class Result:
    """The answer of ``search`` (MAG-SPEC §6.3 without the texts, which MAG-b adds)."""
    parent: Dict[str, Any]
    asks: List[str]
    sites: Any
    search: Dict[str, Any]
    orderings: List[Dict[str, Any]]
    counts: Dict[str, int]
    capped: List[Dict[str, Any]]
    blocked: List[Dict[str, Any]]
    more_at_2x: int = 0
    without_moments: Optional[Dict[str, Any]] = None
    times: Dict[str, float] = dataclasses.field(default_factory=dict)


def _marked(structure, table):
    return dataclasses.replace(structure, magmoms=tuple(float(m) for m in table.moments))


def _entry(par, c: Canon) -> Dict[str, Any]:
    from mace.magnetic import sites as sites_mod
    cls, net = classify(par, c)
    up = sum(1 for s in c.signs if s > 0)
    per: Dict[str, List[int]] = {}
    for (r, _), s in zip(_cell(par, c.H).sites, c.signs):
        sym = sites_mod.symbol(par.numbers[par.magnetic[r]])
        per.setdefault(sym, [0, 0])[0 if s > 0 else 1] += 1
    return {"canon": c, "cls": cls, "net": net, "up": up, "down": len(c.signs) - up,
            "per_element": tuple((k, v[0], v[1]) for k, v in sorted(per.items())),
            "fractions": _antiparallel(par, c)}


def _cell_structure(par, c: Canon, flip: int = 1):
    """The magnetic cell with signed moments (atoms in the order the file will have) and the per-atom signs and
    sizes."""
    import dataclasses as dc
    from mace.magnetic import cells
    st, site_map = cells.supercell(par, c.H)
    rank = _rank(par)
    src = _cell(par, c.H)
    signs, sizes = [], []
    for i, t in site_map:
        if i in rank:
            s = c.signs[src.index(rank[i], t)] * flip
            signs.append(s)
            sizes.append(par.moment(i))
        else:
            signs.append(0)
            sizes.append(0.0)
    st = dc.replace(st, magmoms=tuple(float(s * m) + 0.0 for s, m in zip(signs, sizes)))
    return st, signs, sizes


def _finish(par, entries, code, symprec, parent_ops, times, describe_it=True):
    """symmetry.of on the listed entries, the final order and the ordering dicts (without ids)."""
    from mace.magnetic import describe as describe_mod
    from mace.magnetic import symmetry
    t0 = time.perf_counter()
    for e in entries:
        st, signs, sizes = _cell_structure(par, e["canon"])
        e["structure"] = st
        e["neutral"] = symmetry.of(st, signs, sizes, None, symprec=symprec, parent=parent_ops)
        if code is None or symmetry.same_typing(st.numbers, signs, sizes, code):
            e["shown"] = e["neutral"]           # the code types the atoms as the neutral typing does: one call
        else:
            e["shown"] = symmetry.of(st, signs, sizes, code, symprec=symprec, parent=parent_ops)
    times["spglib"] = times.get("spglib", 0.0) + time.perf_counter() - t0
    entries.sort(key=lambda e: _sort_key(e, e["neutral"]["operations"]))
    out = []
    for e in entries:
        c = e["canon"]
        o = {"id": None, "cls": e["cls"],
             "fingerprint": _fingerprint(e["cls"], c.multiple, e["neutral"]["operations"], e["per_element"],
                                         e["fractions"]),
             "key": c.key, "multiple": c.multiple, "cell": [list(row) for row in c.H], "structure": e["structure"],
             "signs": list(c.signs), "up": e["up"], "down": e["down"], "net_mub": round(e["net"], 4) + 0.0,
             "compensated": c.compensated if e["cls"] == "antiferromagnetic" else None,
             "symmetry": dict(e["shown"]), "operations": e["neutral"]["operations"], "stab": c.stab,
             "fractions": list(e["fractions"]), "canon": c, "description": ""}
        if describe_it:
            o["description"] = describe_mod.describe(par, o)
        out.append(o)
    return out


def _number(out: List[Dict[str, Any]]) -> None:
    counter: Dict[str, int] = {}
    for o in out:
        if o["cls"] == "ferromagnetic":
            o["id"] = "FM"
            continue
        counter[o["cls"]] = counter.get(o["cls"], 0) + 1
        o["id"] = "%s-%d" % (_PREFIX[o["cls"]], counter[o["cls"]])


def _canons_for(par, choice, times, capped, search_info):
    """The canonical orderings of the choice (sweep or fixed), or None when a fixed cell is over the cap."""
    from mace.magnetic import cells
    nmag = len(par.magnetic)
    canons: List[Canon] = []
    t0 = time.perf_counter()
    if choice.kind == "sweep":
        multiples, skipped, shape_counts = [], [], {}
        for k in range(1, choice.multiple + 1):
            if k * nmag > MAX_SITES:
                skipped.append(k)
                continue
            if skipped:
                skipped.append(k)
                continue
            reps = cells.shapes(par, k)
            multiples.append(k)
            shape_counts[str(k)] = len(reps)
            for h in reps:
                canons.extend(enumerate_cell(par, h, sweep=True))
        search_info.update({"cell": choice.text, "multiples": multiples, "shapes": shape_counts,
                            "skipped": skipped})
        if skipped:
            capped.append({"reason": "sweep_cut", "searched": max(multiples) if multiples else 0,
                           "skipped": list(skipped), "sites": MAX_SITES})
    else:
        h = cells.opened_cell(par, choice)
        k = cells.det(h)
        search_info.update({"cell": choice.text, "multiples": [k], "shapes": {str(k): 1}, "skipped": [],
                            "matrix": [list(r) for r in h]})
        n = k * nmag
        if n > MAX_SITES:
            capped.append({"reason": "too_many_sites", "sites": n, "count": count(par, h), "limit": MAX_SITES})
            times["tuples"] = time.perf_counter() - t0
            return None
        t1 = time.perf_counter()
        survivors = _first_pass(par, h)
        times["tuples"] = time.perf_counter() - t1
        t2 = time.perf_counter()
        seen = set()
        for code in survivors:
            c = canonical(par, h, _signs(code, n))
            if c.key not in seen:
                seen.add(c.key)
                canons.append(c)
        times["canonical"] = time.perf_counter() - t2
        return canons
    times["tuples"] = time.perf_counter() - t0
    return canons


def _user_signed(structure, table, moments) -> List[float]:
    """Signed starting moments per atom for a Custom pattern: the user's signed value where given, else the file's
    signed moment, else the table's size up."""
    from mace.magnetic import sites as sites_mod
    out = []
    labels = list(structure.labels) if structure.labels else [None] * structure.n_sites
    mags = list(structure.magmoms) if structure.magmoms else []
    for i, z in enumerate(structure.numbers):
        size = table.moments[i]
        found, value = sites_mod._user_value(moments, i, sites_mod.symbol(z), labels[i])
        sign = 1.0
        if found and isinstance(value, (int, float)) and not isinstance(value, bool) and value < 0:
            sign = -1.0
        elif not found and mags and mags[i] < 0:
            sign = -1.0
        out.append(sign * size)
    return out


def search(structure, *, order: str, cell: str = "this", supercell: Any = None,
           moments: Optional[Mapping[Any, Any]] = None, oxidation: Optional[Mapping[str, Any]] = None,
           symprec: float = 1e-5, code: Optional[str] = "crystal") -> Result:
    """The orderings of ``structure`` (MAG-SPEC §3.3 to §3.6). ``order``: "ferromagnetic", "antiferromagnetic",
    "ferrimagnetic", "custom" (``moments`` signed) or "all" (every class); ``cell``: "this", "2x", "4x" or
    "supercell" with ``supercell``. ``orderings`` holds the asked class (every class for "all"); ``counts`` every
    class of the search."""
    from mace.magnetic import cells
    from mace.magnetic import sites as sites_mod
    from mace.magnetic import symmetry
    if order not in CLASSES + ("custom", "all"):
        raise ValueError("the order is ferromagnetic, antiferromagnetic, ferrimagnetic, custom or all, not %r"
                         % (order,))
    times: Dict[str, float] = {}
    table = sites_mod.sites(structure, moments, oxidation=oxidation)
    asked = sites_mod.asks(structure, oxidation)
    marked = _marked(structure, table)
    if not table.magnetic_atoms():
        raise ValueError("no atom of this structure has a starting moment")
    if order == "custom":
        signed = _user_signed(structure, table, moments)
        return _custom(structure, table, asked, signed, cell, supercell, symprec, code, times)
    par = cells.parent(structure, table.marks(), symprec)
    group = symmetry.parent_group(marked, symprec)
    parent_ops = len(par.rotations) if par.periodicity else len(par.operations)
    choice = cells.in_frame(cells.parse_cell(cell, supercell), structure)
    if choice.kind == "sweep" and par.periodicity == 0:
        choice = cells.parse_cell("this")               # a molecule has no larger cells
    capped: List[Dict[str, Any]] = []
    blocked: List[Dict[str, Any]] = []
    info: Dict[str, Any] = {}
    if order == "ferromagnetic":
        fm = canonical(par, cells.IDENTITY, (1,) * len(par.magnetic))
        info.update({"cell": choice.text, "multiples": [1], "shapes": {"1": 1}, "skipped": []})
        listed = _finish(par, [_entry(par, fm)], code, symprec, parent_ops, times)
        _number(listed)
        return Result(_parent_info(group), asked, table, info, listed, {"ferromagnetic": 1}, capped, blocked, 0,
                      symmetry.without_moments(structure, symprec), times)
    canons = _canons_for(par, choice, times, capped, info)
    if canons is None:
        return Result(_parent_info(group), asked, table, info, [], {}, capped, blocked, 0,
                      symmetry.without_moments(structure, symprec), times)
    entries = [_entry(par, c) for c in canons]
    counts = {k: sum(1 for e in entries if e["cls"] == k) for k in CLASSES}
    listed_entries = []
    for k in CLASSES:
        group_k = [e for e in entries if e["cls"] == k]
        group_k.sort(key=lambda e: _sort_key(e, e["canon"].stab))
        if len(group_k) > MAX_LISTED:
            capped.append({"reason": "list_cut", "class": k, "count": len(group_k), "listed": MAX_LISTED})
            group_k = group_k[:MAX_LISTED]
        listed_entries.extend(group_k)
    by_class: Dict[str, List[Dict[str, Any]]] = {}
    for k in CLASSES:
        part = _finish(par, [e for e in listed_entries if e["cls"] == k], code, symprec, parent_ops, times)
        by_class[k] = part
    allout = by_class["ferromagnetic"] + by_class["antiferromagnetic"] + by_class["ferrimagnetic"]
    _number(allout)
    nmag_cell = len(par.magnetic) * (info["multiples"][0] if choice.kind != "sweep" else 1)
    if order in ("antiferromagnetic", "all") and not by_class["antiferromagnetic"]:
        if choice.kind != "sweep" and nmag_cell == 1:
            blocked.append({"reason": "no_afm_one_site", "element": sites_mod.symbol(par.numbers[par.magnetic[0]]),
                            "class": "antiferromagnetic"})
        elif len(par.magnetic) == 1 and choice.kind != "sweep":
            blocked.append({"reason": "no_afm_translation", "class": "antiferromagnetic"})
    if order in ("ferrimagnetic", "all") and not by_class["ferrimagnetic"] and \
            (by_class["antiferromagnetic"] or order == "ferrimagnetic"):
        blocked.append({"reason": "no_fim_equal", "class": "ferrimagnetic", "cell": choice.text,
                        "larger": choice.kind != "sweep" or (choice.multiple or 0) < 4})
    more = 0
    if choice.kind == "this" and order in ("antiferromagnetic", "ferrimagnetic") and par.periodicity:
        if 2 * len(par.magnetic) <= MAX_SITES:
            mine = set(o["key"] for o in by_class[order])
            sweep_info: Dict[str, Any] = {}
            extra = _canons_for(par, cells.parse_cell("2x"), {}, [], sweep_info) or []
            more = sum(1 for c in extra if classify(par, c)[0] == order and c.key not in mine)
    listed = allout if order == "all" else by_class[order]
    for o in listed:
        o.pop("canon", None)
    return Result(_parent_info(group), asked, table, info, listed, counts, capped, blocked, more,
                  symmetry.without_moments(structure, symprec), times)


def _parent_info(group: Mapping[str, Any]) -> Dict[str, Any]:
    return {"symbol": group["symbol"], "number": group["number"], "operations": group["operations"],
            "tolerance": group["tolerance"], "loose": group["loose"]}


def _custom(structure, table, asked, signed, cell, supercell, symprec, code, times) -> Result:
    """The one ordering CUSTOM on the opened cell (or the given supercell), flipped as a whole when its first
    magnetic atom is down."""
    import dataclasses as dc
    from mace.magnetic import cells
    from mace.magnetic import describe as describe_mod
    from mace.magnetic import symmetry
    par = cells.parent(structure, table.marks(), symprec)
    group = symmetry.parent_group(_marked(structure, table), symprec)
    parent_ops = len(par.rotations) if par.periodicity else len(par.operations)
    choice = cells.in_frame(cells.parse_cell(cell, supercell), structure)
    if choice.kind == "sweep":
        raise ValueError("a custom pattern is set on this cell or a supercell")
    mag_atoms = [i for i, m in enumerate(table.moments) if m > 0]
    flip = -1 if signed[mag_atoms[0]] < 0 else 1
    h = cells.opened_cell(par, choice)
    src = _cell(par, h)
    rank = _rank(par)
    # each site of the cell takes the sign of the opened atom it repeats
    by_parent: Dict[Tuple[int, Tuple[int, int, int]], int] = {}
    mh = cells.hnf(par.M)
    for i, (p, t) in enumerate(par.opened):
        by_parent[(p, cells.reduce(mh, t))] = i
    signs = []
    for r, t in src.sites:
        i = by_parent[(par.magnetic[r], cells.reduce(mh, t))]
        signs.append(1 if signed[i] * flip > 0 else -1)
    c = canonical(par, h, signs)
    cls, net = classify(par, c)
    # the structure: the cell as opened (or the supercell), the user's signs
    if choice.kind == "this":
        st = dc.replace(structure, magmoms=tuple(float(s * flip) + 0.0 for s in signed))
        csigns = [(1 if s * flip > 0 else -1) if table.moments[i] > 0 else 0 for i, s in enumerate(signed)]
        sizes = list(table.moments)
        cell_rows = [list(r) for r in par.M]
    else:
        st, site_map = cells.supercell(par, h)
        csigns, sizes = [], []
        for i, t in site_map:
            if i in rank:
                csigns.append(signs[src.index(rank[i], t)])
                sizes.append(par.moment(i))
            else:
                csigns.append(0)
                sizes.append(0.0)
        st = dc.replace(st, magmoms=tuple(float(s * m) + 0.0 for s, m in zip(csigns, sizes)))
        cell_rows = [list(r) for r in h]
    neutral = symmetry.of(st, csigns, sizes, None, symprec=symprec, parent=parent_ops)
    shown = neutral if code is None else symmetry.of(st, csigns, sizes, code, symprec=symprec, parent=parent_ops)
    entry = _entry(par, c)
    up = sum(1 for s in csigns if s > 0)
    down = sum(1 for s in csigns if s < 0)
    o = {"id": "CUSTOM", "cls": cls,
         "fingerprint": _fingerprint(cls, c.multiple, neutral["operations"], entry["per_element"],
                                     entry["fractions"]),
         "key": c.key, "multiple": c.multiple, "cell": cell_rows, "structure": st,
         "signs": [s for s in csigns if s], "up": up, "down": down,
         "net_mub": round(sum(s * m for s, m in zip(csigns, sizes)), 4) + 0.0,
         "compensated": c.compensated if cls == "antiferromagnetic" else None, "symmetry": dict(shown),
         "operations": neutral["operations"], "stab": c.stab, "fractions": list(entry["fractions"]),
         "flipped": flip < 0}
    o["description"] = describe_mod.describe(par, dict(o, cell=[list(r) for r in c.H], signs=list(c.signs)))
    info = {"cell": choice.text, "multiples": [cells.det(h)], "shapes": {str(cells.det(h)): 1}, "skipped": []}
    return Result(_parent_info(group), asked, table, info, [o], {cls: 1}, [], [], 0,
                  symmetry.without_moments(structure, symprec), times)


def find(structure, pattern: Sequence[float], *, moments: Optional[Mapping[Any, Any]] = None,
         symprec: float = 1e-5, up_to: int = 4) -> Optional[Tuple[str, str]]:
    """(id, cell choice) of the signed per-atom starting moments ``pattern`` in the smallest sweep (1x, 2x, 4x up
    to ``up_to``) that holds an ordering with the same ``key``, or None."""
    user = dict(moments or {})
    user.update({i + 1: float(p) for i, p in enumerate(pattern)})
    custom = search(structure, order="custom", moments=user, symprec=symprec, code=None)
    target = custom.orderings[0]
    if target["cls"] == "ferromagnetic":
        return ("FM", "1x")
    for n in (1, 2, 4):
        if n > up_to or n < target["multiple"]:
            continue
        res = search(structure, order=target["cls"], cell="%dx" % n, moments=user, symprec=symprec, code=None)
        for o in res.orderings:
            if o["key"] == target["key"]:
                return (o["id"], "%dx" % n)
        if any(c["reason"] == "sweep_cut" for c in res.capped):
            break
    return None
