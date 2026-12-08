"""Is the net a tool read from a file the net that was asked for?

A framework builder that finds a net's edges from distances (PORMAKE) can read another net than the file
describes and build on it under the name asked for. This module compares the graph the tool holds (its
*reading*) with the net's own record and answers one of three words:

- ``proven``: the reading is the net (``check``: an exact covering map onto the net's quotient graph was found
  and verified in integers); for a record that holds no graph the word is ``agrees`` (``check_sequences``: a
  consistent reading that has the record's coordination sequences; necessary for the net, not a proof of it);
- ``another net``: something every reading of the net has is missing (integers only: a node's coordination
  number, a repeated edge, the number of connected nets, the counts, the coordination sequences);
- ``undecided``: neither could be shown (no covering map found, a record or a reading that cannot be used, or
  any error inside the check).

Only ``proven`` (or ``agrees``) may be built on. No function here raises on its inputs: an exception inside a
check is ``undecided``.

A net is stored as its quotient graph, as in ``mace.analysis.topology``: ``n`` vertices and edges ``(u, v, t)``,
meaning u in cell 0 is joined to v in cell t. A reading is ``{"n": N, "types": [node type of each node],
"cn": [coordination number of each node type], "edges": [[u, v, [a, b, c]], ...]}`` with one ``edges`` row per
edge *slot* of the tool, so that two slots that join the same pair of nodes through the same translation are
seen.

The proof (``check``). The reading G has N = k·n nodes in its cell and the record P (EPINET's Systre key: the
quotient graph on a primitive cell) has n. G is P when an integer matrix A with \\|det A\\| = k and a map of G's
nodes w -> (vertex u_w of P, integer offset o_w) exist such that
(1) the pairs (u_w, o_w modulo A·Z³) of the N nodes are all different (the map is one-to-one),
(2) every edge (a, b, s) of G lands on an edge (u_a, u_b, A·s + o_b - o_a) of P, and
(3) G has k·m distinct edges, m being P's.
Then (w, t) -> (u_w, o_w + A·t) carries G's infinite net onto P's one-to-one (1; onto because both sides hold
k·n classes modulo A·Z³), edges to edges (2), and no edge of P is left out (3: an injective map between two sets
of k·m edge classes). The candidates for A and the map come from the barycentric placement of both graphs
(floating point; every isomorphism of nets without vertex collisions is affine in it, Delgado-Friedrichs and
O'Keeffe, Acta Cryst. A 59, 351 (2003)); conditions (1) to (3) are then checked in integers, so rounding can only
turn ``proven`` into ``undecided``, never the reverse.

Standard library at module level; NumPy and ``mace.analysis.topology`` are imported inside the functions.
"""
from __future__ import annotations

import itertools
from collections import Counter
from typing import Any, Dict, List, Mapping, NamedTuple, Optional, Sequence, Tuple

__all__ = ["PROVEN", "AGREES", "OTHER", "UNDECIDED", "SHELLS", "Verdict", "check", "check_sequences",
           "check_reading", "sequences", "components"]

PROVEN = "proven"
AGREES = "agrees"
OTHER = "another net"
UNDECIDED = "undecided"
#: shells of the coordination sequences compared (RCSR's and EPINET's ten)
SHELLS = 10

Edge = Tuple[int, int, Tuple[int, int, int]]


class Verdict(NamedTuple):
    """``status`` (PROVEN, AGREES, OTHER or UNDECIDED), the ``reason`` in a few words and ``k``: how many primitive
    cells of the record the reading's cell holds (0 when unknown)."""
    status: str
    reason: str
    k: int = 0


class _Unusable(Exception):
    """The reading or the record is not a graph in this module's form."""


def _canon(u: int, v: int, t: Sequence[int]) -> Edge:
    t = (int(t[0]), int(t[1]), int(t[2]))
    return min((int(u), int(v), t), (int(v), int(u), (-t[0], -t[1], -t[2])))


def _int(x: Any) -> int:
    if isinstance(x, bool) or not isinstance(x, int):
        raise _Unusable("not an integer")
    return x


def _slots(n: int, rows: Any) -> List[Edge]:
    """The edge rows as ``(u, v, t)`` with every index checked."""
    if not isinstance(rows, (list, tuple)):
        raise _Unusable("no edge list")
    out = []
    for row in rows:
        if not isinstance(row, (list, tuple)) or len(row) != 3 or not isinstance(row[2], (list, tuple)) \
                or len(row[2]) != 3:
            raise _Unusable("an edge is not (u, v, (a, b, c))")
        u, v = _int(row[0]), _int(row[1])
        t = (_int(row[2][0]), _int(row[2][1]), _int(row[2][2]))
        if not (0 <= u < n and 0 <= v < n):
            raise _Unusable("an edge names a node that does not exist")
        out.append((u, v, t))
    return out


def _reading(graph: Any) -> Tuple[int, List[int], List[int], List[Edge]]:
    if not isinstance(graph, Mapping):
        raise _Unusable("no graph")
    n = _int(graph.get("n"))
    if n < 1:
        raise _Unusable("no nodes")
    types = graph.get("types")
    if not isinstance(types, (list, tuple)) or len(types) != n:
        raise _Unusable("no node types")
    types = [_int(x) for x in types]
    cn = graph.get("cn")
    if not isinstance(cn, (list, tuple)):
        raise _Unusable("no coordination numbers")
    cn = [_int(x) for x in cn]
    if any(not 0 <= x < len(cn) for x in types):
        raise _Unusable("a node type without a coordination number")
    return n, types, cn, _slots(n, graph.get("edges"))


def _adjacency(n: int, edges: Sequence[Edge]) -> List[List[Tuple[int, Tuple[int, int, int]]]]:
    adj: List[List[Tuple[int, Tuple[int, int, int]]]] = [[] for _ in range(n)]
    for u, v, t in edges:
        adj[u].append((v, t))
        adj[v].append((u, (-t[0], -t[1], -t[2])))
    return adj


def _lattice_add(pivots: Dict[int, List[int]], vec: Sequence[int]) -> None:
    """Add an integer vector to a lattice kept in echelon form (``pivots``: leading column -> row)."""
    v = [int(x) for x in vec]
    for col in range(3):
        if v[col] == 0:
            continue
        row = pivots.get(col)
        if row is None:
            pivots[col] = v
            return
        while v[col] != 0:                       # Euclid on the leading column
            q = row[col] // v[col]
            row, v = v, [r - q * x for r, x in zip(row, v)]
        pivots[col] = row


def components(n: int, edges: Sequence[Edge]) -> int:
    """How many connected nets the quotient graph holds per cell; 0 when a part of it is not 3-periodic (or the
    graph is empty). 1 = one connected 3-periodic net. Every connected part of the quotient graph counts once for
    each class of the lattice modulo the translations of its closed walks: those classes are the interpenetrating
    copies that a lattice translation carries onto each other."""
    if n < 1:
        return 0
    adj = _adjacency(n, edges)
    count = 0
    pot: Dict[int, Tuple[int, int, int]] = {}
    for root in range(n):
        if root in pot:
            continue
        pot[root] = (0, 0, 0)
        stack = [root]
        pivots: Dict[int, List[int]] = {}
        while stack:
            w = stack.pop()
            pw = pot[w]
            for x, s in adj[w]:
                p = (pw[0] + s[0], pw[1] + s[1], pw[2] + s[2])
                if x not in pot:
                    pot[x] = p
                    stack.append(x)
                else:
                    d = (p[0] - pot[x][0], p[1] - pot[x][1], p[2] - pot[x][2])
                    if any(d):
                        _lattice_add(pivots, d)
        if len(pivots) < 3:
            return 0
        count += abs(pivots[0][0] * pivots[1][1] * pivots[2][2])
    return count


def sequences(n: int, edges: Sequence[Edge], shells: int = SHELLS) -> List[Tuple[int, ...]]:
    """The coordination sequence of every vertex (``mace.analysis.topology.PeriodicNet``'s, the one code path)."""
    from .topology import PeriodicNet
    g = PeriodicNet(n, edges)
    return [tuple(g.coordination_sequence(v, shells)) for v in range(n)]


def _why(exc: BaseException) -> str:
    text = str(exc) if isinstance(exc, _Unusable) else f"{type(exc).__name__}: {exc}"
    return text.splitlines()[0][:120] if text else type(exc).__name__


def _self_check(n: int, types: Sequence[int], cn: Sequence[int], slots: Sequence[Edge],
                copies: Optional[int]) -> Optional[Verdict]:
    degree = [0] * n
    for u, v, t in slots:
        if u == v and not any(t):
            return Verdict(OTHER, "an edge joins a node to itself")
        degree[u] += 1
        degree[v] += 1
    for v in range(n):
        if degree[v] != cn[types[v]]:
            return Verdict(OTHER, f"a node with {degree[v]} edges where its type has {cn[types[v]]}")
    distinct = {_canon(*e) for e in slots}
    if len(distinct) != len(slots):
        return Verdict(OTHER, f"{len(slots) - len(distinct)} edge slots repeat another edge")
    parts = components(n, sorted(distinct))
    if parts == 0:
        return Verdict(OTHER, "not a 3-periodic net")
    if copies is None and parts < 2:
        return Verdict(OTHER, "one net where the name says interpenetrating copies")
    if copies is not None and parts != copies:
        return Verdict(OTHER, f"{parts} separate nets where the net is {copies}")
    return None


def check_reading(graph: Any, *, copies: Optional[int] = 1) -> Verdict:
    """What a reading must hold whatever the net is: every node has its type's coordination number, no two edge
    slots are the same edge, no edge joins a node to itself in the same cell, and the whole is ``copies`` connected
    3-periodic nets (1; ``None``: two or more, for a net that is interpenetrating copies by its name).
    AGREES when it does, OTHER when it does not, UNDECIDED for a reading that is not a graph. AGREES here says
    only that the reading is consistent, not which net it is."""
    try:
        n, types, cn, slots = _reading(graph)
        bad = _self_check(n, types, cn, slots, copies)
        return bad if bad is not None else Verdict(AGREES, "a consistent reading; no record to compare with")
    except Exception as exc:  # boundary: any error inside a check is "undecided" (never built on), named in the reason
        return Verdict(UNDECIDED, _why(exc))


def check_sequences(graph: Any, record: Any, *, shells: int = SHELLS, copies: Optional[int] = 1) -> Verdict:
    """A reading against a record that holds no graph, only the coordination sequences of the net's vertex classes
    (RCSR's table): AGREES when the reading passes ``check_reading`` and the set of its nodes' sequences is the
    record's (to the record's shortest length, at most ``shells``); OTHER when it fails either; UNDECIDED when the
    reading or the record cannot be used. AGREES is necessary for the net, not a proof of it."""
    try:
        n, types, cn, slots = _reading(graph)
        bad = _self_check(n, types, cn, slots, copies)
        if bad is not None:
            return bad
        want = _record_sequences(record)
        depth = min(shells, min(len(s) for s in want))
        if depth < 3:
            raise _Unusable("the record's sequences are too short")
        got = {s[:depth] for s in sequences(n, slots, depth)}
        if got != {s[:depth] for s in want}:
            return Verdict(OTHER, "other coordination sequences than the record's")
        return Verdict(AGREES, f"the record's coordination sequences to {depth} shells")
    except Exception as exc:  # boundary: as check_reading's
        return Verdict(UNDECIDED, _why(exc))


def _record_sequences(record: Any) -> List[Tuple[int, ...]]:
    if not isinstance(record, (list, tuple)) or not record:
        raise _Unusable("no record")
    out = []
    for s in record:
        if not isinstance(s, (list, tuple)) or not s:
            raise _Unusable("the record holds no sequences")
        out.append(tuple(_int(x) for x in s))
    return out


def check(graph: Any, vertices: Any, edges: Any, *, shells: int = SHELLS) -> Verdict:
    """A reading against the net's own quotient graph (``vertices``, ``edges``: EPINET's Systre key): PROVEN when
    an exact covering map exists (the module text), OTHER when the reading lacks something every reading of the
    net has, UNDECIDED otherwise."""
    try:
        n, types, cn, slots = _reading(graph)
        bad = _self_check(n, types, cn, slots, 1)
        if bad is not None:
            return bad
        n_key = _int(vertices)
        if n_key < 1:
            raise _Unusable("the record has no vertices")
        key = sorted({_canon(*e) for e in _slots(n_key, edges)})
        if any(u == v and not any(t) for u, v, t in key) or components(n_key, key) != 1:
            raise _Unusable("the record is not one connected 3-periodic net")
        if n % n_key:
            return Verdict(OTHER, f"{n} nodes, not a multiple of the net's {n_key}")
        k = n // n_key
        mine = sorted({_canon(*e) for e in slots})
        if len(mine) != k * len(key):
            return Verdict(OTHER, f"{len(mine)} edges where {k} cells of the net hold {k * len(key)}", k)
        seq_g, seq_p = sequences(n, mine, shells), sequences(n_key, key, shells)
        if Counter(seq_g) != Counter({s: c * k for s, c in Counter(seq_p).items()}):
            return Verdict(OTHER, "other coordination sequences than the net's", k)
        if _find_cover(n, mine, seq_g, n_key, key, seq_p, k) is None:
            return Verdict(UNDECIDED, "no covering map onto the net was found", k)
        return Verdict(PROVEN, f"an exact {k}-fold cover of the net", k)
    except Exception as exc:  # boundary: as check_reading's
        return Verdict(UNDECIDED, _why(exc))


# --- the covering map ------------------------------------------------------------------------------------------------

def _det(a: Sequence[Sequence[int]]) -> int:
    return (a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1]) - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
            + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0]))


def _adjugate(a: Sequence[Sequence[int]]) -> List[List[int]]:
    return [[a[(j + 1) % 3][(i + 1) % 3] * a[(j + 2) % 3][(i + 2) % 3]
             - a[(j + 1) % 3][(i + 2) % 3] * a[(j + 2) % 3][(i + 1) % 3] for j in range(3)] for i in range(3)]


def _apply(a: Sequence[Sequence[int]], v: Sequence[int]) -> Tuple[int, int, int]:
    return (a[0][0] * v[0] + a[0][1] * v[1] + a[0][2] * v[2], a[1][0] * v[0] + a[1][1] * v[1] + a[1][2] * v[2],
            a[2][0] * v[0] + a[2][1] * v[1] + a[2][2] * v[2])


def _is_cover(n: int, edges: Sequence[Edge], n_key: int, key: Sequence[Edge], a: Sequence[Sequence[int]],
              image: Sequence[Tuple[int, Sequence[int]]]) -> bool:
    """Conditions (1) to (3) of the module text, in integers: ``a`` is the 3×3 integer matrix that carries the
    reading's lattice into the record's, ``image[w] = (u_w, o_w)``; ``edges`` and ``key`` are distinct edges."""
    if n < 1 or n_key < 1 or n % n_key or len(image) != n:
        return False
    k = n // n_key
    d = abs(_det(a))
    if d != k:
        return False
    key_set = {_canon(*e) for e in key}
    mine = {_canon(*e) for e in edges}
    if len(key_set) != len(key) or len(mine) != len(edges) or len(mine) != k * len(key_set):       # (3)
        return False
    adj = _adjugate(a)
    cosets = set()
    for u, o in image:
        if not 0 <= u < n_key:
            return False
        c = _apply(adj, o)                       # o is in a·Z³ exactly when adj(a)·o is 0 modulo det a
        cosets.add((u, c[0] % d, c[1] % d, c[2] % d))
    if len(cosets) != n:                                                                           # (1)
        return False
    for u, v, s in mine:                                                                           # (2)
        (pu, ou), (pv, ov) = image[u], image[v]
        t = _apply(a, s)
        if _canon(pu, pv, (t[0] + ov[0] - ou[0], t[1] + ov[1] - ou[1], t[2] + ov[2] - ou[2])) not in key_set:
            return False
    return True


def _barycentric(n: int, edges: Sequence[Edge]):
    """Every vertex at the mean of its neighbors, vertex 0 at the origin (fractional coordinates)."""
    import numpy as np
    lap = np.zeros((n, n))
    rhs = np.zeros((n, 3))
    for u, v, t in edges:
        lap[u, u] += 1.0
        lap[v, v] += 1.0
        lap[u, v] -= 1.0
        lap[v, u] -= 1.0
        rhs[u] += t
        rhs[v] -= t
    x = np.zeros((n, 3))
    if n > 1:
        x[1:] = np.linalg.solve(lap[1:, 1:], rhs[1:])
    return x


def _steps(v: int, adj, x, seq):
    """The one- and two-step walks from ``v`` as ``(class, vector)``: the class is what an isomorphism keeps (the
    coordination sequences of the vertices on the walk), the vector the barycentric displacement."""
    import numpy as np
    out = []
    for w, s in adj[v]:
        d1 = x[w] + np.array(s, float) - x[v]
        out.append(((seq[w],), d1))
        for w2, s2 in adj[w]:
            d2 = x[w2] + np.array(s, float) + np.array(s2, float) - x[v]
            if np.abs(d2).max() > 1e-9:
                out.append(((seq[w], seq[w2]), d2))
    return out


#: candidate frames tried before the search gives up (each costs one small matrix product)
_MAX_TRIES = 2_000_000


def _find_cover(n: int, edges: Sequence[Edge], seq_g: Sequence[Tuple[int, ...]], n_key: int, key: Sequence[Edge],
                seq_p: Sequence[Tuple[int, ...]], k: int) -> Optional[Tuple[List[List[int]], List[Any]]]:
    """A matrix and a node map that ``_is_cover`` accepts, or None. Three independent walks from one node of the
    reading are matched with walks of the same class from every vertex of the record with that node's sequence;
    each match fixes an affine map, which is kept when it is integral, has determinant ±k and passes
    ``_is_cover``."""
    import numpy as np
    adj_g, adj_p = _adjacency(n, edges), _adjacency(n_key, key)
    xg, xp = _barycentric(n, edges), _barycentric(n_key, key)
    frac_p = xp - np.floor(xp)
    frame = None
    for v in sorted(range(n), key=lambda i: (len(adj_g[i]), i)):          # few neighbors: few candidates
        walks = sorted(_steps(v, adj_g, xg, seq_g), key=lambda w: len(w[0]))
        vecs = [w[1] for w in walks]
        for tri in itertools.combinations(range(len(walks)), 3):
            dmat = np.array([vecs[i] for i in tri]).T
            if abs(np.linalg.det(dmat)) > 1e-6:
                frame = (v, [walks[i][0] for i in tri], np.linalg.inv(dmat))
                break
        if frame is not None:
            break
    if frame is None:
        return None
    v, classes, dinv = frame
    tries = 0
    for u0 in range(n_key):
        if seq_p[u0] != seq_g[v]:
            continue
        walks = _steps(u0, adj_p, xp, seq_p)
        pools = [[w[1] for w in walks if w[0] == c] for c in classes]
        for trip in itertools.product(*pools):
            tries += 1
            if tries > _MAX_TRIES:
                return None
            amat = np.array(trip).T @ dinv
            around = np.round(amat)
            if np.abs(amat - around).max() > 1e-6:
                continue
            a = [[int(around[i, j]) for j in range(3)] for i in range(3)]
            if abs(_det(a)) != k:
                continue
            y = (xg - xg[v]) @ around.T + xp[u0]                      # where each node of the reading lands
            fy = y - np.floor(y)
            image: Optional[List[Any]] = []
            for w in range(n):
                diff = frac_p - fy[w]
                diff -= np.round(diff)
                miss = np.abs(diff).max(axis=1)
                u = int(np.argmin(miss))
                if miss[u] > 1e-6:
                    image = None
                    break
                o = np.round(y[w] - xp[u])
                image.append((u, (int(o[0]), int(o[1]), int(o[2]))))
            if image is not None and _is_cover(n, edges, n_key, key, a, image):
                return a, image
    return None
