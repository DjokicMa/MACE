"""``mace.analysis.netcover``: is the graph a builder read from a net file the net that was asked for?

Every graph here is written by hand (or from textbook coordinates) and every expected value has a source that is
not the code under test (VERIFY_RULES V2):

- ``pcu``: one vertex joined to its six lattice neighbors; ``dia``: two vertices, each joined to four of the other
  kind (diamond's primitive cell). Their coordination sequences are RCSR's (``mace/analysis/rcsr_data``, read in
  ``test_the_literals_are_rcsrs``) and, for pcu, EPINET's sqc1 page: 6, 18, 38, 66, 102, 146, 198, 258, 326, 402.
- "The same net" in another cell is the same infinite graph by construction (a change of lattice basis, a doubled
  cell, diamond's conventional cell from its textbook coordinates), so the answer must be "proven".
- "Another net" cases break something every reading of the net has, stated in each case's comment; where the
  argument is a coordination sequence, the test counts the shell with its own breadth-first search (``_shells``).
"""
import math

import pytest

from mace.analysis import netcover as nc

PCU_CS = (6, 18, 38, 66, 102, 146, 198, 258, 326, 402)
DIA_CS = (4, 12, 24, 42, 64, 92, 124, 162, 204, 252)

# the records (quotient graphs on a primitive cell)
PCU = (1, [(0, 0, (1, 0, 0)), (0, 0, (0, 1, 0)), (0, 0, (0, 0, 1))])
DIA = (2, [(0, 1, (0, 0, 0)), (0, 1, (1, 0, 0)), (0, 1, (0, 1, 0)), (0, 1, (0, 0, 1))])


def _reading(n, edges, cn, types=None):
    return {"n": n, "types": list(types) if types is not None else [0] * n, "cn": list(cn),
            "edges": [[u, v, list(t)] for u, v, t in edges]}


def _shells(n, edges, v, shells):
    """Coordination sequence by breadth-first search on (vertex, cell), written here (not the module's)."""
    adj = [[] for _ in range(n)]
    for a, b, t in edges:
        adj[a].append((b, tuple(t)))
        adj[b].append((a, tuple(-x for x in t)))
    seen = {(v, (0, 0, 0))}
    front, out = list(seen), []
    for _ in range(shells):
        nxt = []
        for w, t in front:
            for x, s in adj[w]:
                key = (x, (t[0] + s[0], t[1] + s[1], t[2] + s[2]))
                if key not in seen:
                    seen.add(key)
                    nxt.append(key)
        out.append(len(nxt))
        front = nxt
    return tuple(out)


# pcu with the cell doubled along x: a at x = 0, b at x = 1/2; a-b inside the cell, b-a into the next cell, and each
# keeps its own neighbors along y and z. Two cells of pcu: k = 2.
PCU_DOUBLED = [(0, 1, (0, 0, 0)), (1, 0, (1, 0, 0)), (0, 0, (0, 1, 0)), (0, 0, (0, 0, 1)),
               (1, 1, (0, 1, 0)), (1, 1, (0, 0, 1))]


def _dia_conventional():
    """Diamond's conventional cell from its textbook coordinates: the face-centered points and the same shifted by
    (1/4, 1/4, 1/4); each shifted atom is bonded to the four face-centered atoms at (-1/4, -1/4, -1/4),
    (1/4, 1/4, -1/4), (1/4, -1/4, 1/4) and (-1/4, 1/4, 1/4) from it. 8 vertices, 16 edges: four primitive cells
    (k = 4)."""
    fcc = [(0.0, 0.0, 0.0), (0.0, 0.5, 0.5), (0.5, 0.0, 0.5), (0.5, 0.5, 0.0)]
    pos = fcc + [tuple(x + 0.25 for x in p) for p in fcc]
    edges = []
    for i in range(4, 8):
        for d in ((-0.25, -0.25, -0.25), (0.25, 0.25, -0.25), (0.25, -0.25, 0.25), (-0.25, 0.25, 0.25)):
            q = tuple(pos[i][c] + d[c] for c in range(3))
            t = tuple(math.floor(x + 1e-9) for x in q)
            f = tuple(round(q[c] - t[c], 6) for c in range(3))
            j = [m for m, p in enumerate(fcc) if all(abs(p[c] - f[c]) < 1e-6 for c in range(3))][0]
            edges.append((i, j, t))
    return edges


def test_the_literals_are_rcsrs():
    from mace.analysis import rcsr
    rows = {r["name"]: r for r in rcsr.bundled() if int(r.get("dims", 3)) == 3}
    if not rows:
        pytest.skip("the bundled RCSR table cannot be read (no lzma)")
    assert [tuple(s[:10]) for s in rows["pcu"]["cs"]] == [PCU_CS]
    assert [tuple(s[:10]) for s in rows["dia"]["cs"]] == [DIA_CS]
    assert _shells(*PCU, 0, 10) == PCU_CS and _shells(*DIA, 0, 10) == DIA_CS
    assert _shells(8, _dia_conventional(), 0, 10) == DIA_CS and _shells(8, _dia_conventional(), 5, 10) == DIA_CS


# --- proven --------------------------------------------------------------------------------------------------------

def test_the_net_itself_is_proven():
    v = nc.check(_reading(*PCU, cn=[6]), *PCU)
    assert (v.status, v.k) == (nc.PROVEN, 1)
    v = nc.check(_reading(*DIA, cn=[4]), *DIA)
    assert (v.status, v.k) == (nc.PROVEN, 1)


def test_pcu_in_another_basis_is_proven():
    # the lattice basis (1,0,0), (1,1,0), (1,1,1) has determinant 1: the same lattice, so the same net
    g = _reading(1, [(0, 0, (1, 0, 0)), (0, 0, (1, 1, 0)), (0, 0, (1, 1, 1))], cn=[6])
    v = nc.check(g, *PCU)
    assert (v.status, v.k) == (nc.PROVEN, 1)
    # and with the edges written backwards and in another order
    g = _reading(1, [(0, 0, (-1, -1, -1)), (0, 0, (1, 0, 0)), (0, 0, (-1, -1, 0))], cn=[6])
    assert nc.check(g, *PCU).status == nc.PROVEN


def test_larger_cells_of_the_net_are_proven():
    v = nc.check(_reading(2, PCU_DOUBLED, cn=[6]), *PCU)
    assert (v.status, v.k) == (nc.PROVEN, 2)
    v = nc.check(_reading(8, _dia_conventional(), cn=[4]), *DIA)
    assert (v.status, v.k) == (nc.PROVEN, 4)
    # two node types with the same coordination number (a reader may split one vertex class)
    v = nc.check(_reading(2, PCU_DOUBLED, cn=[6, 6], types=[0, 1]), *PCU)
    assert v.status == nc.PROVEN


# --- another net ---------------------------------------------------------------------------------------------------

def test_the_right_slot_count_with_a_repeated_edge_is_another_net():
    # 2 nodes and 6 edge slots, as two cells of pcu (PB-EPI's guard, which counted slots, passed this): but the
    # slot from b into the next cell repeats the a-b edge inside the cell, so the net has 5 edges and its chain
    # along x is broken into pairs
    edges = list(PCU_DOUBLED)
    edges[1] = (0, 1, (0, 0, 0))
    assert len(edges) + 2 == 2 * (1 + 3)                       # the old guard's arithmetic holds
    v = nc.check(_reading(2, edges, cn=[6]), *PCU)
    assert v.status == nc.OTHER and "repeat" in v.reason
    assert nc.check_sequences(_reading(2, edges, cn=[6]), [PCU_CS]).status == nc.OTHER
    # the same edge written from its other end is still the same edge
    edges[1] = (1, 0, (0, 0, 0))
    assert nc.check(_reading(2, edges, cn=[6]), *PCU).status == nc.OTHER


def test_right_counts_with_one_edge_through_another_translation_is_another_net():
    # two cells of pcu, but b's edge along y goes to the b of the cell at (1, 1, 0) instead of (0, 1, 0): 2 nodes,
    # 6 distinct edges, every node 6-connected, one connected net. In pcu a vertex has 18 second neighbors; here it
    # has 20 (the squares through that edge are open), so it is not pcu
    edges = list(PCU_DOUBLED)
    edges[4] = (1, 1, (1, 1, 0))
    assert _shells(2, edges, 0, 2) == (6, 20) and _shells(2, edges, 1, 2) == (6, 20) and PCU_CS[1] == 18
    g = _reading(2, edges, cn=[6])
    assert nc.components(2, edges) == 1
    v = nc.check(g, *PCU)
    assert v.status == nc.OTHER and "sequences" in v.reason
    assert nc.check_sequences(g, [PCU_CS]).status == nc.OTHER


def test_two_interpenetrating_copies_are_another_net():
    # one vertex with edges (2,0,0), (0,1,0), (0,0,1): the vertices with even x and those with odd x are never
    # joined, so this is two pcu nets through each other. Counts, degrees and all ten shells are pcu's
    edges = [(0, 0, (2, 0, 0)), (0, 0, (0, 1, 0)), (0, 0, (0, 0, 1))]
    assert _shells(1, edges, 0, 10) == PCU_CS
    assert nc.components(1, edges) == 2
    v = nc.check(_reading(1, edges, cn=[6]), *PCU)
    assert v.status == nc.OTHER and "2 separate nets" in v.reason
    assert nc.check_sequences(_reading(1, edges, cn=[6]), [PCU_CS]).status == nc.OTHER
    # three copies, in a basis that is not diagonal: determinant of (1,1,0), (-1,2,0), (0,0,1) is 3
    edges = [(0, 0, (1, 1, 0)), (0, 0, (-1, 2, 0)), (0, 0, (0, 0, 1))]
    assert nc.components(1, edges) == 3 and nc.check(_reading(1, edges, cn=[6]), *PCU).status == nc.OTHER


def test_a_disconnected_reading_is_another_net_without_a_traceback():
    # two pcu nets on two nodes of one cell, never joined: 2 nodes, 6 edges, pcu's shells on both (k = 2)
    edges = PCU[1] + [(1, 1, (1, 0, 0)), (1, 1, (0, 1, 0)), (1, 1, (0, 0, 1))]
    assert _shells(2, edges, 0, 10) == PCU_CS and _shells(2, edges, 1, 10) == PCU_CS
    v = nc.check(_reading(2, edges, cn=[6]), *PCU)
    assert v.status == nc.OTHER and "2 separate nets" in v.reason
    assert nc.check_sequences(_reading(2, edges, cn=[6]), [PCU_CS]).status == nc.OTHER
    # a net that is periodic in two directions only
    flat = [(0, 0, (1, 0, 0)), (0, 0, (0, 1, 0)), (0, 0, (1, 1, 0))]
    assert nc.components(1, flat) == 0
    assert nc.check(_reading(1, flat, cn=[6]), *PCU).status == nc.OTHER


def test_degrees_counts_and_loops():
    assert nc.check(_reading(*PCU, cn=[4]), *PCU).status == nc.OTHER                 # the type says 4, the node has 6
    assert nc.check(_reading(*PCU, cn=[6]), *DIA).status == nc.OTHER                 # 1 node, the net has 2
    three = PCU[1] + [(1, 1, t) for _, _, t in PCU[1]] + [(2, 2, t) for _, _, t in PCU[1]]
    assert nc.check(_reading(3, three, cn=[6]), *DIA).status == nc.OTHER             # 3 is no multiple of 2
    loop = [(0, 0, (0, 0, 0)), (0, 0, (1, 0, 0)), (0, 0, (0, 1, 0))]
    assert nc.check(_reading(1, loop, cn=[6]), *PCU).status == nc.OTHER              # an edge from a node to itself
    assert nc.check(_reading(*DIA, cn=[4]), *PCU).status == nc.OTHER                 # dia is not pcu
    assert nc.check(_reading(*PCU, cn=[6]), *DIA).status == nc.OTHER


# --- undecided: never a traceback, never "proven" ------------------------------------------------------------------

@pytest.mark.parametrize("graph", [
    None, {}, [], "graph", {"n": 1}, {"n": 0, "types": [], "cn": [], "edges": []},
    {"n": 1, "types": [0], "cn": [6], "edges": None},
    {"n": 1, "types": [0], "cn": [6], "edges": [[0, 0, [1, 0]]]},
    {"n": 1, "types": [0], "cn": [6], "edges": [[0, 1, [1, 0, 0]]]},               # a node that does not exist
    {"n": 1, "types": [0], "cn": [6], "edges": [[0, 0, [1.0, 0, 0]]]},             # not integers
    {"n": 1, "types": [1], "cn": [6], "edges": [[0, 0, [1, 0, 0]]]},               # a type without a number
    {"n": True, "types": [0], "cn": [6], "edges": []},
    {"n": 2, "types": [0], "cn": [6], "edges": []},
])
def test_a_reading_that_is_not_a_graph_is_undecided(graph):
    assert nc.check(graph, *PCU).status == nc.UNDECIDED
    assert nc.check_sequences(graph, [PCU_CS]).status == nc.UNDECIDED
    assert nc.check_reading(graph).status == nc.UNDECIDED


def test_a_record_that_cannot_be_used_is_undecided():
    g = _reading(*PCU, cn=[6])
    assert nc.check(g, 0, []).status == nc.UNDECIDED
    assert nc.check(g, 1, None).status == nc.UNDECIDED
    assert nc.check(g, 1, [(0, 0, (2, 0, 0)), (0, 0, (0, 1, 0)), (0, 0, (0, 0, 1))]).status == nc.UNDECIDED
    assert nc.check(g, 2, PCU[1]).status == nc.UNDECIDED                 # a record with an unjoined vertex
    for record in (None, [], [[]], [[6, 18]], "pcu", [[6.0, 18.0, 38.0]]):
        assert nc.check_sequences(g, record).status == nc.UNDECIDED


def test_an_error_inside_the_check_is_undecided(monkeypatch):
    def boom(*a, **k):
        raise ZeroDivisionError("inside")
    monkeypatch.setattr(nc, "sequences", boom)
    g = _reading(*PCU, cn=[6])
    v = nc.check(g, *PCU)
    assert v.status == nc.UNDECIDED and "ZeroDivisionError" in v.reason
    assert nc.check_sequences(g, [PCU_CS]).status == nc.UNDECIDED


def test_right_invariants_without_a_covering_map_are_undecided(monkeypatch):
    # counts, degrees, connectivity and sequences are necessary, not sufficient: without the map nothing is proven
    monkeypatch.setattr(nc, "_find_cover", lambda *a, **k: None)
    v = nc.check(_reading(2, PCU_DOUBLED, cn=[6]), *PCU)
    assert v.status == nc.UNDECIDED and v.k == 2


# --- the map's conditions, in integers -----------------------------------------------------------------------------

def test_the_cover_conditions():
    key = PCU[1]
    right = ([[2, 0, 0], [0, 1, 0], [0, 0, 1]], [(0, (0, 0, 0)), (0, (1, 0, 0))])
    assert nc._is_cover(2, PCU_DOUBLED, 1, key, *right)
    # both nodes on the same vertex and offset: every edge still lands on an edge of pcu, but the map is not
    # one-to-one (a's and b's images coincide), so it proves nothing
    folded = ([[2, 0, 0], [0, 1, 0], [0, 0, 1]], [(0, (0, 0, 0)), (0, (2, 0, 0))])
    assert not nc._is_cover(2, PCU_DOUBLED, 1, key, *folded)
    # determinant 1 for a cell that holds two cells of the net
    assert not nc._is_cover(2, PCU_DOUBLED, 1, key, [[1, 0, 0], [0, 1, 0], [0, 0, 1]], right[1])
    # an edge that lands on no edge of the net
    moved = list(PCU_DOUBLED)
    moved[4] = (1, 1, (1, 1, 0))
    assert not nc._is_cover(2, moved, 1, key, *right)
    # one edge missing: the map is one-to-one and lands on edges, but an edge of the net is left out
    assert not nc._is_cover(2, PCU_DOUBLED[:5], 1, key, *right)
    # a repeated edge is not two edges
    assert not nc._is_cover(2, PCU_DOUBLED[:5] + PCU_DOUBLED[:1], 1, key, *right)


# --- a record without a graph (RCSR's table) -----------------------------------------------------------------------

def test_sequences_against_a_record():
    assert nc.check_sequences(_reading(*PCU, cn=[6]), [PCU_CS]).status == nc.AGREES
    assert nc.check_sequences(_reading(2, PCU_DOUBLED, cn=[6]), [list(PCU_CS)]).status == nc.AGREES
    assert nc.check_sequences(_reading(8, _dia_conventional(), cn=[4]), [DIA_CS]).status == nc.AGREES
    assert nc.check_sequences(_reading(*PCU, cn=[6]), [DIA_CS]).status == nc.OTHER
    assert nc.check_sequences(_reading(*PCU, cn=[6]), [PCU_CS, DIA_CS]).status == nc.OTHER   # a class is missing
    assert nc.check_sequences(_reading(*PCU, cn=[6]), [PCU_CS[:5]]).status == nc.AGREES      # a shorter record
    assert nc.AGREES != nc.PROVEN


def test_interpenetrating_copies_only_where_the_name_says_so():
    two = _reading(1, [(0, 0, (2, 0, 0)), (0, 0, (0, 1, 0)), (0, 0, (0, 0, 1))], cn=[6])
    assert nc.check_sequences(two, [PCU_CS]).status == nc.OTHER
    assert nc.check_sequences(two, [PCU_CS], copies=2).status == nc.AGREES
    assert nc.check_sequences(two, [PCU_CS], copies=3).status == nc.OTHER
    assert nc.check_sequences(two, [PCU_CS], copies=None).status == nc.AGREES
    assert nc.check_sequences(_reading(*PCU, cn=[6]), [PCU_CS], copies=None).status == nc.OTHER   # one net only
    assert nc.check_reading(two).status == nc.OTHER and nc.check_reading(two, copies=None).status == nc.AGREES
    assert nc.check_reading(_reading(*PCU, cn=[6])).status == nc.AGREES
