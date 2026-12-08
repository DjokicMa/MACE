"""A stand-in for the PORMAKE worker that records what it was asked (see README.md).

    python fake_worker.py <log.jsonl> [<reading.json>]

It speaks the worker's protocol 1 (``mace/builder/workers/pormake_worker.py``): a hello line, then one answer per
request. A ``build`` request with a ``cgd`` path appends ``{"request", "cgd"}`` (the file's text, read while the
request is open) to the log and answers a one-atom-per-node structure in the file's cell, ten times larger; a node
list that does not match the file's NODE lines is refused with R-fw-1, as the real worker refuses it, and the block
name UNREADABLE gets the error PORMAKE's reader gives a net it cannot read. A ``build`` or ``describe`` request
without a ``cgd`` path is one for a topology PORMAKE ships (``framework.build``'s route): any name is taken.

``describe`` answers the graph PORMAKE holds after reading the file (the real worker's ``graph``: nodes, node
types, coordination numbers and one ``[u, v, [a, b, c]]`` row per edge slot) and ``build`` answers the graph it
built on. By default both are the right reading (``READINGS``: the synthetic nets and the RCSR names ``pcu`` and
``dia`` in the cells PORMAKE expands them to). The second argument names a JSON file that replaces them:
``{"describe": <graph or null>, "build": <graph or null>, "sha256": "<the topology file's checksum>"}``; a key
left out keeps the default, and ``"describe": "error"`` makes ``describe`` fail as PORMAKE's reader does.
Standard library only.
"""
import json
import math
import sys


def _cgd(path):
    with open(path, encoding="utf-8") as fh:
        text = fh.read()
    cell, nodes = None, []
    for line in text.splitlines():
        tok = line.split()
        if tok and tok[0] == "CELL":
            cell = [float(x) for x in tok[1:4]]
        elif tok and tok[0] == "NODE":
            nodes.append(int(tok[2]))
    return text, cell, nodes


def build(req, log):
    text, cell, cn = _cgd(req["cgd"])
    with open(log, "a", encoding="utf-8") as fh:
        fh.write(json.dumps({"request": req, "cgd": text}) + "\n")
    name, nodes = str(req.get("topology") or ""), [str(x) for x in req.get("nodes") or []]
    if "UNREADABLE" in nodes:                   # PORMAKE's answer when its reader cannot place the net's edges
        return {"ok": False, "code": "error", "message": f"Exception: Invalid cgd file: {name}"}
    if len(nodes) != len(cn):
        n = len(cn)
        return {"ok": False, "code": "R-fw-1", "fields": {"t": name, "n": n},
                "message": f"Topology {name} has {n} node types; give {n} node blocks"}
    a, b, c = (10.0 * x for x in cell)
    edges = [str(x) for x in (req.get("edges") or ["none"])]
    return {"ok": True, "topology": name, "nodes": nodes, "edges": edges[:1], "edge_types": [[0, 0]],
            "rmsd": [0.01] * len(nodes), "max_rmsd": 0.01, "slots": {"node:0": [0]}, "block_atoms": {},
            "atom_blocks": [["node:%d" % i, 1] for i in range(len(nodes))], "graph": _reading(name, "build"),
            "structure": {"numbers": [29] * len(nodes),
                          "positions": [[0.5 * i, 0.0, 0.0] for i in range(len(nodes))],
                          "cell": [[a, 0.0, 0.0], [0.0, b, 0.0], [0.0, 0.0, c]], "pbc": [True, True, True]}}


def _dia():
    """Diamond in its conventional cell, from the textbook coordinates: the four face-centered points and the same
    shifted by (1/4, 1/4, 1/4); each shifted vertex is joined to the four face-centered ones nearest to it."""
    fcc = [(0.0, 0.0, 0.0), (0.0, 0.5, 0.5), (0.5, 0.0, 0.5), (0.5, 0.5, 0.0)]
    edges = []
    for i, p in enumerate(fcc):
        for d in ((-0.25, -0.25, -0.25), (0.25, 0.25, -0.25), (0.25, -0.25, 0.25), (-0.25, 0.25, 0.25)):
            q = [p[c] + 0.25 + d[c] for c in range(3)]
            t = [math.floor(x + 1e-9) for x in q]
            f = [round(q[c] - t[c], 6) for c in range(3)]
            j = [m for m, o in enumerate(fcc) if all(abs(o[c] - f[c]) < 1e-6 for c in range(3))][0]
            edges.append([4 + i, j, t])
    return {"n": 8, "types": [0] * 8, "cn": [4], "edges": edges}


PCU = {"n": 1, "types": [0], "cn": [6], "edges": [[0, 0, [1, 0, 0]], [0, 0, [0, 1, 0]], [0, 0, [0, 0, 1]]]}
#: the right readings: pcu's cell holds one vertex and three edges, diamond's conventional cell 8 and 16
READINGS = {"sqc1": PCU, "sqc90002": _dia(), "pcu": PCU, "dia": _dia()}


def _override():
    if len(sys.argv) > 2:
        with open(sys.argv[2], encoding="utf-8") as fh:
            return json.load(fh)
    return {}


def _reading(name, op):
    over = _override()
    return over[op] if op in over else READINGS.get(name)


def describe(req):
    """The worker's describe answer: the graph PORMAKE holds and the topology file's checksum."""
    name = str(req.get("topology") or "")
    graph = _reading(name, "describe")
    if graph == "error":
        return {"ok": False, "code": "error", "message": f"Exception: Invalid cgd file: {name}"}
    n = (graph["n"] + len(graph["edges"])) if isinstance(graph, dict) and "edges" in graph else 0
    return {"ok": True, "topology": name, "node_cn": [], "edge_types": [], "n_slots": n, "graph": graph,
            "file_sha256": _override().get("sha256", "0" * 64)}


def build_shipped(req, log):
    """A build on a topology PORMAKE ships (no ``cgd``): one atom per node block in a 10 Å cube."""
    with open(log, "a", encoding="utf-8") as fh:
        fh.write(json.dumps({"request": req}) + "\n")
    name, nodes = str(req.get("topology") or ""), [str(x) for x in req.get("nodes") or []]
    edges = [str(x) for x in (req.get("edges") or ["none"])]
    if req.get("op") == "swap":
        edges = [str(req.get("block"))]
    return {"ok": True, "topology": name, "nodes": nodes, "edges": edges[:1], "edge_types": [[0, 0]],
            "rmsd": [0.01] * len(nodes), "max_rmsd": 0.01, "slots": {"node:0": [0]}, "block_atoms": {},
            "atom_blocks": [["node:%d" % i, 1] for i in range(len(nodes))], "graph": _reading(name, "build"),
            "structure": {"numbers": [29] * len(nodes),
                          "positions": [[0.5 * i, 0.0, 0.0] for i in range(len(nodes))],
                          "cell": [[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]],
                          "pbc": [True, True, True]}}


def main():
    log = sys.argv[1]
    print(json.dumps({"op": "hello", "protocol": 1, "python": "3.12.16"}), flush=True)
    for raw in sys.stdin:
        if not raw.strip():
            continue
        req = json.loads(raw)
        if req.get("op") == "quit":
            break
        if req.get("op") == "build" and req.get("cgd"):
            ans = build(req, log)
        elif req.get("op") == "describe":
            ans = describe(req)
        elif req.get("op") in ("build", "swap"):
            ans = build_shipped(req, log)
        else:
            ans = {"ok": False, "code": "error", "message": "fake worker: only build with a cgd path"}
        print(json.dumps(ans), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
