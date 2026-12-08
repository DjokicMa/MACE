"""The PORMAKE worker: a standalone script run in the PORMAKE environment's interpreter (BUILDER BK5).

    python -I pormake_worker.py

It never imports MACE (the environment has none) and imports only the standard library at module level; PORMAKE
(MIT), its ASE, NumPy and jax are imported inside the functions. It never writes a file: PORMAKE's import-time
``runtime.log`` handler is replaced by a null handler, and topologies are read from their ``.cgd`` files directly
(``pormake.Topology``), not through ``pormake.Database.get_topology``, which caches a pickle beside each one.

Protocol 1: newline-delimited JSON on stdin and stdout. On start the worker prints
``{"op": "hello", "protocol": 1, "python": "3.12.16"}``; then one answer per request:

    {"op": "self_check"}  -> {"ok": true, "pormake": "0.2.3", "summary": "..."}
    {"op": "topologies"}  -> {"ok": true, "pormake", "topologies": [names], "nodes": {name: [cn per node type]},
                              "blocks": {name: connection points}}
    {"op": "describe", "topology": t}
                          -> {"ok": true, "topology", "node_cn": [...], "edge_types": [[i, j], ...], "n_slots",
                              "graph": {"n", "types", "cn", "edges": [[u, v, [a, b, c]], ...]} | null,
                              "file_sha256"}
                             (``graph``: the net PORMAKE holds after reading the file, see ``_graph``; MACE builds
                             only on a graph it can check against the net's own record)
    {"op": "build", "topology": t, "nodes": [b0, b1, ...], "edges": [e0, ...] | null, "rmsd_max": r,
     "user": {"user:1": path, ...}, "cgd": path | null}
                          -> {"ok": true, "structure": {"numbers", "positions", "cell", "pbc"}, "rmsd": [per node
                              type], "slots": {"node:0": [slot indices], "edge:0-1": [...]}, "block_atoms": {...},
                              "atom_blocks": [[type, count], ...] (each atom's node or edge type, in atom order),
                              "graph": the graph of the topology that was built on (as ``describe`` answers it)}
    {"op": "swap", <the build fields>, "slot": "node:1" | "edge:0-1", "block": b}
                          -> the build answer for the blocks with ``slot`` changed to ``block``
    {"op": "quit"} or stdin EOF -> exit 0

A refused request answers ``{"ok": false, "code": "R-fw-n" | "edge_count" | "edge_points" | "topology",
"fields": {...}, "message": "..."}``; MACE writes the reason from ``code`` and ``fields``. Any other error answers
``{"ok": false, "code": "error", "message": "<type>: <first line>"}``.

Placement is deterministic for fixed inputs: PORMAKE's locator scans a fixed Euler-angle grid, its scaler runs
SciPy's L-BFGS-B from the topology's own cell, and nothing draws random numbers (PORMAKE 0.2.3 source; two
processes with PYTHONHASHSEED 1 and 2 gave identical HKUST-1 coordinates). It is also the same on every CPU
(F456-215, F456-V2F-6: HKUST-1, the E41 swap and the recorded pcu and cds enumeration agree within 1e-11 Å on AMD
EPYC 7H12, AMD EPYC 9654 and Xeon Gold 6148), because the worker removes the four places where PORMAKE 0.2.3 lets
a rounding difference of the CPU's own math kernels choose the result (``_read_topology``, ``_permutations``,
``_locator``, ``_pormake``):

- ``pormake.utils.read_cgd`` reads the cell parameters as float32, so the cell's zero off-diagonal terms are
  float32 rounding (1e-7 Å) from pymatgen's ``Lattice.from_parameters``, whose float32 ``arccos`` and ``cos``
  numpy computes with other kernels on AVX2 and on AVX-512 CPUs (tbo: 2.1e-7 against -3.7e-7 Å), and the order
  in which ASE lists a slot's neighbors follows those positions;
- ``Locator.locate`` keeps the first trial with a strictly smaller RMSD, and a block on a symmetric slot (the
  copper paddle-wheel N409 on tbo's square nodes) fits several connection-point permutations with the same RMSD:
  which one wins was decided by the last bits of SciPy's Kabsch fit, and each one is another structure (0.15 Å
  RMS apart);
- ``Locator.locate_with_permutation`` fits an edge block's two connection points to the edge's two antiparallel
  directions, which leaves the block's turn about the edge free; the last bits of the fit's SVD chose it (E19 1.2-
  2.3 Å apart);
- the scaler's objective and gradient run in jax's default float32, whose sums the XLA compiler vectorizes per
  CPU, and L-BFGS-B stops on that noise.
"""
import json
import os
import sys

PROTOCOL = 1
MAX_LINE = 64 * 1024 * 1024
OUT = None          # the protocol stream: the original stdout (see claim_stdout)


def claim_stdout():
    """Keep the real stdout for the protocol only: PORMAKE logs and SciPy warns on stdout, so file descriptor 1 and
    sys.stdout are pointed at stderr (the worker's log)."""
    global OUT
    OUT = os.fdopen(os.dup(1), "w", buffering=1, encoding="utf-8")
    os.dup2(2, 1)
    sys.stdout = sys.stderr


def send(obj):
    OUT.write(json.dumps(obj) + "\n")
    OUT.flush()


class Refused(Exception):
    def __init__(self, code, message, **fields):
        super().__init__(message)
        self.code, self.fields = code, fields


class _NoFile:
    """Stands in for ``logging.FileHandler`` while PORMAKE is imported: its log module opens ``runtime.log`` in the
    current folder at import time (``pormake/log.py``), and the worker writes no file."""

    def __new__(cls, *args, **kwargs):
        import logging
        return logging.NullHandler()


def _pormake():
    """PORMAKE, imported without its log file, with jax in float64: the scaler's objective (``pormake/scaler.py``)
    is a jax function, and in float32 its value and gradient differ in the last bits from one CPU to another,
    enough to stop L-BFGS-B at another point (F456-215). The worker's environment keeps MACE's default
    (``JAX_ENABLE_X64=0``, ``envs._child_env``); only this process changes it."""
    import logging
    import jax
    jax.config.update("jax_enable_x64", True)
    real = logging.FileHandler
    logging.FileHandler = _NoFile
    try:
        import pormake
    finally:
        logging.FileHandler = real
    try:
        pormake.log.disable_print()
    except AttributeError:
        pass
    return pormake


def _database_dir(pm):
    from pathlib import Path
    return Path(pm.__file__).resolve().parent / "database"


def _version():
    import importlib.metadata as md
    try:
        return md.version("pormake")
    except md.PackageNotFoundError:
        return "unknown"


def _cgd_nodes(path):
    """The coordination number of each NODE line of a .cgd file, in file order (PORMAKE's node types are the NODE
    lines in this order, ``pormake.utils.read_cgd``)."""
    out = []
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            tok = line.split()
            if len(tok) >= 3 and tok[0] == "NODE":
                out.append(int(tok[2]))
    return out


def _xyz_points(path):
    """Connection points (``X`` atoms) of a PORMAKE block file."""
    with open(path, encoding="utf-8", errors="replace") as fh:
        lines = fh.read().splitlines()
    n = int(lines[0].split()[0])
    return sum(1 for line in lines[2:2 + n] if line.split() and line.split()[0] == "X")


def topologies():
    pm = _pormake()
    root = _database_dir(pm)
    names = sorted(p.stem for p in (root / "topologies").glob("*.cgd"))
    nodes = {}
    for name in names:
        try:
            nodes[name] = _cgd_nodes(root / "topologies" / (name + ".cgd"))
        except (OSError, ValueError, IndexError):
            nodes[name] = []
    blocks = {}
    for p in sorted((root / "bbs").glob("*.xyz")):
        try:
            blocks[p.stem] = _xyz_points(p)
        except (OSError, ValueError, IndexError):
            continue
    return {"ok": True, "pormake": _version(), "topologies": names, "nodes": nodes, "blocks": blocks}


def _topology_file(pm, msg):
    """(the .cgd file a request names, the topology's name)"""
    root = _database_dir(pm)
    if msg.get("cgd"):
        return str(msg["cgd"]), str(msg.get("topology") or "")
    name = str(msg.get("topology") or "")
    path = root / "topologies" / (name + ".cgd")
    if not name or "/" in name or not path.is_file():
        raise Refused("topology", f"{name} is not a topology PORMAKE ships", t=name)
    return path, name


def _cell_parameters(path):
    """The CELL line of a .cgd file in float64, found as ``pormake.utils.read_cgd`` finds it (the file's lines
    without the first and the last, comment lines dropped, the third one)."""
    with open(path, encoding="utf-8", errors="replace") as fh:
        lines = [line for line in fh.readlines()[1:-1] if not line.startswith("#")]
    return [float(x) for x in lines[2].split()[1:]]


def _read_topology(pm, path):
    """``pormake.Topology(path)`` made the same on every CPU (F456-215): its cell is set from the file's cell
    parameters in float64 (PORMAKE reads them as float32, ``read_cgd``) with the atoms kept at their fractional
    positions and each neighbor vector carried along (the net PORMAKE found is kept, not searched again), and each
    slot's neighbors are put in one order: by the neighbor's index, then by its cell. A neighbor's order sets the
    order of the slot's directions, which the locator's permutations refer to."""
    import numpy as np
    from pymatgen.core import Lattice
    topo = pm.Topology(path)
    old = np.asarray(topo.atoms.cell[:], float)
    new = np.asarray(Lattice.from_parameters(*_cell_parameters(path)).matrix, float)
    carry = np.linalg.solve(old, new)                     # old Cartesian -> new Cartesian, fractions kept
    topo.atoms.set_cell(new, scale_atoms=True)
    pos = np.asarray(topo.atoms.positions, float)
    inv = np.linalg.inv(new)
    data = []
    for i in range(int(topo.n_slots)):
        rows = []
        for nb in topo.neighbor_list[i]:
            j = int(nb.index)
            d = np.asarray(nb.distance_vector, float) @ carry
            cell = tuple(int(x) for x in np.round((pos[i] + d - pos[j]) @ inv))
            rows.append(((j, cell), (j, d)))
        rows.sort(key=lambda r: r[0])
        data.append([r[1] for r in rows])
    topo.neighbor_list.set_data(data)
    return topo


def _topology(pm, msg):
    path, name = _topology_file(pm, msg)
    return _read_topology(pm, path), name


def _graph(topo):
    """The net PORMAKE holds after reading a file, as a quotient graph: ``n`` nodes, each node's type (its index in
    PORMAKE's node types) and each type's coordination number, and one row ``[u, v, [a, b, c]]`` per edge slot:
    the slot joins node u to node v of the cell (a, b, c) cells away. PORMAKE finds the two nodes of an edge center
    from distances (``pormake/neighbor_list.py``), so this graph, not the file, is what a framework is built on;
    MACE compares it with the net's own record (``mace.analysis.netcover``). None when an edge slot does not have
    exactly two nodes or a neighbor vector does not end on its node."""
    import numpy as np
    inv = np.linalg.inv(np.asarray(topo.atoms.cell[:], float))
    pos = np.asarray(topo.atoms.positions, float)
    nodes = [int(s) for s in topo.node_indices]
    index = {s: i for i, s in enumerate(nodes)}
    kinds = {int(t): i for i, t in enumerate(topo.unique_node_types)}
    edges = []
    for e in topo.edge_indices:
        ends = []
        for nb in topo.neighbor_list[int(e)]:
            s = int(nb.index)
            cells = (pos[int(e)] + np.asarray(nb.distance_vector, float) - pos[s]) @ inv
            whole = np.round(cells)
            if s not in index or np.abs(cells - whole).max() > 1e-6:
                return None
            ends.append((index[s], whole.astype(int)))
        if len(ends) != 2:
            return None
        edges.append([ends[0][0], ends[1][0], [int(x) for x in ends[1][1] - ends[0][1]]])
    return {"n": len(nodes), "types": [kinds[int(topo.node_types[s])] for s in nodes],
            "cn": [int(x) for x in topo.unique_cn], "edges": edges}


def _sha256(path):
    import hashlib
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def _block(pm, name, user):
    root = _database_dir(pm)
    if name in user:
        return pm.BuildingBlock(user[name])
    path = root / "bbs" / (str(name) + ".xyz")
    if not name or "/" in str(name) or not path.is_file():
        raise Refused("R-fw-5", f"{name} is not a PORMAKE block or a user block", name=name)
    return pm.BuildingBlock(path)


def _edge_types(topo):
    return [[int(x) for x in t] for t in topo.unique_edge_types]


def describe(msg):
    pm = _pormake()
    path, name = _topology_file(pm, msg)
    topo = _read_topology(pm, path)
    return {"ok": True, "topology": name, "node_cn": [int(x) for x in topo.unique_cn],
            "edge_types": _edge_types(topo), "n_slots": int(topo.n_slots), "graph": _graph(topo),
            "file_sha256": _sha256(path)}


def _assign(pm, topo, name, msg):
    """The node and edge blocks by type, checked: R-fw-1 (count), R-fw-2 (connection points), R-fw-5 (names), the
    edge count and the edges' two connection points."""
    user = {str(k): str(v) for k, v in (msg.get("user") or {}).items()}
    nodes = [str(x) for x in msg.get("nodes") or []]
    cn = [int(x) for x in topo.unique_cn]
    if len(nodes) != len(cn):
        raise Refused("R-fw-1", f"Topology {name} has {len(cn)} node types; give {len(cn)} node blocks",
                      t=name, n=len(cn))
    node_bbs = {}
    for i, (b, k) in enumerate(zip(nodes, cn)):
        bb = _block(pm, b, user)
        c = int(bb.n_connection_points)
        if c != k:
            raise Refused("R-fw-2", f"Block {b} has {c} connection points, but node type {i} of {name} needs {k}",
                          b=b, c=c, i=i, t=name, k=k)
        node_bbs[i] = bb
    types = _edge_types(topo)
    edges = msg.get("edges")
    edge_bbs = {}
    names = {}
    if edges:
        edges = [str(x) for x in edges]
        if len(edges) == 1 and len(types) > 1:
            edges = edges * len(types)                # one edge block for every edge type
        if len(edges) != len(types):
            raise Refused("edge_count", f"Topology {name} has {len(types)} edge types; give {len(types)} edge "
                          "blocks or none", t=name, n=len(types))
        for t, e in zip(types, edges):
            names[tuple(t)] = e
            if e.lower() == "none":
                edge_bbs[tuple(t)] = None
                continue
            bb = _block(pm, e, user)
            c = int(bb.n_connection_points)
            if c != 2:
                raise Refused("edge_points", f"Block {e} has {c} connection points, but an edge block needs 2",
                              b=e, c=c)
            edge_bbs[tuple(t)] = bb
    return nodes, node_bbs, types, edge_bbs, names


def _fit(pm, topo, name, nodes, node_bbs, rmsd_max):
    """R-fw-3: the best RMSD of each node type's block (or its mirror image) against the node's shape."""
    loc = pm.Locator()
    out = []
    for i, bb in sorted(node_bbs.items()):
        local = topo.unique_local_structures[i]
        r = min(loc.calculate_rmsd(local, bb), loc.calculate_rmsd(local, bb.make_chiral_building_block()))
        out.append(float(r))
        if r > rmsd_max:
            raise Refused("R-fw-3", f"No block fits {name} within RMSD {rmsd_max:g} Å", t=name, r=rmsd_max,
                          i=i, b=nodes[i], rmsd=float(r))
    return out


#: Two RMSDs of a block on a slot's unit directions closer than this are a tie. SciPy's Kabsch fit rounds an RMSD
#: of 0.14 at 1e-15 and one of 2e-5 at 1e-11 (it takes a root of a difference of sums); different fits seen differ by
#: 0.05 (HKUST-1: N409 on tbo 0.1432 and 0.1963).
TIE = 1e-8


def _locate(target, bb, max_n_slices=4):
    """(permutation, RMSD) as ``pormake.Locator.locate`` finds them, by its own steps (the Euler-angle grid of
    ``max_n_slices``, ``find_best_permutation`` and ``find_best_orientation`` at each angle, the first trial below
    1e-4 taken at once), except that permutations whose RMSD ties with the smallest (within ``TIE``) are decided
    by the smallest permutation, not by the last bits of the fit (``Locator.locate`` keeps the first strictly
    smaller one)."""
    import itertools
    import numpy as np
    from pormake import locator as pl
    p = target.atoms.positions
    local = bb.local_structure()
    q = local.atoms.positions
    n = p.shape[0]
    slices = 1 if n == 2 else max_n_slices - 2 if n == 3 else max_n_slices - 1 if n == 4 else max_n_slices
    rows = []
    for a, b, g in itertools.product(np.linspace(0, 360, slices), np.linspace(0, 180, slices),
                                     np.linspace(0, 360, slices)):
        atoms = local.atoms.copy()
        atoms.euler_rotate(a, b, g, center=(0, 0, 0))
        perm = pl.find_best_permutation(p, atoms.positions)
        _, rmsd = pl.find_best_orientation(p, q[perm])
        rows.append((float(rmsd), tuple(int(x) for x in perm)))
        if rmsd < 1e-4:
            return list(rows[-1][1]), rows[-1][0]
    best = min(r for r, _ in rows)
    return list(min(perm for r, perm in rows if r <= best + TIE)), best


def _permutations(locator, topo, bbs):
    """``Builder.build``'s placement of the node blocks (its slot loop: the smallest RMSD of the block and of its
    mirror image on the slot's node type, a finer grid and then the mirror image when the fit is more than 1 %
    worse) with ``_locate`` in place of ``Locator.locate``: {node slot: permutation}, and ``bbs`` with the mirror
    image where it was taken. ``Builder.build`` is then given these permutations."""
    bbs = list(bbs)
    perms, smallest = {}, {}
    for i in topo.node_indices:
        bb = bbs[i]
        target = topo.local_structure(i)
        key = (topo.get_node_type(i), bb.name)
        if key not in smallest:
            smallest[key] = min(locator.calculate_rmsd(target, bb, max_n_slices=6),
                                locator.calculate_rmsd(target, bb.make_chiral_building_block()))
        perm, rmsd = _locate(target, bb)
        if rmsd / smallest[key] > 1.01:
            perm, rmsd = _locate(target, bb, 6)
        ratio = rmsd / smallest[key]
        if ratio > 1.01:
            bb = bb.make_chiral_building_block()
            perm, rmsd = _locate(target, bb, 6)
            bbs[i] = bb
        if ratio < 0.99 and smallest[key] > 1e-3:          # Builder.build's own check
            raise RuntimeError("MIN_RMSD is not correct. Slot: %s; rmsd: %.3E." % (key, rmsd))
        perms[int(i)] = perm
    return perms, bbs


def _frame(axis):
    """A right-handed orthonormal frame (columns) whose first vector is ``axis``; the second is the first of x, y, z
    (in that order) at least 26° off the axis, made perpendicular to it. Two vectors along one axis fix a rotation
    only up to a turn about that axis; this frame fixes the turn."""
    import numpy as np
    a = np.asarray(axis, float)
    a = a / np.linalg.norm(a)
    c = next(e for e in np.eye(3) if abs(e @ a) < 0.9)
    b = c - (c @ a) * a
    b = b / np.linalg.norm(b)
    return np.column_stack([a, b, np.cross(a, b)])


def _locator(pm):
    """``pormake.Locator`` with one change (F456-215 for edge blocks, F456-V2F-6): ``locate_with_permutation`` on a
    two-point target (an edge slot, or a 2-connected node) turns the block so that its connection-point axis lies
    on the target's and its own frame (``_frame``) lies on the frame of the target's axis in the cell's Cartesian
    axes. ``Locator.locate_with_permutation`` fits two antiparallel directions with SciPy's Kabsch fit, which
    leaves the turn about the axis free: it was set by the last bits of an SVD, so an edge block (E19's ring)
    lay in another plane on an AVX2 than on an AVX-512 CPU. Other targets keep PORMAKE's own fit."""
    import numpy as np

    class Locator(pm.Locator):
        def locate_with_permutation(self, target, bb, permutation):
            p = np.asarray(target.atoms.positions, float)
            if p.shape[0] != 2:
                return super().locate_with_permutation(target, bb, permutation)
            q = np.asarray(bb.local_structure().atoms.positions, float)[np.asarray(permutation)]
            rot = _frame(p[0] - p[1]) @ _frame(q[0] - q[1]).T          # block vectors -> target vectors
            rmsd = float(np.sqrt(np.mean(np.sum((q @ rot.T - p) ** 2, axis=1))))
            bb = bb.copy()
            centroid = np.asarray(bb.centroid, float)
            bb.atoms.set_positions((np.asarray(bb.atoms.positions, float) - centroid) @ rot.T + centroid)
            return bb, rmsd

    return Locator()


def build(msg, swap=None):
    pm = _pormake()
    import numpy as np
    topo, name = _topology(pm, msg)
    if swap is not None:
        slot, block = swap
        nodes = [str(x) for x in msg.get("nodes") or []]
        types = _edge_types(topo)
        edges = [str(x) for x in (msg.get("edges") or ["none"] * len(types))]
        if len(edges) == 1 and len(types) > 1:
            edges = edges * len(types)
        if slot.startswith("node:") and slot[5:].isdigit() and int(slot[5:]) < len(nodes):
            nodes[int(slot[5:])] = block
        elif slot.startswith("edge:") and slot[5:] in ["%d-%d" % tuple(t) for t in types] \
                and len(edges) == len(types):
            edges[["%d-%d" % tuple(t) for t in types].index(slot[5:])] = block
        else:
            raise Refused("slot", f"{slot} is not a node or edge type of {name}", slot=slot, t=name)
        msg = dict(msg, nodes=nodes, edges=edges)
    nodes, node_bbs, types, edge_bbs, edge_names = _assign(pm, topo, name, msg)
    rmsd = _fit(pm, topo, name, nodes, node_bbs, float(msg.get("rmsd_max", 0.3)))
    builder = pm.Builder(locator=_locator(pm))
    # Builder.build_by_type's two steps, with the node permutations decided by _permutations (F456-215)
    perms, bbs = _permutations(builder.locator, topo, builder.make_bbs_by_type(topo, node_bbs, edge_bbs))
    fw = builder.build(topo, bbs, permutations=perms)
    atoms = fw.atoms
    slots = {}
    for i in range(len(nodes)):
        slots[f"node:{i}"] = [int(s) for s in topo.node_indices if int(topo.node_types[s]) == i]
    for t in types:
        slots["edge:%d-%d" % tuple(t)] = [int(s) for s in topo.edge_indices
                                          if [int(x) for x in topo.edge_types[s]] == t]
    # the block type of every atom, as runs [type, count] in PORMAKE's atom order (the slots in index order, each
    # block's atoms without its X points; ``Builder.build`` merges the located blocks that way)
    nonx = lambda bb: int(sum(1 for a in bb.atoms if a.symbol != "X"))       # noqa: E731
    runs = []
    node_set = {int(s) for s in topo.node_indices}
    for s in range(int(topo.n_slots)):
        if s in node_set:
            key, bb = f"node:{int(topo.node_types[s])}", node_bbs[int(topo.node_types[s])]
        else:
            t = tuple(int(x) for x in topo.edge_types[s])
            key, bb = "edge:%d-%d" % t, edge_bbs.get(t)
            if bb is None:
                continue
        if runs and runs[-1][0] == key:
            runs[-1][1] += nonx(bb)
        else:
            runs.append([key, nonx(bb)])
    if sum(n for _, n in runs) != len(atoms):
        runs = []
    block_atoms = {}
    for b, bb in list(zip(nodes, [node_bbs[i] for i in range(len(nodes))])) + \
            [(edge_names[tuple(t)], edge_bbs[tuple(t)]) for t in types if edge_bbs.get(tuple(t)) is not None]:
        block_atoms[b] = int(sum(1 for a in bb.atoms if a.symbol != "X"))
    ans = {"ok": True, "topology": name, "nodes": nodes,
           "edges": [edge_names.get(tuple(t), "none") for t in types],
           "edge_types": types, "rmsd": rmsd, "max_rmsd": float(fw.info.get("max_rmsd", 0.0)),
           "slots": slots, "block_atoms": block_atoms, "atom_blocks": runs, "graph": _graph(topo),
           "structure": {"numbers": [int(z) for z in atoms.numbers],
                         "positions": np.asarray(atoms.positions, float).tolist(),
                         "cell": np.asarray(atoms.cell[:], float).tolist(),
                         "pbc": [True, True, True]}}
    return ans


def self_check():
    """PORMAKE imports, its library is there and HKUST-1 (tbo, the Cu paddle-wheel N409 and the BTC core N10, the
    PORMAKE README's example) builds."""
    ans = build({"topology": "tbo", "nodes": ["N10", "N409"], "rmsd_max": 0.3})
    n = len(ans["structure"]["numbers"])
    return {"ok": True, "pormake": _version(), "n_atoms": n,
            "summary": f"PORMAKE {_version()}: tbo with N10 and N409 (HKUST-1) built, {n} atoms"}


def answer(line):
    """(reply dict or None, quit?)"""
    try:
        msg = json.loads(line)
    except ValueError:
        return {"ok": False, "code": "error", "message": "not JSON"}, False
    op = msg.get("op") if isinstance(msg, dict) else None
    if op == "quit":
        return None, True
    try:
        if op == "self_check":
            return self_check(), False
        if op == "topologies":
            return topologies(), False
        if op == "describe":
            return describe(msg), False
        if op == "build":
            return build(msg), False
        if op == "swap":
            return build(msg, swap=(str(msg.get("slot") or ""), str(msg.get("block") or ""))), False
        return {"ok": False, "code": "error", "message": f"unknown op {op!r}"}, False
    except Refused as exc:
        return {"ok": False, "code": exc.code, "fields": exc.fields, "message": str(exc)}, False
    except Exception as exc:  # boundary: the worker process's request loop answers any PORMAKE error, never dies on one
        return {"ok": False, "code": "error",
                "message": (type(exc).__name__ + ": " + str(exc)).splitlines()[0][:300]}, False


def keep_to_one_cpu():
    """jax's XLA CPU client starts a thread pool as large as the CPUs the process may use, whatever the OMP and XLA
    settings say (994 threads on a 192-core node, enough to reach a cluster's per-user thread limit with a few
    workers); PORMAKE needs one CPU, so the worker keeps to one (chosen by its process id, so parallel workers
    spread). Placement does not depend on it (the same HKUST-1 coordinates either way)."""
    try:
        cpus = sorted(os.sched_getaffinity(0))
        os.sched_setaffinity(0, {cpus[os.getpid() % len(cpus)]})
    except (AttributeError, OSError, IndexError):
        pass


def main():
    keep_to_one_cpu()
    claim_stdout()
    send({"op": "hello", "protocol": PROTOCOL, "python": "%d.%d.%d" % sys.version_info[:3]})
    for line in sys.stdin:
        if len(line) > MAX_LINE:
            send({"ok": False, "code": "error", "message": "line too long"})
            continue
        if not line.strip():
            continue
        rep, quit_ = answer(line)
        if quit_:
            break
        send(rep)
    return 0


if __name__ == "__main__":
    sys.exit(main())
