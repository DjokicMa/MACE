"""Frameworks from RCSR topologies and building blocks with PORMAKE (BUILDER §15.5): ``framework.build``,
``framework.enumerate`` and ``framework.swap_slot``.

PORMAKE (MIT) runs in its own environment (``mace build setup pormake``, ``mace.builder.envs``) through the worker
``mace/builder/workers/pormake_worker.py`` (BK5): one worker process per build or per enumeration job, JSON lines.
This module turns the worker's answers into ``mace.core.structure.Structure`` (BK6) and its refusal codes into the
R-fw texts below. The lists the forms and checks need (topology names, node coordination numbers, block connection
points) come from the environment's pin file, never from a worker in the request thread.

Every result cites PORMAKE (Lee et al. 2021) and, as courtesy, the building blocks' sources ToBaCCo (Colón et al. 2017)
and CoRE MOF 2019 (Chung et al. 2019) and the topologies' RCSR (O'Keeffe et al. 2008), and says that MACE asserts no
license on it (``ATTRIBUTION_PAIRS``): the kinds' ``citations``, the record's pairs and the summary line.

An area module (BK4): the standard library and guarded ``mace.builder`` modules at module level; nothing heavy is
imported here at all (the worker does the work).
"""
from __future__ import annotations

import builtins
import logging
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

from mace.core.refusal import Choice, Refusal, RefusedError
from mace.core.structure import Structure

from . import envs
from .base import NOCTX, Built, Estimate

BUILDER_AREA = True          # BK4: an area module (the PORMAKE worker client)

__all__ = ["R_FW_1", "R_FW_2", "R_FW_3", "R_FW_4", "R_FW_5", "EDGE_COUNT", "EDGE_POINTS", "NO_TOPOLOGY", "NO_SLOT",
           "SUMMARY", "ATTRIBUTION_PAIRS", "CITATIONS", "TOOL", "WORKER_ARGV", "topology_choices", "slot_choices",
           "check_nodes", "check_edges", "check_block", "check_enumerate", "build", "swap_slot", "enumerate",
           "estimate", "variant", "combinations", "parse_list", "job_record_fields"]

log = logging.getLogger(__name__)

# The refusals (BUILDER §15.5, verbatim; R-1)
R_FW_1 = "Topology {t} has {n} node types; give {n} node blocks"
R_FW_2 = "Block {b} has {c} connection points, but node type {i} of {t} needs {k}"
R_FW_3 = "No block fits {t} within RMSD {r} Å"
R_FW_4 = "This framework has no building-block record; build it with framework.build first"
R_FW_5 = "{name} is not a PORMAKE block or a user block"
# provisional (R-1): the cases §15.5 does not name
EDGE_COUNT = "Topology {t} has {n} edge types; give {n} edge blocks or none"
EDGE_POINTS = "Block {b} has {c} connection points, but an edge block needs 2"
NO_TOPOLOGY = "{t} is not a topology PORMAKE ships"
NO_SLOT = "{slot} is not a node or edge type of this framework's topology"
#: F456-32: a framework on an EPINET net is rebuilt by its own kind (its net file, license and tag), not by the swap
EPINET_SWAP = ("This framework is built on the EPINET net {net}; Swap a Node or Linker rebuilds RCSR topologies only: "
               "build it again with Framework from an EPINET Net and the new block")

# --- what a framework says about citation and license (round 120: the license research's text B); the one place the
# record (BK34), mace build show, the GUI's Build tab, MCP and the summary line read it from (the texts themselves
# are defined in ``envs.ATTRIBUTION``, which the setup shows: ``envs`` cannot import this module)
#: the summary line's attribution (§15.5: every result cites its sources), said of every framework, a user's own block
#: too, so it names no block source
SUMMARY = ("built with PORMAKE (MIT License; cite Lee et al. 2021) on an RCSR topology; MACE asserts no license on the "
           "generated structure")
#: the record's attribution pairs (BK34 keys): the citation, the courtesy citations, the license sentence; the texts
#: are ``envs.ATTRIBUTION`` (one definition, also the setup's notice)
ATTRIBUTION_PAIRS: Tuple[Tuple[str, str], ...] = tuple(zip(("attribution",) * 4 + ("source_license",),
                                                           envs.ATTRIBUTION))
#: the kinds' citations (shown with every result, BK17, BK112), in ATTRIBUTION_PAIRS' order
CITATIONS = ("10.1021/acsami.1c02471", "10.1021/acs.cgd.7b00848", "10.1021/acs.jced.9b00835", "10.1021/ar800124u")
#: BuildRecord.tool (§4.2) without the version, which comes from the pin file
TOOL = "pormake"

#: the worker's command line; None = the environment's interpreter and ``workers/pormake_worker.py``. Tests set a
#: replaying script here (``tests/data/builder_frameworks/``).
WORKER_ARGV: Optional[Sequence[str]] = None

_ENV = "pormake"
_CODES = {"R-fw-1": R_FW_1, "R-fw-2": R_FW_2, "R-fw-3": R_FW_3, "R-fw-5": R_FW_5, "edge_count": EDGE_COUNT,
          "edge_points": EDGE_POINTS, "topology": NO_TOPOLOGY, "slot": NO_SLOT}
_AXES = {"R-fw-1": "framework.nodes", "R-fw-2": "framework.nodes", "R-fw-3": "framework.rmsd_max",
         "R-fw-5": "framework.nodes", "edge_count": "framework.edges", "edge_points": "framework.edges",
         "topology": "framework.topology", "slot": "swap.slot"}
#: refusals that drop one candidate of an enumeration (counted, never a gap in the numbering, BK59)
SKIPPED_CODES = frozenset({"R-fw-2", "R-fw-3", "edge_points", "edge_count", "overlap"})


def parse_list(text: Any) -> List[str]:
    """A comma list (``"N10, N409"``) as its names, empty items left out; a list or tuple as it is."""
    if text is None:
        return []
    items = text if isinstance(text, (list, tuple)) else str(text).split(",")
    return [str(x).strip() for x in items if str(x).strip()]


def _refusal(text: str, axis: str = "", category: str = "input") -> Refusal:
    return Refusal(text, axis=axis, category=category)


def _tables() -> Dict[str, Any]:
    """The pin file's tables (empty without the environment)."""
    data = envs.pins(_ENV) or {}
    return {"topologies": list(data.get("topologies") or []), "nodes": dict(data.get("nodes") or {}),
            "blocks": dict(data.get("blocks") or {}), "pormake": data.get("pormake") or "unknown",
            "python": data.get("python") or "unknown"}


# --- choices and checks (no worker: the pin file's tables) -------------------------------------------------

def topology_choices(values: Mapping[str, Any], ctx: Any) -> List[Choice]:
    """``framework.topology``: the RCSR names PORMAKE ships, as the setup listed them (never EPINET names)."""
    return [Choice(t, t, True) for t in _tables()["topologies"]]


def _record_of(structure: Any) -> Any:
    from mace.core.structure import BuildRecord
    rec = getattr(structure, "origin", None)
    return rec if isinstance(rec, BuildRecord) and rec.topology and rec.building_blocks else None


def _slots(rec: Any) -> List[Tuple[str, str]]:
    """``(slot, block)`` pairs of a framework's ``building_blocks`` record (``node:0=N10``, ``edge:0-1=none``)."""
    out = []
    for item in rec.building_blocks:
        slot, _, block = str(item).partition("=")
        out.append((slot, block))
    return out


def slot_choices(values: Mapping[str, Any], ctx: Any) -> List[Choice]:
    """``swap.slot``: the node and edge types of the source's ``building_blocks`` record."""
    rec = _record_of(getattr(ctx, "structure", None))
    if rec is None:
        return []
    out = []
    for slot, block in _slots(rec):
        kind, _, which = slot.partition(":")
        what = f"Node type {which}" if kind == "node" else f"Edge type {which}"
        out.append(Choice(slot, f"{what} ({block if block != 'none' else 'bare edge'})", True))
    return out


def _user_names(values: Mapping[str, Any]) -> List[str]:
    return [f"user:{i}" for i in range(1, len(values.get("framework.blocks") or ()) + 1)]


def _unknown(names: Sequence[str], values: Mapping[str, Any], key: str, *, allow_none: bool = False) -> List[Refusal]:
    blocks = _tables()["blocks"]
    if not blocks:
        return []                                 # no environment: availability already grays the kind
    users = _user_names(values)
    return [_refusal(R_FW_5.format(name=b), key) for b in names
            if b not in blocks and b not in users and not (allow_none and b.lower() == "none")]


def check_nodes(values: Mapping[str, Any], structure: Any, ctx: Any) -> List[Refusal]:
    """R-fw-5, R-fw-1 and R-fw-2 for ``framework.nodes`` against the chosen topology (user blocks are checked by
    the worker, which reads them)."""
    names = parse_list(values.get("framework.nodes"))
    bad = _unknown(names, values, "framework.nodes")
    if bad:
        return bad
    tab = _tables()
    t = values.get("framework.topology")
    cn = tab["nodes"].get(t) if t else None
    if not cn:
        return []
    if len(names) != len(cn):
        return [_refusal(R_FW_1.format(t=t, n=len(cn)), "framework.nodes")]
    out = []
    for i, (b, k) in builtins.enumerate(zip(names, cn)):
        c = tab["blocks"].get(b)
        if c is not None and c != k:
            out.append(_refusal(R_FW_2.format(b=b, c=c, i=i, t=t, k=k), "framework.nodes"))
    return out


def check_edges(values: Mapping[str, Any], structure: Any, ctx: Any) -> List[Refusal]:
    """R-fw-5 and the two connection points of an edge block for ``framework.edges`` (and ``edge_set``)."""
    out = []
    for key in ("framework.edges", "framework.edge_set"):
        names = parse_list(values.get(key))
        bad = _unknown(names, values, key, allow_none=True)
        if bad:
            out += bad
            continue
        blocks = _tables()["blocks"]
        out += [_refusal(EDGE_POINTS.format(b=b, c=blocks[b]), key) for b in names
                if b in blocks and blocks[b] != 2]
    return out


def check_block(values: Mapping[str, Any], structure: Any, ctx: Any) -> List[Refusal]:
    """R-fw-5 for ``swap.block``."""
    return _unknown(parse_list(values.get("swap.block"))[:1], values, "swap.block", allow_none=True)


def check_enumerate(values: Mapping[str, Any], structure: Any, ctx: Any) -> List[Refusal]:
    """The topologies PORMAKE ships and the node blocks' names for ``framework.enumerate``."""
    tab = _tables()
    if not tab["topologies"]:
        return []
    known = set(tab["topologies"])
    out = [_refusal(NO_TOPOLOGY.format(t=t), "framework.topologies")
           for t in parse_list(values.get("framework.topologies")) if t not in known]
    return out + _unknown(parse_list(values.get("framework.node_set")), values, "framework.node_set")


# --- the worker ---------------------------------------------------------------------------------------------

def _worker() -> envs.Worker:
    try:
        return envs.start(_ENV, WORKER_ARGV)
    except envs.WorkerError as exc:
        raise RuntimeError(str(exc)) from None


def _refused(ans: Mapping[str, Any]) -> RefusedError:
    """A worker refusal as the R-fw text MACE owns (``fields`` fill the template), carrying its id."""
    rid = str(ans.get("code"))
    fields = dict(ans.get("fields") or {})
    template = _CODES.get(rid)
    if template is None:
        raise RuntimeError(f"PORMAKE failed: {ans.get('message') or ans}")
    if rid == "R-fw-3":
        fields["r"] = f"{float(fields.get('r', 0.0)):g}"
    try:
        text = template.format(**fields)
    except (KeyError, IndexError, ValueError):
        text = str(ans.get("message") or template)
    # the worker's id travels as the Refusal's code, which _skippable reads
    return RefusedError([Refusal(text, axis=_AXES.get(rid, ""), category="input", code=rid)])


def _user_blocks(values: Mapping[str, Any]) -> Dict[str, str]:
    """``user:<n>`` -> the path of the n-th ``framework.blocks`` entry (an XYZ file with ``X`` connection points);
    a database material is not a block file (R-fw-5)."""
    out = {}
    for i, ref in builtins.enumerate(values.get("framework.blocks") or (), start=1):
        path = ref.get("path") if isinstance(ref, Mapping) else None
        if path:
            from pathlib import Path
            out[f"user:{i}"] = str(Path(path).resolve())
    return out


def _request(values: Mapping[str, Any], topology: str, nodes: Sequence[str], edges: Sequence[str]) -> Dict[str, Any]:
    user = _user_blocks(values)
    for b in list(nodes) + list(edges):
        if b.startswith("user:") and b not in user:
            raise RefusedError([_refusal(R_FW_5.format(name=b), "framework.blocks")])
    return {"op": "build", "topology": topology, "nodes": list(nodes), "edges": list(edges) or None,
            "rmsd_max": float(values.get("framework.rmsd_max", 0.3)), "user": user}


def _structure(ans: Mapping[str, Any]) -> Structure:
    s = ans["structure"]
    cell = [list(map(float, row)) for row in s["cell"]]
    return Structure.from_cell([int(z) for z in s["numbers"]], [list(map(float, p)) for p in s["positions"]], cell,
                               pbc=(True, True, True))


def _overlap_limit(values: Mapping[str, Any]) -> float:
    from .fragments import OVERLAP_RULE
    v = values.get("framework.overlap")
    return float(OVERLAP_RULE["tolerance"] if v is None else v)


def _no_overlap(s: Structure, values: Mapping[str, Any]) -> Structure:
    """F456-58: a framework whose atoms overlap (``fragments.overlap``, R-frag-5's rule on the whole structure,
    the limit ``framework.overlap``) is refused with the pair, the distance and the limit (code ``overlap``, so an
    enumeration skips and counts the candidate)."""
    import dataclasses
    from .fragments import overlap_refusal
    r = overlap_refusal(s, _overlap_limit(values), axis="framework.overlap")
    if r is not None:
        raise RefusedError([dataclasses.replace(r, code="overlap")])
    return s


def _blocks_record(ans: Mapping[str, Any]) -> Tuple[str, ...]:
    """BuildRecord.building_blocks: ``node:<i>=<block>`` per node type, ``edge:<i>-<j>=<block|none>`` per edge
    type (the slots ``framework.swap_slot`` offers)."""
    out = [f"node:{i}={b}" for i, b in builtins.enumerate(ans["nodes"])]
    out += ["edge:%d-%d=%s" % (t[0], t[1], e) for t, e in zip(ans["edge_types"], ans["edges"])]
    return tuple(out)


def _site_block(ans: Mapping[str, Any]) -> Tuple[int, ...]:
    """BuildRecord.site_block (CORE I7, B2): for every atom, the index of its node or edge type in
    ``building_blocks`` (the worker's ``atom_blocks`` runs); empty when the worker could not tell."""
    index = {b.partition("=")[0]: i for i, b in builtins.enumerate(_blocks_record(ans))}
    out: List[int] = []
    for key, n in ans.get("atom_blocks") or ():
        out += [index.get(str(key), -1)] * int(n)
    return tuple(out) if len(out) == len(ans["structure"]["numbers"]) else ()


def _fields(ans: Mapping[str, Any], *, sites: bool = False) -> Dict[str, Any]:
    """The record fields (§15.5, BK112): topology, building blocks, the tool and the attribution pairs; with
    ``sites`` (``framework.swap_slot``) also ``site_block``."""
    tab = _tables()
    fields: Dict[str, Any] = {"topology": str(ans["topology"]), "building_blocks": _blocks_record(ans),
                              "tool": f"{TOOL} {tab['pormake']}",
                              "provenance": ATTRIBUTION_PAIRS + (("env", f"{_ENV} python {tab['python']}"),)}
    site = _site_block(ans) if sites else ()
    if site:
        fields["site_block"] = site
    return fields


def job_record_fields(values: Mapping[str, Any]) -> Dict[str, Any]:
    """The fields every ``framework.enumerate`` candidate's record carries (``jobs.run`` puts them in the job record,
    BK66): the tool and the attribution pairs of every PORMAKE result (§15.5)."""
    tab = _tables()
    return {"tool": f"{TOOL} {tab['pormake']}",
            "provenance": ATTRIBUTION_PAIRS + (("env", f"{_ENV} python {tab['python']}"),)}


def _label(topology: str, nodes: Sequence[str], edges: Sequence[str]) -> str:
    return "-".join([topology] + list(nodes) + [e for e in edges if e.lower() != "none"][:1])


def _summary(ans: Mapping[str, Any], n: int) -> str:
    edges = [e for e in ans["edges"] if e.lower() != "none"]
    with_edges = f", edges {', '.join(edges)}" if edges else ""
    return f"{ans['topology']} with {', '.join(ans['nodes'])}{with_edges}: {n} atoms; {SUMMARY}"


def _build_one(w: envs.Worker, values: Mapping[str, Any], topology: str, nodes: Sequence[str],
               edges: Sequence[str], *, swap: Optional[Tuple[str, str]] = None,
               graphs: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """One build on an RCSR topology, behind the net guard: PORMAKE's reading of the topology is checked first
    (``_rcsr_graph``; ``graphs`` keeps the checked readings of one worker's topologies), and the answer must be
    built on that same reading."""
    req = _request(values, topology, nodes, edges)
    if swap is not None:
        req.update(op="swap", slot=swap[0], block=swap[1])
        if swap[1].startswith("user:") and swap[1] not in req["user"]:
            raise RefusedError([_refusal(R_FW_5.format(name=swap[1]), "swap.block")])
    graph = _rcsr_graph(w, topology, graphs)
    ans = w.request(req)
    if not ans.get("ok"):
        raise _refused(ans)
    if ans.get("graph") != graph:
        raise RefusedError([_refusal(RCSR_UNDECIDED.format(t=topology), "framework.topology")])
    return ans


# --- the net guard: PORMAKE finds a net's edges from distances and can read another net than its file describes
# (``pormake/topology.py`` checks only the first EDGE row's edge centers). Nothing is built on a reading that MACE
# cannot check: ``mace.analysis.netcover`` compares the graph the worker holds with the net's record. For an RCSR
# topology the record is MACE's bundled RCSR table, which holds coordination sequences and no graph, so a reading
# can only agree with the record (one connected net, every node with its coordination number, no repeated edge, the
# table's ten-shell sequences); for an EPINET net (``build_epinet``) the record is the net's own graph and the
# reading is proven. -------------------------------------------------------------------------------------------------

__all__ += ["NO_RCSR_NET", "RCSR_UNDECIDED", "RCSR_OTHER_NET"]

# provisional (R-1)
NO_RCSR_NET = "PORMAKE reads the topology {t} as another net; nothing was built"
RCSR_UNDECIDED = ("MACE cannot check PORMAKE's reading of the topology {t} against RCSR's record; nothing was "
                  "built")

#: Topologies whose PORMAKE 0.2.3 file and MACE's RCSR table (2026-01-28) describe different nets under one name,
#: with the SHA-256 of that file: the file's own EDGE rows, expanded with its space group without a distance
#: search, give exactly the net PORMAKE reads (an exact cover, ``netcover.check``) and other coordination sequences
#: than the table's row (EPI-R0, 2026-11-16). A naming difference, not a misreading: the table is no record of
#: what PORMAKE builds under these names, so only the reading's own consistency is checked. The exception holds
#: for the file with this checksum only; any other file under the name is held to the table.
#: The same consistency check is all that can be done for a name the table has no row for (in PORMAKE 0.2.3:
#: ast-a, bph, cua-d, cuz, dnadnj-a, fff-a, ftee-a, nia-a-d, pry, raf, rag, test-, twf-t).
RCSR_OTHER_NET: Dict[str, str] = {
    "dnv": "c2284f33d1b268c8c8871a1404d780301366fc8b3653bb31dd9c653ffa72ef9c",
    "fnf": "8c765026dd62372c93784728856f011f84c6279c6b802a6f056882f6de398612",
    "msx": "7351542a5b05e438443f29d63a08628998457c5cc1ba5ad4449b8e75d3007e90",
    "pti": "c2af98a0c884764a75916ff2261ed219bcb4cccf83680e61d324e747eb27a8ee",
    "tfm": "1187e2b16165bbe506cd55c89ba922d1f2ed148bbe5403c8ee6fade26bc29dcc",
    "xay": "d6f331eec8f57274a26a709c88619026701368da04fc3315ab8b9a81cfa436b4",
    "xbo": "46fe55cc011724cbd2860556e4b4834c59568f8ef620232ec9f9493d6251c7d2",
    "ydq": "f83a07debd2c42e5f6cb5a765c2982216cfe46bf3c4bf6cd2be3cd0e98ba7e11",
}


def _rcsr_verdict(topology: str, described: Mapping[str, Any]) -> Any:
    """PORMAKE's reading of an RCSR topology (the worker's ``describe`` answer) against MACE's RCSR table:
    ``netcover``'s AGREES, OTHER or UNDECIDED. A name that ends in RCSR's ``-c`` or ``-c<n>`` is interpenetrating
    copies of its base net (every such row of the table carries its base net's sequences): two or more nets are
    asked of it, the number is not checked (the table does not hold it); every other name must be one net."""
    import re
    from mace.analysis import netcover
    try:
        from mace.analysis import rcsr
        rows = rcsr.bundled()
        if not rows:
            return netcover.Verdict(netcover.UNDECIDED, "the bundled RCSR table cannot be read")
        copies = None if re.search(r"-c[0-9]*$", topology) else 1
        row = next((r for r in rows if r.get("name") == topology and int(r.get("dims", 3)) == 3), None)
        other = RCSR_OTHER_NET.get(topology)
        if row is None or (other is not None and described.get("file_sha256") == other):
            return netcover.check_reading(described.get("graph"), copies=copies)
        return netcover.check_sequences(described.get("graph"), row.get("cs"), copies=copies)
    except Exception as exc:  # boundary: an error reading the table or inside the check is "undecided": no build
        return netcover.Verdict(netcover.UNDECIDED, f"{type(exc).__name__}: {exc}"[:120])


def _rcsr_graph(w: envs.Worker, topology: str, graphs: Optional[Dict[str, Any]] = None) -> Any:
    """The graph PORMAKE holds for an RCSR topology, once it agrees with the record; refused otherwise."""
    from mace.analysis import netcover
    if graphs is not None and topology in graphs:
        return graphs[topology]
    ans = w.request({"op": "describe", "topology": topology})
    if not ans.get("ok"):
        raise _refused(ans)
    verdict = _rcsr_verdict(topology, ans)
    if verdict.status != netcover.AGREES:
        text = NO_RCSR_NET if verdict.status == netcover.OTHER else RCSR_UNDECIDED
        log.info("framework: %s refused: %s (%s)", topology, verdict.status, verdict.reason)
        raise RefusedError([_refusal(text.format(t=topology), "framework.topology")])
    if graphs is not None:
        graphs[topology] = ans.get("graph")
    return ans.get("graph")


# --- the kinds ----------------------------------------------------------------------------------------------

def build(source: Optional[Structure], values: Mapping[str, Any], *, ctx: Any = NOCTX,
          seed: Optional[int] = None) -> Built:
    """``framework.build``: the topology with one node block per node type and, optionally, one edge block per edge
    type (``none`` = a bare edge)."""
    topology = str(values["framework.topology"])
    nodes, edges = parse_list(values.get("framework.nodes")), parse_list(values.get("framework.edges"))
    ctx.progress(0.05, "Starting PORMAKE")
    with _worker() as w:
        ctx.check()
        ans = _build_one(w, values, topology, nodes, edges)
    s = _no_overlap(_structure(ans), values)
    return Built(structure=s, summary=_summary(ans, s.n_sites), record_fields=_fields(ans),
                 info={"rmsd": ans.get("rmsd"), "slots": ans.get("slots")})


def swap_slot(source: Optional[Structure], values: Mapping[str, Any], *, ctx: Any = NOCTX,
              seed: Optional[int] = None) -> Built:
    """``framework.swap_slot``: the source framework built again with one node or edge type's block changed (the
    source's own record names its topology and blocks; R-fw-4 without one)."""
    rec = _record_of(source)
    if rec is None:
        raise RefusedError([_refusal(R_FW_4, "source", "structure")])
    if str(rec.topology).startswith("epinet:"):
        raise RefusedError([_refusal(EPINET_SWAP.format(net=str(rec.topology)[len("epinet:"):]), "source", "structure")])
    pairs = _slots(rec)
    slot, block = str(values["swap.slot"]), parse_list(values.get("swap.block"))[0]
    if slot not in [s for s, _ in pairs]:
        raise RefusedError([_refusal(NO_SLOT.format(slot=slot), "swap.slot")])
    nodes = [b for s, b in pairs if s.startswith("node:")]
    edges = [b for s, b in pairs if s.startswith("edge:")]
    ctx.progress(0.05, "Starting PORMAKE")
    with _worker() as w:
        ctx.check()
        ans = _build_one(w, values, rec.topology, nodes, edges, swap=(slot, block))
    s = _no_overlap(_structure(ans), values)
    old = dict(pairs)[slot]
    return Built(structure=s, summary=f"{slot} {old} -> {block}; " + _summary(ans, s.n_sites),
                 record_fields=_fields(ans, sites=True),
                 info={"rmsd": ans.get("rmsd"), "slots": ans.get("slots")})


def combinations(values: Mapping[str, Any], tables: Optional[Mapping[str, Any]] = None
                 ) -> Iterator[Tuple[str, Tuple[str, ...], str]]:
    """``framework.enumerate``'s candidates in the contract's order (§15.5: topologies, then nodes, then edges, each
    sorted): ``(topology, node blocks by node type, edge block or "none")``. For a topology with k node types the
    node blocks are the sorted ``node_set`` blocks whose connection points equal each type's coordination number
    (user blocks, whose points the worker reads, are tried for every type); one edge block of ``edge_set`` is used
    for every edge type (``none`` or no ``edge_set``: bare edges)."""
    import itertools
    tab = tables if tables is not None else _tables()
    node_set = sorted(set(parse_list(values.get("framework.node_set"))))
    edge_set = sorted(set(parse_list(values.get("framework.edge_set")))) or ["none"]
    for t in sorted(set(parse_list(values.get("framework.topologies")))):
        cn = tab["nodes"].get(t) or []
        per_type = [[b for b in node_set if b.startswith("user:") or tab["blocks"].get(b) == k] for k in cn]
        if not per_type:
            continue
        for nodes in itertools.product(*per_type):
            for e in edge_set:
                yield t, tuple(nodes), e


def estimate(source: Optional[Structure], values: Mapping[str, Any]) -> Estimate:
    """The candidate count (the product of the per-topology block lists, §1.6 of the brief; a stated deviation from
    §15.5's ``None``), a bound because a combination PORMAKE cannot fit (R-fw-2, R-fw-3) is skipped. Seconds and
    bytes are left to the jobs probe (BK63)."""
    n = sum(1 for _ in combinations(values))
    return Estimate(n_atoms=None, count=n, count_is_bound=True,
                    summary=f"at most {n:,} frameworks (combinations PORMAKE cannot fit are skipped)")


def enumerate(source: Optional[Structure], values: Mapping[str, Any], *, ctx: Any = NOCTX,
              seed: Optional[int] = None) -> Iterator[Tuple[Structure, Dict[str, Any]]]:
    """``framework.enumerate``: one worker for the job; every combination of ``combinations`` built in order and
    yielded as ``(Structure, {"topology", "nodes", "edges", "label"})``; a combination the worker refuses with
    R-fw-2 or R-fw-3 (or an edge mismatch) is skipped and counted, never a gap in the numbering (BK59)."""
    combos = list(combinations(values))
    skipped = overlapping = 0
    graphs: Dict[str, Any] = {}
    with _worker() as w:
        for t in sorted({c[0] for c in combos}):          # the net guard, before anything is built
            ctx.check()
            _rcsr_graph(w, t, graphs)
        for t, nodes, e in combos:
            ctx.check()
            try:
                ans = _build_one(w, values, t, nodes, [e] if e != "none" else [], graphs=graphs)
                s = _no_overlap(_structure(ans), values)
            except RefusedError as exc:
                if not _skippable(exc):
                    raise
                if exc.refusals[0].axis == "framework.overlap":
                    overlapping += 1
                else:
                    skipped += 1
                log.info("framework.enumerate: %s-%s-%s skipped: %s", t, "-".join(nodes), e, exc.refusals[0].reason)
                continue
            yield s, _variant(t, nodes, e)
    if skipped or overlapping:
        why = []                     # one count alone keeps the line's old form; both name their own counts
        if skipped:
            why.append((f"{skipped:,} with " if overlapping else "") + "no fit within "
                       f"RMSD {float(values.get('framework.rmsd_max', 0.3)):g} Å or wrong connection points")
        if overlapping:
            why.append((f"{overlapping:,} with " if skipped else "") + "atoms closer than the overlap limit "
                       f"{_overlap_limit(values):g} × the sum of their bond radii")
        ctx.progress(1.0, f"{skipped + overlapping:,} of {len(combos):,} combinations skipped ({'; '.join(why)})",
                     force=True)


def _skippable(exc: RefusedError) -> bool:
    """Every refusal is one that drops a single candidate (``SKIPPED_CODES``, by the worker's id: R-fw-1 also
    starts "Topology ")."""
    return all(r.code in SKIPPED_CODES for r in exc.refusals)


def _variant(t: str, nodes: Sequence[str], e: str) -> Dict[str, Any]:
    return {"topology": t, "nodes": list(nodes), "edges": [e], "label": _label(t, nodes, [e])}


def variant(source: Optional[Structure], values: Mapping[str, Any], variant: Mapping[str, Any]) -> Structure:
    """BK39: one candidate of ``framework.enumerate`` built again from its variant."""
    edges = [e for e in variant.get("edges") or [] if str(e).lower() != "none"]
    with _worker() as w:
        ans = _build_one(w, values, str(variant["topology"]), [str(x) for x in variant["nodes"]], edges)
    return _no_overlap(_structure(ans), values)


# --- EPINET: an acknowledged non-commercial opt-in (BUILDER §15.5, BK17, BK76a, BK77) ------------------------------
# ``topology.epinet`` names a structure's net against EPINET's nets and ``framework.build_epinet`` builds a framework
# on one of them; both are separate kinds, never a choice of a default kind (GMB-Q4 (a)). The nets are fetched by
# ``setup_epinet`` after the dated acknowledgment and every result carries the "(non-commercial)" tag (the registry
# adds ``licenses.result_pairs``). ``mace.analysis.epinet`` is imported inside the functions (X1b-07, BK4).

__all__ += ["R_EPI_1", "EPINET_ID", "NO_EMBEDDING", "NO_READ", "NO_NET", "NOT_PROVEN", "EPINET_TERMS", "EPINET_SUMMARY",
            "EPINET_ATTRIBUTION_PAIRS", "EPINET_CITATIONS", "EPINET_ARCHIVE_ENV", "EPINET_SHA256_ENV",
            "check_epinet_net", "check_epinet_nodes", "identify_epinet", "build_epinet", "setup_epinet"]

# BUILDER §15.5's R-epi-1 (verbatim); provisional (R-1): the id's form and a missing embedding
R_EPI_1 = "{net} is not in the downloaded EPINET list"
EPINET_ID = "EPINET net: sqc and a number (sqc1 to sqc14645)"
NO_EMBEDDING = "EPINET's file of {net} has no {embedding} embedding; choose the other one"
# R456-D-9: PORMAKE's own message goes to the log (the details), not into the sentence
NO_READ = ("PORMAKE cannot find the edges of {net} in its {embedding} embedding on this computer (PORMAKE's reading of "
           "a net file can differ between computers; MACE builds only on the reading it can check here); try the "
           "other embedding")
NO_NET = "PORMAKE reads the {embedding} embedding of {net} as another net; try the other embedding"
NOT_PROVEN = "MACE cannot prove that PORMAKE read {net} as EPINET's net; nothing was built"

#: what ``mace build setup epinet`` and the GUI show before the acknowledgment (the record's own words, BK76a)
EPINET_TERMS = (
    "EPINET (Euclidean Patterns in Non-Euclidean Tilings, The Australian National University): 14,645 periodic "
    "nets, sqc1 to sqc14645.",
    "Record: https://researchdata.edu.au/periodic-net-records-sqc1-sqc14645/3879526 (doi:10.25911/HQ20-MJ54)",
    "License: \"This data is made available under the Creative Commons License CC BY-NC-SA. Details of the "
    "license can be found at http://creativecommons.org.au/licenses.\" (http://creativecommons.org/licenses/"
    "by-nc-sa/4.0/)",
    "Please cite doi:10.1107/S0108767308040592 and doi:10.1016/j.solidstatesciences.2006.04.001.",
    "MACE does not ship these nets: the setup downloads them once (about 13.5 MB) from the record's data "
    "(datacommons.anu.edu.au). MACE tags every result made with it \"(non-commercial)\".",
)
EPINET_SUMMARY = ("built with PORMAKE on an EPINET net (CC BY-NC-SA 4.0, non-commercial); blocks from ToBaCCo "
                  "(LGPL-3.0/GPL-3.0) and CoRE MOF 2019 (CC BY 4.0)")
EPINET_ATTRIBUTION_PAIRS: Tuple[Tuple[str, str], ...] = (
    ("attribution", "EPINET: Periodic net records from the EPINET database: sqc1 to sqc14645, The Australian "
                    "National University, doi:10.25911/HQ20-MJ54"),
    ("attribution", "EPINET: Acta Cryst. A 65, 81-108 (2009), doi:10.1107/S0108767308040592; Solid State Sci. 8, "
                    "740-752 (2006), doi:10.1016/j.solidstatesciences.2006.04.001"),
    ("source_license", "CC-BY-NC-SA-4.0 (EPINET nets)"),
)
#: the two EPINET works the record lists
EPINET_CITATIONS = ("10.1107/S0108767308040592", "10.1016/j.solidstatesciences.2006.04.001")
#: test seams, honored only with MACE_BUILDER_TEST_HOOKS=1: the archive's address (a file:// archive) and checksum
EPINET_ARCHIVE_ENV = "MACE_EPINET_ARCHIVE_URL"
EPINET_SHA256_ENV = "MACE_EPINET_ARCHIVE_SHA256"


def check_epinet_net(values: Mapping[str, Any], structure: Any, ctx: Any) -> List[Refusal]:
    """``epinet.net``: an EPINET id (``sqc<N>``) that is in the downloaded list (R-epi-1); nothing to check before
    the setup (availability grays the kind with MISSING_ASSET)."""
    from mace.analysis import epinet
    v = (values or {}).get("epinet.net")
    if v is None:
        return []
    net = str(v).strip()
    if not epinet.NET_ID.match(net):
        return [Refusal(EPINET_ID, axis="epinet.net", value=str(v), category="setting")]
    if epinet.manifest() is not None and not (epinet.folder() / "nets" / f"{net}.cgd").is_file():
        return [_refusal(R_EPI_1.format(net=net), "epinet.net")]
    return []


def _epinet_net(values: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    from mace.analysis import epinet
    net = str(values.get("epinet.net") or "").strip()
    return epinet.load(net) if net else None


def check_epinet_nodes(values: Mapping[str, Any], structure: Any, ctx: Any) -> List[Refusal]:
    """R-fw-5, R-fw-1 and R-fw-2 for ``framework.nodes`` against the EPINET net's node types (its ``ATOM`` rows, in
    file order: PORMAKE's node types), as ``check_nodes`` checks an RCSR topology."""
    names = parse_list(values.get("framework.nodes"))
    bad = _unknown(names, values, "framework.nodes")
    if bad:
        return bad
    net = _epinet_net(values)
    emb = (net or {}).get("embeddings", {}).get(str(values.get("epinet.embedding") or "relaxed"))
    if not emb:
        return []
    t, cn = net["id"], [int(a[1]) for a in emb["atoms"]]
    if len(names) != len(cn):
        return [_refusal(R_FW_1.format(t=t, n=len(cn)), "framework.nodes")]
    blocks = _tables()["blocks"]
    return [_refusal(R_FW_2.format(b=b, c=blocks[b], i=i, t=t, k=k), "framework.nodes")
            for i, (b, k) in builtins.enumerate(zip(names, cn)) if blocks.get(b) is not None and blocks[b] != k]


def _ack_date() -> str:
    from . import licenses
    rec = licenses.acknowledgment("epinet")
    return str(rec["acknowledged_utc"])[:10] if rec else ""


def identify_epinet(source: Structure, values: Mapping[str, Any], *, ctx: Any = NOCTX,
                    seed: Optional[int] = None) -> Built:
    """``topology.epinet``: ``topology.identify``'s net (``mace.analysis.topology.analyze``, ``topology.mode``,
    ``topology.tolerance``) named against the downloaded EPINET nets instead of RCSR: the report has
    ``topology.identify``'s shape without the building units, ``"source": "EPINET"``, the license tag and the
    acknowledgment date. A net no EPINET net matches is a result ("No EPINET net has these coordination
    sequences"), not a refusal."""
    from mace.analysis import epinet, topology
    from . import topoview
    topoview._check_3d(source, "topology.epinet")
    mode = str(values.get("topology.mode", "auto"))
    tol = float(values.get("topology.tolerance", topoview.TOLERANCE_DEFAULT))
    ast = topoview._to_analysis(source)
    ctx.progress(0.05, "net")
    r = topology.analyze(ast, mode=mode, tolerance=tol, reference=[])
    if topoview._no_net(r):
        raise topoview._refuse(topoview.R_TOPO_1.format(x=topoview._fmt(tol)), axis="topology.tolerance",
                               value=tol, category="structure")
    ctx.progress(0.5, "EPINET")
    nets = []
    for n in r["nets"]:
        ctx.check()
        matches = epinet.match(n["vertex_classes"], dims=n["periodicity"]) if n["periodicity"] == 3 else []
        nets.append({"topology": matches[0]["name"] if matches else None, "matches": matches,
                     "vertex_classes": n["vertex_classes"], "td10": n["td10"], "periodicity": n["periodicity"],
                     "vertices": n["vertices"], "copies": n["copies"]})
    dim = r["dimensionality"]
    shown = [n for n in nets if n["periodicity"] == dim] or [n for n in nets if 0 < n["periodicity"] < dim]
    summary = dict(r["summary"], topologies=sorted({n["topology"] or "unknown" for n in shown}))
    if any(n["periodicity"] == 3 and not n["matches"] for n in nets):
        note = "No EPINET net has these coordination sequences"
        summary["note"] = f"{summary['note']}; {note}" if summary.get("note") else note
    tag, date = _epinet_tag(), _ack_date()
    report = {"summary": summary, "mode": r["mode"], "vertices": r["vertices"], "edges": r["edges"], "nets": nets,
              "overlay": topoview.overlay_data(r, ast.cell), "source": epinet.SOURCE, "citation": epinet.CITATION,
              "license_tag": tag, "acknowledged": date}
    names = ", ".join(summary["topologies"]) or "unknown"
    parts = [f"{names} (EPINET, {tag.strip('()')}; acknowledged {date})",
             f"{r['vertices']} vertices, {r['edges']} edges ({r['mode']})"]
    if summary.get("note"):
        parts.append(summary["note"])
    ctx.progress(1.0, "EPINET")
    return Built(structure=None, summary="; ".join(parts), report=report)


def _epinet_tag() -> str:
    """EPINET's result tag (``licenses.COMPONENTS["epinet"].tag``: "(non-commercial)")."""
    from . import licenses
    return licenses.COMPONENTS["epinet"].tag


def build_epinet(source: Optional[Structure], values: Mapping[str, Any], *, ctx: Any = NOCTX,
                 seed: Optional[int] = None) -> Built:
    """``framework.build_epinet``: ``framework.build`` on a downloaded EPINET net instead of a topology PORMAKE
    ships: the chosen embedding (``epinet.embedding``) is written as an RCSR-style ``.cgd`` in a temporary folder
    inside the build's work folder and handed to the worker (its ``cgd`` field). The record's ``topology`` is
    ``epinet:<id>``; the registry adds the license tag and the acknowledgment date."""
    import tempfile
    from pathlib import Path
    from mace.analysis import epinet, netcover
    net_id = str(values["epinet.net"]).strip()
    embedding = str(values.get("epinet.embedding") or "relaxed")
    net = epinet.load(net_id)
    if net is None:
        raise RefusedError([_refusal(R_EPI_1.format(net=net_id), "epinet.net")])
    try:
        text = epinet.rcsr_style_cgd(net, embedding)
    except KeyError:
        raise RefusedError([_refusal(NO_EMBEDDING.format(net=net_id, embedding=embedding),
                                     "epinet.embedding")]) from None
    nodes, edges = parse_list(values.get("framework.nodes")), parse_list(values.get("framework.edges"))
    work = getattr(ctx, "work_dir", None)
    ctx.progress(0.05, "Starting PORMAKE")
    with tempfile.TemporaryDirectory(prefix=".mace-epinet-", dir=str(work) if work else None) as tmp:
        cgd = Path(tmp) / f"{net_id}.cgd"
        cgd.write_text(text, encoding="utf-8")
        with _worker() as w:
            ctx.check()
            req = _request(values, net_id, nodes, edges)
            req["cgd"] = str(cgd)
            # PORMAKE rebuilds the net from distances (the net guard above): the graph it holds must be proven to
            # be the net of the file's own graph (EPINET's Systre key), or nothing is built
            ans = w.request({"op": "describe", "topology": net_id, "cgd": str(cgd)})
            graph = None
            if ans.get("ok"):
                graph = ans.get("graph")
                verdict = netcover.check(graph, net.get("vertices"), net.get("edges"))
                if verdict.status != netcover.PROVEN:
                    text = NO_NET if verdict.status == netcover.OTHER else NOT_PROVEN
                    log.info("framework: %s (%s) refused: %s (%s)", net_id, embedding, verdict.status,
                             verdict.reason)
                    raise RefusedError([_refusal(text.format(net=net_id, embedding=embedding), "epinet.embedding")])
                ans = w.request(req)
        if not ans.get("ok"):
            message = str(ans.get("message") or "")
            rid = ans.get("code")                                    # the worker's refusal id
            if rid == "error" and "cgd" in message:                  # PORMAKE's reader: its edges are found
                log.info("framework: %s (%s) not read: %s", net_id, embedding, message)       # from distances
                raise RefusedError([_refusal(NO_READ.format(net=net_id, embedding=embedding), "epinet.embedding")])
            raise _refused(ans)
    if graph is None or ans.get("graph") != graph:          # the structure was not built on the proven reading
        raise RefusedError([_refusal(NOT_PROVEN.format(net=net_id, embedding=embedding), "epinet.embedding")])
    s = _no_overlap(_structure(ans), values)
    fields = _fields(ans)
    fields["topology"] = f"epinet:{net_id}"
    fields["provenance"] = ATTRIBUTION_PAIRS + EPINET_ATTRIBUTION_PAIRS + tuple(fields["provenance"][-1:])
    edge_names = [e for e in ans["edges"] if e.lower() != "none"]
    with_edges = f", edges {', '.join(edge_names)}" if edge_names else ""
    summary = (f"epinet:{net_id} ({embedding}) with {', '.join(ans['nodes'])}{with_edges}: {s.n_sites} atoms; "
               f"{EPINET_SUMMARY}")
    return Built(structure=s, summary=summary, record_fields=fields,
                 info={"rmsd": ans.get("rmsd"), "slots": ans.get("slots"), "embedding": embedding})


def _epinet_source() -> Tuple[str, str, bool]:
    """The archive's address and checksum: the pinned ones, or the test seams under MACE_BUILDER_TEST_HOOKS=1."""
    import os
    from mace.analysis import epinet
    url, sha = epinet.ARCHIVE_URL, epinet.ARCHIVE_SHA256
    if os.environ.get("MACE_BUILDER_TEST_HOOKS") == "1":
        url = os.environ.get(EPINET_ARCHIVE_ENV, "").strip() or url
        sha = os.environ.get(EPINET_SHA256_ENV, "").strip().lower() or sha
        return url, sha, url.startswith("file:")
    return url, sha, False


def setup_epinet(*, yes: bool, accept_academic: bool, tty: bool, ask: Any, out: Any) -> int:
    """``mace build setup epinet`` (and the GUI's Set up, ``ask=None``): show the record's terms, record the dated
    non-commercial acknowledgment through ``license_ack`` (2 without it: nothing fetched, nothing written), then
    download EPINET's archive, check its pinned SHA-256 and unpack the nets (``mace.analysis.epinet.fetch``; 1 when
    a step fails, the acknowledgment kept). A second run with the set and the acknowledgment in place does
    nothing."""
    from mace.analysis import epinet
    from mace.utils import license_ack
    from . import deps, fetch, licenses
    say = lambda text="": out(str(text) + "\n")          # noqa: E731 (the hooks' out() writes what it is given)
    url, sha, local = _epinet_source()
    man = epinet.manifest()
    ack = licenses.acknowledgment("epinet")
    if ack is not None and man is not None and man.get("sha256") == sha:
        say(f"EPINET is set up: {int(man.get('nets') or 0):,} nets in {epinet.folder()} (acknowledged "
            f"{str(ack['acknowledged_utc'])[:10]}).")
        return 0
    for line in EPINET_TERMS:
        say(line)
    from mace.preopt.mlip_install import quota_lines              # the plan's quota lines (13.5 MB: EPINET_TERMS)
    say("\n".join(quota_lines(epinet.folder(), 13.5, None)))      # no file count is known for the archive
    c = licenses.COMPONENTS["epinet"]
    how = license_ack.consent(label="EPINET", license=c.license, url=c.url, accept=accept_academic, yes=yes,
                              ask=ask, tty=tty, out=out, texts=licenses.texts_for("epinet"))
    if how is None:
        return 2
    licenses.acknowledge("epinet", "gui" if ask is None else how)
    say(f"Acknowledged: EPINET for non-commercial work ({licenses.acknowledgment('epinet')['acknowledged_utc']}).")
    try:
        got = epinet.fetch(url=url, sha256=sha, out=say, timeout=fetch._timeout(), max_bytes=fetch._max_bytes(),
                           allow_file=local)
    except epinet.EpinetError as exc:
        say(f"Failed: {exc}")
        return 1
    deps.reset()
    what = "is set up" if got["fetched"] else "was already downloaded"
    say(f"EPINET {what}: {got['nets']:,} nets in {got['folder']}. Identify Topology (EPINET) and Framework from an "
        f"EPINET Net are available; their results are tagged {c.tag}.")
    return 0
