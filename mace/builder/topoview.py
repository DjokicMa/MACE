"""The topology kinds' functions (BUILDER §15.5, PB-S3): the underlying net of a 3D crystal named against RCSR
(``topology.identify``, MACE's own simplification in ``mace.analysis.topology``) or by CrystalNets.jl
(``topology.crystalnets``, the user's own Julia in a separate process).

``identify``'s report is ``analyze``'s: the summary, the nets with their RCSR matches, vertex classes and td10, the
overlay (``net_frac``, ``net_edges``, ``net_labels`` as ``analyze`` returns them, with the cell they are fractional
in), the building units' 2D drawings, and RCSR's citation. The organic building units (``units``) are the pieces
``analyze``'s building-unit rule leaves once the metals and their inorganic bridges are taken away, each a 0D
structure; RDKit draws them (``depictions``, through ``molecule.depict``) when it is installed, and without it each
unit's note says so (R456-D-3: RDKit is not a component of the kind).

``crystalnets`` writes the structure as a P1 CIF in a temporary folder inside the build's own folder
(``ctx.work_dir``), runs ``julia`` on it with CrystalNets.jl's ``determine_topology`` and reads the result as the
package prints it (``InterpenetratedTopologyResult``'s text form). MACE installs no Julia and no Julia package.

Area module (BK4): numpy at module level; ``mace.analysis.topology``, ``mace.builder.molecule`` (RDKit) and the
Julia process only inside the functions.
"""
from __future__ import annotations

import hashlib
import math
import os
import re
import shutil
import subprocess
import tempfile
from collections import Counter, deque
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np

from mace.core.refusal import Refusal, RefusedError
from mace.core.structure import Structure

from . import deps
from .base import NOCTX, Built, KindError

BUILDER_AREA = True

__all__ = ["R_TOPO_1", "R_CN_STOPPED", "R_CN_TIME", "R_CN_FAILED", "R_CN_WORK", "TIMEOUT_S", "TIMEOUT_ENV",
           "CUTOFF_DEFAULT", "TOLERANCE_DEFAULT", "DEPICT_SIZE", "CRYSTALNETS_CITATION", "CRYSTALNETS_DOI", "SCRIPT",
           "identify", "crystalnets", "units", "depictions", "overlay_data", "parse_crystalnets", "cif_text",
           "_to_analysis"]

# BK104: the refusal of BUILDER.md §15.5
R_TOPO_1 = "No net was found: the structure has no bonded periodic framework at tolerance {x}"
# provisional (PB-S3): the CrystalNets.jl process's refusals, which the contract has no row for; a julia that cannot
# load the package is not one of them: it is the component's own refusal (``deps.lost``, R456-F-5)
R_CN_STOPPED = "julia stopped with exit status {rc}: {line}"
#: what julia prints for a package it cannot find (``Base.require``'s ArgumentError)
_NOT_FOUND = "Package CrystalNets not found"
R_CN_TIME = "CrystalNets.jl did not finish in {seconds:,} s; set MACE_CRYSTALNETS_TIMEOUT (seconds) to wait longer"
R_CN_FAILED = "CrystalNets.jl could not find the topology: {message}"
R_CN_WORK = "CrystalNets.jl's input file cannot be written in {folder}: {error}"

#: design constants (decision 58: the timeout is adjustable through its environment variable, read at run time)
TIMEOUT_S = 600                       # s: one CrystalNets.jl run, Julia's start and the package's load included
TIMEOUT_ENV = "MACE_CRYSTALNETS_TIMEOUT"
TOLERANCE_DEFAULT = 1.15              # topology.tolerance's default (mace.analysis.topology.analyze)
#: CrystalNets.jl's own default bond coefficient (``Options(cutoff_coeff=0.75)``, src/options.jl, CrystalNets 1.2.0):
#: topology.tolerance scales it, so the default tolerance runs CrystalNets.jl at its own default
CUTOFF_DEFAULT = 0.75
DEPICT_SIZE = 240                     # px: one building unit's drawing (molecule.depict's depict.size)
#: a building unit's note when RDKit is not installed (R456-D-3: the topology is answered, the drawing is not made)
NO_DRAWING = "No drawing (RDKit is not installed)"

CRYSTALNETS_DOI = "10.21468/SciPostChem.1.2.005"
CRYSTALNETS_CITATION = ("L. Zoubritzky and F.-X. Coudert, CrystalNets.jl: Identification of Crystal Topologies, "
                        "SciPost Chem. 1, 005 (2022), doi:" + CRYSTALNETS_DOI)

#: topology.mode -> CrystalNets.jl's keyword arguments (its StructureType and Clustering, src/options.jl): ``atoms``
#: keeps each atom a vertex (EachVertex: vertices of degree 2 or lower are removed, as in analyze's atoms mode),
#: ``sbu`` maps each building unit to one vertex (MOF, SingleNodes, as analyze's single-node representation),
#: ``auto`` is the package's own guess (Guess: clusters as for MOFs where it finds them, else its Auto)
_JULIA_MODE = {"auto": "structure=StructureType.Guess",
               "atoms": "structure=StructureType.Auto, clusterings=[Clustering.EachVertex]",
               "sbu": "structure=StructureType.MOF, clusterings=[Clustering.SingleNodes]"}
_MARK = "MACE-CRYSTALNETS-RESULT"
#: the Julia program: no exported files, no warnings, the result as the package prints it after a marker line
SCRIPT = ("using CrystalNets; CrystalNets.toggle_export(false); CrystalNets.toggle_warning(false); "
          "r = determine_topology(ARGS[1]; {kw}, cutoff_coeff={cutoff}); "
          "println(\"CrystalNets \", pkgversion(CrystalNets)); println(\"" + _MARK + "\"); "
          "show(stdout, MIME(\"text/plain\"), r); println()")

_TITLES = {"identify": "Identify topology (RCSR)", "crystalnets": "Identify topology (CrystalNets.jl)"}
_SUBNETS = re.compile(r"^(\d+) interpenetrated substructures:\s*$")
_SUBNET = re.compile(r"^\W*Subnet\s+(\d+)\s*\S+\s*(.*)$")


def _refuse(text: str, axis: str = "", category: str = "input", value: Any = None) -> RefusedError:
    return RefusedError([Refusal(text, axis=axis, value=value, category=category)])


def _fmt(x: float) -> str:
    return f"{float(x):g}"


def _check_3d(source: Structure, kind_id: str) -> None:
    if source is None or source.periodicity != 3:
        got = None if source is None else source.periodicity
        raise KindError(f"BK19: {kind_id}: the source is {got}D, not 3D")


def _to_analysis(structure: Structure):
    """BK111: ``structure`` (3D) as ``mace.analysis.structure.Structure``: the cell rows, fractional coordinates
    (the Cartesian positions in that cell, so ``frac · cell`` is where the atoms are drawn), numbers and pbc."""
    from mace.analysis.structure import Structure as AnalysisStructure
    cell = np.array([[float(x) for x in v] for v in structure.lattice], float)
    if abs(np.linalg.det(cell)) < 1e-12:
        raise KindError("BK111: the structure's cell is singular")
    frac = np.asarray(structure.positions, float).reshape(-1, 3) @ np.linalg.inv(cell)
    return AnalysisStructure(cell, frac, np.asarray(structure.numbers, int), structure.pbc)


# --- topology.identify ---------------------------------------------------------------------------------------------

def overlay_data(result: Mapping[str, Any], cell: Sequence[Sequence[float]]) -> Dict[str, Any]:
    """The net to draw over the structure: ``analyze``'s ``net_frac`` (fractional in ``cell``, rows in Å),
    ``net_edges`` (``[u, v, image]``: u in cell 0 bonded to v in cell ``image``) and ``net_labels``, unchanged."""
    return {"frac": result["net_frac"], "edges": result["net_edges"], "labels": result["net_labels"],
            "cell": [[float(x) for x in row] for row in cell]}


def _no_net(result: Mapping[str, Any]) -> bool:
    return not result.get("vertices") or not any(n.get("periodicity", 0) > 0 for n in result.get("nets", ()))


def identify(source: Structure, values: Mapping[str, Any], *, ctx: Any = NOCTX, seed: Optional[int] = None) -> Built:
    """``topology.identify``: ``mace.analysis.topology.analyze`` on the source (``topology.mode``,
    ``topology.tolerance``), its nets named against RCSR, the net for the overlay and the building units drawn."""
    _check_3d(source, "topology.identify")
    from mace.analysis import topology
    mode = str(values.get("topology.mode", "auto"))
    tol = float(values.get("topology.tolerance", TOLERANCE_DEFAULT))
    ast = _to_analysis(source)
    ctx.progress(0.05, "net")
    r = topology.analyze(ast, mode=mode, tolerance=tol)
    if _no_net(r):
        raise _refuse(R_TOPO_1.format(x=_fmt(tol)), axis="topology.tolerance", value=tol, category="structure")
    ctx.check()
    ctx.progress(0.6, "building units")
    pieces = units(source, tol)
    drawn = depictions(pieces, ctx=ctx)
    nets = [{"topology": n["topology"], "matches": n["matches"], "vertex_classes": n["vertex_classes"],
             "td10": n["td10"], "periodicity": n["periodicity"], "vertices": n["vertices"], "copies": n["copies"]}
            for n in r["nets"]]
    report = {"summary": r["summary"], "mode": r["mode"], "vertices": r["vertices"], "edges": r["edges"],
              "nets": nets, "overlay": overlay_data(r, ast.cell), "units": drawn, "citation": r["citation"]}
    names = ", ".join(r["summary"]["topologies"]) or "unknown"
    parts = [f"{names} (RCSR)", f"{r['vertices']} vertices, {r['edges']} edges ({r['mode']})"]
    if r["summary"].get("note"):
        parts.append(r["summary"]["note"])
    if drawn and drawn[0]["note"] == NO_DRAWING:
        parts.append(f"{len(drawn)} building unit{'s' if len(drawn) != 1 else ''}, not drawn (RDKit is not "
                     "installed)")
    elif drawn:
        parts.append(f"{len(drawn)} building unit{'s' if len(drawn) != 1 else ''} drawn")
    return Built(structure=None, summary="; ".join(parts), report=report)


# --- building units ------------------------------------------------------------------------------------------------

def _graph_key(symbols: Sequence[str], adj: Sequence[Sequence[int]]) -> str:
    """A key equal for isomorphic element-labeled graphs (three Weisfeiler-Lehman rounds over the element labels),
    in practice unique for the small organic pieces of a framework."""
    lab = list(symbols)
    for _ in range(3):
        lab = [hashlib.sha1((lab[i] + "|" + ",".join(sorted(lab[j] for j in adj[i]))).encode()).hexdigest()[:16]
               for i in range(len(lab))]
    return ",".join(sorted(Counter(lab).elements()))


def _formula(symbols: Sequence[str]) -> str:
    c = Counter(symbols)
    order = sorted(c, key=lambda s: (s != "C", s != "H", s))
    return "".join(f"{s}{c[s] if c[s] > 1 else ''}" for s in order)


def units(source: Structure, tolerance: float = TOLERANCE_DEFAULT) -> List[Dict[str, Any]]:
    """The organic building units of a framework, each once: ``[{"label", "count", "structure", "cut"}]``.

    The pieces of ``mace.analysis.topology.sbu_net``'s rule (topology.py ``sbu_net``, the ``inorganic`` list):
    the bonded atoms of ``atom_net(st, tolerance, metal_metal=True)`` without the metal atoms (not in
    ``topology.NONMETALS``) and without the non-carbon atoms that bond to a metal and to no carbon ("metal atoms
    with the non-carbon atoms that bond only to metals (oxo, hydroxo, halide bridges) form the inorganic building
    units"); the connected rest, hydrogens included. A piece is a unit when it holds carbon, is finite and bonds to
    a metal (a linker; a guest molecule or an all-organic framework is none), made whole across the cell faces as a
    0D structure. Units equal in formula and bonded graph are listed once, with their number per cell (``count``);
    ``cut`` is how many of its atoms bonded to a metal. A framework without metal or carbon (SOD) has none."""
    from mace.analysis import topology
    ast = _to_analysis(source)
    net = topology.atom_net(ast, tolerance, metal_metal=True)
    sym = net.labels
    n = net.n
    metal = [s not in topology.NONMETALS for s in sym]
    carbon_bonded = [False] * n
    for u, v, _t in net.edges:
        if sym[v] == "C":
            carbon_bonded[u] = True
        if sym[u] == "C":
            carbon_bonded[v] = True
    inorganic = [metal[i] or (sym[i] not in ("C", "H") and not carbon_bonded[i]
                              and any(metal[w] for w, _ in net.adj[i])) for i in range(n)]
    seen = [False] * n
    found: Dict[str, Dict[str, Any]] = {}
    for s in range(n):
        if inorganic[s] or seen[s]:
            continue
        seen[s] = True
        off = {s: np.zeros(3)}
        members, q, infinite = [s], deque([s]), False
        while q:
            u = q.popleft()
            for w, t in net.adj[u]:
                if inorganic[w]:
                    continue
                o = off[u] + np.asarray(t, float)
                if w not in off:
                    off[w] = o
                    seen[w] = True
                    members.append(w)
                    q.append(w)
                elif np.any(np.abs(o - off[w]) > 0.5):
                    infinite = True
        syms = [sym[m] for m in members]
        cut = sum(1 for m in members if any(metal[w] for w, _ in net.adj[m]))
        if infinite or "C" not in syms or not cut:
            continue
        index = {m: k for k, m in enumerate(members)}
        adj = [[index[w] for w, _ in net.adj[m] if w in index] for m in members]
        key = _formula(syms) + "/" + _graph_key(syms, adj)
        if key in found:
            found[key]["count"] += 1
            continue
        cart = np.array([(net.frac[m] + off[m]) @ net.cell for m in members])
        cart -= cart.mean(axis=0)
        numbers = [int(ast.numbers[m]) for m in members]
        st = Structure.from_cell(numbers, cart.tolist(), None, pbc=(False, False, False))
        found[key] = {"label": _formula(syms), "count": 1, "structure": st, "cut": cut}
    return sorted(found.values(), key=lambda u: (-u["count"], u["label"]))


def depictions(pieces: Sequence[Mapping[str, Any]], *, ctx: Any = NOCTX) -> List[Dict[str, Any]]:
    """Each unit's 2D drawing (SVG) by ``molecule.depict``: the bond orders for the first total charge 0, -1, ...,
    -cut that RDKit finds valid (a carboxylate linker cut from its metals is an anion: BTC is found at -3); no
    drawing (``svg`` None, ``note`` says why) when none is, or when RDKit is not installed (``NO_DRAWING``, R456-D-3).
    RDKit runs inside ``deps.require`` (BK82: a broken install is the kind's refusal)."""
    if not pieces:
        return []
    if not deps.status("rdkit")[0]:
        return [{"label": p["label"], "count": p["count"], "charge": None, "svg": None, "note": NO_DRAWING}
                for p in pieces]
    import dataclasses
    from mace.builder import molecule
    out = []
    with deps.require("rdkit", _TITLES["identify"]):
        import rdkit  # noqa: F401  (a missing RDKit is the kind's refusal, before any drawing)
        for k, p in enumerate(pieces):
            ctx.check()
            svg, charge, note = None, None, "RDKit found no valid bond orders for this unit"
            for q in range(0, -int(p["cut"]) - 1, -1):
                try:
                    built = molecule.depict(dataclasses.replace(p["structure"], charge=q),
                                            {"depict.format": "svg", "depict.size": DEPICT_SIZE})
                except RefusedError:
                    continue
                svg, charge, note = built.report["text"], q, ""
                break
            out.append({"label": p["label"], "count": p["count"], "charge": charge, "svg": svg, "note": note})
            ctx.progress(0.6 + 0.4 * (k + 1) / len(pieces), "building units")
    return out


# --- topology.crystalnets ------------------------------------------------------------------------------------------

def _timeout() -> float:
    raw = os.environ.get(TIMEOUT_ENV, "").strip()
    try:
        t = float(raw) if raw else float(TIMEOUT_S)
    except ValueError:
        t = float(TIMEOUT_S)
    return t if t > 0 and math.isfinite(t) else float(TIMEOUT_S)


def cif_text(source: Structure) -> str:
    """The structure as a P1 CIF: the cell's lengths and angles, one site per atom (labels element + number)."""
    from mace.analysis.structure import symbols_of
    ast = _to_analysis(source)
    lat = ast.lattice()
    lines = ["data_mace", "_symmetry_space_group_name_H-M 'P 1'", "_symmetry_Int_Tables_number 1",
             "loop_", "_symmetry_equiv_pos_as_xyz", "x,y,z"]
    for k in ("a", "b", "c"):
        lines.append(f"_cell_length_{k} {lat[k]:.8f}")
    for k in ("alpha", "beta", "gamma"):
        lines.append(f"_cell_angle_{k} {lat[k]:.8f}")
    # the fractional coordinates in the cell of those lengths and angles (a, b, c as rows, a along x)
    frac = ast.frac
    lines += ["loop_", "_atom_site_label", "_atom_site_type_symbol", "_atom_site_fract_x", "_atom_site_fract_y",
              "_atom_site_fract_z"]
    for i, (s, f) in enumerate(zip(symbols_of(ast.numbers), frac)):
        lines.append(f"{s}{i + 1} {s} {f[0]:.10f} {f[1]:.10f} {f[2]:.10f}")
    return "\n".join(lines) + "\n"


def _result_of(text: str) -> str:
    """One substructure's result without its clustering prefix ("EachVertex: sod, SOD" -> "sod, SOD"; with several
    clusterings, "AllNodes, SingleNodes: tbo | PE: ..." -> the first one's)."""
    first = text.strip().split("|")[0].strip()
    first = first.splitlines()[0] if first else ""
    if ":" in first and not first.startswith("FAILED"):
        head, rest = first.split(":", 1)
        if not head.strip()[:1].isdigit():
            first = rest
    return first.strip()


def _names_of(text: str) -> List[str]:
    """The net's names in one substructure's text: RCSR's symbol first, then the package's other names ("sod, SOD":
    the zeolite code); [] for an unnamed net (its genome: "UNKNOWN ..." or "3-<name> (...)"), "0-dimensional" and
    "FAILED with: ..."."""
    r = _result_of(text)
    if not r or r.startswith(("UNKNOWN", "FAILED", "0-dimensional")) or r[0].isdigit():
        return []
    return [x.strip() for x in r.split(",") if x.strip()]


def parse_crystalnets(stdout: str) -> Dict[str, Any]:
    """CrystalNets.jl's answer as ``SCRIPT`` prints it: ``{"version", "text", "nets": [{"topology", "text"}]}``
    (``InterpenetratedTopologyResult``'s text: one net, or "<n> interpenetrated substructures:" and one
    "⋅ Subnet i → <result>" line each)."""
    lines = stdout.splitlines()
    version = ""
    for ln in lines:
        if ln.startswith("CrystalNets "):
            version = ln.split(None, 1)[1].strip()
    if _MARK in lines:
        lines = lines[lines.index(_MARK) + 1:]
    text = "\n".join(lines).strip()
    body = [ln for ln in text.splitlines() if ln.strip()]
    nets: List[Dict[str, Any]] = []
    if body and _SUBNETS.match(body[0]):
        for ln in body[1:]:
            m = _SUBNET.match(ln)
            if m:
                names = _names_of(m.group(2))
                nets.append({"topology": names[0] if names else None, "names": names, "text": m.group(2).strip()})
    elif body:
        names = _names_of(text)
        nets.append({"topology": names[0] if names else None, "names": names, "text": text})
    return {"version": version, "text": text, "nets": nets}


def crystalnets(source: Structure, values: Mapping[str, Any], *, ctx: Any = NOCTX,
                seed: Optional[int] = None) -> Built:
    """``topology.crystalnets``: CrystalNets.jl's ``determine_topology`` on the source, in the user's own Julia
    (a separate process). ``topology.mode`` picks its structure type and clustering, ``topology.tolerance`` scales
    its bond coefficient (``CUTOFF_DEFAULT`` at the default tolerance). A missing package or a failed run is a
    refusal naming julia and its first error line; the run stops after ``TIMEOUT_S`` (``MACE_CRYSTALNETS_TIMEOUT``)."""
    _check_3d(source, "topology.crystalnets")
    title = _TITLES["crystalnets"]
    exe = shutil.which("julia")
    if exe is None:
        raise RefusedError([deps.refusal("crystalnets", title) or Refusal(
            deps.MISSING_PROGRAM.format(kind=title, program="julia", hint=deps.COMPONENTS["crystalnets"].hint),
            axis="component", value="crystalnets", category="build")])
    mode = str(values.get("topology.mode", "auto"))
    tol = float(values.get("topology.tolerance", TOLERANCE_DEFAULT))
    cutoff = round(CUTOFF_DEFAULT * tol / TOLERANCE_DEFAULT, 6)
    program = SCRIPT.format(kw=_JULIA_MODE.get(mode, _JULIA_MODE["auto"]), cutoff=repr(cutoff))
    timeout = _timeout()
    work = str(getattr(ctx, "work_dir", None) or os.getcwd())
    try:
        scratch = tempfile.TemporaryDirectory(prefix=".mace-crystalnets-", dir=work)
    except OSError as exc:
        raise _refuse(R_CN_WORK.format(folder=work, error=exc.strerror or exc), category="build") from None
    ctx.progress(0.05, "CrystalNets.jl")
    with scratch as tmp:
        cif = Path(tmp) / "structure.cif"
        cif.write_text(cif_text(source), encoding="utf-8")
        try:
            proc = subprocess.run([exe, "--startup-file=no", "--color=no", "-e", program, str(cif)], cwd=tmp,
                                  capture_output=True, text=True, timeout=timeout, stdin=subprocess.DEVNULL)
        except subprocess.TimeoutExpired:
            raise _refuse(R_CN_TIME.format(seconds=int(timeout) if timeout == int(timeout) else timeout),
                          category="build") from None
    if proc.returncode != 0:
        if _NOT_FOUND in (proc.stderr or ""):          # the package went missing after the probe: grayed from now on
            raise deps.lost("crystalnets", title)
        errs = [ln.strip() for ln in (proc.stderr or "").splitlines() if ln.strip()]
        line = next((ln for ln in errs if ln.startswith("ERROR")), errs[0] if errs else "no error text")
        raise _refuse(R_CN_STOPPED.format(rc=proc.returncode, line=line[:160]), axis="component",
                      value="crystalnets", category="build")
    res = parse_crystalnets(proc.stdout or "")
    nets = res["nets"]
    results = [_result_of(n["text"]) for n in nets]
    if not nets or all(r.startswith("0-dimensional") for r in results):
        raise _refuse(R_TOPO_1.format(x=_fmt(tol)), axis="topology.tolerance", value=tol, category="structure")
    if all(r.startswith("FAILED") for r in results):
        raise _refuse(R_CN_FAILED.format(message=results[0][len("FAILED with:"):].strip()[:150] or "no reason"),
                      category="build")
    names = sorted({n["topology"] or "unknown" for n in nets})
    summary = {"topologies": names, "interpenetration": len(nets)}
    if len(nets) > 1:
        summary["note"] = f"{len(nets)} interpenetrated substructures"
    report = {"summary": summary, "mode": mode, "nets": nets,
              "crystalnets": {"version": res["version"], "text": res["text"], "cutoff_coeff": cutoff},
              "citation": CRYSTALNETS_CITATION}
    parts = [f"{', '.join(names)} (CrystalNets.jl{' ' + res['version'] if res['version'] else ''})"]
    if len(nets) > 1:
        parts.append(summary["note"])
    return Built(structure=None, summary="; ".join(parts), report=report)
