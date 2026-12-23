"""The screening funnel's hand-off (BUILDER §9 BK72, §15.10): ``to_workflow``.

``funnel.to_workflow`` reads a ranked screen index (the ``index.jsonl`` of ``screen.rank``) and writes, in that
screen run's folder, ``workflow-<short_hash(recipe, 8)>/`` (the recipe: the kind, its values without the input
file and the input index's sha256, as ``screen.run_folder``):

* ``inputs/<token>.cif``: the best ``funnel.top_k`` candidates (by ``mlip_rank``), each as built (the candidate file
  of the enumeration job, the structure ``screen.on_finish`` saved as the material) or, with ``funnel.geometry =
  "relaxed"``, its MLIP-relaxed geometry from the pre-screen's ``relaxed/`` folder. A 3D candidate is written in its
  own cell and its space group when the group's operations give back every atom (``mace.preopt.cifout``, the CIF
  writer of the deck path), else in P1 with the reason; a slab, chain or molecule in P1 in the box of its candidate
  file (the positions as built, the periodic axes first), the CIF the workflow's CIF start converts once it is told
  the dimensionality;
* ``workflow_spec.json``: a version 1 spec, ``{"version", "label", "inputs": {"type": "cif", "directory": "inputs"},
  "template"}``. It names no method, no basis, no resources and no other setting, so ``mace workflow --spec`` plans
  every step with ``mace workflow``'s own defaults (the CRYSTAL method of its CIF start, spin-polarized; BK72). The
  one addition is for a 2D, 1D or 0D set: the first step carries the structure's own dimensionality as its only
  override (``steps.<first>_1.overrides.dimensionality``: SLAB, POLYMER or MOLECULE), the way the example suite
  converts its slab and chain (``mace convert`` with ``dimensionality``); the workflow's CIF start detects each CIF's
  dimensionality as ``mace convert --batch`` does, so the override states the candidate's kind, it does not correct
  it;
* ``README.txt``: the candidates with their rank, formula and screening numbers, each beside the model, its tier and
  its training reference (BK69; the MLIP energies are never compared with another method's, BK68).

The default template is the one ``mace workflow`` and New Workflow start on: ``full_electronic`` (the planner's menu
default "3", ``planner.py`` "Select workflow template"; ``mace workflow --workflow``'s default; the GUI dialog's
draft). Refusals: an input that is not a ranked screen (provisional text), lines of two methods (BK68's text),
``top_k`` above the ranked count (R-fun-1), candidates of different periodicities (one workflow converts its CIFs
with one dimensionality; provisional), a molecule set with a template step CRYSTAL does not run for molecules
(``mace.codes.crystal.d3_scope.PERIODIC_ONLY``; provisional), and an MLIP-relaxed geometry a single-point screen
does not have (provisional). Nothing in the folder depends on the clock: the same input gives the same files.

Guarded (BK3): standard library, ``mace.core`` and guarded ``mace.builder`` modules at module level; ase, spglib,
numpy, ``mace.preopt``, ``mace.workflow`` and ``mace.codes`` only inside functions.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

from mace.core.dimensionality import DIM_LABELS
from mace.core.identity import canonical_json, short_hash
from mace.core.refusal import Refusal, RefusedError

from .base import NOCTX, Built

__all__ = ["R_FUN_1", "NOT_RANKED", "MIXED_PERIODICITY", "MOLECULE_STEPS", "NOT_RELAXED", "DEFAULT_TEMPLATE",
           "SPEC_FILE", "README_FILE", "INPUTS", "check_top_k", "workflow_folder", "write_cif", "to_workflow"]

#: R-fun-1 (§15.10, verbatim)
R_FUN_1 = "top_k {k} is larger than the {n} ranked candidates"
#: an input that is not a ranked screen: R-scr-1's sibling (provisional)
NOT_RANKED = "{path} is not a ranked screen; rank it first (Rank Screened Candidates)"
#: the top candidates of more than one periodicity (provisional)
MIXED_PERIODICITY = ("The top {k} candidates are {dims}: a workflow converts all its CIFs with one dimensionality; "
                     "send one periodicity at a time")
#: a molecule set with a step CRYSTAL does not run for molecules (provisional)
MOLECULE_STEPS = ("The {template} template runs {steps}, which CRYSTAL does not run for a molecule: {why}. Choose a "
                  "template without {them}: {fits}")
#: funnel.geometry "relaxed" on a candidate without an MLIP-relaxed geometry (provisional)
NOT_RELAXED = "{token} has no MLIP-relaxed geometry (a single-point screen); send it as built"

#: the template mace workflow and New Workflow start on (module doc)
DEFAULT_TEMPLATE = "full_electronic"
SPEC_FILE = "workflow_spec.json"
README_FILE = "README.txt"
INPUTS = "inputs"
#: spglib's distance tolerance (Å) for a 3D candidate's group: the deck writer's (handoff_in.SYMPREC)
SYMPREC = 1e-5
#: why a 2D, 1D or 0D candidate is written in P1 (cifout's reason, shown in the report and the README)
LOW_DIM_P1 = {2: "a slab is written in P1 (the converter maps most layer groups only when they are named)",
              1: "a chain is written in P1 (rod group 1, as mace convert writes chains)",
              0: "a molecule is written in P1 (point group 1, as mace convert writes molecules)"}
_NOUN = {3: "3D", 2: "2D", 1: "1D", 0: "0D"}
#: rank.by in words (kinds/screen.py's choice labels)
_BY = {"mlip_energy_per_atom": "energy per atom", "mlip_volume_change": "volume change (its size)",
       "mlip_max_force": "largest force"}


def _refused(text: str, *, axis: str = "", category: str = "input") -> RefusedError:
    return RefusedError([Refusal(text, axis=axis, category=category)])


def check_top_k(k: int, n: int) -> Optional[str]:
    """R-fun-1's text when ``k`` is larger than the ``n`` ranked candidates, else None."""
    return R_FUN_1.format(k=int(k), n=int(n)) if int(k) > int(n) else None


def workflow_folder(screen_run: Path, params: Mapping[str, Any], input_sha256: str) -> Path:
    """``<screen run>/workflow-<short_hash(recipe, 8)>/`` (module doc)."""
    recipe = canonical_json({"kind": "funnel.to_workflow", "params": dict(params), "input": input_sha256})
    return Path(screen_run) / f"workflow-{short_hash(recipe, 8)}"


def _ds(ds: Any, name: str) -> Any:
    return ds[name] if isinstance(ds, dict) else getattr(ds, name)


def write_cif(path: Path, atoms: Any, periodicity: int, *, name: str, header: Sequence[str]) -> Dict[str, Any]:
    """``atoms`` (a candidate file's atoms: its own cell, or the box of a 0D-2D candidate) as the CIF at ``path``
    through ``mace.preopt.cifout.write``: a 3D structure in its space group when spglib finds one above P1 and the
    group's operations give back every atom (cifout's read-back), else P1; 0D-2D in P1. Returns cifout's answer
    ``{"mode", "reason", "group"}``."""
    from mace.preopt import cifout
    if periodicity != 3:
        return cifout.write(path, atoms, name=name, header=list(header), p1_reason=LOW_DIM_P1[periodicity])
    import spglib
    from ase.spacegroup import Spacegroup
    from mace.utils.spg import check_cell
    check_cell(atoms.cell.array, atoms.positions)
    ds = spglib.get_symmetry_dataset((atoms.cell[:], atoms.get_scaled_positions(), [int(z) for z in atoms.numbers]),
                                     symprec=SYMPREC)
    if ds is None:
        return cifout.write(path, atoms, name=name, header=list(header),
                            p1_reason="spglib found no space group at 1e-05 Å")
    number = int(_ds(ds, "number"))
    group = Spacegroup(number, setting=1) if number > 1 else None
    return cifout.write(path, atoms, name=name, header=list(header), spacegroup=group,
                        kinds=[int(x) for x in _ds(ds, "equivalent_atoms")])


def _read(path: Path, periodicity: int):
    import warnings
    import ase.io
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        atoms = ase.io.read(str(path))
    if periodicity == 3:
        atoms.pbc = True
    return atoms


def _all_lines(index: Path) -> List[Dict[str, Any]]:
    return [json.loads(x) for x in Path(index).read_text(encoding="utf-8").splitlines() if x]


def _num(v: Any, fmt: str) -> str:
    return "-" if v is None else format(float(v), fmt)


def _readme(folder: Path, run_name: str, method: Mapping[str, Any], by: str, geometry: str, template: str,
            sequence: Sequence[str], rows: Sequence[Mapping[str, Any]], spec: Mapping[str, Any]) -> str:
    head = [f"Top {len(rows)} candidates of the screen {run_name}, ranked by {_BY.get(by, by)} (lowest first).",
            f"Model: {method.get('label', '?')} · tier {method.get('tier', '?')} · {method.get('reference', '?')}",
            "MLIP numbers come from this model alone; they are never compared with another method's energies.",
            f"Geometry: {'MLIP-relaxed (the pre-screen relaxed/ files)' if geometry == 'relaxed' else 'as built'}",
            "",
            f"{'Rank':>4}  {'Candidate':<14} {'Formula':<12} {'E/atom (eV/atom)':>17} {'ΔV (%)':>8} "
            f"{'F_max (eV/Å)':>13}  CIF"]
    for r in rows:
        head.append(f"{r['rank']:>4}  {r['token']:<14} {str(r.get('formula') or ''):<12} "
                    f"{_num(r.get('mlip_energy_per_atom'), '.6f'):>17} {_num(r.get('mlip_volume_change'), '.3f'):>8} "
                    f"{_num(r.get('mlip_max_force'), '.4f'):>13}  {r['file']}"
                    + ("" if r["cif"]["mode"] == "input_group" else f"  (P1: {r['cif']['reason']})"))
    dim = ((spec.get("steps") or {}).get(f"{sequence[0]}_1") or {}).get("overrides", {}).get("dimensionality")
    head += ["",
             f"Workflow: {SPEC_FILE}, template {template} ({' -> '.join(sequence)}), with the settings mace workflow "
             "uses by default for every step (no method, basis or resources are set here)"
             + (f"; the first step converts the CIFs as {dim}." if dim else "."),
             "Write its plan, then run it:",
             f"  mace workflow --spec {folder / SPEC_FILE} --write-plan",
             "or open the CIFs in New Workflow (Workflows › New Workflow…) to change the template and settings first.",
             ""]
    return "\n".join(head)


def to_workflow(source: Any, values: Mapping[str, Any], *, ctx: Any = None, seed: Any = None) -> Built:
    """``funnel.to_workflow`` (module doc)."""
    from mace.workflow.common.constants import WORKFLOW_TEMPLATES
    from . import screen as S
    ctx = NOCTX if ctx is None else ctx
    value = values["funnel.screen"]
    job_out, lines, inp = S.read_input(value)
    run = inp["screen"]
    if run is None or run.get("kind") != "screen.rank":
        raise _refused(NOT_RANKED.format(path=S._path_of(value)), axis="funnel.screen")
    index = Path(inp["path"])
    methods = {x.get("method_fingerprint") for x in _all_lines(index) if x.get("mlip_rank") is not None}
    if len(methods) > 1 or None in methods:
        raise _refused(S.MIXED_METHODS, axis="funnel.screen")
    ranked = sorted((x for x in lines if x.get("mlip_rank") is not None), key=lambda x: (int(x["mlip_rank"]),
                                                                                        int(x["i"])))
    top_k = int(values.get("funnel.top_k", 10))
    why = check_top_k(top_k, len(ranked))
    if why:
        raise _refused(why, axis="funnel.top_k")
    chosen = ranked[:top_k]
    dims = sorted({int(x.get("periodicity", 3)) for x in chosen}, reverse=True)
    if len(dims) > 1:
        raise _refused(MIXED_PERIODICITY.format(k=top_k, dims=" and ".join(_NOUN[d] for d in dims)),
                       axis="funnel.screen")
    p = dims[0]
    template = values.get("funnel.template") or DEFAULT_TEMPLATE
    sequence = list(WORKFLOW_TEMPLATES[template])
    if p == 0:
        from mace.codes.crystal.d3_scope import PERIODIC_ONLY
        from mace.workflow.common.constants import PLANNER_TEMPLATE_MENU
        bad = [s for s in sequence if s in PERIODIC_ONLY]
        if bad:
            menu = list(PLANNER_TEMPLATE_MENU) + [t for t in WORKFLOW_TEMPLATES if t not in PLANNER_TEMPLATE_MENU]
            fits = [t for t in menu if not set(WORKFLOW_TEMPLATES[t]) & set(PERIODIC_ONLY)]
            raise _refused(MOLECULE_STEPS.format(template=template, steps=" and ".join(bad),
                                                 why="; ".join(PERIODIC_ONLY[s] for s in bad),
                                                 them="them" if len(bad) > 1 else "it", fits=", ".join(fits)),
                           axis="funnel.template")
    geometry = values.get("funnel.geometry", "built")
    if geometry == "relaxed":
        missing = next((x for x in chosen if not x.get("relaxed")), None)
        if missing is not None:
            raise _refused(NOT_RELAXED.format(token=missing["token"]), axis="funnel.geometry")
    params = {k: v for k, v in values.items() if k != "funnel.screen"}
    folder = workflow_folder(index.parent, params, inp["sha256"])
    inputs = folder / INPUTS
    inputs.mkdir(parents=True, exist_ok=True)
    rows: List[Dict[str, Any]] = []
    n = len(chosen)
    for k, line in enumerate(chosen):
        ctx.check()
        ctx.progress(k / max(n, 1), f"{k:,} of {n:,} candidates written")
        rel = line["relaxed"] if geometry == "relaxed" else line["file"]
        atoms = _read(Path(job_out) / str(rel), p)
        token = str(line["token"])
        target = inputs / f"{token}.cif"
        header = [f"# MACE: candidate {token} of {index.parent.name}, rank {line['mlip_rank']} "
                  f"({'MLIP-relaxed' if geometry == 'relaxed' else 'as built'}; {README_FILE})"]
        tmp = target.with_name(f".{target.name}.tmp")
        cif = write_cif(tmp, atoms, p, name=token, header=header)
        os.replace(tmp, target)
        rows.append({"rank": int(line["mlip_rank"]), "token": token, "file": f"{INPUTS}/{target.name}",
                     "formula": line.get("formula"), "n_atoms": line.get("n_atoms"), "periodicity": p,
                     "source": str(rel), "cif": cif,
                     **{key: line.get(key) for key in ("mlip_energy_per_atom", "mlip_volume_change", "mlip_max_force")}})
    spec: Dict[str, Any] = {"version": 1, "label": f"{index.parent.name}-top{top_k}",
                            "inputs": {"type": "cif", "directory": INPUTS}, "template": template}
    if p != 3:
        spec["steps"] = {f"{sequence[0]}_1": {"overrides": {"dimensionality": DIM_LABELS[p]}}}
    method = dict(run.get("method") or {})
    by = (run.get("params") or {}).get("rank.by", "mlip_energy_per_atom")
    _write_text(folder / SPEC_FILE, json.dumps(spec, indent=2) + "\n")
    _write_text(folder / README_FILE, _readme(folder, index.parent.name, method, by, geometry, template, sequence,
                                              rows, spec))
    ctx.progress(1.0, f"{n:,} of {n:,} candidates written", force=True)
    notes = [f"{r['token']}: {r['cif']['reason']}" for r in rows if r["cif"]["mode"] != "input_group" and p == 3]
    command = f"mace workflow --spec {folder / SPEC_FILE} --write-plan"
    summary = (f"{n:,} candidate{'s' if n != 1 else ''} written to {folder.name} with a workflow spec "
               f"({template}: {' → '.join(sequence)}); next: {command}")
    report = {"kind": "funnel.to_workflow", "folder": str(folder), "folder_name": folder.name,
              "spec": str(folder / SPEC_FILE), "readme": str(folder / README_FILE), "screen": str(index),
              "job": str(job_out), "count": n, "template": template, "sequence": sequence, "geometry": geometry,
              "dimensionality": DIM_LABELS[p], "by": by, "method": method, "inputs": rows, "notes": notes,
              "command": command}
    return Built(structure=None, summary=summary, report=report)


def _write_text(path: Path, text: str) -> None:
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)
