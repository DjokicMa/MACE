"""Go on with the selected magnetic orderings (MAG-SPEC §11.4 item 4): the copy behind ``mace database --action
orderings --select RULE --copy-to DIR`` and the Material page's "Continue With…".

``copy(conn, materials, rule, dest, ...)`` ranks each material's orderings with ``mace.properties.rows.orderings``
and ``select_orderings`` (one rule for every surface), then writes per material:

* one ordering selected: ``DIR/<material>.mcif`` (the ordering's magnetic CIF, byte for byte) and its entry in
  ``DIR/magnetic_ordering.json`` (``mace.magnetic.study.point``), so the runs made from it are that ordering's;
* several: ``DIR/<material>/<ID>/<material>.mcif`` and ``DIR/<material>/magnetic_orderings.json``, the study with
  the selected entries only.

With a sequence it writes ``DIR/workflow_spec.json`` (a version 2 spec, its own writer, checked by
``mace.workflow.spec.validate_spec`` before it is written) and a README. The study form of the spec
(``inputs.magnetic.studies``) needs a MACE whose spec reads it (``mace.workflow.spec.MAGNETIC_INPUTS``); without it
a material with several selected orderings gets its files and a closing line, and no spec is written. No spec
lists two files of one name. Nothing is submitted.

Standard library at import; MACE's modules are imported inside the functions.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

SPEC_FILE = "workflow_spec.json"
README_FILE = "README.txt"
NOT_EMPTY = "mace database: {dest} is not empty: give an empty or new folder"
NO_GROUP = "mace database: no material has two runs with magnetic results to compare"
NOTHING = "Nothing was selected, so nothing was copied."
SEVERAL = ("{material}: {n} orderings selected; a workflow runs one ordering per structure: run each folder as its "
           "own workflow, or select one")
NO_SEQUENCE = "Give --sequence to also write a workflow spec."


class SelectError(ValueError):
    """A refusal of the copy, said as one sentence (the command exits 2)."""


def _input_of(conn, calc_id: str) -> Optional[Path]:
    """The input a run was started from, on disk: its recorded input, else the input beside its output."""
    from mace.properties import rows
    got = conn.execute("SELECT input_file, output_file FROM calculations WHERE calc_id = ?", (calc_id,)).fetchone()
    if got is None:
        return None
    base = rows._db_dir(conn)
    inp = rows._on_disk(got[0], base)
    if inp is None:
        out = rows._on_disk(got[1], base)
        if out is not None:
            from mace.properties.defs.magnetic_order import input_beside
            inp = input_beside(out)
    return inp


def _study_file(inp: Path) -> Optional[Path]:
    """The study file that holds a run's ordering (``mace.magnetic.study.find``'s two rules): one folder up, else
    the pointer file's ``study_file``."""
    from mace.magnetic import study
    up = inp.parent.parent / study.STUDY_FILE
    found = study.find(inp)
    if found is None:
        return None
    from mace.utils.recorded_files import may_open
    if up.is_file() and may_open(up) and json.loads(up.read_text(encoding="utf-8")).get("study") == found[0].get("study"):
        return up
    pointer = inp.parent / study.POINTER_FILE
    if pointer.is_file():
        entry = (json.loads(pointer.read_text(encoding="utf-8")).get("inputs") or {})
        entry = entry.get(inp.name) or entry.get("*") or {}
        if entry.get("study_file") and (inp.parent / entry["study_file"]).is_file() and may_open(inp.parent / entry["study_file"]):
            return (inp.parent / entry["study_file"]).resolve()
    return None


def _dump(obj: Any) -> str:
    from mace.core.identity import canonical_json
    return canonical_json(obj) + "\n"


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(".%s.tmp-%d" % (path.name, os.getpid()))
    with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
    os.replace(tmp, path)


def _changed_mcif(source: Path, signs: Sequence[int], elements: Optional[Sequence[str]], dest: Path) -> None:
    """The ordering's magnetic CIF with the signs the run reached (``--include-changed``): its cell, atoms and moment
    sizes; each site's sign the run's own, the atoms of one element taken in the order the run and the file list
    them (the run's elements from its stored site moments; without them, the file's order)."""
    from mace.utils import mcif
    cell = mcif.read_mcif(source)
    if elements and len(elements) == len(signs) and sorted(elements) == sorted(cell.symbols):
        queue: Dict[str, List[int]] = {}
        for el, s in zip(elements, signs):
            queue.setdefault(el, []).append(int(s))
        signs = [queue[el].pop(0) for el in cell.symbols]
    moments = [abs(float(m)) * int(s) for m, s in zip(cell.moments, signs)]
    mcif.write_mcif(dest, cell.cellpar, cell.symbols, cell.fractions, cell.labels, moments,
                    header=[f"MACE: {source.parent.name} as the run ended (the signs it reached)"])


def plan(conn, materials: Sequence[str], rule: str, *, include_changed: bool = False,
         code: Optional[str] = None) -> List[Dict[str, Any]]:
    """Per material: ``rows.select_orderings`` of its ``rows.orderings`` (nothing written)."""
    from mace.properties import rows
    return [rows.select_orderings(rows.orderings(conn, m), rule, include_changed=include_changed, code=code)
            for m in materials]


def copy(conn, materials: Sequence[str], rule: str, dest: Any, *, sequence: Optional[Sequence[str]] = None,
         include_changed: bool = False, chosen: Optional[Dict[str, Sequence[str]]] = None,
         code: Optional[str] = None) -> Dict[str, Any]:
    """Select and copy (module doc). ``chosen``: {material: [ordering ids]} picked by hand (the card's dialog) in
    place of ``rule``'s pick, each id one the material's group lists. ``code``: the code whose table is ranked
    (``rows.select_orderings``); when no material has a table of it, SelectError with the materials' lines. Returns
    ``{"dest", "selections", "written", "spec", "lines"}``: ``lines`` the warnings, the per-material lines and the
    closing lines, in order. SelectError for a ``dest`` that is not empty; ValueError for a rule that is not one."""
    from mace.magnetic import study
    from mace.properties import rows
    from mace.utils.recorded_files import may_open
    dest = Path(dest)
    if dest.exists() and (not dest.is_dir() or any(dest.iterdir())):
        raise SelectError(NOT_EMPTY.format(dest=dest))
    sels = plan(conn, materials, rule, include_changed=include_changed, code=code)
    if code is not None and sels and all(s.get("refused") for s in sels):
        raise SelectError("mace database: " + "; ".join(s["lines"][-1] for s in sels))
    if chosen:
        for s in sels:
            ids = chosen.get(s["material_id"])
            if ids is None:
                continue
            doc = rows.orderings(conn, s["material_id"])
            every = rows.select_orderings(doc, "all", include_changed=include_changed, code=code)
            s["selected"] = [x for x in every["selected"] if x["ordering"] in set(ids)]
            s["warnings"] = []
    lines: List[str] = []
    for s in sels:
        lines += s["warnings"] + s["lines"]
    written: Dict[str, List[str]] = {}
    single: List[str] = []
    several: Dict[str, List[str]] = {}
    for s in sels:
        if not s["selected"]:
            continue
        mid = s["material_id"]
        items = []
        for x in s["selected"]:
            inp = _input_of(conn, x["calc_id"])
            sf = _study_file(inp) if inp is not None else None
            if sf is None:
                lines.append(f"{mid}: {x['label']}: its study file is not in this folder: not copied")
                continue
            data = json.loads(sf.read_text(encoding="utf-8"))
            entry = next((o for o in data.get("orderings", []) if o.get("id") == x["ordering"]), None)
            if entry is not None and entry.get("class") == "nonmagnetic":
                lines.append(f"{mid}: {x['ordering']} is the nonmagnetic calculation: it has no magnetic CIF to copy")
                continue
            if entry is None or not entry.get("structure"):
                lines.append(f"{mid}: {x['label']}: its study lists no magnetic CIF for {x['ordering']}: not copied")
                continue
            if not may_open(sf.parent / entry["structure"]):
                lines.append(f"{mid}: {x['label']}: its magnetic CIF is outside the open folder or hidden: not copied")
                continue
            items.append((x, sf, data, entry))
        if not items:
            continue
        dest.mkdir(parents=True, exist_ok=True)
        if len(items) == 1:
            x, sf, data, entry = items[0]
            target = dest / f"{mid}.mcif"
            src = sf.parent / entry["structure"]
            if x["kind"] == "changed" and x.get("signs"):
                _changed_mcif(src, x["signs"], x.get("elements"), target)
            else:
                target.write_bytes(src.read_bytes())
            study.point(dest, data, entry, inputs=[target.name],
                        reached=x.get("signs") if x["kind"] == "changed" else None)
            written[mid] = [target.name]
            single.append(target.name)
        else:
            folder = dest / mid
            keep = []
            for x, sf, data, entry in items:
                target = folder / entry["id"] / f"{mid}.mcif"
                target.parent.mkdir(parents=True, exist_ok=True)
                src = sf.parent / entry["structure"]
                if x["kind"] == "changed" and x.get("signs"):
                    _changed_mcif(src, x["signs"], x.get("elements"), target)
                else:
                    target.write_bytes(src.read_bytes())
                keep.append({**entry, "folder": entry["id"], "structure": f"{entry['id']}/{mid}.mcif", "inputs": []})
            first = items[0][2]
            _write(folder / study.STUDY_FILE, _dump({**first, "orderings": keep}))
            written[mid] = [f"{mid}/{e['id']}/{mid}.mcif" for e in keep]
            several[mid] = [e["id"] for e in keep]
    n_orderings = sum(len(v) for v in written.values())
    spec_path = None
    if not written:
        # a material with tables was not selected from for the reason its line gives (two codes, a left-out run)
        lines.append(NOTHING if any(s.get("tables") for s in sels) else NO_GROUP)
        return {"dest": str(dest), "selections": sels, "written": written, "spec": None, "lines": lines}
    if sequence:
        from mace.workflow import spec as wspec
        studies_ok = bool(getattr(wspec, "MAGNETIC_INPUTS", False))
        if several and not studies_ok:
            lines += [SEVERAL.format(material=m, n=len(ids)) for m, ids in several.items()]
        else:
            raw: Dict[str, Any] = {"version": 2, "label": "magnetic-orderings",
                                   "inputs": {"type": "cif", "files": sorted(single)},
                                   "sequence": [str(x).strip() for x in sequence]}
            if several:
                raw["inputs"]["magnetic"] = {"studies": [f"{m}/{study.STUDY_FILE}" for m in sorted(several)]}
                raw["steps"] = {f"{raw['sequence'][0]}_1": {"magnetic_choice": {"rule": "all"}}}
            names = [Path(f).name for f in raw["inputs"]["files"]]
            if len(names) != len(set(names)):
                raise SelectError("mace database: two selected files share a name; select one ordering per material")
            wspec.validate_spec(raw, dest)
            spec_path = dest / SPEC_FILE
            _write(spec_path, json.dumps(raw, indent=2, sort_keys=True) + "\n")
    _write(dest / README_FILE, readme(sels, written, sequence, spec_path is not None, several))
    lines.append(f"Selected {n_orderings} ordering{'s' if n_orderings != 1 else ''} of {len(written)} "
                 f"material{'s' if len(written) != 1 else ''} into {dest}.")
    if spec_path is not None:
        lines.append(f"Next: mace workflow --spec {spec_path}")
    elif not sequence:
        lines.append(NO_SEQUENCE)
    return {"dest": str(dest), "selections": sels, "written": written,
            "spec": str(spec_path) if spec_path else None, "lines": lines}


def readme(sels: Sequence[Dict[str, Any]], written: Dict[str, List[str]], sequence: Optional[Sequence[str]],
           spec: bool, several: Dict[str, List[str]]) -> str:
    """The folder's README: what was selected, by which rule and from which runs, and what to run next."""
    from mace.properties import rows
    out = ["Magnetic orderings selected by `mace database --action orderings` (rule: "
           f"{sels[0]['rule'] if sels else ''}).",
           "Energies are compared per formula unit within one code, method, set of numerical settings and calculation "
           "type; the lowest listed ordering is the lowest of those run, not necessarily the ground state.", ""]
    for s in sels:
        if s["material_id"] not in written:
            continue
        out.append(f"{s['material_id']} ({s['group']}):")
        for x, f in zip(s["selected"], written[s["material_id"]]):
            de = "0 (lowest)" if x["de_mev"] == 0 else f"+{rows.display_mev(x['de_mev'])} meV per formula unit"
            out.append(f"  {f}  {x['label']}  {de}  (from {x['calc_id']})")
    out.append("")
    if spec:
        out += [f"Workflow: {SPEC_FILE} ({' -> '.join(sequence or [])}). Write its plan, then run it:",
                f"  mace workflow --spec {SPEC_FILE} --write-plan"]
    elif several and sequence:
        out += [SEVERAL.format(material=m, n=len(ids)) + "." for m, ids in several.items()]
    else:
        out.append("Run a workflow on these files with `mace workflow`, or open the folder in Batch Setup.")
    return "\n".join(out) + "\n"
