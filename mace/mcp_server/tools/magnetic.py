"""The magnetic orderings of a structure: ``mace convert --magnetic-list``'s table as data (MAG-SPEC §6.3, §6.4).

``magnetic_orderings`` reads the structure as the selected code's conversion reads it, plans the study with
``mace.magnetic.study.plan`` and answers ``Study.to_json()`` (no preview): the same orderings, ids, symmetries,
descriptions and notes the command line prints, and the same refusals. It writes nothing; the setup tools write
the inputs (``setup_d12_write``'s ``magnetic``, ``setup_code_write``'s ``magnetic_*`` values).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

_SITE_MAP = {"type": ["object", "string"], "description": (
    "starting moments in μB by element, site label or atom number ({\"Ni\": 2}, or Ni=2,O1=0); signed under custom")}


def register(reg) -> None:
    from mace.magnetic import specs
    reg.tool("magnetic_orderings", (
        "List the symmetry-distinct magnetic orderings of a structure as mace convert --magnetic-list prints them for "
        "CRYSTAL or Quantum ESPRESSO: each ordering's id, class, symmetry and description, the elements asked about "
        "and the counts of the search. It writes nothing. Write the chosen ones with setup_d12_write (magnetic.pick) "
        "or setup_code_write (magnetic_pick)."),
        {"properties": {
            "structure": {"type": "string",
                          "description": "Path of a CIF or a magnetic CIF (.mcif) in the served folder"},
            "code": {"type": "string", "description": "crystal (default) or qe; lammps carries no spin"},
            "order": {"type": "string", "enum": list(specs.ORDER_VALUES), "description": "the magnetic order"},
            "cell": {"type": "string", "enum": ["this", "2x", "4x", "supercell"],
                     "description": "where to search (default: this)"},
            "supercell": {"type": "array", "description": "cell supercell: three multipliers or the 3x3 matrix"},
            "moments": _SITE_MAP,
            "symprec": {"type": "number", "minimum": 0, "description": "symmetry tolerance in Å (default: 1e-5)"}},
         "required": ["structure", "order"]},
        title="Magnetic orderings", group="setup")(magnetic_orderings)


def _structure(p: Path, code: str):
    """The structure as ``code``'s ``mace convert`` reads it (the kind it detects): CRYSTAL's converter, or the
    reader the other codes share; a code that carries no spin is refused with its grayed reason."""
    from mace import codes
    from mace.codes import schema
    from mace.core.selection import PartialSelection
    backend = codes.get(code)
    if backend.capabilities.schema == "legacy":
        from mace.magnetic import crystal
        return crystal._structure(p, crystal._kind(p, {}))
    order = next((s for s in schema.specs_for(PartialSelection(code=code, calc_type="SP"))
                  if s.key == "magnetic.order"), None)
    if order is None or order.grayed_reason:
        raise ValueError(order.grayed_reason if order is not None else
                         f"{codes.entry(code).label} inputs take no magnetic order")
    from mace.codes import cli as codes_cli
    atoms = codes_cli._read_cif(p)
    detected = codes_cli.detected_pbc(atoms)
    return codes_cli._structure(atoms, codes_cli._pbc(detected, sum(detected)), name=p.name)


def magnetic_orderings(ctx, args) -> Dict[str, Any]:
    from mace import codes
    from mace.magnetic import study
    p = ctx.path(args["structure"], kind="file")
    if p.suffix.lower() not in (".cif", ".mcif"):
        raise ValueError(f"{p.name}: the orderings are listed for a CIF or a magnetic CIF")
    code = str(args.get("code") or codes.code_or_default(None))
    try:
        codes.get(code)
    except codes.UnknownCode as exc:
        raise ValueError(str(exc).strip("'\"")) from None
    values: Dict[str, Any] = {k: args[k] for k in ("order", "cell", "supercell", "moments", "symprec")
                              if args.get(k) not in (None, "")}
    try:
        req = study.Request.from_mapping({"magnetic_" + k: v for k, v in values.items()})
        st = study.plan(_structure(p, code), req, code=code, source=p)
    except study.Refused as exc:
        raise ValueError(str(exc)) from None
    return st.to_json()
