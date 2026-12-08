"""The run name of a LAMMPS calculation (LAMMPS.md L2 LK7; CORE §13): ``<material>_<class>_lmp_<calc>_<method>[_<tag>]``.

``name_parts`` gives the slots; ``mace.codes.cli`` writes them through ``core.naming.format_name``. Class ``ff`` (SP,
OPT) or ``md`` (MD); calc ``sp``, ``opt`` or ``<ensemble><T>K`` with ``T = format(temperature_k, ".10g")`` and ``.``
written as ``p``; method ``UFF4MOF`` or ``UFF``; tags ``boxrelax`` (C5 true) and ``nh`` (the Nosé-Hoover thermostat).
Stdlib and ``mace.core`` only.
"""
import re
from typing import Any, List, Mapping

from mace.core.calc_types import base_kind
from mace.core.naming import CODE_TOKENS, NameParts

CODE = "lammps"
CALC_TOKENS = {"SP": "sp", "OPT": "opt"}
_UNSAFE = re.compile(r"[^A-Za-z0-9_-]")


def material_token(material_id: Any) -> str:
    """The material id with every character outside ``[A-Za-z0-9_-]`` written as ``-`` (LK7)."""
    return _UNSAFE.sub("-", str(material_id or ""))


def name_parts(backend, calc, resolved: Mapping[str, Any], structure) -> NameParts:
    """The slots of ``calc``'s run name; ``resolved``: the resolved values (canonical). ``ValueError`` from
    ``NameParts`` when the material token cannot be written."""
    kind = base_kind(calc.calc_type)
    tags: List[str] = []
    if kind == "MD":
        ensemble = calc.md.ensemble if calc.md is not None else "nvt"
        calc_tok = "%s%sK" % (ensemble, format(float(resolved["md.temperature"]), ".10g").replace(".", "p"))
        if resolved.get("md.thermostat") == "nose-hoover":
            tags.append("nh")
    else:
        calc_tok = CALC_TOKENS[kind]
        if kind == "OPT" and resolved.get("lammps.box_relax") is True:
            tags.insert(0, "boxrelax")
    return NameParts(material_token(calc.settings.get("material_id")), "md" if kind == "MD" else "ff",
                     CODE_TOKENS[CODE], calc_tok, calc.method.name, None, tuple(tags))
