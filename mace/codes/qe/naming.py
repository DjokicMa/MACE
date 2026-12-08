"""The run name of a QE calculation (QE.md Q2; CORE §13): ``<material>_dft_qe_<calc>_<method>[_<basis>][_<tag>]``.

``name_parts`` gives the slots; ``mace.codes.cli`` writes them through ``core.naming.format_name``. The method is the
canonical name plus ``-D3`` (D3BJ) or ``-D3ZERO`` (zero damping), and ``-D3-3B``/``-D3ZERO-3B`` with the three-body term
and ``-D2`` for Grimme's D2, ``-TS``/``-MBD`` for Tkatchenko-Scheffler and many-body dispersion (QL-H1b's choice:
two runs that differ only in that term would otherwise share a name; REV-W18 finding 12); the
basis is ``pdnc04``/``pdnc05`` for a PseudoDojo v0.4/v0.5 family (``pseudo.TOKENS``); the tags are ``atomonly`` for an
atoms-only optimization of a periodic cell and ``pp<xc>`` for a family other than the one the functional derives.
Stdlib and ``mace.core`` only at import; the pseudopotential module inside the function.
"""
import re
from typing import Any, List, Mapping, Optional

from mace.core.calc_types import base_kind
from mace.core.naming import CODE_TOKENS, NameParts

CODE = "qe"
CALC_TOKENS = {"SP": "sp", "OPT": "opt"}
DISPERSION_SUFFIX = {"D3BJ": "-D3", "D3ZERO": "-D3ZERO", "D3BJ-3B": "-D3-3B", "D3ZERO-3B": "-D3ZERO-3B", "D2": "-D2",
                     "TS": "-TS", "MBD": "-MBD"}
_UNSAFE = re.compile(r"[^A-Za-z0-9_-]")


def material_token(material_id: Any) -> str:
    """The material id with every character outside ``[A-Za-z0-9_-]`` written as ``-`` (QE.md Q2)."""
    return _UNSAFE.sub("-", str(material_id or ""))


def method_token(method) -> str:
    return method.name + DISPERSION_SUFFIX.get(getattr(method, "dispersion", None) or "", "")


def name_parts(backend, calc, resolved: Mapping[str, Any], structure) -> NameParts:
    """The slots of ``calc``'s run name; ``resolved``: the resolved values (canonical). ``ValueError`` from
    ``NameParts`` when the material token cannot be written."""
    from mace.codes.qe import pseudo
    kind = base_kind(calc.calc_type)
    described = backend.model.describe(calc)
    family: Optional[str] = described.get("family")
    basis = None
    tags: List[str] = []
    if kind == "OPT" and resolved.get("opt.cell_relax") is False and structure is not None \
            and structure.periodicity > 0:
        tags.append("atomonly")
    if family and family != pseudo.USER:
        basis = pseudo.TOKENS.get(str(described.get("version")))
        if family != pseudo.default_family(calc.method.name):
            man = pseudo.manifest_of(family) or {}
            if man.get("xc"):
                tags.append("pp" + str(man["xc"]))
    return NameParts(material_token(calc.settings.get("material_id")), "dft", CODE_TOKENS[CODE],
                     CALC_TOKENS[kind], method_token(calc.method), basis, tuple(tags))
