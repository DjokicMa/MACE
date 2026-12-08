"""The Builder's component license table, the license gate and the MLIP model choices
(BUILDER §10, BK17, BK70, BK74-BK79).

``COMPONENTS`` is transcribed once from ``.planning/1.1.7/BUILDER_LICENSES.md`` (the programs and
data tables after PB-X1b fix X1b-05); the verdicts are never re-decided in code (BK74). Commercial-safe
by default: an ``opt-in`` component is offered only after the user's dated acknowledgment (or, for the
Materials Project key, the user's own ``MP_API_KEY``), its results are tagged, and it is never a default,
preset or ``auto`` choice (BK17, BK77). Guarded (BK3): standard library, ``mace.core``,
``mace.utils.license_ack`` and guarded ``mace.builder`` modules; preopt is imported inside
``model_choices``. ``Component`` mirrors ``mace.codes.base.LicenseRecord`` without importing it.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Dict, List, Mapping, Optional, Tuple

from mace.core.refusal import NEEDS_ACK, Choice, Refusal
from mace.utils import license_ack

from . import deps

__all__ = ["VERDICTS", "Component", "COMPONENTS", "BY_BUILD", "ACK_HOW", "gate", "acknowledgment", "acknowledge",
           "result_pairs", "texts_for", "check_kind", "model_choices", "licensed_as", "unread_build", "NEEDS_ACK_UNREAD"]

VERDICTS = ("default", "opt-in", "excluded")
ACK_HOW = "mace build setup {tool} --accept-academic-license, or the GUI's acknowledgment"
#: the remedy a NEEDS_ACK refusal names (``Refusal.fix``): the GUI offers its acknowledgment dialog (F456-30)
ACK_FIX = "acknowledge"


@dataclass(frozen=True)
class Component:                     # the fields of mace.codes.base.LicenseRecord plus verdict and key
    component: str                   # == deps.COMPONENTS key; LicenseRecord's field name
    license: str                     # SPDX id or the text as found
    verdict: str                     # in VERDICTS
    commercial: Optional[bool]       # None counts as not commercial-safe (CODES M2)
    ack_required: bool = False
    key_required: Optional[str] = None
    url: str = ""
    statement: str = ""
    source: str = "upstream"         # upstream | builtin | user | bundled
    citation: Tuple[str, ...] = ()
    attribution: str = ""
    tag: str = ""                    # result tag
    noun: str = "program"            # "program" or "data": the acknowledgment text (BK79)
    label: str = ""                  # the name the acknowledgment shows when the row id is not the tool's (RF456-R3-N1)

    def __post_init__(self):
        if self.verdict not in VERDICTS:
            raise ValueError(f"Component {self.component}: verdict {self.verdict!r}")


def _c(component, license, verdict="default", commercial=True, **kw):
    return Component(component, license, verdict, commercial, **kw)


_NC = "(non-commercial)"

COMPONENTS: Mapping[str, Component] = MappingProxyType({c.component: c for c in (
    # Programs and libraries
    _c("ase", "LGPL-2.1-or-later"),
    _c("rdkit", "BSD-3-Clause"),
    _c("ketcher", "Apache-2.0"),                                   # fetched with its license shown
    _c("openbabel", "GPL-2.0", "excluded"),
    _c("pormake", "MIT"),
    _c("crystalnets", "MIT", source="user"),
    _c("tobacco", "GPL-3.0", "excluded"),
    _c("autografs", "LGPL-2.1-or-later", "excluded"),
    _c("pymatgen", "MIT"),
    _c("enumlib", "MIT", source="user"),
    _c("bsym", "MIT"),
    _c("icet", "MPL-2.0"),
    _c("pyxtal", "MIT"),
    _c("mattergen", "MIT"),
    _c("packmol", "MIT"),
    _c("mbuild", "MIT with listed exceptions", "excluded"),
    _c("polyply", "Apache-2.0", "excluded"),
    _c("pdbfixer", "MIT"),
    _c("openmm", "MIT (API, Reference and CPU platforms); LGPL (CUDA and OpenCL platforms)"),
    _c("peptidebuilder", "MIT"),
    _c("biopython", "Biopython License Agreement"),
    _c("pdb2pqr", "BSD-3-Clause"),
    _c("propka", "LGPL-2.1"),
    # ruling C4; the BSD-3-Clause release (github.com/x3dna-dssr/x3dna-v2.4 LICENSE at v2.4.9 and v2.4.10, read
    # 2026-11-20), not the forum's v2.4.8-2023nov10 download (CC-BY-NC-4.0, F456-146)
    _c("3dna", "BSD-3-Clause (3DNA v2.4.9 or later)", source="user", url="https://github.com/x3dna-dssr/x3dna-v2.4"),
    # the forum's v2.4.8-2023nov10 download ("distributed under the CC-BY-NC-4.0 license"): academic-only, run only
    # after the dated acknowledgment, its results tagged; the row of a detected v2.4.8 build (``BY_BUILD``; F456-146,
    # Marcus's answer 13 "a")
    _c("3dna-nc", "CC-BY-NC-4.0 (3DNA v2.4.8)", "opt-in", False, ack_required=True, source="user", tag=_NC,
       url="http://forum.x3dna.org/site-announcements/download-instructions/", label="3DNA v2.4.8"),
    _c("dssr", "DSSR (free for academic users)", "opt-in", False, ack_required=True, source="user",
       tag="(academic license)", url="https://x3dna.org"),
    _c("spglib", "BSD-3-Clause"),
    _c("mp-api", "BSD-3-Clause-LBNL", "excluded"),
    # Data sources (fetched by the user; never shipped)
    _c("rcsr", "no license or terms stated", source="bundled", noun="data"),
    # the fiber models of bio.nucleic (data/fiber/README.md): Arnott's tables as AmberClassic's src/nabc/fd_helix.c
    # holds them, under that file's own header: "Redistribution and use in source and binary forms, with or without
    # modification, are permitted provided that the following conditions are met" (BSD-2-Clause; read 2026-11-16)
    _c("fiber-models", "BSD-2-Clause", source="bundled", noun="data",
       url="https://github.com/Amber-MD/AmberClassic/blob/main/src/nabc/fd_helix.c",
       attribution="Copyright (c) 2018 David A. Case (fd_helix.c)",
       citation=("Arnott S, Hukins DWL, Dover SD, Fuller W, Hodgson AR. J Mol Biol 81, 107-122 (1973)",
                 "Fuller W, Wilkins MHF, Wilson HR, Hamilton LD, Arnott S. J Mol Biol 12, 60 (1965)",
                 "Arnott S, Campbell Smith PJ, Chandrasekaran R. Handbook of Biochemistry and Molecular Biology, "
                 "3rd ed., Nucleic Acids vol. II, 411-422 (CRC Press, 1976)")),
    _c("epinet", "CC-BY-NC-SA-4.0", "opt-in", False, ack_required=True, tag=_NC, noun="data",
       url="https://researchdata.edu.au/periodic-net-records-sqc1-sqc14645/3879526",
       citation=("10.1107/S0108767308040592", "10.1016/j.solidstatesciences.2006.04.001")),   # BK76a
    _c("rcsb", "CC0-1.0", noun="data"),
    _c("afdb", "CC-BY-4.0", noun="data", attribution="AlphaFold DB (EMBL-EBI)"),
    _c("cod", "CC0-1.0", noun="data"),
    _c("materials-project", "CC-BY-4.0", "opt-in", True, key_required="MP_API_KEY", noun="data"),   # BY-C only
    _c("materials-project-nc", "CC-BY-NC-4.0", "opt-in", False, ack_required=True, tag=_NC, noun="data"),
    _c("oqmd", "CC-BY-4.0", noun="data"),
)})


#: F456-146 part 2 (Marcus's answer 13 "a"): a user-installed program whose license depends on its build ->
#: (the program's name in its version line as ``record.component_version`` reads it, the first version under the
#: component's own row, the row of every other build). 3DNA's ``$X3DNA/config/version`` names the build: v2.4.8 is
#: the forum's CC-BY-NC-4.0 download, v2.4.9 and later the BSD-3-Clause releases (the ``3dna`` row). A build whose
#: line is not a readable version (no ``$X3DNA``, a file that cannot be read, a line with no version) takes the
#: other row too (Marcus, round 209 item 9: "3DNA with an unreadable version is academic-only: opt-in, dated,
#: results tagged, as v2.4.8 (13a)")
BY_BUILD: Mapping[str, Tuple[str, Tuple[int, ...], str]] = MappingProxyType({"3dna": ("3DNA", (2, 4, 9), "3dna-nc")})
#: NEEDS_ACK for a build whose version could not be read (F2-3DNA-UNREAD): why, the acknowledgment, and the release
#: that needs none (``deps.COMPONENTS["3dna"].hint``)
NEEDS_ACK_UNREAD = ("{what}: the installed 3DNA's version could not be read ($X3DNA/config/version), so it counts as "
                    "the academic, non-commercial v2.4.8 build: acknowledge its license first ({how}), or "
                    "install 3DNA v2.4.9 or later, BSD-3-Clause, from github.com/x3dna-dssr/x3dna-v2.4 to run it "
                    "without one")


def _build_version(name: str) -> Optional[Tuple[int, ...]]:
    """The version ``name``'s install names in its version line ("3DNA v2.4.10-2026nov01" -> (2, 4, 10)), or None
    when the line names none (``record.component_version``: "unknown" for no install folder or an unreadable file)."""
    from . import record
    m = re.match(re.escape(BY_BUILD[name][0]) + r" v(\d+)\.(\d+)\.(\d+)(?![0-9])", record.component_version(name))
    return tuple(int(x) for x in m.groups()) if m else None


def unread_build(name: str) -> bool:
    """``name`` is a ``BY_BUILD`` program installed here (its probe finds it) whose version line names no version."""
    return name in BY_BUILD and deps.status(name)[0] and _build_version(name) is None


def licensed_as(name: str) -> str:
    """The license row of ``name`` as installed here: its own row for a build at or after ``BY_BUILD``'s first
    version (or when the program is not installed: nothing runs), else ``BY_BUILD``'s other row (an older build, or
    one whose version cannot be read)."""
    rule = BY_BUILD.get(name)
    if rule is None or not deps.status(name)[0]:
        return name
    version = _build_version(name)
    return name if version is not None and version >= rule[1] else rule[2]


def texts_for(name: str) -> Dict[str, str]:
    """The acknowledgment texts of a component: "this program"/"this data" and its result tag (BK79)."""
    c = COMPONENTS[name]
    return license_ack.component_texts(c.noun, c.tag)


def acknowledgment(name: str) -> Optional[Dict[str, Any]]:
    """The recorded acknowledgment of a component (``ack_dir()/<name>.json``), or None."""
    return license_ack.read(name, directory=license_ack.ack_dir(), filename=f"{name}.json")


def acknowledge(name: str, how: str) -> str:
    """Record the dated acknowledgment of ``name`` after the user gave it (``how``: typed, flag, gui);
    returns the path. Only setup hooks and the GUI acknowledgment call this (BK25)."""
    c = COMPONENTS[name]
    statement = texts_for(name)["statement"].format(license=c.license)
    return str(license_ack.record(name, how, license=c.license, statement=statement,
                                  directory=license_ack.ack_dir(), filename=f"{name}.json"))


def _acknowledged(name: str, ctx: Any = None) -> bool:
    if ctx is not None and name in getattr(ctx, "acknowledged", ()):
        return True
    return acknowledgment(name) is not None


def gate(kind: Any, ctx: Any = None) -> List[Refusal]:
    """§10.2: the license refusals of a kind (empty: allowed). A key is read from the environment
    only and never stored (decision 47, GMB-Q3 (a))."""
    out: List[Refusal] = []
    for component in kind.components:
        name = licensed_as(component)
        c = COMPONENTS.get(name)
        if c is None or c.verdict == "default":
            continue
        if c.ack_required and not _acknowledged(name, ctx):
            text = NEEDS_ACK_UNREAD if name != component and unread_build(component) else NEEDS_ACK
            out.append(Refusal(text.format(what=kind.title, how=ACK_HOW.format(tool=name)),
                               axis="component", value=name, category="license", fix=ACK_FIX))
        if c.key_required and not os.environ.get(c.key_required, "").strip():
            out.append(Refusal(deps.NEEDS_KEY.format(kind=kind.title), axis="component", value=name,
                               category="license"))
    return out


def result_pairs(kind: Any, ctx: Any = None) -> List[Tuple[str, str]]:
    """The provenance pairs every result of an acknowledged academic component carries:
    ``("license_tag", tag)`` and ``("acknowledged", "<component> <UTC date>")``."""
    out: List[Tuple[str, str]] = []
    for name in map(licensed_as, kind.components):
        c = COMPONENTS.get(name)
        if c is None or not c.ack_required:
            continue
        rec = acknowledgment(name)
        if rec is None:
            continue
        out.append(("license_tag", c.tag))
        out.append(("acknowledged", f"{name} {str(rec['acknowledged_utc'])[:10]}"))
    return out


def check_kind(kind: Any) -> None:
    """BK17 at discovery: no excluded or unknown component; a kind without opt-in components never
    offers an opt-in component or kind as a choice value (GMB-Q4 (a): separate entries)."""
    from .base import KindError
    opt_in = set()
    for name in kind.components:
        c = COMPONENTS.get(name)
        if c is not None and c.verdict == "excluded":
            raise KindError(f"BK17: {kind.id}: component {name!r} is excluded (BUILDER_LICENSES.md)")
        if name not in deps.COMPONENTS:
            raise KindError(f"BK17: {kind.id}: unknown component {name!r} (not in deps.COMPONENTS)")
        if c is not None and c.verdict == "opt-in":
            opt_in.add(name)
    if not opt_in:
        named = {k for k, c in COMPONENTS.items() if c.verdict != "default"}
        for spec in kind.params:
            bad = [v for v in spec.choices + ((spec.default,) if isinstance(spec.default, str) else ())
                   if isinstance(v, str) and v in named]
            if bad:
                raise KindError(f"BK17: {kind.id}: {spec.key} offers the opt-in or excluded component "
                                f"{bad[0]!r}; it gets a kind of its own")


def model_choices(values: Mapping[str, Any], ctx: Any = None) -> List[Choice]:
    """BK70 (PB-X1b fixes X1b-02, X1b-13): every preopt-scope model, academic ones included. An academic
    model is offered iff ``preopt.detect.academic_ack(model)`` is not None, else grayed with
    ``detect.mlip_status``'s reason and hint. The ``academic`` listing flag never reaches this function;
    surfaces filter what they list. Never ``mace.methods``' descriptor list."""
    from mace.preopt import detect, registry
    out: List[Choice] = []
    for m in registry.load(scope="preopt", include_academic=True):
        if not registry.is_academic(m):
            out.append(Choice(m["id"], m["label"], True))
            continue
        label = registry.tag(m)
        if detect.academic_ack(m) is not None:
            out.append(Choice(m["id"], label, True))
            continue
        st = detect.mlip_status(m)
        reason = st.get("reason") or "acknowledge its license first"
        hint = st.get("hint")
        out.append(Choice(m["id"], label, False, reason=f"{reason} ({hint})" if hint else reason))
    return out
