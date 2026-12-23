"""``QEBackend``: Quantum ESPRESSO's pw.x as a MACE code (QE.md Q1, Q18; PQ-A §1.1).

The core owns recognition, the capability record (``capabilities.record``), the option catalog and key table
(``schema``), the manual defaults (``defaults``) and the registrations below. Every facet that reads or writes
a run delegates in one line to the module that owns it, imported inside the method: the reader and classifier
(``read``, ``classify``: PQ-C), the writer (``write``: PQ-B). The run-time members (job template, resources,
site tables) are PQ-E's (``runtime``); recovery and restarts are QL-J's (``recovery``, QE.md Q13).

Registrations at import (process-global, CRT-E E2; no test may assume they are absent or present):
``schema.register_value_policy`` for ``hint`` (QE.md D20), ``qe_periodicity`` (D45) and ``qe_cell_dofree``
(D30), and ``core.kmesh.register_policy_impl("scf_density", ...)`` (Q5), a wrapper that imports the writer's
``scf_density_policy`` only when it runs. None of them imports anything at registration.

Import budget (QE.md Q18, PQ-A §1.1; CODES L6, ``tests/test_startup_imports.py``): the standard library,
``mace.core``, ``mace.codes.base``, ``mace.codes.schema``, ``mace.methods.dft`` and this package's ``capabilities``,
``schema``, ``defaults`` and ``dft_names``; never ``write``, ``read``, ``classify``, ``pseudo*``, spglib, numpy,
ase or ``d12_constants``.
"""
import re
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

from mace.codes import schema as _schema
from mace.codes.base import CodeCapabilities
from mace.codes.qe import capabilities, defaults, dft_names  # noqa: F401 (dft_names: PQ-B2's and PQ-C's seam)
from mace.codes.qe import schema
from mace.core import kmesh as _kmesh
from mace.core.calc_types import base_kind
from mace.core.options import ResolvedDefault
from mace.core.run import dotted_version_key
from mace.core.selection import PartialSelection

_BANNER = b"Program PWSCF v."
_NAMELIST = re.compile(r"&(?:control|system)\b", re.I)
_POSITIONS = re.compile(r"\bATOMIC_POSITIONS\b", re.I)
_CALCULATION = re.compile(r"""\bcalculation\s*=\s*['"]\s*([A-Za-z-]+)\s*['"]""", re.I)
_KIND_OF = {"scf": "SP", "relax": "OPT", "vc-relax": "OPT"}
_DOFREE_BY_DIM = {3: "all", 2: "2Dxy", 1: "x"}


def _later(member: str, owner: str):
    raise NotImplementedError("%s: %s, MACE 1.1.7" % (member, owner))


# --- value policies and the k-mesh policy (registered below) --------------------------------------------------

def _hint(name: str, spec: Any, selection: Any, ctx: Any) -> ResolvedDefault:
    """``hint:<level>`` (QE.md D20): the cutoff hint itself, origin ``deviation`` (the row is MACE's choice)."""
    return ResolvedDefault("hint:" + name, "deviation", note="the pseudopotential family's %s cutoff hint" % name)


def _detected(ctx: Any) -> Optional[int]:
    structure = getattr(ctx, "structure", None)
    return structure.periodicity if structure is not None else None


def _periodicity(name: str, spec: Any, selection: Any, ctx: Any) -> ResolvedDefault:
    """``qe_periodicity:detected`` (QE.md D45): the dimensionality of ``ctx.structure``."""
    d = _detected(ctx)
    if d is None:
        return ResolvedDefault(None, "policy", note="detected when a structure is given")
    return ResolvedDefault(d, "policy", note="the dimensionality MACE detected (%dD)" % d)


def _cell_dofree(name: str, spec: Any, selection: Any, ctx: Any) -> ResolvedDefault:
    """``qe_cell_dofree:dimension`` (QE.md D30, Q4, QC12): all 3D, 2Dxy 2D, x 1D, from the detected
    dimensionality (a value policy sees no other spec's value, so a user ``qe.periodicity`` 3 on a 2D cell keeps
    the 2D default; the writer re-checks it with R40)."""
    d = _detected(ctx)
    value = _DOFREE_BY_DIM.get(d) if d is not None else None
    if value is None:
        note = "set from the structure's dimensionality" if d is None else "no cell relaxation for a 0D cell"
        return ResolvedDefault(None, "policy", note=note)
    return ResolvedDefault(value, "policy", note="the cell freedom of a %dD cell" % d)


def _scf_density(structure, parent_kmesh=None):
    """The ``scf_density`` k-mesh policy (QE.md Q5): the writer's implementation, imported when it runs."""
    from mace.codes.qe.write import scf_density_policy
    return scf_density_policy(structure, parent_kmesh=parent_kmesh)


_schema.register_value_policy("hint", _hint)
_schema.register_value_policy("qe_periodicity", _periodicity)
_schema.register_value_policy("qe_cell_dofree", _cell_dofree)
_kmesh.register_policy_impl("scf_density", _scf_density)


class QEModel:
    """The model input of QE: plane waves and pseudopotentials. Each member delegates to ``pseudo.Policy`` (PQ-D:
    family coverage R10-R12, the licenses and the family choices), imported when it runs."""
    kind = "planewave+pp"

    def describe(self, calc) -> Dict[str, Any]:
        from mace.codes.qe.pseudo import Policy
        return Policy().describe(calc)

    def refusals(self, structure, calc) -> List[Any]:
        from mace.codes.qe.pseudo import Policy
        return Policy().refusals(structure, calc)

    def licenses(self) -> List[Any]:
        from mace.codes.qe.pseudo import Policy
        return Policy().licenses()

    def choices(self, selection, ctx) -> List[Any]:
        from mace.codes.qe.pseudo import Policy
        return Policy().choices(selection, ctx)


#: Quantum ESPRESSO's own texts of the Magnetic order control (MAG-SPEC §4.6 T-16, T-17; §6.2 the question in this
#: code's grammar): ``mace.magnetic.texts.for_code`` names the keys
MAGNETIC_TEXTS = {
    "T16": "Not set: spin-polarized, no starting pattern; the run starts with the same small moment on every atom",
    "T17": ("{El} can carry a magnetic moment and no magnetic order is set: the run starts with a small parallel "
            "moment on every atom. Set Magnetic order."),
    "NOT_SET": ("Spin-polarized with no starting pattern (MACE's default). The run starts with the same small moment "
                "on every atom."),
    "CHOICE_LIST": ("  1: Not set", "  2: Nonmagnetic", "  3: Ferromagnetic", "  4: Antiferromagnetic",
                    "  5: Ferrimagnetic", "  6: Custom"),
    "PROMPTS": {"order": "Select QE magnetic order (1-6) [Not set]: ",
                "cell": "Select QE where to search (1-4) [This cell]: ",
                "supercell": "QE supercell multipliers (three integers, or nine for a matrix): ",
                "pick": "QE orderings to write (numbers, or all): ",
                "pick_folder": "QE orderings to write for each structure (all, or first N): ",
                "with_fm": "QE also write the ferromagnetic state? [y/N] ",
                "with_nm": "QE also write the nonmagnetic calculation? [y/N] ",
                "moment": "QE starting moment of {El} (μB) [{m}]: ",
                "moment_split": "QE starting moment of {El} (μB; s = set its {n} atoms separately) [{m}]: ",
                "moment_atom": "QE starting moment of {label} (μB) [{m}]: ", "prefix": "QE "},
    "BACK": "b",                       # goes back one prompt, as everywhere in this code's question flow
}


class QEBackend:
    """pw.x (SP: ``scf``; OPT: ``relax``/``vc-relax``). Core plus the ``electronic`` facet."""
    name = "qe"
    label = "QE"

    def __init__(self):
        self.model = QEModel()
        self._capabilities: Optional[CodeCapabilities] = None

    @property
    def capabilities(self) -> CodeCapabilities:
        if self._capabilities is None:
            self._capabilities = capabilities.record(self.model.kind)
        return self._capabilities

    # -- recognition (B2: total, by content) -------------------------------------------------------------------

    def claims_output(self, path: Path, head: bytes) -> bool:
        return isinstance(head, (bytes, bytearray)) and _BANNER in head

    def claims_input(self, path: Path, text: str) -> bool:
        return isinstance(text, str) and bool(_NAMELIST.search(text)) and bool(_POSITIONS.search(text))

    def calc_kind_of_input(self, path: Path, text: str) -> Optional[str]:
        if not self.claims_input(path, text):
            return None
        m = _CALCULATION.search(text)
        return "SP" if m is None else _KIND_OF.get(m.group(1).lower())

    def calc_kind_of_output(self, path: Path, text: str) -> Optional[str]:
        """``None``: the kind of a pw.x output is read with its input (PQ-C, PQ-H2)."""
        return None

    def output_for(self, inp: Path) -> Path:
        return Path(inp).with_suffix(".pwo")

    def version_key(self, version: str) -> Tuple[int, ...]:
        return dotted_version_key(version)

    # -- the Magnetic order control (``mace.magnetic``, MAG-SPEC §3.6; CODES L5) ---------------------------------

    #: the control's Quantum ESPRESSO texts (``mace.magnetic.texts.for_code``)
    magnetic_texts = MAGNETIC_TEXTS

    def magnetic_types(self, numbers, signs, moments) -> List[int]:
        """spglib types of a magnetic cell as the writer types its atoms: ``write._types`` on (Z, signed moment
        rounded to 0.01)."""
        from mace.codes.qe.write import _types
        signed = [float(s) * float(m) for s, m in zip(signs, moments)]
        return _types([int(z) for z in numbers], signed)[0]

    # -- reading (PQ-C) ------------------------------------------------------------------------------------------

    def classify(self, out: Path):
        from mace.codes.qe import classify
        return classify.classify(out)

    def facts(self, out: Path):
        from mace.codes.qe import read
        return read.facts(out)

    def detect_version(self, text: str) -> Optional[str]:
        from mace.codes.qe import read
        return read.detect_version(text)

    def final_structure(self, out: Path):
        from mace.codes.qe import read
        return read.final_structure(out)

    def input_structure(self, inp: Path):
        from mace.codes.qe import read
        return read.input_structure(inp)

    def extract(self, out: Path, material_id: str, calc_id: str) -> Dict[str, Any]:
        from mace.codes.qe import read
        return read.extract(out, material_id, calc_id)

    def kmesh_of(self, inp: Path):
        from mace.codes.qe.read import kmesh_of        # a module function, not a facet call (CODES B1)
        return kmesh_of(inp)

    def fermi(self, run: Path):
        from mace.codes.qe.read import fermi        # a module function, not a facet call (CODES B1)
        return fermi(run)

    def spin_orbit_run(self, run: Path):
        """Whether a pw.x run has spin-orbit coupling; None when neither its output nor its input tells."""
        from mace.codes.qe.read import spin_orbit_run        # a module function, not a facet call (CODES B1)
        return spin_orbit_run(run)

    def intent_from_input(self, inp: Path):
        """``read.intent_from_input``; an input that states no ``input_dft`` and has no sidecar method gets the
        method its pseudopotentials were made with (``method_from_pseudopotentials``) when they agree."""
        import dataclasses
        from mace.codes.qe.read import intent_from_input        # a module function, not a facet call (CODES B1)
        intent = intent_from_input(inp)
        if intent.method is not None:
            return intent
        from mace.codes.qe.read import dispersion_of, parse_input
        parsed = parse_input(inp)
        if str(parsed.namelists.get("system", {}).get("input_dft") or "").strip():
            return intent                 # the input names a functional MACE does not map: never another one
        method, _reason = self.method_from_pseudopotentials(inp)
        if method is None:
            return intent
        return dataclasses.replace(intent, method=dataclasses.replace(method, dispersion=dispersion_of(parsed)))

    def method_from_pseudopotentials(self, inp: Path):
        """``(method, None)``: the functional every pseudopotential of ``inp`` was made with (the ``functional``
        attribute of its ``<PP_HEADER>``, the short name pw.x takes for ``input_dft`` or its term list), mapped
        through ``mace.methods`` as ``input_dft`` is; ``(None, reason)`` when a file is missing, names none, names
        one MACE does not map, or the files disagree."""
        from mace.codes.qe import foreign, pseudo_files
        from mace.codes.qe.read import _qe_name, parse_input
        from mace.methods.dft import descriptor
        # the term lists a generator writes for pw.x's short names, as UPF headers spell them ("SLA  PW   PBX  PBC";
        # QE XClib/qe_dft_list.f90: dft_full(7) "PBE" ! sla+pw+pbx+pbc, dft_full(12) "PBESOL" ! sla+pw+psx+psc)
        terms = {("SLA", "PW", "PBX", "PBC"): "PBE", ("SLA", "PW", "PSX", "PSC"): "PBESOL"}
        try:
            parsed = parse_input(inp)
            folder = foreign.pseudo_folder(inp)
        except (OSError, ValueError) as exc:
            return None, f"{Path(inp).name} cannot be read: {exc}"
        names = {}
        for _label, (_mass, name) in parsed.species.items():
            path = folder / name
            try:
                attrs = pseudo_files.header_attributes(path.read_bytes())
            except OSError:
                return None, f"{name} is not in {folder}"
            raw = attrs.get("functional", "").strip()
            if not raw:
                return None, f"{name} names no functional in its PP_HEADER"
            words = tuple(w for w in re.split(r"[\s+]+", raw.upper()) if w)
            mace_name = _qe_name(raw) or _qe_name(terms.get(words, ""))
            if mace_name is None:
                return None, f"{name} was made with {raw!r}, a functional MACE does not map"
            names[name] = mace_name
        if not names:
            return None, f"{Path(inp).name} names no pseudopotential file"
        if len(set(names.values())) > 1:
            return None, "the pseudopotentials were made with different functionals: " + ", ".join(
                f"{n} {f}" for n, f in names.items())
        method = descriptor(next(iter(names.values())))
        return (method, None) if method is not None else (None, f"{next(iter(names.values()))} has no method record")

    def extractor_script(self) -> str:
        from mace.codes.qe import extract
        return extract.extractor_script()

    def find_sibling(self, out: Path, kind: str) -> Optional[Path]:
        from mace.codes.qe import extract
        return extract.find_sibling(out, kind)

    def store_run(self, db, out: Path, *, material_id: str, calc_id: str, run_record=None) -> Dict[str, Any]:
        """The queue callback's store path (PQ-H2): ``extract.store``; a refused store raises ``RefusedError``."""
        from mace.codes.qe import extract
        from mace.core.refusal import Refusal, RefusedError
        try:
            return extract.store(db, out, material_id=material_id, calc_id=calc_id, run_record=run_record)
        except extract.StoreRefused as exc:
            raise RefusedError([Refusal(exc.reason, code=extract.CODE, category="input")]) from None

    def ensure_sidecar(self, inp: Path, *, periodicity: Optional[int] = None):
        """``(sidecar, checksums)`` of ``inp``, written first for a hand-written input (QC13): ``foreign``."""
        from mace.codes.qe import foreign
        return foreign.ensure_sidecar(inp, periodicity=periodicity)

    # -- writing (PQ-B) ------------------------------------------------------------------------------------------

    def write_input(self, calc, work_dir, *, structure=None, parent=None, job_name=None) -> List[Path]:
        """``mace.codes.qe.write.write_input``: ``[<job>.pwi, <job>.mace.json, <job>.pseudo.sha256]``."""
        from mace.codes.qe import write
        return write.write_input(self, calc, work_dir, structure=structure, parent=parent, job_name=job_name)

    def accepts_handoff(self, calc, parent, parent_code) -> List[Any]:
        """``[]``: SP and OPT start from a geometry, so no kind needs another code's artifacts (X14)."""
        return []

    # -- run time (PQ-E, QL-J) -----------------------------------------------------------------------------------

    def restart_artifacts(self, run):
        """``structure`` (``<job>.xml``) and ``log`` (``<job>.pwo``) when present; nothing crosses codes (CODES B4)."""
        from mace.core.run import Artifact
        from mace.core.trajectory import sha256_file
        work = Path(run.work_dir)
        found = [("structure", work / (run.job_name + ".xml")), ("log", work / (run.job_name + ".pwo"))]
        return [Artifact(kind, self.name, str(p), sha256_file(p)) for kind, p in found if p.is_file()]

    def job_template(self, stage: str):
        from mace.codes.qe import runtime
        return runtime.job_template(stage)

    def runtime(self, site):
        from mace.codes.qe import runtime
        return runtime.runtime(site)

    def scratch_subdir(self, stage: str) -> str:
        from mace.codes.qe import runtime
        return runtime.scratch_subdir(stage)

    def default_resources(self, stage: str, kind: str, node_type: Optional[str] = None):
        from mace.codes.qe import runtime
        return runtime.default_resources(stage, kind, node_type)

    def site_tables(self) -> Dict[str, Set[str]]:
        from mace.codes.qe import runtime
        return runtime.site_tables()

    def recovery_handlers(self) -> Dict[str, Callable[..., Any]]:
        """``{class: CodeHandler}`` of Q13 (``recovery.handlers``); every other class is never retried."""
        from mace.codes.qe import recovery
        return recovery.handlers()

    def stage_restart(self, calc, parent, work_dir, job_name, *, writers=None, kind="geometry", args=()):
        """``None`` for a QE parent (a geometry restart is ``write_input`` from its final structure, MIXED.md); a
        parent of another code is the handoff refusal (CODES B4)."""
        from mace import codes
        from mace.codes.handoff import RESTART_NEEDS_SAME_CODE
        from mace.core.refusal import Refusal, RefusedError
        from mace.core.run import code_of
        parent_code = code_of(parent) if isinstance(parent, dict) else getattr(parent, "code", self.name)
        if parent_code in (None, self.name):
            return None
        try:
            parent_label = codes.entry(parent_code).label
        except codes.UnknownCode:
            parent_label = parent_code
        kind_name = (calc.get("calc_type") if isinstance(calc, dict) else getattr(calc, "calc_type", None)) or "SP"
        raise RefusedError([Refusal(RESTART_NEEDS_SAME_CODE.format(kind=kind_name, child=codes.entry(self.name).label,
                                                                   parent=parent_label),
                                    axis="source", value=parent_code, code=self.name, category="handoff")])

    # -- schema (CODES §8-§9; decision 58) -----------------------------------------------------------------------

    def setup_schema(self, mode: str) -> Dict[str, Any]:
        """The generated form of an SP selection (QE has no legacy Setup schema)."""
        sel = PartialSelection(code=self.name, calc_type="SP")
        return _schema.to_form_json(_schema.specs_for(sel), sel)

    def option_specs(self, selection: PartialSelection) -> Tuple[Any, ...]:
        """QE's own specs for the selection's base kind (``schema.specs_for_kind``)."""
        return schema.specs_for_kind(base_kind(selection.calc_type))

    def override_keys(self, kind: str) -> Tuple[str, ...]:
        """Every recorded spec ``specs_for`` returns for ``kind`` (generic fields QE resolves, then QE's own);
        the axis mirrors are plan axes, not override keys."""
        sel = PartialSelection(code=self.name, calc_type=kind)
        kept, _ = _schema._split_generic(sel, self)
        return tuple(s.key for s in kept + self.option_specs(sel) if s.record)

    def manual_default(self, setting: str, calc_kind: str):
        return defaults.manual_default(setting, calc_kind)

    def key_refusal(self, key: str, value: Optional[str] = None) -> Optional[str]:
        """The refusal text of the ``KEYS`` row for an L or P ``(key, value)``; ``None`` for a G row (PQ-A §1.4).
        PQ-B2 wires it into ``validate`` (W17)."""
        return schema.key_refusal(key, value)

    def name_parts(self, calc, resolved, structure):
        """The slots of the run name (QE.md Q2; ``mace.codes.qe.naming``, QL-H1b)."""
        from mace.codes.qe import naming
        return naming.name_parts(self, calc, resolved, structure)

    def prompt_layout(self, selection):
        """How the generated prompts are arranged (``mace.codes.qe.prompts``, QL-H1b; CODES §10.2)."""
        from mace.codes.qe import prompts
        return prompts.layout(selection)
