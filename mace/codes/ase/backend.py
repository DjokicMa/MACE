"""``AseCode``: the ASE entry, a hidden in-process code (CODES §3, §4; SPEC §5.7).

It stands for the calculator backends run through ASE or natively: UFF/UFF4MOF and EQeq
(force fields and charges) and DFTB+ (semiempirical).

The entry is read-only in 1.1.7: ``mace calc`` and ``mace preopt`` keep running the calculators
directly, and nothing asks ``offer()`` about it in production. Recognition is total and always says
no (B2), the job fragment raises ``RefusedError`` (K4), every other member raises
``NotImplementedError``, and the settings side resolves no generic setting (decision 58: the values
stay ``mace calc``'s ``CalcSpec`` defaults, adjustable through its flags and the GUI Calculators
panel).

Imports: the standard library, ``mace.core`` and ``mace.codes.base`` at module level (CODES L6);
``mace.calculators`` only inside function bodies, as module objects (R19).
"""
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from mace.codes.base import CodeCapabilities, ModelSupport, Refusal, RefusedError
from mace.core.run import dotted_version_key

# the calculator backends this code runs (the inverse of ``mace.codes._BACKEND_CODES``, in registry order)
_BACKENDS = ("uff", "eqeq", "dftb")
_MD_ENSEMBLES = ("nve", "nvt", "npt")


def _stub(member: str):
    def method(self, *args, **kwargs):
        raise NotImplementedError("%s: the %s entry is read-only in 1.1.7; mace calc runs it directly"
                                  % (member, self.label))
    method.__name__ = member
    return method


class AseModel:
    """The model input of ASE: UFF, UFF4MOF and EQeq parameters are built into MACE and the DFTB+ Slater-Koster sets are the user's folder; nothing to choose or license in 1.1.7."""
    kind = "forcefield"

    def describe(self, calc) -> Dict[str, Any]:
        return {}

    def refusals(self, structure, calc) -> List[Any]:
        return []

    def licenses(self) -> List[Any]:
        return []

    def choices(self, selection, ctx) -> List[Any]:
        return []



class AseCode:
    """ASE: no recognition, no batch job, a capability record built from the calculators."""
    name = "ase"
    label = "ASE"

    def __init__(self):
        self._capabilities: Optional[CodeCapabilities] = None
        self.model = AseModel()

    @property
    def capabilities(self) -> CodeCapabilities:
        """Built once from the calculator classes and the pinned method tables (CODES §3)."""
        if self._capabilities is None:
            self._capabilities = self._build()
        return self._capabilities

    def _build(self) -> CodeCapabilities:
        import mace.calculators.base as cb
        import mace.calculators.registry as creg
        from mace.core.calculation import TASK_TO_CALC_TYPE
        caps = [creg.get(b).capabilities for b in _BACKENDS]
        tasks = set().union(*(c.tasks for c in caps))
        periodicities = sorted(set().union(*(c.periodicities for c in caps)))
        supported = ("supported", "")
        calc_kinds = {}
        for task in cb.TASKS:
            if task in tasks:
                calc_kinds.setdefault("SP" if task == "charges" else TASK_TO_CALC_TYPE[task], supported)
        from mace import methods
        names: Dict[str, List[str]] = {}
        for b in _BACKENDS:
            for _mid, name, _default in methods.backend_methods(b):
                cls = methods.method_class(name)
                if name not in names.setdefault(cls, []):
                    names[cls].append(name)
        method_classes = {cls: supported for cls in names}
        models = {cls: ModelSupport(tuple(n), "in_process") for cls, n in names.items()}

        return CodeCapabilities(
            domain=frozenset({"electronic", "classical"}), facets=frozenset({"dynamics"}), drive="in_process",
            model_kind=self.model.kind, schema="optionspec",
            periodicities={p: supported for p in periodicities}, calc_kinds=calc_kinds,
            method_classes=method_classes, models=models,
            ensembles={e: supported for e in _MD_ENSEMBLES}, thermostats={"langevin": supported},
            barostats={"berendsen": supported}, cell_dofs=frozenset({"iso"}),
            charged_cells=(True, ""))

    # -- recognition is total and always says no (B2); hidden codes are never asked --------------------

    def claims_output(self, path: Path, head: bytes) -> bool:
        return False

    def claims_input(self, path: Path, text: str) -> bool:
        return False

    def calc_kind_of_input(self, path: Path, text: str) -> Optional[str]:
        return None

    def calc_kind_of_output(self, path: Path, text: str) -> Optional[str]:
        return None

    def version_key(self, version: str) -> Tuple[int, ...]:
        return dotted_version_key(version)

    # -- no job fragment (K4) -------------------------------------------------------------------------

    def job_template(self, stage: str) -> Path:
        raise RefusedError([Refusal("%s runs inside MACE (mace calc), not as a batch job" % self.label,
                                    axis="code", value=self.name, code=self.name)])

    # -- the settings side (decision 58): no generic setting is resolved -------------------------------

    def option_specs(self, selection) -> tuple:
        return ()

    def override_keys(self, kind: str) -> Tuple[str, ...]:
        return ()

    def manual_default(self, setting: str, calc_kind: str):
        raise KeyError(setting)

    def setup_schema(self, mode: str) -> Dict[str, Any]:
        from mace.codes.schema import to_form_json
        from mace.core.selection import PartialSelection
        return to_form_json((), PartialSelection(code=self.name))

    # -- read-only in 1.1.7 ---------------------------------------------------------------------------
    classify = _stub("classify")
    facts = _stub("facts")
    output_for = _stub("output_for")
    detect_version = _stub("detect_version")
    final_structure = _stub("final_structure")
    input_structure = _stub("input_structure")
    extract = _stub("extract")
    extractor_script = _stub("extractor_script")
    find_sibling = _stub("find_sibling")
    write_input = _stub("write_input")
    restart_artifacts = _stub("restart_artifacts")
    runtime = _stub("runtime")
    scratch_subdir = _stub("scratch_subdir")
    default_resources = _stub("default_resources")
    site_tables = _stub("site_tables")
    recovery_handlers = _stub("recovery_handlers")
    accepts_handoff = _stub("accepts_handoff")
    md_intent_from_input = _stub("md_intent_from_input")
    trajectory_of = _stub("trajectory_of")
    frame = _stub("frame")
    thermo_series = _stub("thermo_series")
