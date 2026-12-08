"""``MlipCode``: the MLIP entry, a hidden in-process code (CODES §3, §4; SPEC §5.7).

It runs the universal ML potentials of the ``mace.preopt`` registry (calc scope) in their own
interpreter, for the calculator backend ``mlip``.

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

from mace.codes.base import (CodeCapabilities, LicenseRecord, ModelChoice, ModelSupport, Refusal, RefusedError,
                             license_choice)
from mace.core.run import dotted_version_key

# the calculator backends this code runs (the inverse of ``mace.codes._BACKEND_CODES``, in registry order)
_BACKENDS = ("mlip",)
_MD_ENSEMBLES = ("nve", "nvt", "npt")


def _stub(member: str):
    def method(self, *args, **kwargs):
        raise NotImplementedError("%s: the %s entry is read-only in 1.1.7; mace calc runs it directly"
                                  % (member, self.label))
    method.__name__ = member
    return method


class MlipModel:
    """The model input of the ML potentials (CODES §5): every model of the registry's calc scope, the
    academic-only ones grayed through ``license_choice`` until the user acknowledges them (M2)."""
    kind = "ml-model"

    @staticmethod
    def _models() -> List[Dict[str, Any]]:
        from mace.preopt import registry
        return registry.load(scope="calc", include_academic=True)

    def describe(self, calc) -> Dict[str, Any]:
        from mace.preopt import registry
        m = registry.get(getattr(calc.method, "name", None), scope="calc")
        return registry.provenance_info(m) if m else {}

    def refusals(self, structure, calc) -> List[Refusal]:
        return []

    def licenses(self) -> List[Any]:
        return [c.license for c in self._records()]

    def choices(self, selection, ctx) -> List[Any]:
        return [license_choice(c, ctx, how="mace mlip fetch %s --accept-academic-license" % c.id)
                for c in self._records()]

    def _records(self) -> List[Any]:
        from mace.preopt import registry
        default = registry.default_id(scope="calc")
        out = []
        for m in self._models():
            academic = registry.is_academic(m)
            lic = LicenseRecord(component=m["id"], license=m["weights"]["license"], commercial=not academic,
                                ack_required=academic, source="upstream",
                                tag="(academic license)" if academic else "")
            out.append(ModelChoice(id=m["id"], label=m["label"], license=lic, default=(m["id"] == default)))
        return out



class MlipCode:
    """MLIP: no recognition, no batch job, a capability record built from the calculators."""
    name = "mlip"
    label = "MLIP"

    def __init__(self):
        self._capabilities: Optional[CodeCapabilities] = None
        self.model = MlipModel()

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
        from mace.preopt import registry
        # academic models are listed so that the license check, not method_name, decides (M2)
        ids = tuple(m["id"] for m in registry.load(scope="calc", include_academic=True))
        method_classes = {"mlip": supported}
        models = {"mlip": ModelSupport(ids, "in_process")}

        return CodeCapabilities(
            domain=frozenset({"classical"}), facets=frozenset({"dynamics"}), drive="in_process",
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
