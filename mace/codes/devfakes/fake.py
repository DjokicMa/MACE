"""``FakeCode``: the development fake of a DFT code (CODES §3, §4, §6 G4-G6).

A batch code with the electronic facet that runs nothing: its input is a JSON deck holding the
calculation, its options, the structure and the parent, and its output is a JSON document a test (or a
fake job) writes. It covers what a real DFT code declares: a capability record that ``offer()`` and
``options()`` read, total recognition by content (B2), a writer that checks ``offer()`` before it
touches disk (B3), the reader side, and one derived option spec with its manual defaults, so it takes
every decision-58 check (CODES §4 notes; §8-§10). Registered as a dev entry it is never submitted or
stored: ``job_template`` gives the G6 refusal (``mace.codes.submission_refusal``).

Imports: the standard library, ``mace.core``, ``mace.codes`` and ``mace.codes.base`` at module level
(CODES §1, L6); ``mace.codes.schema`` inside methods.
"""
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from mace import codes as _registry
from mace.codes.base import CodeCapabilities, ModelSupport, Resources, Runtime, offer
from mace.core.calculation import CalculationSpec, intent_of
from mace.core.options import NO_MANUAL_DEFAULT, Constraints, ManualDefault, OptionSpec
from mace.core.refusal import Refusal, RefusedError
from mace.core.run import FermiLevel, Outcome, RunFacts, dotted_version_key
from mace.core.selection import PartialSelection
from mace.core.structure import Structure

INPUT_MARK = "mace_fake_code"
OUTPUT_MARK = "mace_fake_output"
_OUTPUT_NEEDLE = b'"mace_fake_output": "fake"'        # how json.dumps writes the mark
_KINDS = ("SP", "OPT")
_SUPPORTED = ("supported", "")
_NOT_3D_2D = ("unsupported", "FAKE runs 3D and 2D cells only")
_SOURCE = "FAKE manual"
# the settings FAKE resolves (decision 58); any other setting raises KeyError
_MANUAL = {
    "scf.tier": ManualDefault(NO_MANUAL_DEFAULT, None, "", "MACE tier"),
    "scf.energy_tol": ManualDefault(1e-6, "Ry", "energy_tolerance", _SOURCE),
    "spin.polarized": ManualDefault(False, None, "spin", _SOURCE),
    "kmesh.density": ManualDefault(NO_MANUAL_DEFAULT, None, "kpoints", _SOURCE),
    "scf.max_cycles": ManualDefault(100, None, "max_cycles", _SOURCE),
}
# a derived spec (default None): the writer computes the cutoff when it is not set (CODES §9)
_SPECS = (OptionSpec(key="fake.cutoff", type="float", units="Ry", scope="code", label="wavefunction cutoff",
                     constraints=Constraints(min=1), advanced=True,
                     help="plane-wave cutoff; computed from the pseudopotentials when not set"),)


def _document(path: Path, mark: str, text: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """The JSON object at ``path`` (or in ``text``) when it carries ``mark: "fake"``; ``None`` for
    anything else (never raises)."""
    try:
        doc = json.loads(Path(path).read_text(encoding="utf-8") if text is None else text)
    except Exception:
        return None
    return doc if isinstance(doc, dict) and doc.get(mark) == "fake" else None


def _calc_kind(doc: Optional[Dict[str, Any]]) -> Optional[str]:
    calc = doc.get("calc") if doc is not None else None
    kind = calc.get("calc_type") if isinstance(calc, dict) else None
    return kind if kind in _KINDS else None


def _structure(value: Any) -> Optional[Structure]:
    try:
        return None if value is None else Structure.from_dict(value)
    except Exception:
        return None


class FakeModel:
    """The model input of FAKE: notional pseudopotentials; nothing to choose or license."""
    kind = "fake-pseudo"

    def describe(self, calc) -> Dict[str, Any]:
        return {}

    def refusals(self, structure, calc) -> List[Any]:
        return []

    def licenses(self) -> List[Any]:
        return []

    def choices(self, selection, ctx) -> List[Any]:
        return []


class FakeCode:
    """FAKE: a DFT code that runs nothing (dev entry ``fake``)."""
    name = "fake"
    label = "FAKE"

    def __init__(self):
        self._capabilities: Optional[CodeCapabilities] = None
        self.model = FakeModel()

    @property
    def capabilities(self) -> CodeCapabilities:
        """Built once (CODES §3)."""
        if self._capabilities is None:
            self._capabilities = CodeCapabilities(
                domain=frozenset({"electronic"}), facets=frozenset({"electronic"}), drive="batch",
                model_kind=self.model.kind, schema="optionspec",
                periodicities={3: _SUPPORTED, 2: _SUPPORTED, 1: _NOT_3D_2D, 0: _NOT_3D_2D},
                calc_kinds={k: _SUPPORTED for k in _KINDS},
                method_classes={"dft": _SUPPORTED},
                models={"dft": ModelSupport(("PBE", "PBESOL", "HSE06"), "native")},
                functionals={"PBE": (True, ""), "PBESOL": (True, ""), "HSE06": (True, "")},
                dispersion=frozenset({"D3BJ"}), corrections=frozenset(),
                spin_modes=frozenset({"closed", "collinear"}), charged_cells=(True, ""),
                property_kinds=frozenset({"energy"}), input_suffixes={k: ".json" for k in _KINDS})
        return self._capabilities

    # -- recognition by content, total (B2) ------------------------------------------------------------

    def claims_output(self, path: Path, head: bytes) -> bool:
        return isinstance(head, (bytes, bytearray)) and _OUTPUT_NEEDLE in head

    def claims_input(self, path: Path, text: str) -> bool:
        return _document(path, INPUT_MARK, text) is not None

    def calc_kind_of_input(self, path: Path, text: str) -> Optional[str]:
        return _calc_kind(_document(path, INPUT_MARK, text))

    def calc_kind_of_output(self, path: Path, text: str) -> Optional[str]:
        return _calc_kind(_document(path, OUTPUT_MARK, text))

    # -- writing (B3) ----------------------------------------------------------------------------------

    def write_input(self, calc: CalculationSpec, work_dir: Path, *, structure: Optional[Structure], parent: Any,
                    job_name: str) -> List[Path]:
        """``<job_name>.json``: the calculation, its options, the structure and the parent; refused by
        ``offer()`` before anything is written."""
        verdict = offer(self.name, calc.calc_type, structure, intent_of(calc))
        if isinstance(verdict, Refusal):
            raise RefusedError([verdict])
        spec = calc.to_dict()
        deck = {INPUT_MARK: "fake", "calc": spec, "options": spec["settings"].get("options", {}),
                "structure": None if structure is None else structure.to_dict(),
                "parent": None if parent is None else parent.to_dict()}
        path = Path(work_dir) / (job_name + ".json")
        path.write_text(json.dumps(deck, sort_keys=True, allow_nan=False), encoding="utf-8")
        return [path]

    def output_for(self, inp: Path) -> Path:
        inp = Path(inp)
        return inp.with_name(inp.stem + ".out.json")

    def restart_artifacts(self, run) -> List[Any]:
        return []

    # -- reading ---------------------------------------------------------------------------------------

    def classify(self, out: Path) -> Tuple[str, Optional[str]]:
        doc = _document(out, OUTPUT_MARK)
        if doc is None:
            return ("unknown", None)
        try:
            status = Outcome(doc.get("status")).value
        except ValueError:
            status = "unknown"
        error = doc.get("error")
        return (status, error if isinstance(error, str) else None)

    def facts(self, out: Path) -> RunFacts:
        doc = _document(out, OUTPUT_MARK)
        status, error = self.classify(out)
        if doc is None:
            return RunFacts(outcome=Outcome.UNKNOWN)
        energy = doc.get("energy_ev")
        return RunFacts(outcome=Outcome(status), calc_kind=_calc_kind(doc), error_class=error,
                        energy_ev=None if energy is None else float(energy),
                        final_structure=_structure(doc.get("final_structure")))

    def final_structure(self, out: Path) -> Optional[Structure]:
        doc = _document(out, OUTPUT_MARK)
        return None if doc is None else _structure(doc.get("final_structure"))

    def input_structure(self, inp: Path) -> Optional[Structure]:
        doc = _document(inp, INPUT_MARK)
        return None if doc is None else _structure(doc.get("structure"))

    def extract(self, out: Path, material_id: str, calc_id: str) -> Dict[str, Any]:
        doc = _document(out, OUTPUT_MARK) or {}
        return {k: doc[k] for k in ("energy_ev",) if doc.get(k) is not None}

    def extractor_script(self) -> str:
        return ""

    def find_sibling(self, out: Path, kind: str) -> Optional[Path]:
        return None

    def detect_version(self, text: str) -> Optional[str]:
        return None

    def version_key(self, version: str) -> Tuple[int, ...]:
        return dotted_version_key(version)

    # -- the electronic facet --------------------------------------------------------------------------

    def kmesh_of(self, inp: Path):
        return None

    def fermi(self, run: Path) -> FermiLevel:
        doc = _document(run, OUTPUT_MARK) or {}
        energy = doc.get("fermi_ev")
        if energy is None:
            return FermiLevel(energy_ev=None, source="unknown")
        return FermiLevel(energy_ev=float(energy), source="output")

    def intent_from_input(self, inp: Path):
        doc = _document(inp, INPUT_MARK)
        if doc is None:
            raise ValueError("%s is not a %s input" % (Path(inp).name, self.label))
        return intent_of(CalculationSpec.from_dict(doc["calc"]))

    def stage_restart(self, calc, parent, work_dir, job_name):
        return None

    # -- the job side ----------------------------------------------------------------------------------

    def job_template(self, stage: str) -> Path:
        refusal = _registry.submission_refusal(self.name)
        if refusal is not None:
            raise RefusedError([refusal])
        raise NotImplementedError("job_template: FAKE has no job fragment yet; the fake-SLURM template comes "
                                  "with the end-to-end tests")

    def runtime(self, site) -> Runtime:
        return Runtime("fake", (), {}, {})

    def scratch_subdir(self, stage: str) -> str:
        return "fake"

    def default_resources(self, stage: str, kind: str, node_type: Optional[str] = None) -> Resources:
        return Resources(ntasks=1)

    def site_tables(self) -> Dict[str, Any]:
        return {}

    def recovery_handlers(self) -> Dict[str, Any]:
        return {}

    # -- the settings side (decision 58) ---------------------------------------------------------------

    def option_specs(self, selection) -> Tuple[OptionSpec, ...]:
        return _SPECS

    def manual_default(self, setting: str, calc_kind: str) -> ManualDefault:
        try:
            return _MANUAL[setting]
        except (KeyError, TypeError):
            raise KeyError(setting) from None

    def override_keys(self, kind: str) -> Tuple[str, ...]:
        """Every recorded spec visible under an offered method class (CODES §4 decision-58 note)."""
        from mace.codes import schema
        keys: List[str] = []
        for cls, (status, _) in self.capabilities.method_classes.items():
            if status not in ("supported", "experimental"):
                continue
            sel = PartialSelection(code=self.name, calc_type=kind, extra={"method_class": cls})
            for s in schema.specs_for(sel):
                if s.record and s.key not in keys:
                    keys.append(s.key)
        return tuple(keys)

    def setup_schema(self, mode: str) -> Dict[str, Any]:
        from mace.codes import schema
        sel = PartialSelection(code=self.name)
        return schema.to_form_json(self.option_specs(sel), sel)

    def accepts_handoff(self, calc, parent, parent_code: str) -> List[Refusal]:
        return []
