"""The code protocol layer (CODES contract §2-§7, §14, §15).

What every code provides and how MACE asks it whether a calculation can run:

- the capability record (``CodeCapabilities`` with ``ModelSupport``, ``FeatureSupport``,
  ``VersionTable``) and its invariants (``validate_capabilities``, C1-C7);
- the ``CodeBackend`` protocol, its facets (``ElectronicFacet``, ``DynamicsFacet``,
  ``ForceFieldFacet``, ``PythonDrivenFacet``; ``has_facet``/``require_facet``, B1) and the model
  policy (``ModelPolicy``, ``LicenseRecord``, ``ModelFile``, ``ModelChoice``; ``license_choice``, M2);
- the job fragment types ``Runtime`` and ``Resources`` (§14);
- the one table of checks (``CHECKS``), the one evaluator (``evaluate``), ``offer()`` and ``options()`` (§7).

The shared result types (``Refusal``, ``Choice``, ``RefusedError``, ``STATUS``, ``CATEGORIES``, the
reason templates) and the selection types (``AXES``, ``SOURCES``, ``PartialSelection``,
``OfferContext``, ``selection_of``) live in ``mace.core`` and are re-exported here unchanged.

Every reason a check gives is built from capability data or a template (R-2) and passes
``lint_reason`` (R-1). Refusal categories per check: ``code.registered`` "input" for an invalid
capability record, else "unsupported"; ``source`` "input"; ``version.*`` "version"; ``build.*``
"build"; ``model_coverage`` "model"; ``license`` "license"; every other check "unsupported".

``mace.methods`` is reached only through two lazy seams (``_global_method_class``, ``_descriptor_of``)
for a name outside the code's own tables and for ``model_coverage``.

Stdlib and ``mace.core`` at module level; never ``mace.calculators``, ``Crystal_d12``, an optional
package or a backend module.
"""
import dataclasses
import re
from pathlib import Path
from typing import (TYPE_CHECKING, Any, Callable, Dict, FrozenSet, Iterator, List, Mapping, Optional, Protocol,
                    Sequence, Set, Tuple, Union, runtime_checkable)

from mace import codes as _registry
from mace.core.calc_types import DOMAINS, get_kind
from mace.core.calculation import CalculationSpec
from mace.core.dynamics import CELL_DOFS, ENSEMBLES, PRESSURE_ENSEMBLES, MDIntent
from mace.core.identity import freeze
from mace.core.intent import SPIN_MODES, Intent
from mace.core.methods import METHOD_CLASSES, MethodDescriptor
from mace.core.refusal import (BASIS_DROPPED, BELOW_FLOOR, CATEGORIES, DISPERSION_LIMIT_DROPPED, DISPERSION_VARIANT,
                               DROPPED, FUNCTIONAL_BASE, FUNCTIONAL_FAMILY, FUNCTIONAL_RUNG, FUNCTIONAL_RUNG_CLOSEST,
                               KMESH_OWN_RULE, NEAREST_RUNG, NEEDS_ACK, NEEDS_BUILD, NEEDS_VERSION, NO_SETTING, NOT_RUN,
                               NOT_YET, SPIN_MODE_NOT_CARRIED, STATUS, TEMPLATES, Choice, Refusal, RefusedError)
from mace.core.selection import AXES, SOURCES, OfferContext, PartialSelection, selection_of
from mace.core.structure import Structure

if TYPE_CHECKING:  # annotations only
    from mace.core.kmesh import KMesh
    from mace.core.options import ManualDefault, OptionSpec
    from mace.core.run import Artifact, FermiLevel, RunFacts, RunHandle
    from mace.core.trajectory import FrameSummary, TrajectoryRef

__all__ = [
    # re-exported from mace.core.refusal and mace.core.selection (unchanged objects)
    "STATUS", "CATEGORIES", "Refusal", "Choice", "RefusedError", "TEMPLATES", "NOT_YET", "NOT_RUN", "NO_SETTING",
    "NEEDS_VERSION", "NEEDS_BUILD", "BELOW_FLOOR", "NEEDS_ACK", "NEAREST_RUNG", "DROPPED", "BASIS_DROPPED",
    "FUNCTIONAL_BASE", "FUNCTIONAL_FAMILY", "FUNCTIONAL_RUNG", "FUNCTIONAL_RUNG_CLOSEST", "DISPERSION_VARIANT",
    "DISPERSION_LIMIT_DROPPED", "SPIN_MODE_NOT_CARRIED", "KMESH_OWN_RULE",
    "AXES", "SOURCES", "PartialSelection", "OfferContext", "selection_of",
    # this module
    "AxisTable", "FACET_NAMES", "DRIVES", "SCHEMAS", "MECHANISMS", "FEATURE_STATUS", "LICENSE_SOURCES", "REASON_MAX",
    "NOTE_REFERENCE_ASSUMED", "NOTE_UNVALIDATED", "CapabilityError", "FacetError",
    "ModelSupport", "FeatureSupport", "VersionTable", "CodeCapabilities", "LicenseRecord", "ModelFile",
    "ModelChoice", "Runtime", "Resources", "Offer", "Check",
    "CodeBackend", "ElectronicFacet", "DynamicsFacet", "ForceFieldFacet", "PythonDrivenFacet", "ModelPolicy",
    "FACETS", "has_facet", "require_facet", "license_choice", "lint_reason", "reason_strings", "bounded_listing",
    "validate_capabilities", "CHECKS", "evaluate", "offer", "options",
]

AxisTable = Mapping[Any, Tuple[str, str]]      # value -> (status in STATUS, reason or note)

FACET_NAMES = ("electronic", "dynamics", "forcefield", "python_driven")
DRIVES = ("batch", "python", "in_process")
SCHEMAS = ("optionspec", "legacy")              # "legacy": CRYSTAL's frozen Setup schema (§12)
MECHANISMS = ("native", "pair_style", "in_process", "plugin")
FEATURE_STATUS = ("validated", "checked", "untested")    # decision 50
LICENSE_SOURCES = ("upstream", "builtin", "user", "bundled")
REASON_MAX = 200                                # CODES R-1

# Version notes (CODES §15, §17 Q6). They have no core/refusal.py template yet: they live here in W5
# and move into refusal.TEMPLATES later (amended ORCH decision 3).
NOTE_REFERENCE_ASSUMED = "the installed {code} version is unknown: MACE assumes the reference {code} {reference}"
NOTE_UNVALIDATED = "{what} on {code} {installed} is {status} (MACE validates it on {code} {reference})"


class CapabilityError(ValueError):
    """An invalid capability record; the message starts with the rule id ("C3: ...")."""


class FacetError(TypeError):
    """A facet method called on a backend without that facet (B1), or an unknown facet name."""


# --- capability records (§3) ------------------------------------------------------------------------
# The records only freeze their mappings (C3: a record holding a mapping is unhashable); every rule is
# checked by validate_capabilities, so a broken record can be built and refused with its rule id.

@dataclasses.dataclass(frozen=True)
class ModelSupport:
    """What runs for one method class and how. Holds a mapping, so it is unhashable."""
    names: Tuple[str, ...]                     # functionals, xTB levels, MLIP model ids, force-field families
    mechanism: str                             # in MECHANISMS
    refused: Mapping[str, str] = dataclasses.field(default_factory=dict)   # known names with a custom reason

    def __post_init__(self):
        object.__setattr__(self, "names", freeze(self.names))
        object.__setattr__(self, "refused", freeze(self.refused))


@dataclasses.dataclass(frozen=True)
class FeatureSupport:
    """Version and build support of one feature id ``"<axis>:<value>"`` (§15). Hashable."""
    min_version: Optional[str] = None          # None: no version limit (a build-only requirement)
    status: str = "validated"                  # in FEATURE_STATUS
    requires: FrozenSet[str] = frozenset()     # build features the site must have (OfferContext.site_features)
    note: str = ""
    status_at: Tuple[Tuple[str, str], ...] = ()   # (version, status): from that version on; else ``status``


@dataclasses.dataclass(frozen=True)
class VersionTable:
    """Which versions support what (decision 50). Holds a mapping, so it is unhashable."""
    reference: str                             # the 100% reference build
    floor: Optional[str] = None                # oldest version MACE runs at all
    features: Mapping[str, FeatureSupport] = dataclasses.field(default_factory=dict)
    pending: bool = True                       # True until PV-C writes the generated table

    def __post_init__(self):
        object.__setattr__(self, "features", freeze(self.features))


_TABLE_FIELDS = ("periodicities", "calc_kinds", "method_classes", "ensembles", "thermostats", "barostats")
_FROZENSET_FIELDS = ("domain", "facets", "dispersion", "corrections", "spin_modes", "cell_dofs", "property_kinds",
                     "restart_kinds", "legacy_reasons")


@dataclasses.dataclass(frozen=True)
class CodeCapabilities:
    """What a code is, accepts and produces (CODES §3). Holds mappings, so it is unhashable.

    Every accepts-axis is an ``AxisTable`` and defaults to empty: a value absent from a table is
    refused with ``NOT_RUN`` (C1). ``versions=None`` means no version data: every ``version.*`` and
    ``build.*`` check is skipped. Two fields beyond the CODES §3 listing (2026-10-29, BRF-W5b):
    ``dispersion_limits`` ((dispersion, canonical method name) -> refusal reason; CRYSTAL's "D3 only
    for ``D3_FUNCTIONALS``"; never lists a 3c composite) and ``legacy_reasons`` (the R-1a allowlist of
    verbatim legacy strings, which pass the reason lint as they are).
    """
    # what it is
    domain: FrozenSet[str]                     # {"electronic"} | {"classical"} | both
    facets: FrozenSet[str]                     # subset of FACET_NAMES
    drive: str                                 # in DRIVES
    model_kind: str                            # == model.kind (C6)
    schema: str = "optionspec"                 # in SCHEMAS
    # what it accepts
    periodicities: AxisTable = dataclasses.field(default_factory=dict)
    calc_kinds: AxisTable = dataclasses.field(default_factory=dict)
    calc_kind_limits: Mapping[Tuple[str, int], str] = dataclasses.field(default_factory=dict)
    calc_kind_sources: Mapping[str, AxisTable] = dataclasses.field(default_factory=dict)   # absent source: no limit
    method_classes: AxisTable = dataclasses.field(default_factory=dict)
    models: Mapping[str, ModelSupport] = dataclasses.field(default_factory=dict)
    functionals: Mapping[str, Tuple[bool, str]] = dataclasses.field(default_factory=dict)
    dispersion: FrozenSet[str] = frozenset()
    corrections: FrozenSet[str] = frozenset()
    dispersion_limits: Mapping[Tuple[str, str], str] = dataclasses.field(default_factory=dict)
    spin_modes: FrozenSet[str] = frozenset()
    spin_mode_limits: Mapping[Tuple[str, str], str] = dataclasses.field(default_factory=dict)
    ensembles: AxisTable = dataclasses.field(default_factory=dict)
    thermostats: AxisTable = dataclasses.field(default_factory=dict)
    barostats: AxisTable = dataclasses.field(default_factory=dict)
    cell_dofs: FrozenSet[str] = frozenset()
    # (bool, reason) for every periodicity, or {periodicity 0-3: (bool, reason)} (PQ-CHG, W18)
    charged_cells: Union[Tuple[bool, str], Mapping[int, Tuple[bool, str]]] = (False, "")
    # what it produces
    property_kinds: FrozenSet[str] = frozenset()
    restart_kinds: FrozenSet[str] = frozenset()
    input_suffixes: Mapping[str, str] = dataclasses.field(default_factory=dict)
    setup_groups: Tuple[Any, ...] = ()
    # which versions support what
    versions: Optional[VersionTable] = None
    # the R-1a allowlist
    legacy_reasons: FrozenSet[str] = frozenset()
    # where a run's frames are read (the GUI's frame player): "output" (every geometry step is in the output), "dump"
    # (a dump file beside it); None: the run's <stem>_traj.extxyz
    trajectory_source: Optional[str] = None

    def __post_init__(self):
        for f in dataclasses.fields(self):
            value = getattr(self, f.name)
            if isinstance(value, (Mapping, list, tuple)):
                object.__setattr__(self, f.name, freeze(value))


# --- model policy and licenses (§5) ---------------------------------------------------------------

@dataclasses.dataclass(frozen=True)
class LicenseRecord:
    """The license of one model component. ``commercial=None`` counts as NOT commercial-safe (M2)."""
    component: str
    license: str                               # SPDX id or the text as found
    url: str = ""
    commercial: Optional[bool] = None          # True only with a commercial grant; False: academic-only
    ack_required: bool = False
    statement: str = ""
    source: str = "upstream"                   # in LICENSE_SOURCES
    citation: Tuple[str, ...] = ()
    tag: str = ""                              # result tag for academic components


@dataclasses.dataclass(frozen=True)
class ModelFile:
    name: str
    sha256: str
    license: LicenseRecord
    path: Optional[Path] = None


@dataclasses.dataclass(frozen=True)
class ModelChoice:
    """One entry of the model-input axis. Never ``default`` unless commercial-safe (M2)."""
    id: str
    label: str
    license: LicenseRecord
    default: bool = False
    installed: bool = True

    def __post_init__(self):
        if self.default and self.license.commercial is not True:
            raise ValueError("M2: %s cannot be a default: its license is not commercial-safe (commercial=%r)"
                             % (self.id, self.license.commercial))


def license_choice(mc: ModelChoice, ctx: OfferContext, *, how: str) -> Choice:
    """The ``Choice`` for ``mc`` under ``ctx`` (the one place M2 is applied). ``commercial=True`` is
    offered; ``False`` only when ``ctx.acknowledged`` holds its component; ``None`` only when
    acknowledged or a user folder (``source="user"``). Otherwise grayed with ``NEEDS_ACK``."""
    lic = mc.license
    acked = lic.component in ctx.acknowledged
    if lic.commercial is True or acked or (lic.commercial is None and lic.source == "user"):
        return Choice(mc.id, mc.label, True)
    return Choice(mc.id, mc.label, False, reason=NEEDS_ACK.format(what=mc.label, how=how))


# --- the job fragment (§14) -------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True)
class Runtime:
    """How a code runs at a site. Holds mappings, so it is unhashable."""
    code: str
    modules: Tuple[str, ...]
    binaries: Mapping[str, str]
    env: Mapping[str, str]
    version: Optional[str] = None
    version_source: Optional[str] = None       # "banner" | "module" | "binary"
    gpu_device: Optional[int] = None           # profile/site setting (K5)
    purge_before_callback: bool = False

    def __post_init__(self):
        for name in ("modules", "binaries", "env"):
            object.__setattr__(self, name, freeze(getattr(self, name)))


@dataclasses.dataclass(frozen=True)
class Resources:
    """Default resources of one stage (the keys of ``site.TEMPLATE_RESOURCES`` plus GPUs and node type)."""
    ntasks: int
    nodes: int = 1
    cpus_per_task: int = 1
    mem_form: str = "mem_per_cpu"
    mem: str = ""
    walltime: Optional[str] = None
    gpus: int = 0
    node_type: Optional[str] = None


# --- results and checks (§2, §7) --------------------------------------------------------------------

@dataclasses.dataclass(frozen=True)
class Offer:
    """A selection that runs. ``method``, ``dimensionality`` and ``ensemble`` are ``None`` when the
    selection leaves them unset (2026-10-29, BRF-W5b: CODES typed the first two non-optional)."""
    code: str
    calc_type: str
    method: Optional[str]
    dimensionality: Optional[int]
    ensemble: Optional[str] = None
    status: str = "supported"                  # "experimental" when any table entry read was experimental
    notes: Tuple[str, ...] = ()                # experimental and version notes, in check order
    version: Optional[str] = None              # the installed version the verdict was made for (None: reference)


@dataclasses.dataclass(frozen=True)
class Check:
    """One row of ``CHECKS``: its id, the axes it reads, the refusal function and, optionally, a note
    function returning ``(experimental, text)`` for the table entry or version verdict it read (an
    addition inside the contract: CODES gives ``evaluate`` notes but ``fn`` only a refusal)."""
    id: str
    axes: FrozenSet[str]
    fn: Callable[[Any, PartialSelection, OfferContext], Optional[Refusal]]
    note: Optional[Callable[[Any, PartialSelection, OfferContext], Optional[Tuple[bool, str]]]] = None


# --- protocols (§4, §5) -----------------------------------------------------------------------------

@runtime_checkable
class CodeBackend(Protocol):
    """The small core every code implements (CODES §4).

    B2: recognition (``claims_output``, ``claims_input``, ``calc_kind_of_*``) is total: any path, any
    bytes, never raises; ``claims_input`` decides by content, never by suffix alone. B3:
    ``write_input`` checks ``offer()`` and raises ``RefusedError`` before any file is created. B4:
    ``stage_restart`` refuses a parent whose artifacts carry another code. B5: ``extract`` is core
    (classical codes store thermo properties through it). K4: an in-process code
    (``drive="in_process"``) has no job fragment: ``job_template`` raises ``RefusedError``.

    Decision 58 (every default stays user-adjustable): ``option_specs(selection)`` is callable for any
    ``PartialSelection(code=<name>, calc_type=<kind>)`` without a structure and returns every spec the
    code resolves, ``advanced`` ones included; a legacy-schema code (``capabilities.schema ==
    "legacy"``, CRYSTAL) returns ``()``. ``manual_default(setting, calc_kind)`` raises
    ``KeyError(setting)`` for a setting the code does not resolve at all and returns
    ``ManualDefault(value=NO_MANUAL_DEFAULT, ...)`` for one it resolves without a manual value.
    ``override_keys(kind)`` of an ``optionspec`` code includes the key of every visible recorded spec
    that ``mace.codes.schema.specs_for`` returns for the kind, derived (``default=None``) specs
    included (CODES §4 decision-58 note, 2026-10-29); a legacy-schema code follows §12's rule. No
    ``Check`` reads a setting value, so ``offer()`` never blocks an override.
    """
    name: str
    label: str
    capabilities: CodeCapabilities
    model: "ModelPolicy"

    def claims_output(self, path: Path, head: bytes) -> bool: ...
    def claims_input(self, path: Path, text: str) -> bool: ...
    def calc_kind_of_input(self, path: Path, text: str) -> Optional[str]: ...
    def calc_kind_of_output(self, path: Path, text: str) -> Optional[str]: ...
    def classify(self, out: Path) -> Tuple[str, Optional[str]]: ...
    def facts(self, out: Path) -> "RunFacts": ...
    def output_for(self, inp: Path) -> Path: ...
    def detect_version(self, text: str) -> Optional[str]: ...
    def version_key(self, version: str) -> Tuple[int, ...]: ...   # the only way versions are ordered (§15)
    def final_structure(self, out: Path) -> Optional[Structure]: ...
    def input_structure(self, inp: Path) -> Optional[Structure]: ...
    def extract(self, out: Path, material_id: str, calc_id: str) -> Dict[str, Any]: ...
    def extractor_script(self) -> str: ...
    def find_sibling(self, out: Path, kind: str) -> Optional[Path]: ...
    def write_input(self, calc: CalculationSpec, work_dir: Path, *, structure: Optional[Structure],
                    parent: Optional["RunHandle"], job_name: str) -> List[Path]: ...
    def restart_artifacts(self, run: "RunHandle") -> List["Artifact"]: ...
    def job_template(self, stage: str) -> Path: ...
    def runtime(self, site: Any) -> Runtime: ...
    def scratch_subdir(self, stage: str) -> str: ...
    def default_resources(self, stage: str, kind: str, node_type: Optional[str] = None) -> Resources: ...
    def site_tables(self) -> Dict[str, Set[str]]: ...
    def recovery_handlers(self) -> Dict[str, Callable[..., Any]]: ...
    def setup_schema(self, mode: str) -> Dict[str, Any]: ...
    def option_specs(self, selection: PartialSelection) -> Tuple["OptionSpec", ...]: ...
    def override_keys(self, kind: str) -> Tuple[str, ...]: ...
    def manual_default(self, setting: str, calc_kind: str) -> "ManualDefault": ...
    def accepts_handoff(self, calc: CalculationSpec, parent: "RunHandle", parent_code: str) -> List[Refusal]: ...


@runtime_checkable
class ElectronicFacet(Protocol):
    """Electronic-structure reads; called only behind ``has_facet(backend, "electronic")`` (B1)."""
    def kmesh_of(self, inp: Path) -> Optional["KMesh"]: ...
    def fermi(self, run: Path) -> "FermiLevel": ...
    def intent_from_input(self, inp: Path) -> Intent: ...
    def stage_restart(self, calc: CalculationSpec, parent: "RunHandle", work_dir: Path, job_name: str
                      ) -> Optional[str]: ...


@runtime_checkable
class DynamicsFacet(Protocol):
    """Trajectory reads; called only behind ``has_facet(backend, "dynamics")`` (B1)."""
    def md_intent_from_input(self, inp: Path) -> MDIntent: ...
    def trajectory_of(self, run: "RunHandle") -> Optional["TrajectoryRef"]: ...
    def frame(self, run: "RunHandle", i: int) -> Structure: ...
    def thermo_series(self, run: "RunHandle") -> "FrameSummary": ...


@runtime_checkable
class ForceFieldFacet(Protocol):
    """Atom typing and parameter files; ``assign_types`` gives one ``Refusal`` per untyped atom."""
    def assign_types(self, structure: Structure, forcefield: str) -> List[Refusal]: ...
    def parameter_files(self, calc: CalculationSpec) -> List[ModelFile]: ...


@runtime_checkable
class PythonDrivenFacet(Protocol):
    """Codes driven by a Python script in their own environment (decision 10)."""
    def script_for(self, calc: CalculationSpec) -> str: ...
    def environment(self, site: Any) -> Path: ...


@runtime_checkable
class ModelPolicy(Protocol):
    """The model input of a code (basis sets, pseudopotentials, force fields, ML models; §5).
    ``refusals`` names every missing element or untyped atom in one pass (M5); ``choices`` grays
    license-gated entries through ``license_choice`` (M2)."""
    kind: str
    def describe(self, calc: CalculationSpec) -> Dict[str, Any]: ...
    def refusals(self, structure: Structure, calc: CalculationSpec) -> List[Refusal]: ...
    def licenses(self) -> List[LicenseRecord]: ...
    def choices(self, selection: PartialSelection, ctx: OfferContext) -> List[Choice]: ...


FACETS = {"electronic": ElectronicFacet, "dynamics": DynamicsFacet, "forcefield": ForceFieldFacet,
          "python_driven": PythonDrivenFacet}


def has_facet(backend: Any, facet: str) -> bool:
    """``isinstance(backend, FACETS[facet]) and facet in backend.capabilities.facets`` (both, always).
    An unknown facet name raises ``FacetError``."""
    if facet not in FACETS:
        raise FacetError("unknown facet %r; known facets: %s" % (facet, ", ".join(FACETS)))
    return isinstance(backend, FACETS[facet]) and facet in backend.capabilities.facets


def require_facet(backend: Any, facet: str) -> Any:
    """``backend`` when it has ``facet``; ``FacetError`` otherwise (B1)."""
    if not has_facet(backend, facet):
        raise FacetError("B1: code %r has no %s facet" % (getattr(backend, "name", backend), facet))
    return backend


# --- reasons (§2) -----------------------------------------------------------------------------------

_MARKUP = re.compile(r"\[/?[a-z][a-z0-9 _#.-]*\]")      # a Rich tag: [bold], [/bold], [nvt]
_ABBREVIATION = re.compile(r"\b(?:e\.g|i\.e|vs|approx|cf)\. ")     # "e.g. QE", "vs. PBE": not a sentence end
_SENTENCE_BREAK = re.compile(r"[.!?] [A-Z]")


def lint_reason(text: Any, *, legacy: FrozenSet[str] = frozenset()) -> List[str]:
    """The R-1 problems of ``text`` (empty list: fine): one non-empty sentence, no newline, no trailing
    period, at most ``REASON_MAX`` characters, no Rich markup. A string in ``legacy`` passes (R-1a)."""
    if isinstance(text, str) and text in legacy:
        return []
    if not isinstance(text, str) or not text.strip():
        return ["empty or not a str"]
    problems = []
    if "\n" in text or "\r" in text:
        problems.append("contains a newline")
    if text.rstrip().endswith("."):
        problems.append("ends with a period")
    if len(text) > REASON_MAX:
        problems.append("longer than %d characters (%d)" % (REASON_MAX, len(text)))
    if _MARKUP.search(text):
        problems.append("contains Rich markup %r" % _MARKUP.search(text).group(0))
    if _SENTENCE_BREAK.search(_ABBREVIATION.sub("x ", text)):
        problems.append("more than one sentence")
    return problems


def reason_strings(caps: CodeCapabilities) -> List[Tuple[str, str]]:
    """Every non-empty reason and note of a record as ``(where, text)``, for the R-1 lint."""
    out: List[Tuple[str, str]] = []

    def table(where, t):
        for value, entry in t.items():
            if isinstance(entry, tuple) and len(entry) == 2 and isinstance(entry[1], str) and entry[1]:
                out.append(("%s[%r]" % (where, value), entry[1]))

    for name in _TABLE_FIELDS:
        table(name, getattr(caps, name))
    for source, t in caps.calc_kind_sources.items():
        if isinstance(t, Mapping):
            table("calc_kind_sources[%r]" % source, t)
    for name in ("calc_kind_limits", "spin_mode_limits", "dispersion_limits"):
        for key, text in getattr(caps, name).items():
            out.append(("%s[%r]" % (name, key), text))
    for cls, ms in caps.models.items():
        if isinstance(ms, ModelSupport):
            for n, text in ms.refused.items():
                out.append(("models[%r].refused[%r]" % (cls, n), text))
    for n, entry in caps.functionals.items():
        if isinstance(entry, tuple) and len(entry) == 2 and entry[1]:
            out.append(("functionals[%r]" % n, entry[1]))
    if isinstance(caps.charged_cells, tuple) and len(caps.charged_cells) == 2 and caps.charged_cells[1]:
        out.append(("charged_cells", caps.charged_cells[1]))
    elif isinstance(caps.charged_cells, Mapping):
        for p, entry in caps.charged_cells.items():
            if isinstance(entry, tuple) and len(entry) == 2 and isinstance(entry[1], str) and entry[1]:
                out.append(("charged_cells[%r]" % (p,), entry[1]))
    if isinstance(caps.versions, VersionTable):
        for fid, f in caps.versions.features.items():
            if isinstance(f, FeatureSupport) and f.note:
                out.append(("versions.features[%r].note" % fid, f.note))
    return out


# --- validate_capabilities (§3 C1-C7) ---------------------------------------------------------------

def _fail(rule: str, text: str) -> None:
    raise CapabilityError("%s: %s" % (rule, text))


def _check_table(where: str, t: Any, keys_ok: Callable[[Any], bool] = lambda k: True) -> None:
    if not isinstance(t, Mapping):
        _fail("C1", "%s must be a mapping value -> (status, text)" % where)
    for value, entry in t.items():
        if not keys_ok(value):
            _fail("C1", "%s has an unknown value %r" % (where, value))
        if not (isinstance(entry, tuple) and len(entry) == 2 and isinstance(entry[1], str)):
            _fail("C1", "%s[%r] must be a (status, text) pair" % (where, value))
        status, text = entry
        if status not in STATUS:
            _fail("C1", "%s[%r] has status %r, not one of %s" % (where, value, status, ", ".join(STATUS)))
        if status != "supported" and not text.strip():
            _fail("C1", "%s[%r] is %s and needs a reason" % (where, value, status))


def _check_reason_map(where: str, m: Any, key_ok: Callable[[Any], bool]) -> None:
    if not isinstance(m, Mapping):
        _fail("C1", "%s must be a mapping" % where)
    for key, text in m.items():
        if not key_ok(key):
            _fail("C1", "%s has a malformed key %r" % (where, key))
        if not isinstance(text, str) or not text.strip():
            _fail("C1", "%s[%r] needs a reason" % (where, key))


def _pair(types):
    return lambda k: isinstance(k, tuple) and len(k) == 2 and all(isinstance(x, t) for x, t in zip(k, types))


def _offered(entry: Tuple[str, str]) -> bool:
    return entry[0] != "unsupported"


def validate_capabilities(caps: Any, backend: Any = None) -> None:
    """Check C1-C4 on ``caps`` (and C5, C6 when ``backend`` is given) and lint every reason and note
    (R-1, with ``caps.legacy_reasons`` as the R-1a allowlist). Raises ``CapabilityError("C<n>: ...")``.
    C7 needs the registry entry and is checked by ``mace.codes.get``."""
    if not isinstance(caps, CodeCapabilities):
        _fail("C1", "capabilities must be a CodeCapabilities, not %s" % type(caps).__name__)
    for name in _FROZENSET_FIELDS:
        value = getattr(caps, name)
        if not isinstance(value, frozenset) or not all(isinstance(x, str) for x in value):
            _fail("C1", "%s must be a frozenset of str" % name)
    if not caps.domain or not caps.domain <= set(DOMAINS):
        _fail("C1", "domain must be a non-empty subset of %s" % ", ".join(DOMAINS))
    if caps.drive not in DRIVES:
        _fail("C1", "drive must be one of %s, not %r" % (", ".join(DRIVES), caps.drive))
    if caps.schema not in SCHEMAS:
        _fail("C1", "schema must be one of %s, not %r" % (", ".join(SCHEMAS), caps.schema))
    if not isinstance(caps.model_kind, str) or not caps.model_kind:
        _fail("C1", "model_kind must be a non-empty str")
    # C1: uniform axis tables
    _check_table("periodicities", caps.periodicities, lambda k: type(k) is int and 0 <= k <= 3)
    _check_table("calc_kinds", caps.calc_kinds, lambda k: isinstance(k, str) and bool(k))
    _check_table("method_classes", caps.method_classes, lambda k: k in METHOD_CLASSES)
    _check_table("ensembles", caps.ensembles, lambda k: k in ENSEMBLES)
    _check_table("thermostats", caps.thermostats, lambda k: isinstance(k, str) and bool(k))
    _check_table("barostats", caps.barostats, lambda k: isinstance(k, str) and bool(k))
    if not isinstance(caps.calc_kind_sources, Mapping):
        _fail("C1", "calc_kind_sources must be a mapping source -> table")
    for source, t in caps.calc_kind_sources.items():
        if source not in SOURCES:
            _fail("C1", "calc_kind_sources has an unknown source %r" % (source,))
        _check_table("calc_kind_sources[%r]" % source, t, lambda k: isinstance(k, str) and bool(k))
    _check_reason_map("calc_kind_limits", caps.calc_kind_limits, _pair((str, int)))
    _check_reason_map("spin_mode_limits", caps.spin_mode_limits, _pair((str, str)))
    _check_reason_map("dispersion_limits", caps.dispersion_limits, _pair((str, str)))
    if not caps.spin_modes <= set(SPIN_MODES):
        _fail("C1", "spin_modes must be a subset of %s" % ", ".join(SPIN_MODES))
    if not caps.cell_dofs <= set(CELL_DOFS):
        _fail("C1", "cell_dofs must be a subset of %s" % ", ".join(CELL_DOFS))
    cc = caps.charged_cells

    def _charge_pair(e):
        return isinstance(e, tuple) and len(e) == 2 and type(e[0]) is bool and isinstance(e[1], str)

    if isinstance(cc, Mapping):
        if not (cc and set(cc) <= {0, 1, 2, 3} and all(type(p) is int for p in cc)
                and all(_charge_pair(e) for e in cc.values())):
            _fail("C1", "charged_cells must map periodicities 0-3 to (bool, reason) pairs (at least one)")
    elif not _charge_pair(cc):
        _fail("C1", "charged_cells must be a (bool, reason) pair")
    if not isinstance(caps.models, Mapping):
        _fail("C1", "models must be a mapping class -> ModelSupport")
    for cls, ms in caps.models.items():
        if not isinstance(ms, ModelSupport):
            _fail("C1", "models[%r] must be a ModelSupport" % (cls,))
        if ms.mechanism not in MECHANISMS:
            _fail("C1", "models[%r].mechanism must be one of %s" % (cls, ", ".join(MECHANISMS)))
        if not isinstance(ms.names, tuple) or not all(isinstance(n, str) and n for n in ms.names):
            _fail("C1", "models[%r].names must be a tuple of non-empty str" % (cls,))
        _check_reason_map("models[%r].refused" % (cls,), ms.refused, lambda k: isinstance(k, str) and bool(k))
    if not isinstance(caps.functionals, Mapping):
        _fail("C1", "functionals must be a mapping name -> (offered, reason)")
    for n, entry in caps.functionals.items():
        if not (isinstance(entry, tuple) and len(entry) == 2 and type(entry[0]) is bool and isinstance(entry[1], str)):
            _fail("C1", "functionals[%r] must be an (offered, reason) pair" % (n,))
        if not entry[0] and not entry[1].strip():
            _fail("C1", "functionals[%r] is refused and needs a reason" % (n,))
    if caps.versions is not None:
        t = caps.versions
        if not isinstance(t, VersionTable) or not isinstance(t.reference, str) or not t.reference:
            _fail("C1", "versions must be None or a VersionTable with a reference")
        for fid, f in t.features.items():
            axis, sep, value = fid.partition(":") if isinstance(fid, str) else ("", "", "")
            if not sep or not value or axis not in _FEATURE_AXES + ("keyword",):
                _fail("C1", "versions.features key %r must be '<axis>:<value>'" % (fid,))
            if not isinstance(f, FeatureSupport) or f.status not in FEATURE_STATUS:
                _fail("C1", "versions.features[%r] must be a FeatureSupport with a status in %s"
                      % (fid, ", ".join(FEATURE_STATUS)))
            if not isinstance(f.requires, frozenset):
                _fail("C1", "versions.features[%r].requires must be a frozenset" % (fid,))
            if not all(isinstance(p, tuple) and len(p) == 2 and isinstance(p[0], str) and p[1] in FEATURE_STATUS
                       for p in f.status_at):
                _fail("C1", "versions.features[%r].status_at must hold (version, status) pairs" % (fid,))
    # C2: method classes cover the models; an unsupported class offers no name
    for cls, ms in caps.models.items():
        if cls not in caps.method_classes:
            _fail("C2", "models[%r] has no method_classes entry" % (cls,))
        if not _offered(caps.method_classes[cls]) and ms.names:
            _fail("C2", "method class %r is unsupported but models[%r] offers names" % (cls, cls))
    # C3: functionals belong to dft/hf; a classical code has no electronic fields
    dft_hf = set()
    for cls in ("dft", "hf"):
        if cls in caps.models:
            dft_hf.update(caps.models[cls].names)
    for n, (ok, _) in caps.functionals.items():
        if ok and n not in dft_hf:
            _fail("C3", "offered functional %r is not in models['dft'] or models['hf']" % (n,))
    if "electronic" not in caps.domain:
        for name in ("functionals", "spin_modes", "dispersion", "corrections", "dispersion_limits"):
            if getattr(caps, name):
                _fail("C3", "a classical code has an empty %s" % name)
    # C4: dynamics fields only with the dynamics facet; a time-evolving kind needs an ensemble
    if "dynamics" not in caps.facets:
        for name in ("ensembles", "thermostats", "barostats", "cell_dofs"):
            if getattr(caps, name):
                _fail("C4", "%s needs the dynamics facet" % name)
    any_ensemble = any(_offered(e) for e in caps.ensembles.values())
    for kind, entry in caps.calc_kinds.items():
        try:
            te = get_kind(kind).time_evolution
        except KeyError:
            continue
        if te and _offered(entry) and not any_ensemble:
            _fail("C4", "calc kind %s evolves in time but no ensemble is offered" % kind)
    # C5, C6: the backend implements what the record says
    if not caps.facets <= set(FACET_NAMES):
        _fail("C5", "facets must be a subset of %s" % ", ".join(FACET_NAMES))
    if backend is not None:
        if not isinstance(backend, CodeBackend):
            _fail("C5", "the backend does not implement CodeBackend")
        for facet in sorted(caps.facets):
            if not isinstance(backend, FACETS[facet]):
                _fail("C5", "facet %s is listed but its protocol is not implemented" % facet)
        kind = getattr(getattr(backend, "model", None), "kind", None)
        if caps.model_kind != kind:
            _fail("C6", "model_kind %r differs from the model policy's kind %r" % (caps.model_kind, kind))
    # R-1 over every reason and note (R-1a: legacy strings pass as they are)
    for where, text in reason_strings(caps):
        problems = lint_reason(text, legacy=caps.legacy_reasons)
        if problems:
            _fail("R-1", "%s: %s (%r)" % (where, "; ".join(problems), text[:80]))


# --- the checks (§7, §15) ---------------------------------------------------------------------------
# Each inner function returns a reason (or a Refusal from a model policy) or None; _check() wraps it
# into the Check.fn that returns a Refusal with the check's axis, value, code and category.

_FEATURE_AXES = ("calc_type", "method", "dimensionality", "ensemble", "spin_mode")
_WHAT_CLIP = 80


def _global_method_class(name: str) -> Optional[str]:
    """Seam: the method class of a name outside the code's tables (``mace.methods``, lazy; P2-B)."""
    try:
        from mace.methods import method_class
    except ImportError:
        return None
    return method_class(name)


def _descriptor_of(name: str) -> Optional[MethodDescriptor]:
    """Seam: the ``MethodDescriptor`` of a name (``mace.methods.descriptor``, lazy; P2-B)."""
    try:
        from mace.methods import descriptor
    except ImportError:
        return None
    return descriptor(name)


def bounded_listing(template: str, values: Sequence[Any], **fields: Any) -> str:
    """``template`` formatted with ``listing`` = the values in order, cut so the reason stays within
    ``REASON_MAX`` characters and ending in ``", and N more"`` when cut; ``"none"`` when empty."""
    items = [_clean(v) for v in values]
    if not items:
        return template.format(listing="none", **fields)
    text = template.format(listing=", ".join(items), **fields)
    k = len(items)
    while len(text) > REASON_MAX and k > 1:
        k -= 1
        text = template.format(listing="%s, and %d more" % (", ".join(items[:k]), len(items) - k), **fields)
    if len(text) > REASON_MAX:                  # a lone value too long on its own: clip it like ``what``
        cut = max(len(items[0]) - (len(text) - REASON_MAX), 1)
        items[0] = items[0][:cut].rstrip()
        text = template.format(listing=items[0] if k == len(items) else "%s, and %d more" % (
            ", ".join(items[:k]), len(items) - k), **fields)
    return text


def _clean(value: Any) -> str:
    """``value`` as one line of text without Rich-style brackets (R-1, R-3), as ``codes._sentence``."""
    return " ".join(str(value).split("\n")).replace("\r", " ").replace("[", "(").replace("]", ")")


def _not_run(label: str, what: str, values: Sequence[Any]) -> str:
    what = _clean(what)
    if len(what) > _WHAT_CLIP:
        what = what[:_WHAT_CLIP].rstrip()
    return bounded_listing(NOT_RUN, values, code=label, what=what)


def _table(table: AxisTable, value: Any, label: str, what: str,
           fmt: Callable[[Any], str] = str) -> Tuple[Optional[str], Optional[Tuple[bool, str]]]:
    """(refusal reason, note) of ``value`` in an AxisTable: absent -> ``NOT_RUN`` with the offered
    values in table order; unsupported -> its own text; experimental -> offered with a note."""
    entry = table.get(value)
    if entry is None:
        return _not_run(label, what, [fmt(v) for v, e in table.items() if _offered(e)]), None
    status, text = entry
    if status == "unsupported":
        return text, None
    return None, ((True, text) if status == "experimental" else None)


def _kind(name: Optional[str]):
    try:
        return get_kind(name)
    except KeyError:
        return None


def _in_tables(caps: CodeCapabilities, name: str) -> Optional[Tuple[str, str]]:
    """(class, the table's spelling) of a method name, case-insensitive, from the code's own tables;
    ``functionals`` keys belong to ``dft`` (``hf`` when the code has no ``dft`` model, C3)."""
    low = name.lower()
    for cls, ms in caps.models.items():
        for n in tuple(ms.names) + tuple(ms.refused):
            if n.lower() == low:
                return cls, n
    for n in caps.functionals:
        if n.lower() == low:
            return ("hf" if "dft" not in caps.models and "hf" in caps.models else "dft"), n
    return None


def _method_info(caps: CodeCapabilities, sel: PartialSelection) -> Tuple[Optional[str], str, bool]:
    """(class, canonical name, found in the code's tables). Outside the tables the class is the
    surface's ``extra["method_class"]`` or ``mace.methods``'s."""
    hit = _in_tables(caps, sel.method)
    if hit is not None:
        return hit[0], hit[1], True
    xc = sel.extra.get("method_class")
    return (xc if xc is not None else _global_method_class(sel.method)), sel.method, False


def _canonical(backend: Any, name: Optional[str]) -> Optional[str]:
    if name is None or backend is None:
        return name
    hit = _in_tables(backend.capabilities, name)
    return name if hit is None else hit[1]


def _offered_names(caps: CodeCapabilities, cls: Optional[str]) -> List[str]:
    pools = [caps.models[cls]] if cls in caps.models else list(caps.models.values())
    out: List[str] = []
    for ms in pools:
        out.extend(n for n in ms.names if n not in out)
    return out


def _r_registered(backend, sel, ctx):
    return _resolve(sel, ctx)[1]


def _r_calc_type(backend, sel, ctx):
    return _table(backend.capabilities.calc_kinds, sel.calc_type, backend.label, sel.calc_type)[0]


def _n_calc_type(backend, sel, ctx):
    return _table(backend.capabilities.calc_kinds, sel.calc_type, backend.label, sel.calc_type)[1]


def _source_table(backend, ctx):
    if ctx.source is None:
        return None
    return backend.capabilities.calc_kind_sources.get(ctx.source)   # absent source: no limit (X2-5)


def _r_source(backend, sel, ctx):
    t = _source_table(backend, ctx)
    if t is None:
        return None
    return _table(t, sel.calc_type, backend.label, "%s from a %s" % (sel.calc_type, ctx.source))[0]


def _n_source(backend, sel, ctx):
    t = _source_table(backend, ctx)
    return None if t is None else _table(t, sel.calc_type, backend.label, sel.calc_type)[1]


def _dim(v):
    return "%dD" % v


def _r_dimensionality(backend, sel, ctx):
    return _table(backend.capabilities.periodicities, sel.dimensionality, backend.label,
                  "%dD structures" % sel.dimensionality, _dim)[0]


def _n_dimensionality(backend, sel, ctx):
    return _table(backend.capabilities.periodicities, sel.dimensionality, backend.label, "", _dim)[1]


def _r_kind_x_dim(backend, sel, ctx):
    return backend.capabilities.calc_kind_limits.get((sel.calc_type, sel.dimensionality))


def _method_class_verdict(backend, sel):
    caps = backend.capabilities
    cls, canon, in_tables = _method_info(caps, sel)
    xc = sel.extra.get("method_class")
    if in_tables and xc is not None and xc != cls:
        return _not_run(backend.label, "%s as a %s method" % (canon, xc), [cls]), None
    if cls is None:
        return None, None                      # an unknown name: method_name refuses it
    return _table(caps.method_classes, cls, backend.label, "%s methods" % cls)


def _r_method_class(backend, sel, ctx):
    return _method_class_verdict(backend, sel)[0]


def _n_method_class(backend, sel, ctx):
    return _method_class_verdict(backend, sel)[1]


def _r_method_name(backend, sel, ctx):
    caps = backend.capabilities
    hit = _in_tables(caps, sel.method)
    if hit is None:
        cls = sel.extra.get("method_class") or _global_method_class(sel.method)
        return _not_run(backend.label, sel.method, _offered_names(caps, cls))
    cls, canon = hit
    f = caps.functionals.get(canon)
    if f is not None and not f[0]:
        return f[1]
    ms = caps.models.get(cls)
    if ms is not None and canon in ms.refused:
        return ms.refused[canon]
    return None


def _r_method_x_kind(backend, sel, ctx):
    kind = _kind(sel.calc_type)
    if kind is None or not kind.valid_method_classes:      # empty: every class (CORE §7.1)
        return None
    if backend is not None:
        cls, label = _method_info(backend.capabilities, sel)[0], backend.label
    else:                                                    # code-less (options(), P2-E)
        cls, label = sel.extra.get("method_class") or _global_method_class(sel.method), "MACE"
    if cls is None or cls in kind.valid_method_classes:
        return None
    return _not_run(label, "%s with %s methods" % (kind.name, cls),
                    [c for c in METHOD_CLASSES if c in kind.valid_method_classes])


def _carried(name: str, ctx: OfferContext) -> bool:
    """A 3c composite's own dispersion and corrections are part of the method."""
    desc = _descriptor_of(name)
    return (desc is not None and desc.composite == "3c" and ctx.dispersion == desc.dispersion
            and ctx.corrections == frozenset(desc.corrections))


def _r_dispersion(backend, sel, ctx):
    caps, label = backend.capabilities, backend.label
    if ctx.dispersion is not None:
        if ctx.dispersion not in caps.dispersion:
            return _not_run(label, "the %s dispersion" % ctx.dispersion, sorted(caps.dispersion))
        limit = caps.dispersion_limits.get((ctx.dispersion, _canonical(backend, sel.method)))
        if limit is not None and not _carried(_canonical(backend, sel.method), ctx):
            return limit
    for c in sorted(ctx.corrections):
        if c not in caps.corrections:
            return _not_run(label, "the %s correction" % c, sorted(caps.corrections))
    return None


def _r_spin_mode(backend, sel, ctx):
    caps = backend.capabilities
    if ctx.spin_mode is None or not caps.spin_modes or ctx.spin_mode in caps.spin_modes:
        return None
    return _not_run(backend.label, "the %s spin mode" % ctx.spin_mode, [m for m in SPIN_MODES if m in caps.spin_modes])


def _r_spin_mode_x_kind(backend, sel, ctx):
    if ctx.spin_mode is None:
        return None
    return backend.capabilities.spin_mode_limits.get((ctx.spin_mode, sel.calc_type))


def _ensemble_verdict(backend, sel):
    kind = _kind(sel.calc_type)
    if kind is None or not kind.time_evolution:
        return None, None
    return _table(backend.capabilities.ensembles, sel.ensemble, backend.label, _what("ensemble", sel.ensemble),
                  lambda e: _own_label("ensemble", e))


def _r_ensemble(backend, sel, ctx):
    return _ensemble_verdict(backend, sel)[0]


def _n_ensemble(backend, sel, ctx):
    return _ensemble_verdict(backend, sel)[1]


def _r_charge(backend, sel, ctx):
    cc = backend.capabilities.charged_cells
    if isinstance(cc, Mapping):
        # per periodicity: the selection's dimensionality, else the context structure's; unknown -> no refusal
        # here (the code's own checks refuse it before any file)
        p = sel.dimensionality if sel.dimensionality is not None else (
            None if ctx.structure is None else ctx.structure.periodicity)
        if p is None:
            return None
        cc = cc.get(p, (False, ""))              # a periodicity the mapping leaves out is refused, as in a table
    ok, reason = cc
    if ctx.charge == 0 or ok:
        return None
    return reason or _not_run(backend.label, "charged cells", ["neutral cells"])


def _key(backend, version):
    try:
        return tuple(backend.version_key(version))
    except Exception:
        return None


def _installed(backend, sel, ctx):
    """(table, installed version, its key); the table is None when the code has no version data."""
    t = backend.capabilities.versions
    inst = ctx.versions.get(sel.code)
    return t, inst, (None if inst is None else _key(backend, inst))


def _r_floor(backend, sel, ctx):
    t, inst, ki = _installed(backend, sel, ctx)
    if t is None or t.floor is None or ki is None:
        return None
    kf = _key(backend, t.floor)
    if kf is not None and ki < kf:
        return BELOW_FLOOR.format(code=backend.label, floor=t.floor, installed=inst)
    return None


def _n_floor(backend, sel, ctx):
    t, inst, ki = _installed(backend, sel, ctx)
    if t is None or t.pending or ki is not None:
        return None
    return False, NOTE_REFERENCE_ASSUMED.format(code=backend.label, reference=t.reference)


def _what(axis: str, value: Any) -> str:
    if axis == "dimensionality":
        return "%dD structures" % value
    if axis == "ensemble":
        return "the %s ensemble" % _own_label("ensemble", value)
    if axis == "spin_mode":
        return "the %s spin mode" % value
    return _clean(value)


def _feature(backend, sel, ctx, axis):
    """(feature, what, table, installed, key) for the feature id ``"<axis>:<value>"``, or None when
    there is no verdict (no table, a pending table, no feature, or an unset spin mode)."""
    t, inst, ki = _installed(backend, sel, ctx)
    if t is None or t.pending:
        return None
    if axis == "spin_mode":
        value = ctx.spin_mode
        if value is None:
            return None
    elif axis == "method":
        value = _canonical(backend, sel.method)
    else:
        value = getattr(sel, axis)
    f = t.features.get("%s:%s" % (axis, value))
    return None if f is None else (f, _what(axis, value), t, inst, ki)


def _version_rule(axis):
    def fn(backend, sel, ctx):
        hit = _feature(backend, sel, ctx, axis)
        if hit is None:
            return None
        f, what, _, inst, ki = hit
        if f.min_version is None or ki is None:
            return None
        km = _key(backend, f.min_version)
        if km is not None and ki < km:
            return NEEDS_VERSION.format(what=what, code=_product(backend), min=f.min_version, installed=inst)
        return None
    return fn


def feature_status(backend, f: FeatureSupport, ki) -> str:
    """The status (one of ``FEATURE_STATUS``) of the feature ``f`` on the installed version whose key is ``ki``
    (``backend.version_key``): the ``status_at`` pair with the greatest version that holds for the install, else
    ``f.status``. The one rule of ``_version_note`` and ``versions.feature_rows``."""
    # the pair with the greatest version that holds for the install: a "checked" pair for its build and that
    # build's patch builds (its key a prefix of the install's: 7.3 covers 7.3.2, never 7.30 or 7.4; F-PVH-V1-01),
    # any other status from its version on
    at = [(k, s) for k, s in ((_key(backend, v), s) for v, s in f.status_at)
          if k is not None and (ki[:len(k)] == k if s == "checked" else k <= ki)]
    return max(at)[1] if at else f.status


def _version_note(axis):
    def note(backend, sel, ctx):
        hit = _feature(backend, sel, ctx, axis)
        if hit is None:
            return None
        f, what, t, inst, ki = hit
        if ki is None or ki == _key(backend, t.reference):
            return None
        status = feature_status(backend, f, ki)
        if status == "validated":
            return None
        return False, NOTE_UNVALIDATED.format(what=what, code=backend.label, installed=inst, status=status,
                                              reference=t.reference)
    return note


def _product(backend):
    """The code's name in a sentence: its label, unless the label is an abbreviation of the product name
    (``Quantum ESPRESSO``, not ``QE``; ``CRYSTAL`` stays, as "needs CRYSTAL 23" reads); the label when the registry
    does not know the code."""
    try:
        name = _registry.entry(backend.name).display_name
    except (_registry.UnknownCode, AttributeError):
        return backend.label
    return backend.label if name.startswith(backend.label) else name


def _build_rule(axis):
    def fn(backend, sel, ctx):
        hit = _feature(backend, sel, ctx, axis)
        if hit is None or not hit[0].requires or sel.code not in ctx.site_features:
            return None                          # no site record: reference build assumed (§15)
        missing = hit[0].requires - ctx.site_features[sel.code]
        if not missing:
            return None
        return NEEDS_BUILD.format(what=hit[1], code=_product(backend), feature=", ".join(sorted(missing)))
    return fn


def _r_model_coverage(backend, sel, ctx):
    if ctx.structure is None:
        return None
    kind = _kind(sel.calc_type)
    if kind is None:
        return None
    cls, canon, _ = _method_info(backend.capabilities, sel)
    desc = _descriptor_of(canon)
    if desc is None:
        if cls is None or cls == "dft":            # a dft descriptor needs a rung (ME1)
            return None
        try:
            desc = MethodDescriptor(method_class=cls, name=canon, source=sel.code)
        except ValueError:
            return None
    md = None
    if kind.time_evolution:
        ens = sel.ensemble or "nvt"
        try:
            md = MDIntent(ensemble=ens, pressure_gpa=0.0) if ens in PRESSURE_ENSEMBLES else MDIntent(ensemble=ens)
        except ValueError:                     # e.g. a reservoir ensemble without reservoirs: coverage
            md = MDIntent()                    # does not depend on the ensemble
    try:
        calc = CalculationSpec(method=desc, calc_type=kind.name, code=sel.code, md=md)
    except ValueError:
        return None
    refusals = backend.model.refusals(ctx.structure, calc)
    return refusals[0] if refusals else None


def _r_license(backend, sel, ctx):
    canon = _canonical(backend, sel.method)
    for ch in backend.model.choices(sel, ctx):
        if ch.value == canon or (isinstance(ch.value, str) and ch.value.lower() == canon.lower()):
            return None if ch.offered else ch.reason
    return None


# axis of each check's refusal (CODES §7's axes is a frozenset, so it is fixed here) and its category
_AXIS = {"code.registered": "code", "version.floor": "code", "spin_mode": "code", "charge": "code",
         "version.spin_mode": "code", "source": "source", "kind_x_dim": "dimensionality",
         "ensemble": "ensemble", "version.ensemble": "ensemble", "build.ensemble": "ensemble",
         "method_x_kind": "method"}
_CATEGORY = {"source": "input", "model_coverage": "model", "license": "license"}


def _check(check_id: str, axes: Tuple[str, ...], inner, note=None) -> Check:
    axis = _AXIS.get(check_id) or next(a for a in axes if a != "code")
    category = _CATEGORY.get(check_id) or ("version" if check_id.startswith("version.")
                                           else "build" if check_id.startswith("build.") else "unsupported")

    def fn(backend, sel, ctx):
        out = inner(backend, sel, ctx)
        if out is None or isinstance(out, Refusal) and check_id == "code.registered":
            return out
        reason, fix = (out.reason, out.fix) if isinstance(out, Refusal) else (out, "")
        value = ctx.source if axis == "source" else getattr(sel, axis)
        return Refusal(reason, axis=axis, value=value, code=sel.code or "", category=category, fix=fix)

    fn.__name__ = "check_" + check_id.replace(".", "_")
    return Check(check_id, frozenset(axes), fn, note)


def _version_checks(axis: str, axes: Tuple[str, ...]) -> Tuple[Check, Check]:
    return (_check("version." + axis, axes, _version_rule(axis), _version_note(axis)),
            _check("build." + axis, axes, _build_rule(axis)))


CHECKS: Tuple[Check, ...] = (                   # global order = refusal precedence
    _check("code.registered", ("code",), _r_registered),
    _check("version.floor", ("code",), _r_floor, _n_floor),
    _check("calc_type.supported", ("code", "calc_type"), _r_calc_type, _n_calc_type),
    _check("source", ("code", "calc_type"), _r_source, _n_source),
    _check("dimensionality", ("code", "dimensionality"), _r_dimensionality, _n_dimensionality),
    _check("kind_x_dim", ("code", "calc_type", "dimensionality"), _r_kind_x_dim),
    _check("method_class", ("code", "method"), _r_method_class, _n_method_class),
    _check("method_name", ("code", "method"), _r_method_name),
    _check("method_x_kind", ("calc_type", "method"), _r_method_x_kind),
    _check("dispersion", ("code", "method"), _r_dispersion),
    _check("spin_mode", ("code",), _r_spin_mode),
    _check("spin_mode_x_kind", ("code", "calc_type"), _r_spin_mode_x_kind),
    _check("ensemble", ("code", "calc_type", "ensemble"), _r_ensemble, _n_ensemble),
    _check("charge", ("code",), _r_charge),
    *_version_checks("calc_type", ("code", "calc_type")),
    *_version_checks("method", ("code", "method")),
    *_version_checks("dimensionality", ("code", "dimensionality")),
    *_version_checks("ensemble", ("code", "calc_type", "ensemble")),
    _check("version.spin_mode", ("code",), _version_rule("spin_mode"), _version_note("spin_mode")),
    _check("model_coverage", ("code", "method"), _r_model_coverage),
    _check("license", ("code", "method"), _r_license),
)
_REGISTERED = CHECKS[0]


def _resolve(sel: PartialSelection, ctx: OfferContext) -> Tuple[Any, Optional[Refusal]]:
    """(backend, None), or (None, the ``code.registered`` refusal): unknown, hidden without
    ``ctx.include_hidden``, dev with ``ctx.include_dev=False``, or unavailable (G1)."""
    code = sel.code

    def refuse(reason, category="unsupported"):
        return None, Refusal(reason, axis="code", value=code, code=code, category=category)

    try:
        e = _registry.entry(code)
    except _registry.UnknownCode as exc:
        return refuse(str(exc))
    if (e.hidden and not ctx.include_hidden) or (e.dev and ctx.include_dev is False):
        return refuse(str(_registry._unknown(code)))
    try:
        return _registry.get(code), None
    except _registry.CodeUnavailable as exc:
        return refuse(exc.reason, "input" if isinstance(exc.__cause__, CapabilityError) else "unsupported")


def _trace(selection: PartialSelection, ctx: Optional[OfferContext]
           ) -> Iterator[Tuple[Check, Optional[Refusal], Optional[Tuple[bool, str]]]]:
    """Run ``CHECKS`` in order on ``selection``, yielding ``(check, refusal or None, note or None)``
    for every check that runs; ``evaluate`` and ``options`` both read it.

    A check runs only when every axis it reads is set (local semantics, CODES §7), so a partial
    selection is a legal question. The backend is resolved once (``code.registered``); when that
    refuses, no check reading the code runs. A check's note is read only when it does not refuse.
    Lazy: a caller that stops at a refusal runs no later check.
    """
    ctx = ctx if ctx is not None else OfferContext()
    backend = None
    if selection.code is not None:
        backend, refused = _resolve(selection, ctx)
        yield _REGISTERED, refused, None
    for check in CHECKS[1:]:
        if any(getattr(selection, a) is None for a in check.axes):
            continue
        if "code" in check.axes and backend is None:
            continue
        r = check.fn(backend, selection, ctx)
        if r is not None:
            yield check, r, None
        else:
            yield check, None, (None if check.note is None else check.note(backend, selection, ctx))


def evaluate(selection: PartialSelection, ctx: Optional[OfferContext] = None, *, stop_at_first: bool = True
             ) -> Tuple[List[Tuple[Check, Refusal]], Tuple[str, ...], str]:
    """The one evaluator: run ``CHECKS`` in order on ``selection`` (through ``_trace``).

    Returns (refusals with their check, notes in check order, status); status is ``"experimental"``
    iff a note came from an experimental table entry. With ``stop_at_first`` it stops at the first
    refusal.
    """
    refusals: List[Tuple[Check, Refusal]] = []
    notes: List[str] = []
    experimental = False
    for check, r, n in _trace(selection, ctx):
        if r is not None:
            refusals.append((check, r))
            if stop_at_first:
                break
        elif n is not None:
            experimental = experimental or n[0]
            notes.append(n[1])
    return refusals, tuple(notes), ("experimental" if experimental else "supported")


def offer(code: str, kind: str, structure: Optional[Structure], intent: Optional[Intent], *,
          ctx: Optional[OfferContext] = None) -> Union[Offer, Refusal]:
    """``evaluate(*selection_of(code, kind, structure, intent, ctx))``: the first refusal, or an
    ``Offer`` (the method in the code's table spelling; ``None`` for axes the arguments leave unset)."""
    code = _registry.code_or_default(code)
    sel, c = selection_of(code, kind, structure, intent, ctx)
    refusals, notes, status = evaluate(sel, c)
    if refusals:
        return refusals[0][1]
    backend = _registry.get(code)
    return Offer(code=sel.code, calc_type=sel.calc_type, method=_canonical(backend, sel.method),
                 dimensionality=sel.dimensionality, ensemble=sel.ensemble, status=status, notes=notes,
                 version=c.versions.get(code))


def options(selection: PartialSelection, *, ctx: Optional[OfferContext] = None) -> Dict[str, List[Choice]]:
    """Per axis, the candidate values as ``Choice``s, from the same evaluator as ``offer()`` (CODES §7).

    A candidate ``v`` of axis ``a`` is grayed by the first check reading ``a`` that refuses
    ``selection.with_(a, v)`` (local graying, X2-20), with that refusal's reason; otherwise it is
    offered, as ``experimental`` with the first experimental note of a check reading ``a``. The
    selection's own value of an axis is listed last when it is not a candidate. Every axis is a key,
    always; never raises for a partial selection (O3).
    """
    ctx = ctx if ctx is not None else OfferContext()
    backends = _contributing(selection, ctx)
    return {axis: _axis_choices(selection, axis, ctx, backends=backends) for axis in AXES}


def _contributing(selection: PartialSelection, ctx: OfferContext) -> List[Any]:
    """The backends whose tables give the ``calc_type`` and ``method`` candidates: the selection's
    code when ``code.registered`` accepts it (none when it refuses), else every accepted code."""
    names = ([selection.code] if selection.code is not None
             else _registry.names(include_hidden=ctx.include_hidden, include_dev=ctx.include_dev))
    out = []
    for name in names:
        backend, refused = _resolve(PartialSelection(code=name), ctx)
        if refused is None:
            out.append(backend)
    return out


def _method_candidates(caps: CodeCapabilities) -> List[Tuple[str, str]]:
    """(name, class) in table order: per class of ``method_classes``, the model's names and then its
    refused names; then the refused ``functionals`` not yet listed (class as ``_in_tables`` gives it)."""
    out: List[Tuple[str, str]] = []
    seen: Set[str] = set()
    for cls in caps.method_classes:
        ms = caps.models.get(cls)
        if ms is None:
            continue
        for n in tuple(ms.names) + tuple(ms.refused):
            if n not in seen:
                seen.add(n)
                out.append((n, cls))
    fcls = "hf" if "dft" not in caps.models and "hf" in caps.models else "dft"
    for n, (ok, _) in caps.functionals.items():
        if not ok and n not in seen:
            seen.add(n)
            out.append((n, fcls))
    return out


def _candidates(selection: PartialSelection, axis: str, ctx: OfferContext,
                backends: Optional[List[Any]]) -> List[Tuple[Any, str]]:
    """(value, label) candidates of one axis (CODES §7 "Candidates"), in a fixed order."""
    if axis == "code":
        names = _registry.names(include_hidden=ctx.include_hidden, include_dev=ctx.include_dev)
        return [(n, _registry.entry(n).label) for n in names]
    if axis == "dimensionality":
        return [(n, _dim(n)) for n in range(4)]
    if axis == "ensemble":
        kind = _kind(selection.calc_type)
        return [(e, _own_label("ensemble", e)) for e in ENSEMBLES] if kind is not None and kind.time_evolution else []
    backends = _contributing(selection, ctx) if backends is None else backends
    if axis == "calc_type":
        from mace.core.calc_types import ROLES, kinds
        listed: Set[str] = set()
        for b in backends:
            listed.update(b.capabilities.calc_kinds)
        return [(k.name, k.title or k.name) for r in ROLES for k in kinds(role=r) if k.name in listed]
    out: List[Tuple[Any, str]] = []           # method
    seen: Set[str] = set()
    for b in backends:
        for n, cls in _method_candidates(b.capabilities):
            if n not in seen:
                seen.add(n)
                out.append((n, n))              # the name alone (UX-1 §1.9; issue 7)
    return out


def _own_label(axis: str, value: Any) -> str:
    """The label of a set value that is not a candidate (a typo, a code-less name)."""
    if axis == "dimensionality":
        return _dim(value)
    if axis == "calc_type":
        kind = _kind(value)
        return value if kind is None else (kind.title or value)
    if axis == "code":
        try:
            return _registry.entry(value).label
        except _registry.UnknownCode:
            return value
    if axis == "ensemble":                   # as every surface shows it: "NVT (canonical)" (UX-1 §1.9)
        from mace.core.dynamics import ENSEMBLE_LABELS
        return ENSEMBLE_LABELS.get(value, str(value))
    return str(value)


def _axis_choices(selection: PartialSelection, axis: str, ctx: Optional[OfferContext] = None, *,
                  backends: Optional[List[Any]] = None) -> List[Choice]:
    """The ``Choice``s of one axis for ``selection`` (``options()`` per axis): each candidate, then
    the selection's own value when it is not a candidate, judged on ``_trace(selection.with_(axis, v))``
    by the checks whose ``axes`` contain ``axis``."""
    ctx = ctx if ctx is not None else OfferContext()
    cands = _candidates(selection, axis, ctx, backends)
    own = getattr(selection, axis)
    if own is not None and all(v != own for v, _ in cands):
        cands.append((own, _own_label(axis, own)))
    out = []
    for value, label in cands:
        refusal, note, version = None, None, None
        for check, r, n in _trace(selection.with_(axis, value), ctx):
            if axis not in check.axes:
                continue
            if r is not None:
                refusal = r
                break
            if note is None and n is not None and n[0]:
                note = n[1]
            elif version is None and n is not None and check.id.startswith("version.") and check.id != "version.floor":
                version = n[1]                  # the installed version's note, after an experimental one
        if refusal is not None:
            from mace.codes.labels import SHORT_REASONS  # lazy: presentation tables (UX-1 §1.8)
            out.append(Choice(value, label, False, reason=refusal.reason, later=refusal.category == "not_yet",
                              short=SHORT_REASONS.get((selection.code or "", axis, value), "")))
        elif note is not None:
            out.append(Choice(value, label, True, status="experimental", note=note))
        elif version is not None:
            out.append(Choice(value, label, True, note=version))
        else:
            out.append(Choice(value, label, True))
    return out
