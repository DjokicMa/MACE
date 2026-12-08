"""The calculation kinds MACE knows, independent of any code (CORE contract §7).

``KINDS`` is the one table of calculation kinds. Its first sixteen entries are the workflow
types in the order of ``mace/workflow/common/constants.py`` ``CALC_TYPES`` (CK1; the fourteenth, ``COOP``,
the fifteenth, ``XFAC``, and the sixteenth, ``SPOLBP``, are new in 1.1.7); the seventeenth is ``MD`` (CK2), the one production kind outside the electronic domain. A code offers a kind only when
its capabilities list it, so ``MD`` changes no menu of a code that does not list it.

``stage`` groups the kinds the way the code views need them:

- ``"scf"``: a self-consistent run of its own (OPT, SP, FREQ);
- ``"module"``: a response-property module run as its own deck (ELASTIC, EOS, QHA, CPHF);
- ``"properties"``: a post-processing run that reads a finished SCF (BAND, DOSS, TRANSPORT,
  CHARGE+POTENTIAL, ORBITALS, COOP, XFAC, SPOLBP);
- ``"external"``: computed by the workflow around other runs (TAU: strained single points
  and a fit);
- ``"dynamics"``: a time evolution (MD).

Input suffixes, menu numbers and words, commands and scratch folders are per code and live in the
code's own views; every core kind has ``input_suffix=None``.

A ``CalcKind`` is checked where it enters the table (``_check_kind``): the production entries at
import, test kinds in ``register_kind``. ``register_kind`` accepts only ``test=True`` kinds (tests
and the development fakes); ``_reset_test_kinds`` removes them again (for test teardown).
"""

import collections.abc
import dataclasses
import types
from typing import Dict, FrozenSet, Iterable, Mapping, Optional, Tuple

DOMAINS = ("electronic", "classical")
ROLES = ("calc", "model_task")
STAGES = ("scf", "module", "properties", "external", "dynamics")


@dataclasses.dataclass(frozen=True)
class CalcKind:
    """One calculation kind. Sequences are frozen on construction (lists become tuples, sets
    frozensets), so every kind is hashable; the field rules are checked by ``_check_kind``."""

    name: str
    stage: str
    depends_on: Tuple[str, ...] = ()
    produces: FrozenSet[str] = frozenset()
    optional: bool = False
    input_suffix: Optional[str] = None
    domain: str = "electronic"
    time_evolution: bool = False
    valid_method_classes: FrozenSet[str] = frozenset()
    role: str = "calc"
    title: str = ""

    def __post_init__(self):
        for name, kind in (("depends_on", tuple), ("produces", frozenset), ("valid_method_classes", frozenset)):
            value = getattr(self, name)
            if isinstance(value, (str, bytes)) or not isinstance(value, collections.abc.Iterable):
                raise ValueError(f"CK4: {name} must be a collection of names, not {value!r}")
            object.__setattr__(self, name, kind(value))

    def to_dict(self) -> Dict[str, object]:
        """Every field as JSON values (sets as sorted lists)."""
        return {
            "name": self.name, "stage": self.stage, "depends_on": list(self.depends_on),
            "produces": sorted(self.produces), "optional": self.optional,
            "input_suffix": self.input_suffix, "domain": self.domain,
            "time_evolution": self.time_evolution,
            "valid_method_classes": sorted(self.valid_method_classes), "role": self.role,
            "title": self.title,
        }


_KINDS: Dict[str, CalcKind] = {}
_TEST_NAMES = []
KINDS: Mapping[str, CalcKind] = types.MappingProxyType(_KINDS)


def _is_name(value) -> bool:
    return (isinstance(value, str) and bool(value) and value == value.upper() and value == value.strip()
            and not any(c.isspace() for c in value) and not value[-1].isdigit())


def _check_kind(kind: CalcKind, *, test: bool, known: Optional[Iterable[str]] = None) -> None:
    """Raise ``ValueError`` (message starting with the rule id) unless ``kind`` may enter the
    table after the kinds named in ``known`` (default: the current table).

    CK4: the name is upper case, without spaces and without a trailing digit (``base_kind``
    strips trailing digits), and new; ``depends_on`` names known kinds; ``stage``, ``domain`` and
    ``role`` are in ``STAGES``, ``DOMAINS``, ``ROLES``; ``input_suffix`` is ``None`` (suffixes are
    per code); the flags are ``bool`` and the title a ``str``; ``time_evolution=True`` requires
    ``domain="classical"`` unless ``test``. For production kinds (``test=False``) also CK3 (role
    ``"calc"`` only) and CK2 (``MD`` is the one kind outside the electronic domain).
    """
    known = set(_KINDS if known is None else known)
    if not isinstance(kind, CalcKind):
        raise ValueError(f"CK4: expected a CalcKind, got {type(kind).__name__}")
    if not _is_name(kind.name):
        raise ValueError(f"CK4: kind name {kind.name!r} must be upper case, without spaces "
                         "or a trailing digit")
    if kind.name in known:
        raise ValueError(f"CK4: kind {kind.name!r} is already in the table")
    if not all(isinstance(d, str) for d in kind.depends_on):
        raise ValueError(f"CK4: {kind.name}: depends_on must hold kind names")
    unknown = [d for d in kind.depends_on if d not in known]
    if unknown:
        raise ValueError(f"CK4: {kind.name}: depends_on names unknown kinds {', '.join(map(repr, unknown))}")
    if not all(isinstance(p, str) for p in kind.produces) or \
            not all(isinstance(m, str) for m in kind.valid_method_classes):
        raise ValueError(f"CK4: {kind.name}: produces and valid_method_classes hold strings")
    if not isinstance(kind.stage, str) or kind.stage not in STAGES:
        raise ValueError(f"CK4: {kind.name}: stage {kind.stage!r} is not one of {STAGES}")
    if kind.domain not in DOMAINS:
        raise ValueError(f"CK4: {kind.name}: domain {kind.domain!r} is not one of {DOMAINS}")
    if kind.role not in ROLES:
        raise ValueError(f"CK4: {kind.name}: role {kind.role!r} is not one of {ROLES}")
    if kind.input_suffix is not None:
        raise ValueError(f"CK4: {kind.name}: input_suffix must be None (input suffixes are per code)")
    if type(kind.optional) is not bool or type(kind.time_evolution) is not bool:
        raise ValueError(f"CK4: {kind.name}: optional and time_evolution must be bool")
    if not isinstance(kind.title, str):
        raise ValueError(f"CK4: {kind.name}: title must be a str")
    if kind.time_evolution and kind.domain != "classical" and not test:
        raise ValueError(f"CK4: {kind.name}: time_evolution=True requires domain='classical'")
    if not test:
        if kind.role != "calc":
            raise ValueError(f"CK3: {kind.name}: a production kind has role 'calc'")
        if kind.domain != "electronic" and kind.name != "MD":
            raise ValueError(f"CK2: {kind.name}: MD is the one production kind outside the electronic domain")


def _add(kind: CalcKind, *, test: bool) -> None:
    _check_kind(kind, test=test)
    _KINDS[kind.name] = kind
    if test:
        _TEST_NAMES.append(kind.name)


_ELECTRONIC = (
    # name, stage, depends_on, produces, optional, title
    ("OPT", "scf", (), ("optimized_geometry",), False, "Geometry Optimization"),
    ("SP", "scf", ("OPT",), ("wavefunction",), False, "Single Point Energy"),
    ("FREQ", "scf", ("OPT",), ("frequencies", "ir_intensities"), True, "Frequency Calculation"),
    ("BAND", "properties", ("SP", "OPT"), ("band_structure",), True, "Band Structure"),
    ("DOSS", "properties", ("SP", "OPT"), ("dos",), True, "Density of States"),
    ("TRANSPORT", "properties", ("SP", "OPT"), ("conductivity", "seebeck_coefficient"), True,
     "Transport Properties"),
    ("TAU", "external", ("SP",), ("relaxation_time",), True, "Relaxation Time (deformation potentials)"),
    ("CHARGE+POTENTIAL", "properties", ("SP", "OPT"), ("charge_density", "electrostatic_potential"), True,
     "Charge Density & Potential"),
    ("ELASTIC", "module", ("OPT", "SP"), ("elastic_constants",), True, "Elastic Constants (ELASTIC)"),
    ("EOS", "module", ("OPT", "SP"), ("equation_of_state",), True, "Equation of State (EOS)"),
    ("QHA", "module", ("OPT", "SP"), ("thermal_expansion",), True, "Quasi-Harmonic Approximation (QHA)"),
    ("CPHF", "module", ("OPT", "SP"), ("polarizability", "dielectric_tensor"), True,
     "Dielectric Response (CPHF)"),
    ("ORBITALS", "properties", ("SP", "OPT"), ("orbitals",), True, "Orbitals (Molden files)"),
    ("COOP", "properties", ("SP", "OPT"), ("bonding_populations",), True, "Bonding Populations (COOP/COHP)"),
    ("XFAC", "properties", ("SP", "OPT"), ("structure_factors",), True, "X-ray Structure Factors (XFAC)"),
    ("SPOLBP", "properties", ("SP", "OPT"), ("spontaneous_polarization",), True,
     "Spontaneous Polarization (Berry phase)"),
)

# Each entry depends only on entries before it, so the table is checked in order.
for _k in tuple(
    CalcKind(name=n, stage=s, depends_on=d, produces=frozenset(p), optional=o, title=t)
    for n, s, d, p, o, t in _ELECTRONIC
) + (
    CalcKind(name="MD", stage="dynamics", depends_on=(), produces=frozenset({"trajectory", "thermo_series"}),
             optional=False, domain="classical", time_evolution=True,
             valid_method_classes=frozenset({"forcefield", "mlip", "semiempirical"}), role="calc", title="Molecular Dynamics"),
):
    _add(_k, test=False)
del _k


def get_kind(name: str) -> CalcKind:
    """The kind called ``name``; ``KeyError`` naming the known kinds otherwise."""
    try:
        return _KINDS[name]
    except (KeyError, TypeError):
        raise KeyError(f"unknown calculation kind {name!r}; known kinds: {', '.join(_KINDS)}") from None


def kinds(*, role: str = "calc", domains: Optional[Iterable[str]] = None) -> Tuple[CalcKind, ...]:
    """The kinds with this ``role`` (and, when given, a domain in ``domains``), in table order."""
    if role not in ROLES:
        raise ValueError(f"unknown role {role!r}; known roles: {ROLES}")
    if domains is not None:
        domains = {domains} if isinstance(domains, str) else set(domains)
        bad = domains - set(DOMAINS)
        if bad:
            raise ValueError(f"unknown domains {sorted(bad)}; known domains: {DOMAINS}")
    return tuple(k for k in _KINDS.values() if k.role == role and (domains is None or k.domain in domains))


def base_kind(label: Optional[str]) -> Optional[str]:
    """The kind a step label names: ``"OPT2"`` -> ``"OPT"``, ``" sp10 "`` -> ``"SP"``; ``None``
    when the label, upper-cased and without trailing digits, is not a kind."""
    name = str(label or "").strip().upper().rstrip("0123456789")
    return name if name in _KINDS else None


def register_kind(kind: CalcKind, *, test: bool = False) -> None:
    """Add a test or development-fake kind (``test=True`` only; production kinds are the
    table's). Raises ``ValueError`` (``"CK4: ..."``) for any rule ``_check_kind`` refuses."""
    if not test:
        raise ValueError("CK4: register_kind is for tests and development fakes (test=True); "
                         "production kinds are only the table's")
    _add(kind, test=True)


def _reset_test_kinds() -> None:
    """Remove every kind added with ``register_kind(..., test=True)`` (test teardown)."""
    while _TEST_NAMES:
        _KINDS.pop(_TEST_NAMES.pop(), None)
