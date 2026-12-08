"""Molecular-dynamics intent, code-neutral (CORE contract §5; SPEC §5.4; decisions 8, 26, 35).

``MDIntent`` is what an MD run asks for, in MACE's internal units (K, fs, GPa, 1/fs). Each code maps
it to its own input and refuses what it cannot honor (M3): the ensemble only through the ``CHECKS``
``ensemble`` row of ``mace/codes``, every other setting through ``md_gaps`` here, so ``offer()``,
``validate`` and the writer give one string per case.

``CALCSPEC_MD_FIELDS`` maps the MD fields of ``mace.calculators.base.CalcSpec`` onto ``MDIntent``
(M4, M5); ``mace/core/calculation.py`` uses it. The defaults below equal ``CalcSpec``'s; they are not
the user-facing defaults, which come from each code's option defaults (M4).

Stdlib and ``mace.core`` only.
"""
import dataclasses
import math
import operator
from types import MappingProxyType
from typing import Any, Callable, Dict, FrozenSet, Mapping, Optional, Tuple

from mace.core.identity import freeze
from mace.core.refusal import NO_SETTING, Refusal
from mace.core.units import bar_to_gpa

__all__ = ["ENSEMBLES", "PRESSURE_ENSEMBLES", "CELL_DOFS", "BIAS_KINDS", "Reservoir", "BiasSpec", "MDIntent",
           "CALCSPEC_MD_FIELDS", "md_gaps"]

ENSEMBLES = ("nve", "nvt", "npt", "nph", "muvt", "osmotic")   # vocabulary only: each code's ensembles table
                                                              #  says what it runs (CODES §3)
PRESSURE_ENSEMBLES = ("npt", "nph", "osmotic")
RESERVOIR_ENSEMBLES = ("muvt", "osmotic")
CELL_DOFS = ("iso", "aniso", "tri", "xy")
BIAS_KINDS = ("metadynamics", "umbrella")


def _is_int(x: Any) -> bool:
    return type(x) is int


def _is_finite_float(x: Any) -> bool:
    return type(x) is float and math.isfinite(x)


def _opt_str(value: Any, name: str, rule: str) -> None:
    if value is not None and (not isinstance(value, str) or not value):
        raise ValueError("%s: %s must be None or a non-empty str" % (rule, name))


@dataclasses.dataclass(frozen=True)
class Reservoir:
    """A particle reservoir for grand-canonical (``muvt``) or osmotic runs. Hashable."""
    species: str                               # element or molecule template id ("CO2")
    mu_ev: Optional[float] = None              # exactly one of mu_ev / pressure_gpa
    pressure_gpa: Optional[float] = None
    fugacity_coeff: float = 1.0

    def __post_init__(self):
        if not isinstance(self.species, str) or not self.species:
            raise ValueError("M2: Reservoir.species must be a non-empty str")
        for name in ("mu_ev", "pressure_gpa"):
            v = getattr(self, name)
            if v is not None and not _is_finite_float(v):
                raise ValueError("M2: Reservoir.%s must be None or a finite float" % name)
        if (self.mu_ev is None) == (self.pressure_gpa is None):
            raise ValueError("M2: a Reservoir has exactly one of mu_ev and pressure_gpa")
        if not _is_finite_float(self.fugacity_coeff) or self.fugacity_coeff <= 0:
            raise ValueError("M2: Reservoir.fugacity_coeff must be a float > 0")

    def to_dict(self) -> Dict[str, Any]:
        return {"species": self.species, "mu_ev": self.mu_ev, "pressure_gpa": self.pressure_gpa,
                "fugacity_coeff": self.fugacity_coeff}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "Reservoir":
        return cls(species=d["species"], mu_ev=_opt_float(d.get("mu_ev")),
                   pressure_gpa=_opt_float(d.get("pressure_gpa")),
                   fugacity_coeff=float(d.get("fugacity_coeff", 1.0)))


@dataclasses.dataclass(frozen=True)
class BiasSpec:
    """Enhanced sampling (inert in 1.1.7). ``params`` is frozen, so a ``BiasSpec`` is unhashable (C3)."""
    kind: str                                  # "metadynamics" | "umbrella"
    collective_variables: Tuple[str, ...]
    params: Mapping[str, Any] = dataclasses.field(default_factory=dict)

    def __post_init__(self):
        if self.kind not in BIAS_KINDS:
            raise ValueError("M2: BiasSpec.kind %r is not one of %s" % (self.kind, ", ".join(BIAS_KINDS)))
        cvs = self.collective_variables
        if type(cvs) is not tuple or not cvs or not all(isinstance(c, str) and c for c in cvs):
            raise ValueError("M2: BiasSpec.collective_variables must be a non-empty tuple of names")
        if not isinstance(self.params, Mapping):
            raise ValueError("M2: BiasSpec.params must be a mapping")
        object.__setattr__(self, "params", freeze(self.params))

    def to_dict(self) -> Dict[str, Any]:
        return {"kind": self.kind, "collective_variables": list(self.collective_variables),
                "params": _thaw(self.params)}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "BiasSpec":
        return cls(kind=d["kind"], collective_variables=tuple(d["collective_variables"]),
                   params=dict(d.get("params") or {}))


def _thaw(value: Any) -> Any:
    """Frozen value -> plain JSON value (mappings -> dict, tuples -> lists), C3a."""
    if isinstance(value, Mapping):
        return {k: _thaw(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_thaw(v) for v in value]
    return value


def _opt_float(value: Any) -> Optional[float]:
    return None if value is None else float(value)


def _opt_int(value: Any) -> Optional[int]:
    return None if value is None else operator.index(value)


@dataclasses.dataclass(frozen=True)
class MDIntent:
    """The MD settings of a time-evolving calculation (internal units: K, fs, GPa, 1/fs).

    Hashable unless ``enhanced_sampling`` is set (its ``params`` mapping is frozen, C3).
    """
    ensemble: str = "nvt"
    thermostat: Optional[str] = None           # None = the code's default (LAMMPS: Langevin, decision 35)
    barostat: Optional[str] = None
    temperature_k: float = 298.15
    pressure_gpa: Optional[float] = None
    stress_gpa: Optional[Tuple[float, ...]] = None   # 6 Voigt components when set
    timestep_fs: float = 1.0
    steps: int = 1000
    stride: int = 10                           # steps between stored frames
    seed: Optional[int] = None
    friction_per_fs: Optional[float] = None    # Langevin friction; None = the code's default
    cell_dofs: Optional[str] = None            # "iso" | "aniso" | "tri" | "xy"
    reservoirs: Tuple[Reservoir, ...] = ()
    exchange_every: Optional[int] = None
    host_group: Optional[str] = None
    enhanced_sampling: Optional[BiasSpec] = None

    def __post_init__(self):
        # M1: vocabulary, ranges and builtin scalar types (C3b)
        if self.ensemble not in ENSEMBLES:
            raise ValueError("ensemble must be one of %s (lower case)" % ", ".join(ENSEMBLES))
        for name in ("temperature_k", "timestep_fs"):
            v = getattr(self, name)
            if not _is_finite_float(v) or v <= 0:
                raise ValueError("M1: %s must be a finite float > 0, got %r" % (name, v))
        if not _is_int(self.steps) or self.steps < 0:
            raise ValueError("M1: steps must be an int >= 0, got %r" % (self.steps,))
        if not _is_int(self.stride) or self.stride < 1:
            raise ValueError("M1: stride must be an int >= 1, got %r" % (self.stride,))
        if self.seed is not None and (not _is_int(self.seed) or self.seed < 0):
            raise ValueError("M1: seed must be None or an int >= 0, got %r" % (self.seed,))
        if self.friction_per_fs is not None and (not _is_finite_float(self.friction_per_fs)
                                                 or self.friction_per_fs <= 0):
            raise ValueError("M1: friction_per_fs must be None or a finite float > 0, got %r"
                             % (self.friction_per_fs,))
        _opt_str(self.thermostat, "thermostat", "M1")
        _opt_str(self.host_group, "host_group", "M1")
        # M2: what each ensemble needs and allows
        _opt_str(self.barostat, "barostat", "M2")
        if self.pressure_gpa is not None and not _is_finite_float(self.pressure_gpa):
            raise ValueError("M2: pressure_gpa must be None or a finite float")
        if self.stress_gpa is not None and (type(self.stress_gpa) is not tuple or len(self.stress_gpa) != 6
                                            or not all(_is_finite_float(x) for x in self.stress_gpa)):
            raise ValueError("M2: stress_gpa must be None or a tuple of 6 finite floats (Voigt order)")
        has_pressure = self.pressure_gpa is not None or self.stress_gpa is not None
        if self.ensemble in PRESSURE_ENSEMBLES and not has_pressure:
            raise ValueError("M2: ensemble %r needs pressure_gpa or stress_gpa" % self.ensemble)
        if self.ensemble not in PRESSURE_ENSEMBLES and has_pressure:
            raise ValueError("M2: ensemble %r takes no pressure_gpa or stress_gpa" % self.ensemble)
        if self.cell_dofs is not None and self.cell_dofs not in CELL_DOFS:
            raise ValueError("M2: cell_dofs %r is not one of %s" % (self.cell_dofs, ", ".join(CELL_DOFS)))
        if not has_pressure and (self.barostat is not None or self.cell_dofs is not None):
            raise ValueError("M2: barostat and cell_dofs need a pressure")
        if type(self.reservoirs) is not tuple or not all(isinstance(r, Reservoir) for r in self.reservoirs):
            raise ValueError("M2: reservoirs must be a tuple of Reservoir")
        if bool(self.reservoirs) != (self.ensemble in RESERVOIR_ENSEMBLES):
            raise ValueError("M2: reservoirs are set exactly for %s" % " and ".join(RESERVOIR_ENSEMBLES))
        if self.exchange_every is not None:
            if not self.reservoirs:
                raise ValueError("M2: exchange_every needs reservoirs")
            if not _is_int(self.exchange_every) or self.exchange_every < 1:
                raise ValueError("M2: exchange_every must be an int >= 1")
        if self.enhanced_sampling is not None and not isinstance(self.enhanced_sampling, BiasSpec):
            raise ValueError("M2: enhanced_sampling must be None or a BiasSpec")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ensemble": self.ensemble, "thermostat": self.thermostat, "barostat": self.barostat,
            "temperature_k": self.temperature_k, "pressure_gpa": self.pressure_gpa,
            "stress_gpa": None if self.stress_gpa is None else list(self.stress_gpa),
            "timestep_fs": self.timestep_fs, "steps": self.steps, "stride": self.stride, "seed": self.seed,
            "friction_per_fs": self.friction_per_fs, "cell_dofs": self.cell_dofs,
            "reservoirs": [r.to_dict() for r in self.reservoirs], "exchange_every": self.exchange_every,
            "host_group": self.host_group,
            "enhanced_sampling": None if self.enhanced_sampling is None else self.enhanced_sampling.to_dict(),
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "MDIntent":
        stress = d.get("stress_gpa")
        bias = d.get("enhanced_sampling")
        return cls(
            ensemble=d.get("ensemble", "nvt"), thermostat=d.get("thermostat"), barostat=d.get("barostat"),
            temperature_k=float(d.get("temperature_k", 298.15)), pressure_gpa=_opt_float(d.get("pressure_gpa")),
            stress_gpa=None if stress is None else tuple(float(x) for x in stress),
            timestep_fs=float(d.get("timestep_fs", 1.0)), steps=operator.index(d.get("steps", 1000)),
            stride=operator.index(d.get("stride", 10)), seed=_opt_int(d.get("seed")),
            friction_per_fs=_opt_float(d.get("friction_per_fs")), cell_dofs=d.get("cell_dofs"),
            reservoirs=tuple(Reservoir.from_dict(r) for r in d.get("reservoirs") or ()),
            exchange_every=_opt_int(d.get("exchange_every")), host_group=d.get("host_group"),
            enhanced_sampling=None if bias is None else BiasSpec.from_dict(bias),
        )


def _same(x: Any) -> Any:
    return x


# CalcSpec MD field -> (MDIntent field, conversion); test_core_types keeps this equal to CalcSpec's fields.
# "pressure" maps only for PRESSURE_ENSEMBLES; for the others it is not an MDIntent value (CalcSpec carries
# 1.01325 bar for every ensemble).
CALCSPEC_MD_FIELDS: Mapping[str, Tuple[str, Callable[[Any], Any]]] = MappingProxyType({
    "ensemble": ("ensemble", _same), "temperature": ("temperature_k", _same),
    "timestep": ("timestep_fs", _same), "md_steps": ("steps", _same),
    "friction": ("friction_per_fs", _same), "pressure": ("pressure_gpa", bar_to_gpa),
    "interval": ("stride", _same), "seed": ("seed", _same)})


def _listing(names) -> str:
    names = sorted(str(n) for n in names)
    return ", ".join(names) if names else "none"


def _table_gap(value: str, what: str, axis: str, table: Mapping[str, Tuple[str, str]], *,
               code: str, label: str) -> Optional[Refusal]:
    entry = table.get(value)
    if entry is not None and entry[0] != "unsupported":
        return None                            # supported or experimental: offered (R-4)
    if entry is not None and entry[1]:
        reason = entry[1]                      # the table's own reason for an unsupported entry
    else:
        has = [k for k, (status, _) in table.items() if status != "unsupported"]
        reason = NO_SETTING.format(code=label, value=value, what=what, listing=_listing(has))
    return Refusal(reason, axis=axis, value=value, code=code, category="setting")


def md_gaps(intent: MDIntent, *, code: str, label: str,
            thermostats: Mapping[str, Tuple[str, str]], barostats: Optional[Mapping[str, Tuple[str, str]]] = None,
            cell_dofs: FrozenSet[str] = frozenset(), reservoirs: bool = False) -> Tuple[Refusal, ...]:
    """One ``Refusal`` (category ``"setting"``) per MD setting the code cannot honor; ``()`` = all honored.

    ``code`` is the registry name (``Refusal.code``), ``label`` the name shown to users (in the
    reason). ``thermostats``/``barostats`` are the code's ``CodeCapabilities`` AxisTables
    (``value -> (status, reason)``): an ``unsupported`` entry gives its own reason, an absent one the
    ``NO_SETTING`` sentence. The ensemble is never checked here (M3).
    """
    barostats = {} if barostats is None else barostats
    gaps = []
    if intent.thermostat is not None:
        gaps.append(_table_gap(intent.thermostat, "thermostat", "thermostat", thermostats, code=code, label=label))
    if intent.barostat is not None:
        gaps.append(_table_gap(intent.barostat, "barostat", "barostat", barostats, code=code, label=label))
    if intent.cell_dofs is not None and intent.cell_dofs not in cell_dofs:
        gaps.append(Refusal(NO_SETTING.format(code=label, value=intent.cell_dofs, what="cell coupling",
                                              listing=_listing(cell_dofs)),
                            axis="cell_dofs", value=intent.cell_dofs, code=code, category="setting"))
    if not reservoirs:
        for r in intent.reservoirs:
            gaps.append(Refusal(NO_SETTING.format(code=label, value=r.species, what="reservoir", listing="none"),
                                axis="reservoirs", value=r.species, code=code, category="setting"))
    return tuple(g for g in gaps if g is not None)


#: what every surface shows for an ensemble (UX-1 §1.9, D2), in ``ENSEMBLES``' order: lists, questions and reasons
ENSEMBLE_LABELS = {"nve": "NVE (microcanonical)", "nvt": "NVT (canonical)", "npt": "NPT (isothermal-isobaric)",
                   "nph": "NPH (isoenthalpic-isobaric)", "muvt": "μVT (grand canonical)", "osmotic": "NμPT (osmotic)"}
#: the ensembles no code runs before a later MACE version (GCMC and its hybrids)
ENSEMBLE_LATER = frozenset({"muvt", "osmotic"})
