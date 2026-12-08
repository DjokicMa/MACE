"""LAMMPS's manual defaults: one ``ManualDefault`` per setting LAMMPS resolves (LAMMPS.md LK2; PL-A).

Values and citations are the LAMMPS documentation at ``stable_2Aug2023_update2`` ("doc <page>", the page's
"Default" section or its required arguments); no thermostat and no box relaxation unless the fix is given are
``DEFAULTS_DEVIATIONS.md`` §6's LAMMPS mapping, cited by the fix's page (F456-152: no planning id in a printed text).
``NO_MANUAL_DEFAULT`` marks a required LAMMPS argument (CODES §9, REV-W4): the value then comes from MACE's row
(``mace.calculations.deviations``) or is derived by the writer.

``manual_default(setting, kind)`` is per kind (LAMMPS.md PLX-1; ``fake_md`` and QE do the same): ``md.*`` only for
MD; ``min.*``, ``opt.cell_relax`` and ``lammps.box_relax_pressure_tol`` (PL-B) only for OPT; ``ff.vdw_cutoff``
and ``ff.vdw_switch_width`` for SP, OPT and MD. Every other setting (the SCF, spin and k-mesh fields, ``opt.*``
but ``opt.cell_relax``, the tiers) raises ``KeyError``, so ``mace.codes.schema.specs_for`` drops those generic fields for LAMMPS (``_split_generic``).

The display tables of ``mace.codes.labels`` (UX-3 §1; display only, never in an options file, a plan, a sidecar or
the database): ``PROGRAM``, the name the default lines and help lines give the manual; ``DISPLAY_UNITS``, the
Langevin friction ``md.friction`` (γ in 1/fs, canonical) shown as the damping time 1/γ in fs (γ = 0.01 fs⁻¹ is
100 fs; the written ``damp`` is 1/γ in ps, ``write.py``), the frame stride ``md.frame_stride`` in steps, every
other value in LAMMPS metal units as stored;
``NOT_SET``, what the writer uses for a value left unset (the ``derived_*`` rules of ``schema.py``, ``write.py``).

Stdlib and ``mace.core`` only (CODES L6): a display unit is a ``DisplayUnit``-shaped named tuple, read by
``labels.display_units`` by its attributes.
"""
from types import MappingProxyType
from typing import Callable, NamedTuple, Tuple

from mace.core.options import NO_MANUAL_DEFAULT, ManualDefault

PROGRAM = "LAMMPS"


class DisplayUnit(NamedTuple):
    """``mace.codes.labels.DisplayUnit``'s fields (L6: this module imports no ``mace.codes`` module)."""
    units: str
    to_display: Callable[[float], float]
    from_display: Callable[[float], float]


def _damping_time(friction: float) -> float:
    """The damping time 1/γ in fs of a friction γ in 1/fs (γ = 0, no damping, shows as inf)."""
    return float("inf") if friction == 0 else 1.0 / friction


def _friction(damping_time: float) -> float:
    """The friction γ = 1/τ in 1/fs of a damping time τ typed in fs (a ValueError for 0, which has no γ)."""
    if damping_time == 0:
        raise ValueError("the damping time must not be 0 fs")
    return 1.0 / damping_time


def _count(n: float) -> object:
    """A count as typed: a whole number as an int, anything else as its text, so the int codec refuses it with its
    own words (``must be an integer, not '10.5'``)."""
    return int(n) if n == n and abs(n) != float("inf") and float(n).is_integer() else format(n, "g")


#: ``md.frame_stride`` carries the unit "steps" here (display only; the generic spec stays unit-less, decision 3)
DISPLAY_UNITS = MappingProxyType({"md.friction": DisplayUnit("fs", _damping_time, _friction),
                                  "md.frame_stride": DisplayUnit("steps", _count, _count)})

#: key -> the text after "Not set: " (each checked against the writer's rule for an unset value)
NOT_SET = MappingProxyType({
    "lammps.supercell": "the smallest the force field's bonded terms need",    # write.py: the L6 rule
    "lammps.supercell_stretch": "1.1",                                           # write.py BONDSTRETCH 1.1
    "lammps.box_margin": "vdW cutoff + 2 Å",                                     # schema.derived_box_margin
    "lammps.box_relax_pressure": "0 GPa",                                        # write.py: 0.0 when unset
    "lammps.maxeval": "10 × max steps",                                          # schema.derived_maxeval
    "lammps.min_dump_every": "about 50 frames",                                  # schema.derived_min_dump_every
    "md.seed": "a new seed, recorded in the run",                               # deviations md.seed random_recorded
})

#: key -> the help line's meaning where LAMMPS shows the value as something else than the setting's meaning (REV-b
#: 39): the friction γ is typed as its damping time (``DISPLAY_UNITS``), the minimizer's etol is a relative change
HELP = MappingProxyType({
    "md.friction": "thermostat damping time (Langevin: 1/γ of the friction γ; Nosé-Hoover: the relaxation time)",
    "min.energy_tol": "relative energy change between steps that stops the minimization (0 = off)",
})

#: method class -> the help line of the form's model row (``labels.axis_rows``; REV-b 39, UX-3 §1 Method)
MODEL_HELP = MappingProxyType({
    "forcefield": ("the classical force field LAMMPS runs: UFF4MOF (UFF with its parameters for metal-organic "
                   "frameworks) or UFF, both without atomic charges"),
})

_MD = MappingProxyType({
    "md.temperature": ManualDefault(NO_MANUAL_DEFAULT, "K", "velocity create T, fix langevin Tstart Tstop",
                                    "doc velocity, fix_langevin (required)"),
    "md.timestep": ManualDefault(0.001, "ps", "timestep", "doc timestep (Default: 0.001 ps for units metal)"),
    "md.steps": ManualDefault(NO_MANUAL_DEFAULT, None, "run N", "doc run (required)"),
    "md.thermostat": ManualDefault(NO_MANUAL_DEFAULT, None, "fix langevin / fix nvt",
                                   "doc fix_langevin, fix_nh (no thermostat unless a fix is given)"),
    "md.friction": ManualDefault(NO_MANUAL_DEFAULT, None, "fix langevin damp, fix nvt Tdamp",
                                 "doc fix_langevin, fix_nh (required)"),
    "md.seed": ManualDefault(NO_MANUAL_DEFAULT, None, "velocity seed, fix langevin seed",
                             "doc velocity, fix_langevin (a required positive integer)"),
    "md.velocity_init": ManualDefault("uniform", None, "velocity dist", "doc velocity (Default: dist = uniform)"),
    "md.frame_stride": ManualDefault(NO_MANUAL_DEFAULT, None, "thermo N, dump N", "doc dump (N required)"),
    "md.analysis.mser_batch": ManualDefault(NO_MANUAL_DEFAULT, None, "", "MACE analysis, not LAMMPS (MSER)"),
    "md.analysis.mser_min_batches": ManualDefault(NO_MANUAL_DEFAULT, None, "",
                                                  "MACE analysis, not LAMMPS (MSER)"),
})

_OPT = MappingProxyType({
    "min.force_tol": ManualDefault(NO_MANUAL_DEFAULT, "eV/Å", "minimize ftol", "doc minimize (required)"),
    "min.force_norm": ManualDefault("two", None, "min_modify norm", "doc min_modify (Default: norm = two)"),
    "min.max_steps": ManualDefault(NO_MANUAL_DEFAULT, None, "minimize maxiter", "doc minimize (required)"),
    "min.energy_tol": ManualDefault(NO_MANUAL_DEFAULT, None, "minimize etol", "doc minimize (required)"),
    "min.algorithm": ManualDefault("cg", None, "min_style", "doc min_style (Default: min_style cg)"),
    "opt.cell_relax": ManualDefault(False, None, "fix box/relax",
                                    "doc fix_box_relax (no box relaxation unless the fix is given)"),
    # PL-B: MACE's pressure check after a box relaxation (LC5); LAMMPS has no stress threshold of its own
    "lammps.box_relax_pressure_tol": ManualDefault(NO_MANUAL_DEFAULT, "GPa", "",
                                                   "doc minimize, fix_box_relax (no separate stress threshold)"),
})

_ALL = MappingProxyType({
    "ff.vdw_cutoff": ManualDefault(NO_MANUAL_DEFAULT, "Å", "pair_style lj/charmm/coul/charmm outer",
                                   "doc pair_charmm (Default: none; the cutoffs are required)"),
    "ff.vdw_switch_width": ManualDefault(NO_MANUAL_DEFAULT, "Å", "pair_style lj/charmm/coul/charmm outer - inner",
                                         "doc pair_charmm (Default: none; the cutoffs are required)"),
})

# the kinds LAMMPS resolves settings for (LAMMPS.md LK36); any other kind resolves nothing
KINDS = ("SP", "OPT", "MD")


def manual_default(setting: str, calc_kind: str) -> ManualDefault:
    """LAMMPS's manual default of ``setting`` for ``calc_kind`` (a base kind), or ``KeyError(setting)``."""
    if calc_kind in KINDS and setting in _ALL:
        return _ALL[setting]
    if calc_kind == "MD" and setting in _MD:
        return _MD[setting]
    if calc_kind == "OPT" and setting in _OPT:
        return _OPT[setting]
    raise KeyError(setting)


def settings(calc_kind: str) -> Tuple[str, ...]:
    """The setting ids LAMMPS resolves for ``calc_kind``, in table order."""
    if calc_kind not in KINDS:
        return ()
    own = _MD if calc_kind == "MD" else _OPT if calc_kind == "OPT" else {}
    return tuple(own) + tuple(_ALL)
