"""Molecular-dynamics options (SPEC §4)."""

import dataclasses
from typing import Tuple

from mace.calculations.deviations import SETTINGS, generic_spec
from mace.core.options import OptionSpec

CALC_KIND = "MD"
#: what the two MSER options apply to (their help; the settings' own meaning stays the deviations table's)
MSER_SCOPE = ", for the stored thermo averages only; a frame chosen for a follow-up uses MSER-5"

_SPECS: Tuple[OptionSpec, ...] = (
    generic_spec("md.temperature", "float", units="K"),
    generic_spec("md.timestep", "float", units="fs"),
    generic_spec("md.steps", "int"),
    # LAMMPS's lists (lammps/capabilities.py: the thermostats table, VELOCITY_DISTRIBUTIONS; a test pins them), the
    # default first, the stored values unchanged (UX-3 §1, decision 1: a dynamic_choice once a second code differs)
    dataclasses.replace(generic_spec("md.thermostat", "choice", choices=("langevin", "nose-hoover")),
                        choice_labels=("Langevin (stochastic)", "Nosé-Hoover")),
    generic_spec("md.friction", "float"),
    generic_spec("md.seed", "seed"),
    dataclasses.replace(generic_spec("md.velocity_init", "choice", choices=("maxwell-boltzmann", "uniform")),
                        choice_labels=("Maxwell-Boltzmann (gaussian)", "Uniform")),
    generic_spec("md.frame_stride", "int"),
    # the MSER cut is the stored thermo averages' (LAMMPS contract, PLX-7): a frame picked for a follow-up uses MSER-5
    *(dataclasses.replace(generic_spec(key, "int"), help=SETTINGS[key].meaning + MSER_SCOPE)
      for key in ("md.analysis.mser_batch", "md.analysis.mser_min_batches")),
)


def option_specs() -> Tuple[OptionSpec, ...]:
    return _SPECS
