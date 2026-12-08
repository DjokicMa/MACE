"""Frequency options (SPEC §4): the SCF fields and the numerical-derivative fields."""

from typing import Tuple

from mace.calculations.deviations import generic_spec
from mace.calculations.sp import follow_up_scf_fields
from mace.core.options import OptionSpec

CALC_KIND = "FREQ"

_SPECS: Tuple[OptionSpec, ...] = follow_up_scf_fields() + (
    generic_spec("freq.numderiv", "int"),
    generic_spec("freq.step", "float", units="Å"),
    generic_spec("freq.intensities", "bool"),
)


def option_specs() -> Tuple[OptionSpec, ...]:
    return _SPECS
