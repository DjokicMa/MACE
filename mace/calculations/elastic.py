"""Elastic-constant options (SPEC §4): the SCF fields and the strain fields."""

from typing import Tuple

from mace.calculations.deviations import generic_spec
from mace.calculations.sp import follow_up_scf_fields
from mace.core.options import OptionSpec

CALC_KIND = "ELASTIC"

_SPECS: Tuple[OptionSpec, ...] = follow_up_scf_fields() + (
    generic_spec("elastic.numderiv", "int"),
    generic_spec("elastic.strain_step", "float"),
)


def option_specs() -> Tuple[OptionSpec, ...]:
    return _SPECS
