"""The quasi-harmonic options (SPEC §4): the SCF fields only. There are no ``qha.*`` setting ids."""

from typing import Tuple

from mace.calculations.sp import follow_up_scf_fields
from mace.core.options import OptionSpec

CALC_KIND = "QHA"

_SPECS: Tuple[OptionSpec, ...] = follow_up_scf_fields()


def option_specs() -> Tuple[OptionSpec, ...]:
    return _SPECS
