"""The equation-of-state options (SPEC §4): the SCF fields only. ``eos.volume_range`` is a tuple,
so it stays in the table."""

from typing import Tuple

from mace.calculations.sp import follow_up_scf_fields
from mace.core.options import OptionSpec

CALC_KIND = "EOS"

_SPECS: Tuple[OptionSpec, ...] = follow_up_scf_fields()


def option_specs() -> Tuple[OptionSpec, ...]:
    return _SPECS
