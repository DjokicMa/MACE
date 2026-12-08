"""Monte Carlo options (SPEC §4). MC has no production calc kind (CORE CK3) and no setting ids,
so the defaults are ``None``."""

from typing import Tuple

from mace.core.options import OptionSpec

CALC_KIND = "MC"

_SPECS: Tuple[OptionSpec, ...] = (
    OptionSpec(key="mc.ensemble", type="str", scope="generic", help="Monte Carlo ensemble"),
    OptionSpec(key="mc.temperature", type="float", units="K", scope="generic", help="temperature"),
    OptionSpec(key="mc.pressure", type="float", units="GPa", scope="generic", help="pressure"),
    OptionSpec(key="mc.steps", type="int", scope="generic", help="number of Monte Carlo steps"),
    OptionSpec(key="mc.reservoirs", type="element_map", units="eV", scope="generic",
               help="chemical potential per species"),
)


def option_specs() -> Tuple[OptionSpec, ...]:
    return _SPECS
