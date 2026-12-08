"""MACE's internal units and the conversions every code's reader uses (CORE §6).

Internal units: Å, eV, eV/Å, GPa, μB, fs (timestep), ps (trajectory time), K. ``mace/constants.py``
stays the single source of every CODATA value (re-exported here unchanged); this module adds only
exact unit definitions. A code's own units are converted in that code's module, with these
constants (U2). ``mace/properties/units.py`` (display conversions) is separate.
"""
from mace.constants import *  # noqa: F401,F403  HARTREE_TO_EV, BOHR_TO_ANGSTROM, the SI block, EV_TO_KJ_MOL
from mace.constants import EV_TO_KJ_MOL, HARTREE_TO_EV

RY_TO_EV = HARTREE_TO_EV / 2
KJ_MOL_TO_EV = 1.0 / EV_TO_KJ_MOL
BAR_TO_GPA = 1e-4                   # exact by definition (1 bar = 1e5 Pa), not a CODATA value
KBAR_TO_GPA = 0.1
NM_TO_ANGSTROM = 10.0
PS_TO_FS = 1000.0


def bar_to_gpa(x: float) -> float:
    """Bar to GPa. Divides by the exact 1e4, so 1.01325 bar gives 1.01325e-4 GPa exactly
    (``x * 1e-4`` is not correctly rounded)."""
    return float(x) / 1e4


INTERNAL_UNITS = {"length": "Å", "energy": "eV", "force": "eV/Å", "pressure": "GPa",
                  "magnetic_moment": "μB", "timestep": "fs", "time": "ps", "temperature": "K"}

# The unit of a series key (a trajectory column, a stored property) from its suffix.
SERIES_UNITS = {"_ev": "eV", "_ev_per_a": "eV/Å", "_k": "K", "_gpa": "GPa", "_a3": "Å³",
                "_ps": "ps", "_fs": "fs", "_g_cm3": "g/cm³", "_mub": "μB", "_count": "1"}


def series_unit(key: str) -> str:
    """The unit of a series key: the longest suffix of SERIES_UNITS it ends with.

    Raises ValueError when no suffix matches (a key without a unit suffix is a naming error)."""
    best = None
    for suffix in SERIES_UNITS:
        if key.endswith(suffix) and (best is None or len(suffix) > len(best)):
            best = suffix
    if best is None:
        raise ValueError(f"no unit suffix in series key {key!r} (known: {', '.join(sorted(SERIES_UNITS))})")
    return SERIES_UNITS[best]
