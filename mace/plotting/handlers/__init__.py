"""Plotter handlers for mace plotting.

Importing this package registers every handler into the registry (its module
runs ``register(...)`` at import time). Later phases add ``cube``, ``freq``,
and ``spectra`` modules here; each is imported below so a single
``import mace.plotting.handlers`` populates the full registry.
"""
from . import legacy  # noqa: F401  (import side-effect: registers band/DOS/structure)
from . import cube  # noqa: F401  (import side-effect: registers cube volumetric)
from . import freq  # noqa: F401  (import side-effect: registers FREQ vibrational modes)
from . import spectra  # noqa: F401  (import side-effect: registers IR / Raman spectra)
from . import orbitals  # noqa: F401  (import side-effect: registers ORBITALS / Molden orbitals)
from . import transport  # noqa: F401  (import side-effect: registers BOLTZTRA transport)
from . import thermo  # noqa: F401  (import side-effect: registers the MD thermo view)
from . import coop  # noqa: F401  (import side-effect: registers COOP/COHP bonding populations)
from . import maps  # noqa: F401  (import side-effect: registers the 2D maps of ECHG and POTM)

__all__ = ['legacy', 'cube', 'freq', 'spectra', 'orbitals', 'transport', 'thermo', 'coop', 'maps']
