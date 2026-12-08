"""The generic Brillouin-zone geometry of ``mace.codes.crystal.d3.d3_bz``, re-exported without a copy.

``reciprocal``, ``brillouin_zone``, ``cartesian`` and ``inside`` work on any cell, so they serve every
code; they are the very objects of ``mace.codes.crystal.d3.d3_bz`` that ``mace plotting --bz`` and the
GUI use (one module, never a second copy). The CRYSTAL-output readers of ``d3_bz``
(``structure_of``, ``printed_cell``, ``seekpath_points``, ``bz_view``, ``output_for``) and its plot
helpers (``plot_bz``, ``kp_label_tex``) stay CRYSTAL's and are not re-exported.

The names load on first use (PEP 562): importing this module loads no numpy, no ``d3_bz`` and adds
no ``sys.path`` entry.
"""
import sys
from pathlib import Path

__all__ = ["reciprocal", "brillouin_zone", "cartesian", "inside"]


def _d3_bz():
    from mace.codes.crystal.d3 import d3_bz
    return d3_bz


def __getattr__(name):
    if name in __all__:
        return getattr(_d3_bz(), name)
    raise AttributeError("module %r has no attribute %r" % (__name__, name))


def __dir__():
    return sorted(set(globals()) | set(__all__))
