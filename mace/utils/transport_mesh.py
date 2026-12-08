"""Moved: this module is ``mace.codes.crystal.properties.transport_mesh`` since MACE 1.1.7.

The old path keeps working until after MACE 1.2.0: importing it gives the moved module itself, so
every name (private ones included) and every patch acts on that one module.
"""
import sys as _sys

from mace.codes.crystal.properties import transport_mesh as _moved
if getattr(_sys.modules.get(__name__), "__dict__", None) is globals():
    _sys.modules[__name__] = _moved          # `import <old path>` now returns the moved module
globals().update({k: v for k, v in vars(_moved).items() if not (k.startswith("__") and k.endswith("__"))})
