"""Moved: this module is ``mace.codes.crystal.recovery.crystal_errors`` since MACE 1.1.7.

The old path keeps working until after MACE 1.2.0: importing it gives the moved module itself, so
every name (private ones included) and every patch acts on that one module.
"""
import sys as _sys

try:
    from mace.codes.crystal.recovery import crystal_errors as _moved
except ImportError:
    if "mace.codes.crystal.recovery" in _sys.modules:   # this repo's package resolved, the moved module itself failed: a real error
        raise
    _moved = None                              # no mace, a half-imported one, or another package named mace (mace-torch)
if _moved is None:
    # loaded where the mace package cannot be imported (mace/codes/crystal/classify.py run as a script
    # falls back to `from utils import crystal_errors`): the moved file is standard library only, so it
    # is loaded by path under this module's own name
    import importlib.util as _ilu
    from pathlib import Path as _Path
    _spec = _ilu.spec_from_file_location(
        __name__, _Path(__file__).resolve().parents[1] / "codes" / "crystal" / "recovery" / "crystal_errors.py")
    _m = _ilu.module_from_spec(_spec)
    _spec.loader.exec_module(_m)
    globals().update({k: v for k, v in vars(_m).items() if not (k.startswith("__") and k.endswith("__"))})
else:
    if getattr(_sys.modules.get(__name__), "__dict__", None) is globals():
        _sys.modules[__name__] = _moved
    globals().update({k: v for k, v in vars(_moved).items() if not (k.startswith("__") and k.endswith("__"))})
