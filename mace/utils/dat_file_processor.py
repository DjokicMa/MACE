"""Moved: this module is ``mace.codes.crystal.properties.dat_file_processor`` since MACE 1.1.7.

The old path keeps working until after MACE 1.2.0: importing it gives the moved module itself, so
every name (private ones included) and every patch acts on that one module.
"""
import sys as _sys

if __name__ == "__main__":
    import runpy as _runpy
    from pathlib import Path as _Path
    _root = str(_Path(__file__).resolve().parents[2])   # the repository, so `mace` imports from this tree
    # only a real MACE tree goes first on sys.path: a flat copy run in a job folder has an arbitrary
    # ancestor here, and then `mace` comes from PYTHONPATH as before
    if (_Path(_root) / "mace" / "codes" / "crystal").is_dir() and _sys.path[:1] != [_root]:
        _sys.path.insert(0, _root)
    _runpy.run_module("mace.codes.crystal.properties.dat_file_processor", run_name="__main__")
else:
    from mace.codes.crystal.properties import dat_file_processor as _moved
    if getattr(_sys.modules.get(__name__), "__dict__", None) is globals():
        _sys.modules[__name__] = _moved          # `import <old path>` now returns the moved module
    globals().update({k: v for k, v in vars(_moved).items() if not (k.startswith("__") and k.endswith("__"))})
