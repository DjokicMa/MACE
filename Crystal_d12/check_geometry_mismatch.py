#!/usr/bin/env python3
"""Stand-in for mace.codes.crystal.d12.check_geometry_mismatch (moved by decision 46; this file keeps the old path until after MACE 1.2.0)."""
import _mace_path  # noqa: F401  (finds the MACE package first; see _mace_path.py)
import importlib
import runpy
import sys

if __name__ == "__main__":
    runpy.run_module("mace.codes.crystal.d12.check_geometry_mismatch", run_name="__main__", alter_sys=True)
else:
    sys.modules[__name__] = importlib.import_module("mace.codes.crystal.d12.check_geometry_mismatch")
