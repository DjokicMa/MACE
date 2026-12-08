#!/usr/bin/env python3
"""Stand-in for mace.codes.crystal.d12.basis_file_check (moved by decision 46; this file keeps the old path until after MACE 1.2.0)."""
import importlib
import sys

sys.modules[__name__] = importlib.import_module("mace.codes.crystal.d12.basis_file_check")
