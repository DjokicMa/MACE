"""Adapter for tests/data/listed_changes/FIX-P456g-gui-setup-rejoin.json (FIX-P456g3, question 20).

`setup_atoms(text, dimensionality)`: the atoms GUI Setup's CRYSTAL route stages for a MOLECULE or POLYMER deck of the
CIF ``text`` with nothing set (``mace.gui.server._setup_low_dim``'s two calls: ``_setup_rejoin`` and
``structures.standardize_for_dim`` at the Settings default gap), each ``[Z, x, y, z]`` in Å (4 decimals); the deck
NewCifToD12 writes from them has these positions.
"""
import tempfile
from pathlib import Path


def setup_atoms(text, dimensionality):
    import pytest
    pytest.importorskip("ase")  # GUI Setup reads the CIF with ase
    import numpy as np
    from ase.io import read
    from mace.gui import server, structures
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "s.cif"
        path.write_text(text, encoding="utf-8")
        a = read(str(path))
    unwrap, _ = server._setup_rejoin({"patches": {}, "defaults": {}}, a.numbers)
    r = structures.standardize_for_dim(a.numbers, a.positions, np.asarray(a.cell), list(a.pbc), dimensionality,
                                       structures.DIM_GAP, unwrap=unwrap)
    return [[int(z)] + [round(float(v), 4) + 0.0 for v in p] for z, p in zip(a.numbers, np.asarray(r["cart"]))]
