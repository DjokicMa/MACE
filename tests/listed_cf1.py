"""Calls of the CF-1 listed-change pin (tests/data/listed_changes/CF-1.json): the reduced formula and Z that a
cell formula (the case's text, as materials.db stores it, e.g. "C6H8O6") shows in the Materials list and in the
structure viewer; both read one rule, mace.utils.formula.display_reduced."""
import os
import tempfile
from pathlib import Path


def materials_list(text: str) -> list:
    """[reduced formula, Z] of a Materials list row (mace.gui.db._add_reduced, every reader of the list)."""
    from mace.gui import db as gui_db
    row = {"formula": text}
    gui_db._add_reduced(row)
    return [row.get("reduced_formula"), row.get("z")]


def viewer(text: str) -> list:
    """[reduced formula, Z] of the viewer's payload for a structure file holding the formula's atoms (an XYZ file
    read by mace.gui.structures.read_structure, as the viewer opens one)."""
    import pytest
    pytest.importorskip("ase")  # the viewer reads the file with ase
    from ase import Atoms
    from ase.io import write
    from mace.gui import structures as S
    from mace.utils.formula import parse_formula
    symbols = [e for e, n in parse_formula(text).items() for _ in range(n)]
    atoms = Atoms(symbols, positions=[(2.0 * i, 0.0, 0.0) for i in range(len(symbols))])
    with tempfile.TemporaryDirectory(dir=os.environ.get("MACE_TEST_TMP")) as d:
        path = Path(d) / "s.xyz"
        write(str(path), atoms)
        got = S.read_structure(path)
    return [got["reduced_formula"], got["z"]]
