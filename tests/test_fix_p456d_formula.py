"""One formula display rule for the Materials list and the structure viewer (FIX-P456d F456-85; round 140 Q6 = b,
"carbon compounds carbon-first now"; CRT-FIX-P456-bcde B1): the reduced formula in 1.1.6's order (ascending
electronegativity), except an organic formula (C and H, no alkali or alkaline-earth metal) in Hill order.

Independent source (V2): the 1.1.6 texts are hand values, the reduced formulas v1.1.6's viewer gave
(``v1.1.6:mace/gui/structures.py:174-181``, measured by the critic: LiF, SiO2, SiC, CaCO3, NaHCO3, LiFSI
"LiC2S2NO4F6", EC "H4C3O3"); Hill order for EC (C3H4O3) is the rule as Marcus gave it.
"""
import pytest

pytest.importorskip("ase")

#: (cell counts, the text shown): every non-organic formula at its 1.1.6 text, EC (organic) in Hill order
CASES = [
    ({"Li": 4, "F": 4}, "LiF"),
    ({"Si": 3, "O": 6}, "SiO2"),
    ({"Si": 4, "C": 4}, "SiC"),
    ({"Ca": 2, "C": 2, "O": 6}, "CaCO3"),
    ({"Na": 1, "H": 1, "C": 1, "O": 3}, "NaHCO3"),
    ({"Li": 1, "C": 2, "S": 2, "N": 1, "O": 4, "F": 6}, "LiC2S2NO4F6"),
    ({"C": 6, "H": 8, "O": 6}, "C3H4O3"),
]


def _cell(counts):
    from mace.utils.formula import format_formula
    return format_formula(counts, "mace")          # as materials.db stores a cell formula


def test_the_rule_keeps_1_1_6_except_organic():
    from mace.utils.formula import display_reduced
    got = [display_reduced(c)[0] for c, _ in CASES]
    assert got == [t for _, t in CASES]


def test_the_materials_list_uses_the_rule():
    from mace.gui import db as gui_db
    got = []
    for counts, _ in CASES:
        row = {"formula": _cell(counts)}
        gui_db._add_reduced(row)
        got.append(row["reduced_formula"])
    assert got == [t for _, t in CASES]


def test_the_viewer_uses_the_rule(tmp_path):
    from ase import Atoms
    from ase.io import write
    from mace.gui import structures as S
    got = []
    for k, (counts, _) in enumerate(CASES):
        symbols = [e for e, n in counts.items() for _ in range(n)]
        atoms = Atoms(symbols, positions=[(2.0 * i, 0.0, 0.0) for i in range(len(symbols))])
        path = tmp_path / f"s{k}.xyz"
        write(str(path), atoms)
        got.append(S.read_structure(path)["reduced_formula"])
    assert got == [t for _, t in CASES]
