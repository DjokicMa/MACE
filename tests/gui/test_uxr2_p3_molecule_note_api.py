"""U4-V1-3 (wave 4's verifier, p1's row 3): the note beside a structure with no 3D cell names the molecule too: "Space
groups apply to 3D cells. A slab has a layer group, a chain a rod group, a molecule a point group." Both places that
write it (gui/structures.symmetry for a file, server._built_symmetry for a built structure)."""
import numpy as np
import pytest

NOTE = "Space groups apply to 3D cells. A slab has a layer group, a chain a rod group, a molecule a point group."


@pytest.mark.parametrize("pbc", [(False, False, False), (True, True, False)])
def test_the_note_names_the_molecule(pbc):
    pytest.importorskip("spglib")
    from mace.gui import server, structures
    s = structures.symmetry(np.diag([12.0, 12.0, 12.0]), np.array([[0.5, 0.5, 0.5], [0.5, 0.5, 0.59]]), [8, 8], pbc=pbc)
    assert s["note"] == NOTE, s.get("note")
    assert server._built_symmetry({"numbers": [8, 8], "pbc": list(pbc)}, None)["note"] == NOTE
