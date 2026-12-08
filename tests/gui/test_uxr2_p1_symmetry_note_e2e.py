"""U-194 (G3-13): a slab's or a chain's structure says in one sentence why it has no space group, without naming a
program: "Space groups apply to 3D cells. A slab has a layer group, a chain a rod group, a molecule a point
group." Both places that write
the note (gui/structures.symmetry for a file, server._built_symmetry for a built structure) say it; the Inspector
shows it for the example graphene slab's output (MACE_GUI_BROWSER's browser)."""
import numpy as np
import pytest

import guiharness as H
import p4util as U

NOTE = "Space groups apply to 3D cells. A slab has a layer group, a chain a rod group, a molecule a point group."


@pytest.mark.parametrize("pbc", [(True, True, False), (False, False, True), (False, False, False)])
def test_the_payload_note(pbc):
    pytest.importorskip("spglib")
    from mace.gui import server, structures
    cell = np.diag([2.46, 2.46, 20.0])
    frac = np.array([[0.0, 0.0, 0.5], [1 / 3, 2 / 3, 0.5]])
    s = structures.symmetry(cell, frac, [6, 6], pbc=pbc)
    assert s["available"] is False and s["note"] == NOTE, s.get("note")
    b = server._built_symmetry({"numbers": [6, 6], "pbc": list(pbc)}, None)
    assert b["note"] == NOTE, b


@pytest.mark.gui
def test_the_inspector_says_it(tmp_path):
    pytest.importorskip("selenium.webdriver")
    a = U.start_app(tmp_path)
    drv = a[0]
    try:
        U.open_doc(drv, "outputs/graphene_slab_sp.out")
        t = H.wait(drv, "const t = document.querySelector('#inspector').innerText; return /Space groups apply|spglib space groups/.test(t) ? t : null", 30)
        at = max(0, min(i for i in (t.find("Space groups apply"), t.find("spglib space"), len(t)) if i >= 0) - 40)
        assert NOTE in t and "spglib space groups" not in t and "CRYSTAL reports" not in t, t[at:at + 300]
        U.no_errors(drv)
    finally:
        U.stop_app(a)
