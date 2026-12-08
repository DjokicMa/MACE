"""r1's seen: Build > Fragments' This structure (the editor's set_atoms step) dropped a CIF's site labels. Now a kept
atom of the same element keeps its label, an added atom or one given another element has none. The real `mace gui`
on MgO.cif (site labels Mg1, O2)."""
import shutil

import pytest

import guiharness as H
import p4util as U

pytest.importorskip("ase")

MGO = ["Mg1"] * 4 + ["O2"] * 4


@pytest.fixture(scope="module")
def served(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("p3setatoms")
    root = tmp / "demo"
    (root / "structures").mkdir(parents=True)
    shutil.copy(H.EXAMPLES / "structures" / "MgO.cif", root / "structures" / "MgO.cif")
    proc, base, _ = H.start_server(root, tmp / "xdg", MACE_GUI_NO_WARMUP="1", MACE_GUI_TEST_HOOKS="1")
    yield base
    proc.terminate()
    proc.wait(timeout=15)


def test_this_structure_keeps_the_site_labels(served):
    st, _, s = U.req(served, "api/structure?path=structures/MgO.cif")
    st, _, o = U.post(served, "api/edit/open", {"path": "structures/MgO.cif", "expected": s["file"]})
    assert st == 200 and o.get("site_labels") == MGO, o.get("site_labels")
    import numpy as np
    cart = (np.asarray(s["frac"], float) @ np.asarray(s["cell"], float)).tolist() if "frac" in s else s["cart"]
    numbers = list(o.get("numbers") or s["numbers"])
    # the first atom given another element, one atom added: their labels are empty, the others stay
    args = {"numbers": [20] + numbers[1:] + [1], "positions": cart + [[0.5, 0.5, 0.7]], "kept": list(range(8))}
    st, _, r = U.post(served, "api/edit/op", {"session": o["session"], "base_rev": o["rev"], "op": "set_atoms", "args": args})
    assert st == 200, r
    assert r.get("site_labels") == [""] + MGO[1:] + [""], r.get("site_labels")
