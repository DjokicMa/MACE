"""U-019 through the real `mace gui`: a CIF's site labels reach the structure payload (`site_labels`, one per atom in
the payload's atom order, by the rule `mace convert` reads them with), only when the file names its sites; the editor's
session keeps them through an edit, an atom added or given another element has none, and where atoms merged into one
had different labels they are dropped with the step's sentence."""
import shutil
from pathlib import Path

import pytest

import guiharness as H
import p4util as U

pytest.importorskip("ase")
pytest.importorskip("spglib")

DATA = Path(__file__).resolve().parents[1] / "data" / "mcif"
MGO = ["Mg1"] * 4 + ["O2"] * 4

# MgO.cif's atoms with no _atom_site_label column: nothing names a site
UNLABELED = """data_MgO_unlabeled
_cell_length_a 4.2120
_cell_length_b 4.2120
_cell_length_c 4.2120
_cell_angle_alpha 90.00
_cell_angle_beta 90.00
_cell_angle_gamma 90.00
_symmetry_space_group_name_H-M 'F m -3 m'
_symmetry_Int_Tables_number 225

loop_
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
_atom_site_occupancy
Mg 0.0000000000 0.0000000000 0.0000000000 1.0
O 0.5000000000 0.5000000000 0.5000000000 1.0
"""


@pytest.fixture(scope="module")
def served(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("r1labels")
    root = tmp / "demo"
    (root / "structures").mkdir(parents=True)
    shutil.copy(H.EXAMPLES / "structures" / "MgO.cif", root / "structures" / "MgO.cif")
    shutil.copy(DATA / "NiO_afm_R-3m.mcif", root / "structures" / "NiO_afm_R-3m.mcif")
    (root / "structures" / "MgO_unlabeled.cif").write_text(UNLABELED)
    proc, base, _ = H.start_server(root, tmp / "xdg", MACE_GUI_NO_WARMUP="1", MACE_GUI_TEST_HOOKS="1")
    yield base
    proc.terminate()
    proc.wait(timeout=15)


def _structure(base, rel):
    st, _, s = U.req(base, "api/structure?path=" + rel)
    assert st == 200, s
    return s


def _open(base, rel):
    s = _structure(base, rel)
    st, _, o = U.post(base, "api/edit/open", {"path": rel, "expected": s["file"]})
    assert st == 200, o
    return o


def _op(base, o, op, args):
    st, _, r = U.post(base, "api/edit/op", {"session": o["session"], "base_rev": o["rev"], "op": op, "args": args})
    assert st == 200, r
    return r


def test_a_cif_payload_carries_its_site_labels(served):
    s = _structure(served, "structures/MgO.cif")
    assert s["symbols"] == ["Mg"] * 4 + ["O"] * 4, s["symbols"]
    assert s.get("site_labels") == MGO, s.get("site_labels")


def test_a_magnetic_cif_payload_carries_its_site_labels(served):
    s = _structure(served, "structures/NiO_afm_R-3m.mcif")
    assert s.get("site_labels") == ["Ni1"] * 3 + ["Ni2"] * 3 + ["O1"] * 6, s.get("site_labels")


def test_a_cif_without_site_labels_has_no_key(served):
    s = _structure(served, "structures/MgO_unlabeled.cif")
    assert len(s["numbers"]) == 8 and "site_labels" not in s, sorted(s)


def test_the_session_keeps_the_labels_through_edits(served):
    o = _open(served, "structures/MgO.cif")
    assert o.get("site_labels") == MGO, o.get("site_labels")
    r = _op(served, o, "delete", {"indices": [0]})
    assert r.get("site_labels") == MGO[1:], r.get("site_labels")
    r = _op(served, r, "supercell", {"matrix": [[1, 0, 0], [0, 2, 0], [0, 0, 1]]})
    assert r.get("site_labels") == MGO[1:] * 2, r.get("site_labels")
    # an atom given another element names no site of the file; an added atom has no label
    r = _op(served, r, "replace", {"indices": [0], "element": "Ca"})
    assert r.get("site_labels") == [""] + MGO[2:] + MGO[1:], r.get("site_labels")
    r = _op(served, r, "add", {"element": "Li", "frac": [0.25, 0.25, 0.25]})
    assert r.get("site_labels") == [""] + MGO[2:] + MGO[1:] + [""], r.get("site_labels")


def test_merged_sites_with_different_labels_drop_them_and_say_so(served):
    o = _open(served, "structures/NiO_afm_R-3m.mcif")
    r = _op(served, o, "transform", {"kind": "conventional"})
    assert len(r["numbers"]) == 8 and "site_labels" not in r, sorted(r)
    assert "site labels, magnetic moments dropped (atoms merged into one had different values)" in r["op_summary"], \
        r["op_summary"]


def test_an_unlabeled_session_has_no_key(served):
    o = _open(served, "structures/MgO_unlabeled.cif")
    r = _op(served, o, "delete", {"indices": [0]})
    assert "site_labels" not in r and "residues" not in r, sorted(r)
