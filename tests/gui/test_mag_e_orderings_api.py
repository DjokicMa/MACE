"""POST /api/setup/magnetic: Calculation Setup's list of magnetic orderings, without a browser (MAG-SPEC §4.3, §6.3).

The route reads the document's structure as Setup does and answers ``mace.magnetic.study.plan`` with each ordering's
preview: the same JSON as ``Study.to_json(preview=True)``, for CRYSTAL and Quantum ESPRESSO alike; a code without
spin is refused with its grayed reason.
"""
import shutil

import pytest

import guiharness as H
import p4util as U

pytest.importorskip("numpy")
pytest.importorskip("ase")
pytest.importorskip("spglib")

from mace.magnetic import study, texts  # noqa: E402

MCIF = H.REPO_ROOT / "tests" / "data" / "mcif" / "NiO_afm_R-3m.mcif"

NIO_CIF = """data_NiO
_cell_length_a 4.17
_cell_length_b 4.17
_cell_length_c 4.17
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
_symmetry_space_group_name_H-M 'F m -3 m'
_symmetry_Int_Tables_number 225
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
Ni1 Ni 0 0 0
O1 O 0.5 0.5 0.5
"""

P1 = """data_{name}
_cell_length_a {a}
_cell_length_b {b}
_cell_length_c {c}
_cell_angle_alpha {al}
_cell_angle_beta {al}
_cell_angle_gamma {al}
_symmetry_space_group_name_H-M 'P 1'
loop_
_symmetry_equiv_pos_as_xyz
x,y,z
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
{rows}
"""


def _primitive():
    """NiO's primitive cell (one Ni, one O): a rhombohedral P1 cell of 60° angles."""
    return P1.format(name="NiO_prim", a=2.9486, b=2.9486, c=2.9486, al=60,
                     rows="Ni1 Ni 0 0 0\nO1 O 0.5 0.5 0.5")


def _twenty():
    """Five conventional NiO cells along a: 20 Ni atoms (above the 16-site limit of a fixed cell)."""
    rows = []
    for i in range(5):
        for k, (x, y, z) in enumerate(((0, 0, 0), (0, .5, .5), (.5, 0, .5), (.5, .5, 0))):
            rows.append("Ni%d Ni %.6f %.6f %.6f" % (4 * i + k + 1, (x + i) / 5.0, y, z))
        for k, (x, y, z) in enumerate(((.5, .5, .5), (.5, 0, 0), (0, .5, 0), (0, 0, .5))):
            rows.append("O%d O %.6f %.6f %.6f" % (4 * i + k + 1, (x + i) / 5.0, y, z))
    return P1.format(name="NiO_20", a=20.85, b=4.17, c=4.17, al=90, rows="\n".join(rows))


@pytest.fixture(scope="module")
def server(tmp_path_factory):
    root = tmp_path_factory.mktemp("root")
    (root / "NiO.cif").write_text(NIO_CIF)
    (root / "NiO_prim.cif").write_text(_primitive())
    (root / "NiO_20.cif").write_text(_twenty())
    shutil.copyfile(MCIF, root / MCIF.name)
    proc, base, _ = H.start_server(root, tmp_path_factory.mktemp("xdg"), MACE_GUI_NO_WARMUP="1")
    try:
        yield root, base
    finally:
        proc.terminate()
        proc.wait(timeout=15)


def _ask(base, **body):
    st, _, r = U.post(base, "api/setup/magnetic", body, timeout=200)
    return st, r


def _planned(root, name, code, **req):
    from mace.magnetic.cli import read_structure
    path = root / name
    return study.plan(read_structure(path), study.Request(**req), code=code, source=path).to_json(preview=True)


@pytest.mark.parametrize("code", ["crystal", "qe"])
@pytest.mark.parametrize("order,cell", [("antiferromagnetic", "2x"), ("antiferromagnetic", "this"),
                                        ("ferromagnetic", "this"), ("ferrimagnetic", "4x")])
def test_the_answer_is_the_studys_own_json(server, code, order, cell):
    root, base = server
    st, r = _ask(base, path="NiO.cif", code=code, order=order, cell=cell)
    assert st == 200, r
    assert r == _planned(root, "NiO.cif", code, order=order, cell=cell)
    assert r["schema"] == "mace.magnetic-orderings/1" and r["parent"]["symbol"] == "Fm-3m"
    if (order, cell) == ("antiferromagnetic", "2x"):
        assert [(o["id"], o["symmetry"]["symbol"], o["symmetry"]["number"]) for o in r["orderings"]] == [
            ("AFM-1", "P4/mmm", 123), ("AFM-2", "R-3m", 166)]
        assert all(set(o["preview"]) == {"numbers", "cart", "cell", "arrows"} for o in r["orderings"])


def test_this_cell_says_the_2x_sweep_holds_one_more(server):
    _, base = server
    st, r = _ask(base, path="NiO.cif", code="crystal", order="antiferromagnetic", cell="this")
    assert st == 200, r
    assert [o["id"] for o in r["orderings"]] == ["AFM-1"]
    assert r["more_at_2x"]["count"] == 1
    assert r["more_at_2x"]["text"] == "Cells up to 2× the primitive cell hold 1 more."
    assert r["more_at_2x"]["action"] == {"label": "Show them", "set": {"magnetic.cell": "2x"}}


def test_the_primitive_cell_is_blocked_with_its_action(server):
    _, base = server
    st, r = _ask(base, path="NiO_prim.cif", code="crystal", order="antiferromagnetic", cell="this")
    assert st == 200, r
    assert r["orderings"] == []
    assert r["blocked"] == {"text": texts.T5A.format(El="Ni"),
                            "action": {"label": "Search cells up to 2×", "set": {"magnetic.cell": "2x"}}}


def test_a_cell_of_twenty_sites_is_capped(server):
    _, base = server
    st, r = _ask(base, path="NiO_20.cif", code="crystal", order="antiferromagnetic", cell="this")
    assert st == 200, r
    assert r["capped"] is not None and r["capped"]["reason"] == "too_many_sites", r["capped"]
    assert r["capped"]["text"].startswith("This cell has 20 magnetic sites and about "), r["capped"]
    assert r["capped"]["text"].endswith("Choose a smaller cell, or turn magnetic sites off under Starting moments.")


def test_a_code_without_spin_is_refused_with_its_grayed_reason(server):
    _, base = server
    st, r = _ask(base, path="NiO.cif", code="lammps", order="antiferromagnetic", cell="2x")
    assert st == 400 and r["error"] == texts.GRAYED_LAMMPS, r


def test_a_magnetic_cif_s_sites_come_from_the_file(server):
    _, base = server
    st, r = _ask(base, path=MCIF.name, code="crystal", order="antiferromagnetic", cell="this")
    assert st == 200, r
    mags = [s for s in r["sites"] if s["magnetic"]]
    assert mags and all(s["source"] == "the file's moments" for s in mags), r["sites"]


def test_custom_moments_name_the_listed_ordering(server):
    _, base = server
    st, r = _ask(base, path="NiO.cif", code="crystal", order="custom",
                 moments={"1": 2, "2": 2, "3": -2, "4": -2})
    assert st == 200, r
    assert r["equals"]["id"] == "AFM-1"
    assert r["equals"]["text"] == "This is AFM-1 of cells up to 2×: ferromagnetic (001) planes, alternating (type I)."


def test_no_order_and_no_structure_are_refused(server):
    _, base = server
    st, r = _ask(base, path="NiO.cif", code="crystal")
    assert st == 400 and r["error"].startswith("order is one of nonmagnetic"), r
    st, r = _ask(base, path="missing.cif", code="crystal", order="ferromagnetic")
    assert st == 400 and r["error"].startswith("Open a structure file"), r
