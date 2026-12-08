"""U-212 through the real `mace gui`: Supercell and Transform Cell carry each atom's names and magnetic moment into
the new cell (the editor's one rule, the one Reduce Symmetry used); where atoms merged into one had different values,
the value is dropped and the step's text says so in Reduce Symmetry's sentence."""
import shutil
from pathlib import Path

import pytest

import guiharness as H
import p4util as U

np = pytest.importorskip("numpy")
ase_io = pytest.importorskip("ase.io")
pytest.importorskip("spglib")

DATA = Path(__file__).resolve().parents[1] / "data" / "mcif"
DROPPED = "magnetic moments dropped (atoms merged into one had different values)"
NIO = [1.9, 1.9, 1.9, -1.9, -1.9, -1.9] + [0.0] * 6

# NiO in its cubic cell with the origin moved by a quarter along each axis, AFM-I (Ni planes along c alternate),
# written with the identity only: Transform Cell's standard setting moves it back by the shift alone (no atom merges)
SHIFTED_MCIF = """data_NiO_afm1_shifted
_cell_length_a 4.17
_cell_length_b 4.17
_cell_length_c 4.17
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
_space_group.magn_number_BNS 1.1
loop_
_space_group_symop.magn_operation_xyz
x,y,z,+1
loop_
_space_group_symop.magn_centering_xyz
x,y,z,+1
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
Ni1 Ni 0.25 0.25 0.25
Ni2 Ni 0.75 0.75 0.25
Ni3 Ni 0.75 0.25 0.75
Ni4 Ni 0.25 0.75 0.75
O1 O 0.75 0.75 0.75
O2 O 0.25 0.25 0.75
O3 O 0.25 0.75 0.25
O4 O 0.75 0.25 0.25
loop_
_atom_site_moment_label
_atom_site_moment_crystalaxis_x
_atom_site_moment_crystalaxis_y
_atom_site_moment_crystalaxis_z
Ni1 0 0 1.9
Ni2 0 0 1.9
Ni3 0 0 -1.9
Ni4 0 0 -1.9
"""


def _named_xyz(path, atoms, labels, groups):
    atoms = atoms.copy()
    atoms.new_array("labels", np.array(labels, dtype=object))
    atoms.new_array("groups", np.array(groups, dtype=object))
    ase_io.write(str(path), atoms, format="extxyz")


@pytest.fixture(scope="module")
def served(tmp_path_factory):
    from ase.build import bulk
    from ase.spacegroup import crystal
    tmp = tmp_path_factory.mktemp("r1carry")
    root = tmp / "demo"
    s = root / "structures"
    s.mkdir(parents=True)
    shutil.copy(DATA / "NiO_afm_R-3m.mcif", s / "NiO_afm_R-3m.mcif")
    (s / "NiO_shifted.mcif").write_text(SHIFTED_MCIF)
    # a C-centered cell (C2/m) whose names follow its sites: the two atoms the centering relates share a name
    cc = crystal(["Na", "Cl"], [(0, 0, 0), (0.3, 0.1, 0.5)], spacegroup=12, cellpar=[6, 4, 5, 90, 100, 90])
    import spglib
    ds = spglib.get_symmetry_dataset((cc.cell.array, cc.get_scaled_positions(), cc.numbers), symprec=1e-3)
    cls = [int(c) for c in ds.mapping_to_primitive]
    _named_xyz(s / "C2m_named.xyz", cc, [f"S{c}" for c in cls], [f"A:SIT:{c + 1}" for c in cls])
    # rock salt 0.9 x the tolerance (1e-3 A) off its ideal positions, its names by element
    rs = bulk("NaCl", "rocksalt", a=5.64, cubic=True)
    rs.positions[0] += [0.0009, 0.0, 0.0]
    _named_xyz(s / "NaCl_off.xyz", rs, [f"{e}1" for e in rs.get_chemical_symbols()],
               [f"A:{e.upper()}:1" for e in rs.get_chemical_symbols()])
    proc, base, _ = H.start_server(root, tmp / "xdg", MACE_GUI_NO_WARMUP="1", MACE_GUI_TEST_HOOKS="1")
    yield base
    proc.terminate()
    proc.wait(timeout=15)


def _open(base, rel):
    s = U.req(base, "api/structure?path=" + rel)[2]
    st, _, o = U.post(base, "api/edit/open", {"path": rel, "expected": s["file"]})
    assert st == 200, o
    return o


def _op(base, o, op, args):
    st, _, r = U.post(base, "api/edit/op", {"session": o["session"], "base_rev": o["rev"], "op": op, "args": args})
    assert st == 200, r
    return r


def _labels(p):
    r = p.get("residues")
    return r and r["labels"]


def test_supercell_carries_moments(served):
    o = _open(served, "structures/NiO_afm_R-3m.mcif")
    r = _op(served, o, "supercell", {"matrix": [[2, 0, 0], [0, 2, 0], [0, 0, 2]]})
    assert len(r["numbers"]) == 96, len(r["numbers"])
    assert r.get("moments") == [NIO[j % 12] for j in range(96)], r.get("moments")
    assert r["op_summary"].startswith("2x2x2 supercell"), r["op_summary"]


def test_supercell_carries_names(served):
    o = _open(served, "structures/C2m_named.xyz")
    before = _labels(o)
    assert before, sorted(o)
    r = _op(served, o, "supercell", {"matrix": [[1, 0, 0], [0, 2, 0], [0, 0, 1]]})
    assert _labels(r) == [before[j % len(before)] for j in range(2 * len(before))], _labels(r)


def test_standardize_merges_opposite_moments_and_says_so(served):
    o = _open(served, "structures/NiO_afm_R-3m.mcif")
    r = _op(served, o, "transform", {"kind": "conventional"})
    assert len(r["numbers"]) == 8
    assert "moments" not in r and DROPPED in r["op_summary"], r["op_summary"]


def test_primitive_of_a_centered_cell_keeps_every_name(served):
    o = _open(served, "structures/C2m_named.xyz")
    r = _op(served, o, "transform", {"kind": "primitive"})
    assert len(r["numbers"]) == 5 and "dropped" not in r["op_summary"], r["op_summary"]
    got = _labels(r)
    assert got and sorted(set(got)) == sorted(set(_labels(o))), got
    # each primitive atom keeps the name its site had: one name per site, element by element
    assert all(n.startswith("S") for n in got) and len(set(got)) == 5, got


def test_a_cell_just_off_its_ideal_positions_keeps_its_names(served):
    o = _open(served, "structures/NaCl_off.xyz")
    r = _op(served, o, "transform", {"kind": "conventional"})
    assert len(r["numbers"]) == 8 and "dropped" not in r["op_summary"], r["op_summary"]
    assert _labels(r) == [f"{e}1" for e in r["symbols"]], (_labels(r), r["symbols"])


def test_a_setting_move_that_merges_nothing_keeps_every_moment(served):
    o = _open(served, "structures/NiO_shifted.mcif")
    m0 = o.get("moments")
    assert m0 and sorted(m0) == [-1.9, -1.9, 0, 0, 0, 0, 1.9, 1.9], m0
    r = _op(served, o, "transform", {"kind": "setting", "setting": "standard"})
    assert len(r["numbers"]) == 8 and "dropped" not in r["op_summary"], r["op_summary"]
    m = r.get("moments")
    assert m and sorted(m) == sorted(m0), (m, m0)
    assert all((abs(x) == 1.9) == (e == "Ni") for x, e in zip(m, r["symbols"])), (m, r["symbols"])
    # the atoms moved rigidly: each Ni keeps its plane's sign (z of the +1.9 atoms one value, of the -1.9 another)
    up = {round(f[2] % 1.0, 3) for f, m in zip(r["frac"], r["moments"]) if m > 0}
    down = {round(f[2] % 1.0, 3) for f, m in zip(r["frac"], r["moments"]) if m < 0}
    assert len(up) == 1 and len(down) == 1 and up != down, (up, down)


def test_a_setting_move_that_merges_opposite_moments_says_so(served):
    o = _open(served, "structures/NiO_afm_R-3m.mcif")
    r = _op(served, o, "transform", {"kind": "setting", "setting": "standard"})
    assert len(r["numbers"]) == 8 and "moments" not in r, sorted(r)
    assert DROPPED in r["op_summary"], r["op_summary"]
