"""Build › Transform Cell… › Setting or origin (PB-SYM-b1, cases 15 and 18): ``cell.standardize`` with
``standardize.kind = setting`` moves a structure into another setting, origin or axes of its own space group
without changing it, and a symmetrized CIF keeps the setting it is in.

Sources of the expected values (V2):
- the settings of No. 62 and their names: International Tables for Crystallography, Vol. A, Table 4.3.2.1
  (P n m a; b a -c: P m n b; c a b: P b n m; -c b a: P c m n; b c a: P m c n; a -c b: P n a m);
- the CaTiO3 cell lengths: the P b n m file's own (5.3812, 5.4405, 7.6436 Å, tests/data/sym_settings/README.md),
  permuted by hand: in P n m a a' = b, b' = c, c' = a (m is perpendicular to c in P b n m and to b in P n m a,
  so b' = c; n is perpendicular to b and to a, so a' = b; hence c' = a), so 5.4405, 7.6436, 5.3812;
- the origin choices of No. 227: International Tables, Vol. A, No. 227, origin choice 2 at -1/8, -1/8, -1/8
  from origin choice 1, so every atom moves by one vector +-(1/8, 1/8, 1/8);
- calcite on hexagonal axes: 6b + 6a + 18e = 30 atoms; on rhombohedral axes a third, 10 (Vol. A, No. 167);
- the layer group of tests/data/sym_settings/lowdim/l11_shift.cif: p m 1 1 (No. 11) with its mirror at x = 1/4
  instead of x = 0 (the file's README), so the move is a shift along a only and no z changes.
Distances are compared by the test's own minimum-image arithmetic, not by spglib.
"""
import json
import subprocess
import sys
import warnings
from pathlib import Path

import pytest

from helpers import MACE_CLI, REPO_ROOT, mace_env

np = pytest.importorskip("numpy")
ase_io = pytest.importorskip("ase.io")
pytest.importorskip("spglib")

DATA = REPO_ROOT / "tests" / "data" / "sym_settings"
B1 = DATA / "b1"

#: No. 62's six settings (ITA Table 4.3.2.1): file, the value MACE names it by, its symbol
NO62 = (("pnma_std_ops.cif", "standard", "P n m a"), ("catio3_pmnb.cif", "ba-c", "P m n b"),
        ("pbnm_ops.cif", "cab", "P b n m"), ("catio3_pcmn.cif", "-cba", "P c m n"),
        ("catio3_pmcn.cif", "bca", "P m c n"), ("catio3_pnam.cif", "a-cb", "P n a m"))


def read(path):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return ase_io.read(str(path))


def arrays(a):
    return a.cell.array.copy(), a.get_scaled_positions(wrap=False), [int(z) for z in a.numbers]


def move(a, value, pbc=(True, True, True), symprec=1e-3):
    from mace.builder import cell
    L, f, z = arrays(a)
    return cell.standardize(cell=L, frac=f, numbers=z, pbc=pbc, kind="setting", setting=value, symprec=symprec)


def distances(L, f):
    """Every interatomic distance of the cell (minimum image), sorted: the structure's own, whatever its axes."""
    f = np.asarray(f) % 1.0
    d = f[:, None, :] - f[None, :, :]
    d -= np.rint(d)
    return np.sort(np.linalg.norm(d @ np.asarray(L), axis=2).ravel())


def same_atoms(L, f1, z1, f2, z2, tol=1e-6):
    """The two lists are one set of atoms in the cell L (each atom of one within tol Å of one of the other)."""
    f1, f2 = np.asarray(f1) % 1.0, np.asarray(f2) % 1.0
    if len(f1) != len(f2):
        return False
    for p, z in zip(f1, z1):
        d = f2 - p
        d -= np.rint(d)
        dist = np.linalg.norm(d @ np.asarray(L), axis=1)
        if not np.any((dist < tol) & (np.asarray(z2) == z)):
            return False
    return True


# ---------------------------------------------------------------- case 15: the move
@pytest.mark.parametrize("start", NO62, ids=[c[1] for c in NO62])
@pytest.mark.parametrize("target", NO62, ids=[c[1] for c in NO62])
def test_no62_between_all_six_settings(start, target):
    from mace.utils import setting
    a = read(DATA / start[0])
    out = move(a, target[1])
    L, f, z = out["cell"], out["frac"], list(out["numbers"])
    found = setting.setting_of(L, f, z, 1e-3, deck=setting.target_hall(62, target[1]))
    assert found is not None and found.kind == "standard", found
    assert len(z) == 20                                       # S1: 4c + 4a + 4c + 8d
    # rigid: no interatomic distance changes
    L0, f0, _z0 = arrays(a)
    assert np.allclose(distances(L0, f0), distances(L, f), atol=1e-8)
    # and back: every position restored
    from ase import Atoms
    back = move(Atoms(numbers=z, cell=L, scaled_positions=f % 1.0, pbc=True), start[1])
    assert np.allclose(back["cell"], L0, atol=1e-8)          # the cell's own vectors, recombined and back
    assert same_atoms(L0, f0, _z0, back["frac"], back["numbers"], tol=1e-8)


def test_pbnm_to_pnma_lengths_and_text():
    a = read(DATA / "pbnm_ops.cif")
    out = move(a, "standard")
    assert np.allclose(np.linalg.norm(out["cell"], axis=1), [5.4405, 7.6436, 5.3812], atol=1e-4)
    from mace.utils import setting
    from mace.builder import crystal
    info = out["info"]
    assert info["from"] == "P b n m (cab)" and info["to"] == "P n m a (standard)", info
    # the readout is PB-C1c's text of the change (one text for cell changes)
    assert info["change"] == crystal.cell_change(info["matrix"], info["shift"]).text
    # the converter's words for the same move (case 6 of test_cif_settings.py): a' = b, b' = c, c' = a
    assert setting.change_text(info["matrix"], info["shift"]) == "a' = b, b' = c, c' = a"


@pytest.mark.parametrize("start", NO62[1:], ids=[c[1] for c in NO62[1:]])
def test_carry_and_change_cell_give_the_same_atoms(start):
    """setting.carry (a1's rigid move, the converter's) and mace.builder.crystal.change_cell (the Builder's one
    cell-changing path) agree on every case: one shared path for one move."""
    from mace.builder import crystal
    from mace.utils import setting
    a = read(DATA / start[0])
    L, f, z = arrays(a)
    found = setting.setting_of(L, f, z, 1e-3)
    L1, f1 = setting.carry(L, f, found.matrix, found.shift)
    L2, f2, z2 = crystal.change_cell(L, f, z, found.matrix, found.shift, tol=1e-3)
    assert np.allclose(L1, L2, atol=1e-10)
    assert same_atoms(L1, f1, z, f2, z2, tol=1e-8)
    out = move(a, "standard")
    assert same_atoms(L1, f1, z, out["frac"], out["numbers"], tol=1e-8)


def test_spinel_origin_one_and_two():
    a1 = read(DATA / "spinel_o1_ops.cif")
    out = move(a1, "standard")
    L, f, z = arrays(a1)
    assert len(out["numbers"]) == 56 and np.allclose(out["cell"], L, atol=1e-10)
    shifts = []
    for v in ((0.125, 0.125, 0.125), (-0.125, -0.125, -0.125)):
        shifts.append(same_atoms(L, f + np.array(v), z, out["frac"], out["numbers"], tol=1e-6))
    assert any(shifts), "origin 1 -> 2 is one vector +-(1/8, 1/8, 1/8) for every atom"
    assert out["info"]["to"] == "F d -3 m, origin choice 2 (standard)"
    a2 = read(DATA / "spinel_o2_ops.cif")
    back = move(a2, "origin1")
    assert back["info"]["to"] == "F d -3 m, origin choice 1" and len(back["numbers"]) == 56


def test_hexagonal_and_rhombohedral_axes():
    h = read(DATA / "calcite_H_ops.cif")
    r = move(h, "rhombohedral")
    assert len(r["numbers"]) == 10                       # S1: a third of 30
    from mace.builder import cell
    back = cell.standardize(cell=r["cell"], frac=r["frac"], numbers=r["numbers"], kind="setting",
                            setting="hexagonal", symprec=1e-3)
    assert len(back["numbers"]) == 30
    L0, f0, z0 = arrays(h)
    assert np.allclose(sorted(np.linalg.norm(back["cell"], axis=1)), sorted(np.linalg.norm(L0, axis=1)), atol=1e-6)


def test_a_slab_off_its_origin_lands_on_it_with_every_z_kept():
    from mace.utils import setting
    a = read(DATA / "lowdim" / "l11_shift.cif")
    pbc = (True, True, False)
    L, f, z = arrays(a)
    before = setting.layer_setting_of(L, f, z, 1e-3)
    assert before.number_crystal == 11 and before.in_plane_standard is False
    out = move(a, "standard", pbc=pbc)
    assert list(out["pbc"]) == [True, True, False]
    after = setting.layer_setting_of(out["cell"], out["frac"], out["numbers"], 1e-3)
    assert after.number_crystal == 11 and after.in_plane_standard is True
    assert np.allclose(np.asarray(out["frac"])[:, 2] * 20.0, f[:, 2] * 20.0, atol=1e-10)   # every z, Å
    assert np.allclose(out["cell"][2], L[2])
    assert np.allclose(distances(L, f), distances(out["cell"], out["frac"]), atol=1e-8)


@pytest.mark.parametrize("kind", ["primitive", "conventional", "niggli"])
def test_3d_cells_are_refused_on_a_slab(kind):
    from mace.builder import cell
    a = read(DATA / "lowdim" / "l11_ok.cif")
    L, f, z = arrays(a)
    with pytest.raises(ValueError, match="Primitive, conventional and Niggli-reduced cells are for 3D structures"):
        cell.standardize(cell=L, frac=f, numbers=z, pbc=(True, True, False), kind=kind)
    with pytest.raises(ValueError, match="Primitive, conventional and Niggli-reduced cells are for 3D structures"):
        cell._standardize_estimate(cell=L, frac=f, numbers=z, pbc=(True, True, False), kind=kind)


def test_values_accepted_and_an_unknown_one_listed():
    from mace.utils import setting
    assert [v for v, _l, _h in setting.setting_choices(62)] == ["standard", "ba-c", "cab", "-cba", "bca", "a-cb"]
    assert [v for v, _l, _h in setting.setting_choices(227)] == ["origin1", "standard"]
    assert [v for v, _l, _h in setting.setting_choices(167)] == ["standard", "rhombohedral"]
    labels = [lab for _v, lab, _h in setting.setting_choices(62)]
    assert labels[:3] == ["P n m a (standard)", "P m n b (ba-c)", "P b n m (cab)"]
    for value in ("origin2", "hexagonal"):            # the aliases D-9 names
        assert setting.target_hall(227 if value == "origin2" else 167, value) == setting.deck_hall(
            227 if value == "origin2" else 167, 2, False)
    a = read(DATA / "pbnm_ops.cif")
    with pytest.raises(ValueError) as e:
        move(a, "xyz")
    assert str(e.value) == "'standardize.setting' must be one of standard, ba-c, cab, -cba, bca, a-cb"


def test_a_supercell_is_not_shrunk():
    a = read(DATA / "n3_supercell.cif")                # 2 times the conventional cell of P 4/m m m
    out = move(a, "standard")                         # already in it: the cell is kept as it is
    assert len(out["numbers"]) == len(a) == 4


def test_kind_registry_entry():
    from mace.builder import get
    k = get("cell.standardize")
    assert k.accepts == (3, 2) and k.produces == (3, 2)
    spec = {p.key: p for p in k.params}
    assert spec["standardize.kind"].choices == ("primitive", "conventional", "niggli", "setting")
    assert spec["standardize.kind"].choice_labels[-1] == "Setting or origin"
    assert spec["standardize.setting"].type == "dynamic_choice"


# ---------------------------------------------------------------- the CLI and rebuild
def _mace(tmp_path, *args):
    env = mace_env(tmp_path, MACE_CONFIG_DIR=str(tmp_path / "cfg"), XDG_CONFIG_HOME=str(tmp_path / "xdgc"),
                   XDG_DATA_HOME=str(tmp_path / "xdgd"), XDG_CACHE_HOME=str(tmp_path / "xdgk"),
                   MACE_QE_PSEUDO_ROOT=str(tmp_path / "pseudo"))
    return subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", *map(str, args)], cwd=str(tmp_path), env=env,
                          text=True, capture_output=True, timeout=600, stdin=subprocess.DEVNULL)


def test_build_run_setting_and_rebuild(tmp_path):
    src = tmp_path / "pbnm.cif"
    src.write_text((DATA / "pbnm_ops.cif").read_text())
    r = _mace(tmp_path, "build", "run", "cell.standardize", "--input", src, "--standardize-kind", "setting",
              "--standardize-setting", "standard", "--no-input", "--out", "pnma.cif")
    assert r.returncode == 0, (r.stdout[-2000:], r.stderr[-2000:])
    out = read(tmp_path / "pnma.cif")
    assert np.allclose(sorted(out.cell.cellpar()[:3]), sorted([5.4405, 7.6436, 5.3812]), atol=1e-4)
    assert np.allclose(out.cell.cellpar()[:3], [5.4405, 7.6436, 5.3812], atol=1e-4)
    r = _mace(tmp_path, "build", "rebuild", "pnma.build.json")
    assert r.returncode == 0 and r.stdout.startswith("Rebuild: same"), (r.stdout, r.stderr)
    r = _mace(tmp_path, "build", "run", "cell.standardize", "--input", src, "--standardize-kind", "setting",
              "--standardize-setting", "xyz", "--no-input", "--out", "bad.cif")
    assert r.returncode == 2 and "'standardize.setting' must be one of standard, ba-c, cab, -cba, bca, " \
                                 "a-cb" in r.stderr, (r.stdout, r.stderr)
    assert not (tmp_path / "bad.cif").exists()


# ---------------------------------------------------------------- the editor op and case 18 (the save)
def _session(a, name="s"):
    from mace.gui.editor import EditSession
    return EditSession(a.copy(), name)


def test_op_transform_setting_in_place():
    s = _session(read(DATA / "pbnm_ops.cif"))
    s.op_transform("setting", setting="standard")
    assert np.allclose(np.linalg.norm(s.atoms.cell.array, axis=1), [5.4405, 7.6436, 5.3812], atol=1e-4)
    assert len(s.atoms) == 20


def test_symmetrized_save_keeps_the_setting(tmp_path):
    s = _session(read(DATA / "pnma_std_ops.cif"))
    s.op_transform("setting", setting="cab")
    L, f = s.atoms.cell.array.copy(), s.atoms.get_scaled_positions()
    text = s.cif_text("symmetrized")
    assert "_symmetry_space_group_name_H-M 'P b n m'" in text, text
    assert "_space_group_name_Hall '-P 2c 2ab'" in text, text
    p = tmp_path / "back.cif"
    p.write_text(text)
    back = read(p)
    assert len(back) == 20
    assert np.allclose(back.cell.cellpar()[:3], np.linalg.norm(L, axis=1), atol=1e-6)
    assert same_atoms(back.cell.array, back.get_scaled_positions(), back.numbers, f, s.atoms.numbers, tol=1e-6)


@pytest.mark.parametrize("name", ["pnma_std_ops", "spinel_o2_ops", "calcite_H_ops", "p21c_std_ops"])
def test_symmetrized_save_of_a_standard_cell_is_unchanged(name):
    """A standard cell's symmetrized CIF is byte-equal to the one MACE wrote before (made at the base 14ff45264)."""
    from mace.gui.editor import _symmetrized_cif
    a = read(DATA / f"{name}.cif")
    assert _symmetrized_cif(a, 1e-3, name) == (B1 / f"{name}_symmetrized.cif").read_text()


def test_op_transform_setting_on_a_slab_keeps_every_z():
    from ase import Atoms
    from mace.utils import setting
    a = read(DATA / "lowdim" / "l11_shift.cif")
    slab = Atoms(numbers=a.numbers, positions=a.positions, cell=a.cell, pbc=(True, True, False))
    s = _session(slab)
    s.op_transform("setting", setting="standard")
    assert tuple(s.atoms.pbc) == (True, True, False) and len(s.atoms) == len(a)
    assert np.allclose(np.sort(s.atoms.positions[:, 2]), np.sort(a.positions[:, 2]), atol=1e-10)
    after = setting.layer_setting_of(s.atoms.cell.array, s.atoms.get_scaled_positions(wrap=False), s.atoms.numbers, 1e-3)
    assert after.number_crystal == 11 and after.in_plane_standard is True
