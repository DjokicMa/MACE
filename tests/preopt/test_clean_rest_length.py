"""Clean's spring rest length (listed change P4-clean-rest-length): a bond between a heavy cation
(structures.BOND_EXTRA) and a non-metal rests at the median length of that element pair in the
structure Clean starts from, kept between the covalent sum and the sum of the bond radii; every other
bond rests at the covalent sum, bitwise as before. Constructed structures only (AgCl, a = 5.549 Å:
Ag-Cl 2.775 Å, the measured rock-salt cell); no corpus."""
import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("ase")
pytest.importorskip("spglib")

from ase import Atoms  # noqa: E402
from ase.build import bulk  # noqa: E402

import preopt_fixtures as F  # noqa: E402
from preopt_fixtures import preopt_sandbox  # noqa: E402,F401  (autouse: temp root, XDG dirs)
from mace.gui import structures as S  # noqa: E402
from mace.preopt import clean as C  # noqa: E402

A_AGCL = 5.549
LO = 1.45 + 1.02         # Ag-Cl covalent sum (ase's covalent radii)
HI = 1.935 + 1.02        # Ag-Cl bond-radius sum (structures.BOND_EXTRA[47])


def agcl(a=A_AGCL):
    return bulk("AgCl", "rocksalt", a, cubic=True)


def lengths(atoms, bonds):
    c = atoms.cell.array
    return np.array([np.linalg.norm(atoms.positions[j] + np.asarray(s, float) @ c - atoms.positions[i])
                     for i, j, s in bonds])


def covalent(atoms, bonds):
    rc = S._covalent(atoms.numbers)
    return np.array([rc[i] + rc[j] for i, j, _ in bonds], float)


def au_cu3():
    """L1_2 AuCu3: Au a heavy cation, but every pair two metals."""
    return Atoms("AuCu3", scaled_positions=[[0, 0, 0], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]],
                 cell=[3.75] * 3, pbc=True)


def pdzn():
    """L1_0 PdZn (two metals)."""
    return Atoms("PdZn", scaled_positions=[[0, 0, 0], [0.5, 0.5, 0.5]], cell=[2.89, 2.89, 3.34], pbc=True)


def unchanged_structures():
    out = dict(F.t0_structures())
    out["AuCu3"], out["PdZn"] = au_cu3(), pdzn()
    for a in out.values():
        a.rattle(0.02, seed=1)
    return out


@pytest.mark.parametrize("name", list(F.T0) + ["AuCu3", "PdZn"])
def test_pairs_without_a_heavy_cation_keep_the_covalent_sum_bitwise(name, monkeypatch):
    atoms = unchanged_structures()[name]
    bonds = C.held_bonds(atoms)
    assert bonds
    rest = C.rest_lengths(atoms, bonds)
    assert rest.tolist() == covalent(atoms, bonds).tolist()
    now = C.clean(atoms, time_limit=60, max_steps=300)
    monkeypatch.setattr(C, "rest_lengths", covalent)
    before = C.clean(atoms, time_limit=60, max_steps=300)
    assert now["steps"] == before["steps"]
    assert now["atoms"].positions.tobytes() == before["atoms"].positions.tobytes()
    assert now["atoms"].cell.array.tobytes() == before["atoms"].cell.array.tobytes()


def test_agcl_keeps_its_cell():
    res = C.clean(agcl(), keep_symmetry=True, relax_cell=True, max_steps=2000, time_limit=60)
    assert res["converged"]
    assert res["atoms"].cell.cellpar()[0] == pytest.approx(A_AGCL, abs=1e-3)    # 4.94 before


def test_expanded_agcl_shrinks_to_the_bond_radius_sum():
    big = agcl()
    big.set_cell(big.cell.array * 1.08, scale_atoms=True)
    res = C.clean(big, keep_symmetry=True, relax_cell=True, symprec=1e-5, max_steps=2000, time_limit=60)
    assert res["converged"]
    assert res["atoms"].cell.cellpar()[0] == pytest.approx(2 * HI, abs=0.01)


def test_rattled_agcl_moves_back_to_its_bond_length():
    ideal = agcl()
    bonds = C.bonded_pairs(ideal)
    ref = lengths(ideal, bonds)
    rattled = ideal.copy()
    rattled.rattle(0.08, seed=3)
    err0 = np.sqrt(((lengths(rattled, bonds) - ref) ** 2).mean())
    res = C.clean(rattled, keep_symmetry=False, fmax=0.005, max_steps=3000, bonds_held="lenient", time_limit=60)
    after = lengths(res["atoms"], bonds)
    err1 = np.sqrt(((after - ref) ** 2).mean())
    assert res["converged"] and err1 < 0.3 * err0, (err0, err1)
    assert after.mean() == pytest.approx(2.775, abs=0.005)


@pytest.mark.parametrize("start, end", [(2.60, 2.60), (2.30, LO), (3.20, HI)])
def test_one_agcl_bond_rests_at_its_length_within_the_two_sums(start, end):
    pair = Atoms("AgCl", positions=[[5, 5, 5], [5 + start, 5, 5]], cell=[15.0] * 3, pbc=True)
    res = C.clean(pair, keep_symmetry=False, max_steps=3000, time_limit=60)
    assert res["converged"] and res["n_bonds"] == 1
    assert res["atoms"].get_distance(0, 1, mic=True) == pytest.approx(end, abs=0.005)
    if start == end:
        assert res["steps"] == 0


def test_spring_model_without_rest_uses_the_same_rule():
    atoms = agcl()
    atoms.rattle(0.05, seed=5)
    bonds = C.held_bonds(atoms, "lenient")
    rest = C.rest_lengths(atoms, bonds)
    assert ((rest > LO) & (rest < HI)).all()
    got = []
    for calc in (C.SpringModel(bonds), C.SpringModel(bonds, rest=rest)):
        a = atoms.copy()
        a.calc = calc
        got.append((a.get_potential_energy(), a.get_forces().tobytes(), a.get_stress().tobytes()))
    assert got[0] == got[1]
