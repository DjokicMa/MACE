"""`mace calc md` runs at the temperature asked for, however few the atoms, and says that temperature.

The reference is exact, not another MD: springs between every pair of atoms hold 3N - 3 harmonic modes (the center of
mass has none), each with a mean potential energy of kT/2 (equipartition). ASE's Langevin with its default
``fixcm=True`` (3.23 on) gave 10 atoms of C, H and O 1.4 times that; ASE's Berendsen scaling counts the resting center
of mass, so a 2-atom cell ran at twice the temperature. Fixed seeds; every run takes a second or two."""
import json

import numpy as np
import pytest

pytest.importorskip("ase")
from ase import Atoms, units  # noqa: E402
from ase.calculators.calculator import Calculator, all_changes  # noqa: E402
from ase.constraints import FixAtoms  # noqa: E402
import calc_fixtures  # noqa: E402,F401
from test_calc_cli import cif, mace  # noqa: E402,F401

T = 298.15
KT = units.kB * T


class Springs(Calculator):
    """E = k/2 sum over pairs |u_i - u_j|^2, u the displacement from the start; no stress."""
    implemented_properties = ["energy", "forces", "stress"]

    def __init__(self, x0, k=2.0):
        super().__init__()
        self.x0, self.k = x0.copy(), k

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        u = atoms.positions - self.x0
        u = u - u.mean(axis=0)
        n = len(u)
        self.results = {"energy": 0.5 * self.k * n * float((u * u).sum()), "forces": -self.k * n * u,
                        "stress": np.zeros(6)}


class Clock:
    def report(self, *a, **k):
        pass

    def stop_reason(self):
        return None


def crystal(symbols, a=6.0):
    n = len(Atoms(symbols))
    x = np.random.default_rng(3).random((n, 3)) * a
    return Atoms(symbols, positions=x, cell=[a] * 3, pbc=True)


def md(atoms, ensemble="nvt", steps=6000, seed=5, **kw):
    from mace.calculators import tasks
    from mace.calculators.base import CalcSpec
    kw = {"friction": 0.05, "interval": 10, **kw}
    spec = CalcSpec("uff", task="md", ensemble=ensemble, md_steps=steps, seed=seed, temperature=T, **kw)
    k = 20.0 / len(atoms)
    return tasks.molecular_dynamics(atoms, Springs(atoms.positions, k), spec, Clock())


# relative standard error of the mean over ~200 independent samples: sqrt(2 / ((3N - 3) * 200)); the bounds are > 3 of it
@pytest.mark.parametrize("symbols, bound", [("SiC", 0.20), ("C3O3H4", 0.07), ("C24O24H16", 0.025)])
def test_nvt_samples_the_temperature_asked_for(symbols, bound):
    atoms = crystal(symbols)
    r = md(atoms)
    modes = 3 * len(atoms) - 3
    rows = r.log[100:]
    assert np.mean([x["epot_eV"] for x in rows]) == pytest.approx(modes * KT / 2, rel=bound)
    assert np.mean([x["temperature_K"] for x in rows]) == pytest.approx(T, rel=bound)
    assert r.md["mean_temperature_K"] == pytest.approx(T, rel=bound) and r.md["degrees_of_freedom"] == modes
    # nothing drifts: the frames, the final structure and what is measured on them (MSD, RDF) need no correction
    for f in r.trajectory + [r.atoms]:
        assert np.abs(f.get_center_of_mass() - atoms.get_center_of_mass()).max() < 1e-8
        assert np.abs(f.get_momenta().sum(axis=0)).max() < 1e-8


def test_the_random_push_spares_the_center_of_mass_and_no_element():
    """Exact, for every element alone: the noise's covariance is 1 - u u^T with u = sqrt(m / M)."""
    from mace.calculators.tasks import _CenterAtRest
    m = crystal("C3O3H4").get_masses()

    class Units:                                   # one unit vector per draw, so the draws are the covariance's columns
        def standard_normal(self, size=None):
            return np.eye(len(m))

    u = np.sqrt(m / m.sum())
    assert np.allclose(_CenterAtRest(Units(), m).standard_normal((len(m), len(m))), np.eye(len(m)) - np.outer(u, u))


def test_the_shown_temperature_is_that_of_the_written_velocities():
    r = md(crystal("C3O3H4"), steps=20)
    f, row = r.trajectory[-1], r.log[-1]
    v = f.get_velocities()
    v = v - (f.get_masses()[:, None] * v).sum(axis=0) / f.get_masses().sum()
    assert row["temperature_K"] == pytest.approx((f.get_masses()[:, None] * v * v).sum() / (27 * units.kB), rel=1e-9)


@pytest.mark.parametrize("symbols", ["SiC", "Si4C4"])
def test_npt_scales_to_the_temperature_of_the_atoms_that_move(symbols):
    atoms = crystal(symbols)
    r = md(atoms, "npt", steps=4000, taut=20.0, taup=1e6)
    rows = r.log[100:]
    modes = 3 * len(atoms) - 3
    assert np.mean([2 * x["ekin_eV"] / (modes * units.kB) for x in rows]) == pytest.approx(T, rel=0.05)
    assert r.md["mean_temperature_K"] == pytest.approx(T, rel=0.05)


@pytest.mark.parametrize("name, pbc, dof", [("H2O", False, 3), ("CO2", False, 4), ("H2", False, 1), ("SiC", True, 3)])
def test_nve_starts_at_the_temperature_asked_for(name, pbc, dof):
    """The mean start over 400 seeds: dof kT/2, the center of mass (and a molecule's rotation) at rest."""
    from ase.build import molecule
    atoms = crystal(name) if pbc else molecule(name)
    runs = [md(atoms, "nve", steps=1, seed=s) for s in range(400)]
    assert {r.md["degrees_of_freedom"] for r in runs} == {dof}
    start = np.mean([r.trajectory[0].get_kinetic_energy() for r in runs])
    assert start == pytest.approx(dof * KT / 2, rel=3.5 * (2 / dof / 400) ** 0.5)


def test_held_atoms_stay_and_are_not_counted():
    atoms = crystal("Si4C4")
    atoms.set_constraint(FixAtoms([0, 1, 2]))
    r = md(atoms)
    assert r.md["degrees_of_freedom"] == 15 and r.md["mean_temperature_K"] == pytest.approx(T, rel=0.09)
    assert np.allclose(r.atoms.positions[:3], atoms.positions[:3])


def test_one_atom_in_a_cell():
    from mace.calculators.base import CalcError
    r = md(crystal("Cu"), steps=5)
    assert r.md["mean_temperature_K"] == 0 and any("nothing can move" in w for w in r.warnings)
    assert np.allclose(r.atoms.positions, r.trajectory[0].positions)
    with pytest.raises(CalcError, match="at least two atoms"):
        md(crystal("Cu"), "npt", steps=5)


@pytest.mark.parametrize("ensemble", ["nvt", "npt", "nve"])
def test_the_command_writes_the_count(cif, tmp_path, ensemble):  # noqa: F811
    rc, out, err = mace("calc", "md", str(cif), "-b", "uff", "--md-steps", "20", "--interval", "10", "--seed", "1",
                        "--ensemble", ensemble, "-o", str(tmp_path / "out"), "--json")
    assert rc == 0, err
    r = json.loads(out)
    n = round(r["energy_eV"] / r["energy_per_atom_eV"])
    assert r["md"]["degrees_of_freedom"] == 3 * n - 3
    log = next((tmp_path / "out").glob("*_md_log.csv")).read_text().splitlines()
    row = dict(zip(log[0].split(","), map(float, log[-1].split(","))))
    assert row["temperature_K"] == pytest.approx(2 * row["ekin_eV"] / ((3 * n - 3) * units.kB), rel=1e-6)
