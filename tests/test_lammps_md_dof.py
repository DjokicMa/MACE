"""The degrees of freedom of a LAMMPS MD run of a molecule or a chain with the Nosé-Hoover thermostat.

``fix nvt`` only scales the velocities, so the angular momentum the start sets to zero (velocity.rst, ``rot yes``) stays
zero: a molecule never rotates, a chain never turns about its axis. LAMMPS leaves out 3 degrees of freedom by itself, those
of the center of mass (compute_modify.rst:38-43); the other frozen ones must be named, for the printed temperature
(``thermo_temp``) and for the one ``fix nvt`` makes for itself, ``<fix>_temp`` (fix_nh.rst:452-485). Without that a molecule
of N atoms runs at T (3N - 3) / (3N - 6): 298.15 x 27 / 24 = 335.4 K for 10 atoms, while the log shows 298.15 K.
"""
import json
import os
import re
import shutil
import subprocess

import pytest

from test_cli_code_qe import DIAMOND_CIF, EC_CIF, HBN_CIF, PA_CIF, child_env, mace

NH, LANGEVIN = "nose-hoover", "langevin"
#: structure, dimensionality, thermostat -> the degrees of freedom left out (None: no compute_modify, LAMMPS's own 3)
CASES = {
    "molecule-nose-hoover": (EC_CIF, "0", NH, "6"),
    "chain-nose-hoover": (PA_CIF, "1", NH, "4"),
    "slab-nose-hoover": (HBN_CIF, "2", NH, None),
    "crystal-nose-hoover": (DIAMOND_CIF, "3", NH, None),
    "molecule-langevin": (EC_CIF, "0", LANGEVIN, "0"),             # random forces move and turn everything
    "chain-langevin": (PA_CIF, "1", LANGEVIN, "0"),
}


def _input(tmp_path, cif, d, thermostat, *more):
    """``mace convert`` writes the MD input; (its path, its commands' words)."""
    pytest.importorskip("ase", reason="mace convert reads the CIF with ASE")
    work = tmp_path / "w"
    work.mkdir()
    shutil.copy(cif, work / "s.cif")
    p = mace(child_env(tmp_path), "convert", "--code", "lammps", "--batch", "--calc-type", "MD", "--dimensionality", d,
             "--md-thermostat", thermostat, "--md-seed", "31", *more, "s.cif", cwd=work)
    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-2000:]
    (path,) = work.glob("*.lmp")
    return path, [ln.split() for ln in path.read_text(encoding="utf-8").splitlines()]


@pytest.mark.parametrize("case", list(CASES))
def test_the_count_and_the_start(tmp_path, case):
    cif, d, thermostat, extra = CASES[case]
    _, lines = _input(tmp_path, cif, d, thermostat)
    counts = [w[1:] for w in lines if w[0] == "compute_modify"]
    want = [] if extra is None else [["thermo_temp", "extra/dof", extra]]
    if extra is not None and thermostat == NH:
        want.append(["mace_tstat_temp", "extra/dof", extra])
    assert counts == want
    (velocity,) = [w for w in lines if w[0] == "velocity"]
    assert velocity[velocity.index("rot") + 1] == ("yes" if d == "0" or (d == "1" and thermostat == NH) else "no")
    assert (velocity[-2:] == ["temp", "thermo_temp"]) == (extra is not None)
    if extra is not None:                       # before the velocities are made with it, and after the fix that makes it
        order = [w[0] for w in lines if w[0] in ("compute_modify", "velocity", "fix", "run")]
        assert order[:2] == ["compute_modify", "velocity"]
        assert thermostat != NH or order[2:5] == ["fix", "compute_modify", "run"]


@pytest.mark.parametrize("d, atoms, moving", [(0, 1, 0), (0, 2, 1), (0, 3, 3), (0, 10, 24), (1, 2, 2), (1, 16, 44),
                                              (2, 50, 147), (3, 288, 861)])
def test_the_count_is_the_rank_of_what_is_conserved(d, atoms, moving):
    """3N less the rank of the conditions "no total momentum" and "no angular momentum" on the velocities of atoms at
    random places."""
    np = pytest.importorskip("numpy", reason="the rank is computed with NumPy")
    from mace.codes.lammps.write import frozen_dof
    r, eye = np.random.default_rng(1).normal(size=(atoms, 3)), np.eye(3)
    axes = {0: eye, 1: eye[:1]}.get(d, ())
    rows = [np.tile(e, atoms) for e in eye] + [np.concatenate([np.cross(a, x) for x in r]) for a in axes]
    assert 3 * atoms - np.linalg.matrix_rank(np.array(rows)) == moving == 3 * atoms - frozen_dof(d, atoms)


@pytest.mark.parametrize("cif, d, atoms, moving", [(EC_CIF, "0", 10, 24), (PA_CIF, "1", 16, 44)], ids=["molecule", "chain"])
def test_a_run_holds_the_temperature(tmp_path, cif, d, atoms, moving):
    """LAMMPS itself: 0.4 ns (0.2 ns for the chain). The kinetic energy over the degrees of freedom that move is the
    temperature that was set; before the fix 335 K for the molecule."""
    exe = os.environ.get("MACE_TEST_LAMMPS") or shutil.which("lmp") or shutil.which("lmp_serial")
    if exe is None:
        pytest.skip("LAMMPS is not here: MACE_TEST_LAMMPS names its program")
    path, _ = _input(tmp_path, cif, d, NH, "--md-steps", "400000" if d == "0" else "200000", "--md-frame-stride", "50")
    subprocess.run([exe, "-in", path.name, "-log", "run.log", "-screen", "none"], cwd=path.parent, check=True, timeout=600,
                   stdin=subprocess.DEVNULL)
    rows, columns = [], None
    for ln in (path.parent / "run.log").read_text().splitlines():
        words = ln.split()
        if words[:3] == ["step", "time", "temp"]:
            columns = words
        elif columns and len(words) == len(columns) and re.fullmatch(r"\d+", words[0]):
            rows.append(float(words[columns.index("ke")]))
        elif columns and rows:
            break
    record = json.loads(path.with_suffix(".mace.json").read_text())
    assert record["lammps"]["n_input_atoms"] * record["lammps"]["multiplicity"] == atoms and len(rows) > 4000
    rows = rows[len(rows) // 10:]
    kelvin = 2 * sum(rows) / len(rows) / (moving * 8.617333262e-5)                 # k_B in eV/K (CODATA 2018)
    assert abs(kelvin - 298.15) < (12 if d == "0" else 6), kelvin
