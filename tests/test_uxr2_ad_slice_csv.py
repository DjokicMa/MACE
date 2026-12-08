"""CA-108, the CLI twin of j's row 19: ``mace slice -o X.csv`` names the value column by its quantity and unit
(UXR2-ad row 14; S-51).

1.1.6 wrote ``# x_A,y_A,value``; now the third column is named as the GUI's map CSV names it (``plot.js``
``mapColumn``, j's hand-off): ``potential_Ha_per_e`` for the potential, ``density_e_per_bohr3`` for the density,
``spin_density_e_per_bohr3`` for the spin density; the leading "# " stays. Run on the example suite's diamond
cubes through ``mace_cli`` as a subprocess.
"""
import lzma
import shutil
import subprocess
import sys

import pytest

from helpers import MACE_CLI, REPO_ROOT, mace_env

CP = REPO_ROOT / "examples" / "suite" / "2-dense-3d" / "diamond" / "CHARGE+POTENTIAL"


@pytest.mark.parametrize("cube, column", [("POT", "potential_Ha_per_e"), ("DENS", "density_e_per_bohr3"),
                                          ("SPIN", "spin_density_e_per_bohr3")])
def test_the_csv_names_the_quantity_and_its_unit(tmp_path, cube, column):
    name = f"diamond_charge+potential_{cube}.CUBE"
    with lzma.open(CP / (name + ".xz")) as z, open(tmp_path / name, "wb") as fh:
        shutil.copyfileobj(z, fh)
    r = subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", "slice", name, "--axis", "c", "-o", "m.csv"],
                       cwd=str(tmp_path), env=mace_env(tmp_path, MACE_SITE_CONFIG="none", USER="tester"),
                       stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr
    lines = (tmp_path / "m.csv").read_text().splitlines()
    assert lines[0].startswith(f"# {name}: ")
    assert lines[1] == f"# x_A,y_A,{column}"
    assert len(lines[2].split(",")) == 3


def test_the_column_rule_is_the_guis():
    from mace.gui import slice_cli as SC
    assert SC.value_column("Electrostatic potential", "Ha e⁻¹") == "potential_Ha_per_e"
    assert SC.value_column("Potential", "Ha e<sup>−1</sup>") == "potential_Ha_per_e"
    assert SC.value_column("Density difference", "e bohr<sup>−3</sup>") == "density_difference_e_per_bohr3"
    assert SC.value_column("Orbital (Wannier function)", "a.u.") == "orbital_Wannier_function_au"
    assert SC.value_column("", "") == "map"
