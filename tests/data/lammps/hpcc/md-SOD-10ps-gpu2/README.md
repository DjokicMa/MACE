# md-SOD-10ps-gpu2

HPCC run `SOD_md_lmp_nvt298p15K_UFF4MOF` on dev-amd24-h200 at 2026-11-13T22:39:35Z (F_P1 `71e0c646e`), LAMMPS 2Aug2023_update2 through MACE:

    mace convert --code lammps --batch --calc-type MD --method-forcefield UFF4MOF --dimensionality 3 SOD.cif --md-steps 10000 --md-seed 20261113
    mace run --track -n 1 --scratch <base>/md-SOD-10ps-gpu2/scr SOD_md_lmp_nvt298p15K_UFF4MOF.lmp

Result: completed. `stored.json`: the materials.db values the GUI showed (equal). Files: `../MANIFEST.json`.
