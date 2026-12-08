# md-diamond-10ps

HPCC run `diamond_md_lmp_nvt298p15K_UFF4MOF` on dev-amd24 at 2026-11-13T22:23:32Z (F_P1 `71e0c646e`), LAMMPS 2Aug2023_update2 through MACE:

    mace convert --code lammps --batch --calc-type MD --method-forcefield UFF4MOF --dimensionality 3 diamond.cif --md-steps 10000 --md-seed 20261113
    mace run --track -n 4 --scratch <base>/md-diamond-10ps/scr diamond_md_lmp_nvt298p15K_UFF4MOF.lmp

Result: completed. `stored.json`: the materials.db values the GUI showed (equal). Files: `../MANIFEST.json`.
