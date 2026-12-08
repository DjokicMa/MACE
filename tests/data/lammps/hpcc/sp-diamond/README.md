# sp-diamond

HPCC run `diamond_ff_lmp_sp_UFF4MOF` on dev-amd24 at 2026-11-13T22:12:45Z (F_P1 `71e0c646e`), LAMMPS 2Aug2023_update2 through MACE:

    mace convert --code lammps --batch --calc-type SP --method-forcefield UFF4MOF --dimensionality 3 diamond.cif
    mace run --track -n 4 --scratch <base>/sp-diamond/scr diamond_ff_lmp_sp_UFF4MOF.lmp

Result: completed. `stored.json`: the materials.db values the GUI showed (equal). Files: `../MANIFEST.json`.
