# opt-diamond-boxrelax

HPCC run `diamond_ff_lmp_opt_UFF4MOF_boxrelax` on dev-amd24 at 2026-11-13T22:14:03Z (F_P1 `71e0c646e`), LAMMPS 2Aug2023_update2 through MACE:

    mace convert --code lammps --batch --calc-type OPT --method-forcefield UFF4MOF --dimensionality 3 diamond.cif --lammps-box-relax
    mace run --track -n 4 --scratch <base>/opt-diamond-boxrelax/scr diamond_ff_lmp_opt_UFF4MOF_boxrelax.lmp

Result: completed. `stored.json`: the materials.db values the GUI showed (equal). Files: `../MANIFEST.json`.
