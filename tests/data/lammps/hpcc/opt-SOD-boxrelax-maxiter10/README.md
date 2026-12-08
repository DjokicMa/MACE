# opt-SOD-boxrelax-maxiter10

HPCC run `SOD_ff_lmp_opt_UFF4MOF_boxrelax` on dev-amd24 at 2026-11-13T22:14:18Z (F_P1 `71e0c646e`), LAMMPS 2Aug2023_update2 through MACE:

    mace convert --code lammps --batch --calc-type OPT --method-forcefield UFF4MOF --dimensionality 3 SOD.cif --lammps-box-relax --min-max-steps 10
    mace run --track -n 4 --scratch <base>/opt-SOD-boxrelax-maxiter10/scr SOD_ff_lmp_opt_UFF4MOF_boxrelax.lmp

Result: failed / MIN_MAXITER. `stored.json`: the materials.db values the GUI showed (equal). Files: `../MANIFEST.json`.
