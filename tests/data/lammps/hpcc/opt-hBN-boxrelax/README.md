# opt-hBN-boxrelax

HPCC run `hBN_ff_lmp_opt_UFF4MOF_boxrelax` on dev-amd24 at 2026-11-13T22:14:11Z (F_P1 `71e0c646e`), LAMMPS 2Aug2023_update2 through MACE:

    mace convert --code lammps --batch --calc-type OPT --method-forcefield UFF4MOF --dimensionality 2 hBN.cif --lammps-box-relax
    mace run --track -n 4 --scratch <base>/opt-hBN-boxrelax/scr hBN_ff_lmp_opt_UFF4MOF_boxrelax.lmp

Result: completed. `stored.json`: the materials.db values the GUI showed (equal). Files: `../MANIFEST.json`.
