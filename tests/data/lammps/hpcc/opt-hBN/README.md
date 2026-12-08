# opt-hBN

HPCC run `hBN_ff_lmp_opt_UFF4MOF` on dev-amd24 at 2026-11-13T22:13:39Z (F_P1 `71e0c646e`), LAMMPS 2Aug2023_update2 through MACE:

    mace convert --code lammps --batch --calc-type OPT --method-forcefield UFF4MOF --dimensionality 2 hBN.cif
    mace run --track -n 4 --scratch <base>/opt-hBN/scr hBN_ff_lmp_opt_UFF4MOF.lmp

Result: completed. `stored.json`: the materials.db values the GUI showed (equal). Files: `../MANIFEST.json`.
