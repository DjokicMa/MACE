# LAMMPS runs on MSU HPCC through MACE (gate H-L)

Real LAMMPS 2Aug2023_update2 runs made through `mace convert --code lammps` and `mace run --track` on HPCC dev nodes on 2026-11-13, from F_P1 `71e0c646e`; trimmed by PL-HP1's rules (each file at most 64 KiB, gzip with mtime 0 above 8 KiB, thermo blocks above 12 rows thinned to 11 rows after a `MACE fixture trim:` line, dumps to at most 11 frames or the first and last). `MANIFEST.json` lists every file of each run with its raw size and sha256, what was trimmed, `same_as` for a file byte-identical to one stored in another run, and `dropped` with the reason. Each run folder has a README with its commands and `stored.json`, the materials.db values the GUI showed for it.

| Run folder | Run name | Node | materials.db status |
|---|---|---|---|
| `md-SOD-10ps` | `SOD_md_lmp_nvt298p15K_UFF4MOF` | dev-amd24 | completed |
| `md-SOD-10ps-gpu2` | `SOD_md_lmp_nvt298p15K_UFF4MOF` | dev-amd24-h200 | completed |
| `md-diamond-10ps` | `diamond_md_lmp_nvt298p15K_UFF4MOF` | dev-amd24 | completed |
| `opt-EC` | `EC_ff_lmp_opt_UFF4MOF` | dev-amd24 | completed |
| `opt-SOD` | `SOD_ff_lmp_opt_UFF4MOF` | dev-amd24 | completed |
| `opt-SOD-boxrelax-maxiter10` | `SOD_ff_lmp_opt_UFF4MOF_boxrelax` | dev-amd24 | failed / MIN_MAXITER |
| `opt-diamond` | `diamond_ff_lmp_opt_UFF4MOF` | dev-amd24 | completed |
| `opt-diamond-boxrelax` | `diamond_ff_lmp_opt_UFF4MOF_boxrelax` | dev-amd24 | completed |
| `opt-hBN` | `hBN_ff_lmp_opt_UFF4MOF` | dev-amd24 | completed |
| `opt-hBN-boxrelax` | `hBN_ff_lmp_opt_UFF4MOF_boxrelax` | dev-amd24 | completed |
| `opt-polyacetylene` | `polyacetylene_ff_lmp_opt_UFF4MOF` | dev-amd24 | completed |
| `sp-EC` | `EC_ff_lmp_sp_UFF4MOF` | dev-amd24 | completed |
| `sp-EC-noscratch` | `EC_ff_lmp_sp_UFF4MOF` | dev-amd24 | completed |
| `sp-SOD` | `SOD_ff_lmp_sp_UFF4MOF` | dev-amd24 | completed |
| `sp-diamond` | `diamond_ff_lmp_sp_UFF4MOF` | dev-amd24 | completed |
| `sp-hBN` | `hBN_ff_lmp_sp_UFF4MOF` | dev-amd24 | completed |
| `sp-polyacetylene` | `polyacetylene_ff_lmp_sp_UFF4MOF` | dev-amd24 | completed |
