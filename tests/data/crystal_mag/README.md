# CRYSTAL NiO with starting spins from CIF site labels (MACE 1.2.0 development validation, MSU HPCC, 2026-11-16)

The two decks `mace convert` wrote from `tests/data/mcif/NiO_afm.cif` (copied as `m117qm_<test>.cif`) with the
options of `handoff_in.options_for` for an SP (MACE's CRYSTAL default: HSE06-D3, POB-TZVP-REV2, spin-polarized; MACE's
k rule), submitted with `mace submit --track --exclude-amd20 --walltime 4:00:00` (SLURM, a buy-in account, 8 tasks, 5G per
CPU, module `CRYSTAL/23-intel-2023a`, "23 v1.0.1"). The outputs are not stored here (the committed CRYSTAL outputs
are counted by tests/test_code_versions.py); their key lines are quoted below.

| deck | switch | job, node, wall | CRYSTAL's lines |
|---|---|---|---|
| `m117qm_cry_nio_afm_…d12` | `--atomspin Ni1=1 --atomspin Ni2=-1`: R-3m (166), `ATOMSPIN` `2` / `1 1 2 -1`, `SHRINK 12 24` | 21179033, skl-162, 5:49 | `ATOMIC SPINS SET TO (ATOM, AT. N., SPIN)` / `1  28 1   2  28-1   3   8 0   4   8 0`; no new-symmetry stop; `== SCF ENDED - CONVERGENCE ON ENERGY E(AU) -3.1667419195700E+03 CYCLES 11`; `TOTAL ENERGY + DISP (AU) -3.1667857894519E+03`; Mulliken `TOTAL ATOMIC SPINS : 1.6939586 -1.6942321 0.0001368 0.0001368`; alpha-beta electrons 0.000000 |
| `m117qm_cry_nio_fm_…d12` | `--atomspin Ni1=1 --atomspin Ni2=1`: Fm-3m (225), one NiO, `ATOMSPIN` `1` / `1 1`, `SHRINK 10 20` | 21179056, 1:55 | `ATOMIC SPINS SET TO` / `1  28 1   2   8 0`; `E(AU) -1.5833668590520E+03 CYCLES 10`; `TOTAL ENERGY + DISP (AU) -1.5833887939930E+03`; Mulliken spins `1.7546482 0.2453518`; alpha-beta electrons 2.000000 |

Per formula unit (Ha): AFM -3166.74191957 / 2 = -1583.37095979, FM -1583.36685905, so E(FM) - E(AFM) = +0.00410074 Ha
(+111.6 meV): the antiferromagnet is lower, as for NiO's AFM-II ground state (Roth, Phys. Rev. 110, 1333 (1958)). The
two decks use MACE's k rule on their own cells (12 and 10), as the brief's runs do. The stored rows (energies,
Mulliken spins) equal the GUI's (`api/properties/run`: 94 rows each, 0 mismatches).
