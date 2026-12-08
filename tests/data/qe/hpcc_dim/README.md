# Real pw.x runs of molecules, ESM slabs and charged cells through MACE on MSU HPCC (MACE 1.2.0 development, 2026-11-15)

Every folder here is one run made through MACE itself: the input written by `mace convert --code qe --batch
<structure> ...` (one hand-edited input, named below), run by `mace run --track -n 8 <input>` on a development node
(`dev-amd20`) or submitted by `mace submit --track --exclude-amd20 <input>` to SLURM (a buy-in account, 8 tasks), with
`QuantumESPRESSO/7.4.1-foss-2023b` (`Program PWSCF v.7.4.1`), MPI only, pools as MACE chose them. The pseudopotentials
are MACE's bundled PseudoDojo NC SR PBE v0.4.1 table; no UPF file is stored here, only the `<name>.pseudo.sha256` lists
MACE wrote. The structures: ethylene carbonate (EC) from `tests/data/qe/F26_ec_mt_vac20` in a 10 Å P1 CIF (as
`tests/data/qe/hpcc/ec_0d_*`), O₂ at 1.21 Å, NH₄⁺ (Td, N-H 1.03 Å), the suite's hBN monolayer, an AA' hBN bilayer
3.33 Å apart given in the middle of a 20 Å cell, and the MgO rock-salt 2 × 2 × 2 conventional supercell (a = 4.212 Å)
with one O removed (63 atoms); each built as `tests/test_qe_dim.py` and `tests/test_qe_charged_cells.py` build them.

What each folder keeps (names as MACE wrote them): `<name>.pwi`, `<name>.mace.json`, `<name>.pseudo.sha256`,
`<name>.pwo` (pw.x's output with MACE's job-script lines at the end) and `<name>.xml.gz` (`data-file-schema.xml`,
gzipped). Trims (the rules of `tests/data/qe/hpcc`): an output over 24 KiB loses the eigenvalue listing of every SCF
but the last (one marker line each); the scratch prefix of absolute paths reads `<scratch>`; an output still over
64 KiB is stored whole, gzipped (`mgo_vo2_mp`). `MANIFEST.json` gives per file its size here, the untrimmed size and
sha256 and the trim.

| folder | run | pw.x's deciding lines |
|---|---|---|
| `ec_mt_pbe` | EC, 0D, PBE, Martyna-Tuckerman (MACE's 0D default), its E6 box | `!` -139.97123760 Ry (= `hpcc/ec_0d_mt_vac20`; the input is byte-equal to it) |
| `ec_mt_relax` | EC, 0D, `--calc-type OPT`, PBE-D3(BJ), MT (`relax`: the box is not relaxed), `mace run --timeout 1:50:00` | `Stress calculation not meaningful in isolated systems`, `bfgs converged in 6 scf cycles and 4 bfgs steps`, `Final energy = -139.9869747532 Ry` |
| `o2_mt` | O₂, 0D, PBE, MT | `total magnetization = 2.00 Bohr mag/cell` (the triplet), `!` -65.83479430 Ry |
| `hbn_esm` | hBN, 2D, PBE, `--qe-assume-isolated esm` (layer at z = 0, `esm_bc = 'bc1'`) | `Boundary Conditions: Vacuum-Slab-Vacuum`, `!` -26.81666428 Ry |
| `hbn_2d_sp` | the same with the 2D default (`assume_isolated = '2D'`) | `The code is running with the 2D cutoff`, `!` -26.81666427 Ry |
| `bilayer_esm` | the bilayer given mid-cell, ESM (fractional z of both signs) | `Boundary Conditions: Vacuum-Slab-Vacuum`, `!` -53.63188950 Ry |
| `ec_mp` | EC, 0D, PBE, `--qe-assume-isolated makov-payne` (a 23.837782 Å cube) | `Makov-Payne correction with Madelung constant = 2.8373`, `!` -139.97142740 Ry, `Total+Makov-Payne energy = -139.97123252 Ry` (stored) |
| `ec_mt_cubic` | `ec_mp`'s input with only `assume_isolated = 'martyna-tuckerman'` (hand-edited; no sidecar; the same pseudopotentials in `./pseudo`) | `!` -139.97123469 Ry (2.2e-6 Ry from the Makov-Payne total in the same cube) |
| `nh4_mt`, `nh4_mt_v15`, `nh4_mt_v25` | NH₄⁺, `--net-charge 1`, MT, 20 / 15 / 25 Å of vacuum | `tot_charge = 1.0`, 8 electrons; `!` -24.99742394 / -24.99742382 / -24.99742388 Ry |
| `nh4_mp` | NH₄⁺, `--net-charge 1`, Makov-Payne in the 20 Å cube | `charge density inside the Wigner-Seitz cell: 8.00000000`, `Makov-Payne correction 0.07085801 Ry (1st order)`, `Total+Makov-Payne energy = -24.99742489 Ry` (stored) |
| `mgo_vo2_mp` | the MgO supercell with one O removed, `--net-charge 2`, `--qe-assume-isolated makov-payne` (SLURM, 42 min) | `Makov-Payne correction 0.71293186 Ry = 9.700 eV (1st order)`, `2.19982569 Ry = 29.930 eV (total)`, `!` -4835.23684422 Ry (stored: the uncorrected total; the Makov-Payne lines are notes) |

The independent references are CRYSTAL23 all-electron runs of the same molecules (`MOLECULE`, aug-cc-pVTZ from the
Basis Set Exchange, which has no g functions for H, C, N and O at this level, `XXLGRID`, `TOLINTEG 9 9 9 11 38`,
`TOLDEE 10`), run through `mace run --track --scratch .mace_scratch`; their outputs are not stored here (the committed
CRYSTAL outputs are counted by tests/test_code_versions.py). NH₄⁺ PBE (10 electrons): `SCF ENDED … E(AU)
-5.6847113231126E+01`, `TOP OF VALENCE BANDS - BAND 5; K 1; EIG -7.6928008E-01 AU` (HOMO -20.9332 eV) and `BOTTOM OF
VIRTUAL BANDS - BAND 6; K 1; EIG -2.5490935E-01 AU` (-6.9364 eV), against pw.x's Γ band 4 -20.9437 eV and band 5
-6.9514 eV in `nh4_mt`. EC HSE06 (ω 0.11): `SCF ENDED … E(AU) -3.4215896356147E+02`, `TOP OF VALENCE BANDS - BAND 23;
K 1; EIG -3.0467824E-01 AU` (-8.2907 eV), `BOTTOM OF VIRTUAL BANDS - BAND 24; K 1; EIG -2.2654036E-02 AU` (-0.6164 eV).
