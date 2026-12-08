# Key results golden (FIX-P456d WO-1)

`key_results_suite.json`: every Key result of the example suite's database, built through `mace_cli`
(`mace examples copy suite`, then `mace analyze --extract-properties suite --db-path suite/materials.db --register
--skip-unchanged`), one row per material, family and method: the material, the family, the method, whether it is the
primary method, the stored key, the value and the calculation type.

`key_results_mixed.json`: the same database with the recorded LAMMPS OPT of diamond
(`tests/data/lammps/hpcc/opt-diamond`) stored as a newer run of diamond (`tests/test_fix_p3d_rows.stage_lammps`).

Both were written from `mace.properties.rows.key_results` at `14ff45264` (INT-P456), before its FREQ families were
handed to `mace.properties.select`, by `agents/fix-p456d1-139b/golden/make_golden.py`. Every cell is the old walker's,
except the thermodynamic cells (families `zpe`, `gibbs`): these hold the value of the material's phonon-DOS
(dispersion) run where it has one (DBV-SPEC section 4.2 step 5: the dispersion run samples the phonons at several k
points, the plain run at Gamma only). One material moves (class VAL-ROUTE, for the verifier), in both files:

| Material | Method | Family | Old walker (plain FREQ run, Gamma only) | Golden (phonon-DOS run, 8 k points) |
|---|---|---|---|---|
| diamond | B3LYP-D3BJ | zpe | 0.256621353996 eV (`2-dense-3d/diamond/FREQ/diamond_freq.out:3888`, E0 EV/CELL) | 0.371162275802 eV (`2-dense-3d/diamond/PHONON_DOS/diamond_phonon_dos.out:2004`, E0 EV/CELL) |
| diamond | B3LYP-D3BJ | gibbs | -2073.730445152482 eV (the same FREQ run) | -2073.618020751445 eV (the same phonon-DOS run) |

hBN, polyacetylene and EC already showed their dispersion run's values (that run ended last); no other cell moves.

Re-recorded at the fix round's V1 (2026-11-21, class A3-D-PRIMARY): only the `primary` flags of EC, diamond, hBN
and polyacetylene move (69 rows in each file), by the primary-method rule of DBV-SPEC section 4.2 step 2 (rung, then
the number of finished runs, then the newest OPT): diamond's primary method is B3LYP-D3BJ, EC's, hBN's and
polyacetylene's HSESOL3C. No material, family, method, key, value or calculation type changed.

Re-pinned at the V1 point of the UI/UX step's wave 2 (2026-11-26, class UXR2-AB-DERIVED row 1): hBN's `m_e`
0.007489765508107333 to 0.6863443469204827 and `m_h` 0.37173577695825555 to 0.5711534662449321, in both files.
The band reader now takes bands 1-6 as occupied from the electron count (12 per cell), so the masses are fitted
at band 6's top and band 7's bottom at K. No other cell changed.

Added at the V1 point of the UI/UX step's wave 3 (2026-11-27, class UXR2-AA-EXT row 5): the `density` Key
result of four single-point runs of the suite, now stored for runs other than optimizations, in both files:
KNbO3_l0 HSESOL3C 4.601 (SP); KNbO3_l1 HSESOL3C 4.601 (SP); diamond_disp HSESOL3C 3.579 (SP); diamond_ref HSESOL3C 3.579 (SP). No other cell changed.

Re-pinned at the end of the UI/UX step's wave 3 (2026-11-27, class UXR2-AA-EXT row 13, S-11): diamond's
`qha_alpha` (B3LYP-D3BJ, `qha_thermal_expansion_298k_per_k`) 1.5712812499999535e-08 to 4.190731249999999e-07
1/K, in both files: the QHA thermal expansion at 298.15 K is now read from CRYSTAL's Grüneisen table, not the
Helmholtz table's last rows. The added density rows above had hidden it (the test compares the keys first).
No other cell changed.

Changed at the UI/UX step's wave 4 (2026-11-28, UXR2-i1, accepted by its verifier; classes UXR2-I-GAP and
UXR2-I-ROWS), in both files: 16 Key results added, the stored band gap (`gap`) or HOMO-LUMO gap
(`homo_lumo_gap`) of a material with no band-structure run, taken from its single point, else its
optimization: EC homo_lumo_gap HSE06-D3BJ 7.610410989344274 (SP); EC_disp homo_lumo_gap HSESOL3C 8.8234 (SP); EC_ref homo_lumo_gap HSESOL3C 8.8283 (SP); KNbO3_l0 gap HSESOL3C 2.7597 (SP); KNbO3_l1 gap HSESOL3C 2.8301 (SP); NiO_afm_R-3m gap PBE 1.006283793684091 (SP); diamond gap HSE06-D3BJ 5.378832053438402 (SP); diamond_disp gap HSESOL3C 4.8526 (SP); diamond_ref gap HSESOL3C 5.2161 (SP); graphene gap PBE 0.0 (SP); hBN gap HSE06-D3BJ 5.756573455314787 (SP); hBN_disp gap HSESOL3C 5.9922 (SP); hBN_ref gap HSESOL3C 5.9855 (SP); polyacetylene gap HSE06-D3BJ 1.221728495352306 (SP); polyacetylene_disp gap HSESOL3C 1.3672 (SP); polyacetylene_ref gap HSESOL3C 0.9224 (SP). Removed: the `pf_max` row of graphene, hBN and polyacetylene (a power factor per
nominal thickness or cross-section is a Key result of bulk crystals only). No other cell changed.

Added at the integration of cut A on F(12) (2026-12-07, class F(12)'s suite additions, its verifier's golden row), in
both files: 28 Key results of the example suite's two materials run in CRYSTAL and in Quantum ESPRESSO, NiO (16)
and CrI3 (12), as `rows.key_results` gives them once the routes and the view read a run's method rung alike (NiO's
primary method HSESOL3C, `primitive_a` 2.94864). The old rows keep their order; no other cell changed.
