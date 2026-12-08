<!-- Copy of sections 1, 3, 4 and 10 of .planning/1.1.7/DEFAULTS_DEVIATIONS.md (decision 33), taken 2026-10-29, with the open-question marks removed (gate M1 confirmed them). -->
<!-- tests/test_option_schema.py checks mace/calculations/deviations.py against this copy, and this copy against the planning file when that file is reachable. -->

## 1. How to read this

**The principle (decision 33).** Each new code uses its own manual's defaults. On top of them it makes the same deliberate changes MACE makes to the CRYSTAL23 manual's defaults. Example: CRYSTAL's manual default is closed shell, MACE runs spin-polarized, so QE also runs spin-polarized (`nspin=2`, although INPUT_PW's default is 1). A tolerance MACE tightens by a factor is tightened by the same factor in the new code, applied to that code's own default.

**One row = one `Deviation`** (`contracts/CODES.md` §9), keyed by `(setting, calc_kind, tier)`. Each row has one of four kinds:
- `none`: MACE writes the CRYSTAL manual's value. A new code uses its own manual default. These rows are listed so the vocabulary is complete.
- `factor`: MACE tightens (or loosens) a manual number. `factor` = MACE value / manual value, as a linear ratio. CRYSTAL's `TOLDEE n` means 10⁻ⁿ Ha, so TOLDEE 7 against the manual's 6 is factor 0.1. A new code's default = its manual default × factor, in its own units. Example: `conv_thr` 1e-6 Ry × 0.1 = 1e-7 Ry.
- `switch`: MACE replaces the manual's value with a fixed value: a boolean, a keyword, or a CRYSTAL-only tuple. A new code takes the value itself, converted to its units (e.g. spin-polarized `true` → `nspin=2`).
- `mace_choice`: the manual has no default (the input is required, or the setting has no CRYSTAL counterpart), so MACE chooses one. `value` is either the number or a named policy (`policy:<name>`).

**Tiers.** `Standard`, `Tight`, `VeryTight` are the levels of opt2d12's menus (`d12_constants.py:1245-1255`). The SCF settings (`scf.*`) follow the SCF tolerance menu. The `opt.*` settings follow the optimization convergence menu. A follow-up deck takes its parent's level. `*` means every tier.
**Tiers are Loose, Standard, Tight, VeryTight** (fourth-round B2 "b": a "Loose" tier for every code, CRYSTAL included; its values: fifteenth round Q2, "Approve (Recommended)"). A row's `factor` scales the code's manual default, never Standard's. Loose's SCF uses CRYSTAL23's own defaults, measured on the HPCC: a deck that sets neither keyword runs TOLINTEG 6 6 6 6 12 and TOLDEE 6 for a single point, 7 inside an optimization (the manual's p. 130 entry, 7 7 7 7 14, is wrong: its tables and the program agree on 6 6 6 6 12). So the SP and OPT `scf.energy_tol` Loose rows are `none`, and `scf.integral_tol` at Loose is the switch 6 6 6 6 12. MACE's Standard OPT therefore equals CRYSTAL's defaults, and Standard SCF is one step tighter (TOLINTEG 7 7 7 7 14, an explicit switch, and TOLDEE 7). Loose's optimization is 3× looser than Standard (TOLDEG 0.0009, TOLDEX 0.0036: factor 3) with OPTGEOM TOLDEE 6 (factor 10, one decade looser than the manual's 7); MAXCYCLE stays 800. CRYSTAL accepts an OPTGEOM TOLDEE looser than the SCF's (measured), so nothing is clamped. A preset's SCF TOLDEE can depend on the calculation type (Loose: 6 SP, 7 OPT; `scf_tolerances(level, calc_type)`). Module floors still apply (ELASTIC/EOS/CPHF 10⁻⁸, QHA/PHONOPY 10⁻¹⁰), so those rows equal Standard at Loose. Another code's Loose SCF energy is its own default (QE `conv_thr` 1e-6 Ry; third-round B9). opt2d12 and cif2d12 offer Loose as level 0 (the other levels keep their numbers), the workflow planner as level 4 (its 0 keeps the previous step's values); FREQ offers no Loose. In LAMMPS only `min.force_tol` is tiered (its OPT force tolerance, `--min-tier`); the other `min.*` rows are untiered.

**Lookup order (for P1-C).** An exact `calc_kind` beats `*`. Within that, an exact `tier` beats `*`. Example: `(scf.integral_tol, FREQ, *)` wins over `(scf.integral_tol, *, Standard)` for a FREQ deck.

**Units.** `value` is in MACE's internal units (SPEC §5.5: Å, eV, eV/Å, GPa, μB, fs, ps, K). There are two exceptions. CRYSTAL-only tuples (TOLINTEG exponents, buffer words) are written in CRYSTAL's terms because no other code reads them. Counts carry no unit. `value` is empty for `factor` and `none` rows.

**Where the numbers come from.** `crystal23_manual` gives the keyword, the value and the PDF page. `mace_crystal` gives MACE's value, the constant behind it, and a golden case where the value appears in a written deck. The golden labels used in the table are:

| label | golden item | case id |
|---|---|---|
| [D] | 1 | `suite__2-dense-3d__diamond__OPT__diamond_opt.cif@defaults` |
| [F] | 1 | `suite__2-dense-3d__diamond__OPT__diamond_opt.cif@cfg-freq_analysis` |
| [H] | 1 | `suite__2-dense-3d__diamond__OPT__diamond_opt.cif@cfg-high_accuracy_sp` |
| [M] | 1 | `suite__2-dense-3d__diamond__OPT__diamond_opt.cif@cfg-metallic_system` |
| [B] | 1 | `CIFs__1LiFSI-1DEC-conf1_MOLECULE_OPT_symm_HSESOL3C_SOLDEF2MSVP_opt_HSESOL3C_optimized.cif@defaults` |
| [BA] | 3 | `suite__2-dense-3d__diamond__SP__diamond_sp.out@BAND_auto` |
| [DD] | 3 | `suite__2-dense-3d__diamond__SP__diamond_sp.out@DOSS` |
| [DW] | 3 | `SP__4LG_FSI_2x2_AA_graphene_opt_sp.out@DOSS` |
| [TR] | 3 | `suite__1-porous__SOD__OPT__SOD_opt.out@TRANSPORT_standard` |
| [CP] | 3 | `suite__2-dense-3d__diamond__SP__diamond_sp.out@CHARGE+POTENTIAL` |
| [OR] | 3 | `suite__2-dense-3d__diamond__SP__diamond_sp.out@ORBITALS` |

The values were checked against the item-1 and item-3 goldens. All 267 `@defaults` decks of item 1 agree on every SCF/OPT value listed here. No cached item-2 decks (the opt2d12 follow-ups) exist on disk, so the follow-up rows (ELASTIC, EOS, QHA, CPHF, PHONOPY) cite the constant and its caller instead of a deck. R68's test should check them against the item-2 goldens when those are regenerated.

## 3. The table

| setting | calc_kind | tier | kind | value | factor | crystal23_manual | mace_crystal | reason | source |
|---|---|---|---|---|---|---|---|---|---|
| scf.energy_tol | SP | Standard | factor |  | 0.1 | TOLDEE 6 (10⁻⁶ Ha, SCF single point), p. 130 | TOLDEE 7 (10⁻⁷ Ha), `SCF_TOLERANCE_PRESETS["1"]` d12_constants.py:1252; same SCF block as [D] (the preset does not depend on the calc type) | MACE's Standard SCF level is one decade tighter than the manual's SP default. | d12_constants.py:1251-1255; manual p. 130 |
| scf.energy_tol | SP | Tight | factor |  | 0.001 | TOLDEE 6, p. 130 | TOLDEE 9, `SCF_TOLERANCE_PRESETS["2"]` d12_constants.py:1253 (no golden deck uses Tight) | Tight SCF level, three decades tighter. | d12_constants.py:1253; manual p. 130 |
| scf.energy_tol | SP | VeryTight | factor |  | 1e-05 | TOLDEE 6, p. 130 | TOLDEE 11, `SCF_TOLERANCE_PRESETS["3"]` d12_constants.py:1254; [H] | Very tight SCF level, five decades tighter. | d12_constants.py:1254; manual p. 130 |
| scf.energy_tol | OPT | Standard | none |  |  | TOLDEE 7 (geometry optimization OPTGEOM), p. 130 | TOLDEE 7, `SCF_TOLERANCE_PRESETS["1"]` d12_constants.py:1252; [D] | MACE's Standard equals the manual's OPTGEOM default. | d12_constants.py:1252; manual p. 130 |
| scf.energy_tol | OPT | Tight | factor |  | 0.01 | TOLDEE 7, p. 130 | TOLDEE 9, d12_constants.py:1253 (no golden deck uses Tight) | Tight SCF level, two decades tighter than the OPTGEOM default. | d12_constants.py:1253; manual p. 130 |
| scf.energy_tol | OPT | VeryTight | factor |  | 0.0001 | TOLDEE 7, p. 130 | TOLDEE 11, d12_constants.py:1254 | Very tight SCF level, four decades tighter. | d12_constants.py:1254; manual p. 130 |
| scf.energy_tol | FREQ | * | factor |  | 0.1 | TOLDEE 10 (FREQCALC), p. 130 | TOLDEE 11, `FREQ_SCF_LEVEL = "3"` d12_constants.py:1258 and `DEFAULT_FREQ_SETTINGS` d12_calc_freq.py:111; [F] | Every FREQ deck runs the Very tight SCF level. | d12_constants.py:1258; d12_calc_freq.py:111; manual pp. 130, 213 |
| scf.energy_tol | ELASTIC | Standard | none |  |  | TOLDEE 8 (ELASTCON), pp. 130, 291 | TOLDEE max(parent 7, 8) = 8, `MODULE_TOLDEE` d12_calc_elastic.py:50 via `scf_tolerances_for` :638 | The module floor equals the manual's module default. | d12_calc_elastic.py:50, :638; manual pp. 130, 291 |
| scf.energy_tol | ELASTIC | Tight | factor |  | 0.1 | TOLDEE 8, pp. 130, 291 | TOLDEE 9 (the Tight parent's value is kept above the floor), d12_calc_elastic.py:638 | Follow-ups keep the parent's tighter SCF level. | d12_calc_elastic.py:638; manual p. 291 |
| scf.energy_tol | ELASTIC | VeryTight | factor |  | 0.001 | TOLDEE 8, pp. 130, 291 | TOLDEE 11 (parent), d12_calc_elastic.py:638 | Follow-ups keep the parent's tighter SCF level. | d12_calc_elastic.py:638; manual p. 291 |
| scf.energy_tol | EOS | Standard | none |  |  | TOLDEE 8 (EOS), pp. 130, 285 | TOLDEE 8, `MODULE_TOLDEE` d12_calc_elastic.py:50 | The module floor equals the manual's EOS default. | d12_calc_elastic.py:50; manual pp. 130, 285 |
| scf.energy_tol | EOS | Tight | factor |  | 0.1 | TOLDEE 8, p. 285 | TOLDEE 9 (parent), d12_calc_elastic.py:638 | Follow-ups keep the parent's tighter SCF level. | d12_calc_elastic.py:638; manual p. 285 |
| scf.energy_tol | EOS | VeryTight | factor |  | 0.001 | TOLDEE 8, p. 285 | TOLDEE 11 (parent), d12_calc_elastic.py:638 | Follow-ups keep the parent's tighter SCF level. | d12_calc_elastic.py:638; manual p. 285 |
| scf.energy_tol | CPHF | Standard | factor |  | 0.01 | no CPHF value printed; SP default TOLDEE 6, p. 130 | TOLDEE 8, `MODULE_TOLDEE` d12_calc_elastic.py:50 (CPHF is in `TIGHT_SCF_CALC_TYPES` d12_constants.py:1411) | MACE gives CPHF the 10⁻⁸ floor of the strain modules. | d12_calc_elastic.py:50; d12_constants.py:1411 |
| scf.energy_tol | CPHF | Tight | factor |  | 0.001 | SP default TOLDEE 6, p. 130 | TOLDEE 9 (parent) | Follow-ups keep the parent's tighter SCF level. | d12_calc_elastic.py:638 |
| scf.energy_tol | CPHF | VeryTight | factor |  | 1e-05 | SP default TOLDEE 6, p. 130 | TOLDEE 11 (parent) | Follow-ups keep the parent's tighter SCF level. | d12_calc_elastic.py:638 |
| scf.energy_tol | QHA | Standard | none |  |  | TOLDEE 10 (FREQCALC; QHA computes frequencies), p. 130 | TOLDEE max(parent, 10) = 10, `QHA_TOLDEE` d12_calc_elastic.py:635 | The floor equals the manual's frequency default. | d12_calc_elastic.py:635; manual p. 130 |
| scf.energy_tol | QHA | Tight | none |  |  | TOLDEE 10, p. 130 | TOLDEE max(9, 10) = 10, d12_calc_elastic.py:635 | The floor equals the manual's frequency default. | d12_calc_elastic.py:635 |
| scf.energy_tol | QHA | VeryTight | factor |  | 0.1 | TOLDEE 10, p. 130 | TOLDEE 11 (parent), d12_calc_elastic.py:635 | Follow-ups keep the parent's tighter SCF level. | d12_calc_elastic.py:635 |
| scf.energy_tol | PHONOPY | Standard | factor |  | 0.0001 | no phonopy entry; the displaced supercells are SP+GRADCAL decks, SP default TOLDEE 6, p. 130 | TOLDEE max(parent, 10) = 10, `DEFAULT_TOLDEE` d12_calc_phonopy.py:49 | Phonopy forces need a tight SCF (phonopy's own CRYSTAL template uses 10). | d12_calc_phonopy.py:49; manual p. 130 |
| scf.energy_tol | PHONOPY | Tight | factor |  | 0.0001 | SP default TOLDEE 6, p. 130 | TOLDEE max(9, 10) = 10, d12_calc_phonopy.py:49 | Phonopy forces need a tight SCF. | d12_calc_phonopy.py:49 |
| scf.energy_tol | PHONOPY | VeryTight | factor |  | 1e-05 | SP default TOLDEE 6, p. 130 | TOLDEE 11 (parent), d12_calc_phonopy.py:49 | Follow-ups keep the parent's tighter SCF level. | d12_calc_phonopy.py:49 |
| scf.integral_tol | * | Standard | switch | 7 7 7 7 14 |  | TOLINTEG 6 6 6 6 12 (CRYSTAL23's measured default: a deck without TOLINTEG runs it; the p. 130 entry says 7 7 7 7 14, the tables pp. 96, 169 and the program 6 6 6 6 12) | TOLINTEG 7 7 7 7 14, d12_constants.py:1252; [D] | One step tighter than CRYSTAL23's measured default 6 6 6 6 12. | d12_constants.py:1252; manual pp. 96, 130, 169 |
| scf.integral_tol | * | Tight | switch | 8 8 8 9 24 |  | TOLINTEG 7 7 7 7 14, p. 130 | TOLINTEG 8 8 8 9 24, d12_constants.py:1253 (no golden deck uses Tight) | Tight SCF level; CRYSTAL-only (no pw.x counterpart). | d12_constants.py:1253 |
| scf.integral_tol | * | VeryTight | switch | 9 9 9 11 38 |  | TOLINTEG 7 7 7 7 14, p. 130 | TOLINTEG 9 9 9 11 38, d12_constants.py:1254; [H] | Very tight SCF level; CRYSTAL-only. | d12_constants.py:1254 |
| scf.integral_tol | FREQ | * | switch | 9 9 9 11 38 |  | TOLINTEG 7 7 7 7 14, p. 130 | TOLINTEG 9 9 9 11 38, d12_calc_freq.py:111; [F] | Every FREQ deck runs the Very tight SCF level. | d12_calc_freq.py:111; d12_constants.py:1258 |
| scf.max_cycles | * | * | factor |  | 16 | MAXCYCLE 50, p. 119 (also p. 97) | MAXCYCLE 800, `DEFAULT_SETTINGS["maxcycle"]` d12_constants.py:1754 and `SCF_MAXCYCLE_FALLBACK` :1424; [D] | A cap high enough that hybrid spin-polarized SCFs are never cut off. | d12_constants.py:1424, :1754; manual p. 119 |
| scf.max_cycles_floor | FREQ | * | mace_choice | 200 |  | none (MAXCYCLE 50, p. 119) | max(parent MAXCYCLE, 200), `TIGHT_SCF_MIN_MAXCYCLE` d12_constants.py:1410, `tight_scf_maxcycle` :1427 (not reached by the 800 default) | A tighter SCF than the parent's needs more cycles (graphene FREQ stopped at 100). | d12_constants.py:1405-1411 |
| scf.max_cycles_floor | ELASTIC | * | mace_choice | 200 |  | none (MAXCYCLE 50, p. 119) | `TIGHT_SCF_MIN_MAXCYCLE` d12_constants.py:1410 | As for FREQ. | d12_constants.py:1410-1411 |
| scf.max_cycles_floor | EOS | * | mace_choice | 200 |  | none (MAXCYCLE 50, p. 119) | `TIGHT_SCF_MIN_MAXCYCLE` d12_constants.py:1410 | As for FREQ. | d12_constants.py:1410-1411 |
| scf.max_cycles_floor | QHA | * | mace_choice | 200 |  | none (MAXCYCLE 50, p. 119) | `TIGHT_SCF_MIN_MAXCYCLE` d12_constants.py:1410 | As for FREQ. | d12_constants.py:1410-1411 |
| scf.max_cycles_floor | CPHF | * | mace_choice | 200 |  | none (MAXCYCLE 50, p. 119) | `TIGHT_SCF_MIN_MAXCYCLE` d12_constants.py:1410 | As for FREQ. | d12_constants.py:1410-1411 |
| scf.max_cycles_floor | PHONOPY | * | mace_choice | 200 |  | none (MAXCYCLE 50, p. 119) | `TIGHT_SCF_MIN_MAXCYCLE` d12_constants.py:1410 | As for FREQ. | d12_constants.py:1410-1411 |
| scf.mixing_fraction | * | * | none |  |  | FMIXING 30 (IPMIX, % of the previous Fock/KS matrix), p. 110 (the summary tables pp. 97, 169 print 0) | FMIXING 30, `DEFAULT_SETTINGS["fmixing"]` d12_constants.py:1755; [D] | MACE writes the manual's current default explicitly. | d12_constants.py:1755; manual p. 110 |
| scf.mixing_method | * | * | none |  |  | DIIS on by default (Γ-point DIIS), p. 101 | DIIS, `DEFAULT_SETTINGS["scf_method"]` d12_constants.py:1760; [D] | MACE writes the manual's default explicitly. | d12_constants.py:1760; manual p. 101 |
| scf.diis_history | * | * | mace_choice | 100 |  | HISTDIIS: no default printed, p. 101 | HISTDIIS 100, `write_scf_settings(histdiis=100)` d12_writer.py:454, :641; [D] | Long-standing MACE value; CRYSTAL-only. | d12_writer.py:454-498, :641 |
| scf.level_shift | * | * | none |  |  | LEVSHIFT: none, pp. 97, 118 | none written (`levshift=None`), d12_writer.py:450, :646; [D] has no LEVSHIFT | MACE writes no level shifter unless asked. | d12_writer.py:646 |
| scf.smearing | * | * | none |  |  | SMEAR: none, pp. 97, 126 | none written in default decks (all 267 [D]-type decks); only presets add it ([M]: 0.02 Ha) | Smearing only on request or in the metallic preset. | d12_writer.py:590-593 |
| scf.smearing_width | * | * | mace_choice | 0.272114 |  | SMEAR WIDTH: required, no default, p. 126 | 0.01 Ha when smearing is switched on without a width, d12_interactive.py:862 (not in default decks) | The width used when smearing is requested and no width is given. | d12_interactive.py:862 |
| scf.initial_guess | * | * | none |  |  | superposition of atomic densities (GUESSPAT), pp. 97, 115 | no GUESSP in new decks (`guessp=False`), d12_writer.py:447; carried only from a parent, CRYSTALOptToD12.py:1645-1647; [D] | MACE starts from the manual's atomic guess. | d12_writer.py:447, :596-608 |
| scf.direct | * | * | none |  |  | SCFDIR on by default since CRYSTAL14, p. 123 | SCFDIR written, d12_writer.py:610; [D] | MACE writes the manual's default explicitly. | d12_writer.py:610; manual p. 123 |
| scf.bipolar_buffer | * | * | switch | 110000000 |  | BIPOSIZE 4000000, EXCHSIZE 4000000 words, pp. 100, 106 | BIPOSIZE and EXCHSIZE 110000000 above 5 atoms, d12_writer.py:612-625; [B] | Avoids bipolar-buffer I/O on larger cells; CRYSTAL-only. | d12_writer.py:612-625 |
| spin.polarized | * | * | switch | true |  | restricted (no SPIN), p. 140 | SPIN, `DEFAULT_SETTINGS["spin_polarized"]` d12_constants.py:1751; [D] | Spin-polarized stays the default. | d12_constants.py:1751; manual p. 140 |
| spin.lock | * | * | none |  |  | SPINLOCK: none, pp. 97, 129 | none written (`spinlock=None`), d12_writer.py:442; [D] | The moment floats unless asked. | d12_writer.py:442 |
| spin.initial_moment | * | * | mace_choice | 0.1 |  | n/a (no ATOMSPIN by default, p. 99) | n/a: MACE writes no ATOMSPIN; [D] | A new code whose manual starts non-magnetic (pw.x `starting_magnetization` 0) needs a seed moment to honor spin.polarized (PQ Q6). | phases/PQ.md Q6; INPUT_PW starting_magnetization |
| spin.float_smearing | * | * | mace_choice | 0.068028 |  | n/a (UHF aufbau fills α and β with integer occupations and lets the moment float, p. 34) | n/a: no CRYSTAL deck needs it | pw.x refuses nspin=2 with fixed occupations unless tot_magnetization is set; a small smearing lets the moment float. | qe-7.4.1 PW/src/input.f90:770-787 |
| method.functional | * | * | switch | HSE06 |  | no DFT block: RHF, p. 93; in DFT: HF exchange, no correlation, p. 134 | HSE06, `DEFAULT_SETTINGS["functional"]` d12_constants.py:1744; [D] | MACE's default method is the screened hybrid HSE06. | d12_constants.py:1744 |
| method.dispersion | * | * | switch | D3BJ |  | none; when D3 is requested, BJ damping and no three-body term, p. 150 | `-D3` suffix (HSE06-D3), `DEFAULT_SETTINGS["dispersion"]` d12_constants.py:1749; [D] | D3 on by default, in CRYSTAL's own D3 form (BJ, two-body). | d12_constants.py:1749; manual p. 150 |
| basis.set | * | * | mace_choice | POB-TZVP-REV2 |  | none (the basis is required input) | POB-TZVP-REV2, `DEFAULT_SETTINGS["basis_set"]` d12_constants.py:1745; [D] | Triple-zeta solid-state basis; CRYSTAL-only (pseudopotential families are per code, PQ Q16). | d12_constants.py:1745 |
| basis.pw_cutoff | SP | * | mace_choice | hint:normal |  | n/a (Gaussian basis) | n/a | INPUT_PW has no `ecutwfc` default; the pseudo family's `normal` hint (PQ Q9). | phases/PQ.md Q9 |
| basis.pw_cutoff | OPT | * | mace_choice | hint:high |  | n/a (Gaussian basis) | n/a | Cell relaxation (the FULLOPTG analogue) needs the `high` hint (PQ Q9). | phases/PQ.md Q9 |
| basis.pw_density_dual | * | * | mace_choice | 8 |  | n/a (Gaussian basis) | n/a | INPUT_PW's `ecutrho` default, 4 × `ecutwfc`, suits norm-conserving files; ultrasoft files need "8 to 12 times" `ecutwfc` (INPUT_PW), so MACE writes 8 × for ultrasoft/PAW files (only a user folder has them: the bundled PseudoDojo tables are norm-conserving). | INPUT_PW ecutrho (qe-7.4.1 INPUT_PW.def:853-863); QE_PARITY E8-E9; mace/codes/qe/pseudo.py NOTE_DUAL_US_PAW |
| dft.grid | * | * | none |  |  | XLGRID for LDA, GGA and hybrid functionals; XXXLGRID for meta-GGAs, HUGEGRID for SCAN-based ones (pp. 96, 146, 213) | XLGRID, `DEFAULT_SETTINGS["dft_grid"]` d12_constants.py:1747; no grid keyword for a meta-GGA (`default_grid_for`); [D] | MACE writes the manual's default: XLGRID explicitly, and no grid keyword for a meta-GGA, so CRYSTAL picks its own larger grid. | d12_constants.py:1747, `default_grid_for`; manual pp. 96, 146 |
| output.mulliken | * | * | switch | true |  | PPAN: no, p. 98 (keyword p. 122) | PPAN written in every deck, d12_writer.py:652; [D] | Mulliken charges feed MACE's extracted properties; CRYSTAL-only. | d12_writer.py:652 |
| kmesh.density | * | * | mace_choice | policy:scf_density |  | SHRINK IS required, no default, p. 124 | rule A: smallest k with 40 < k·L < 80 Å, L ≥ 40 Å gives 1, fallback 12, `generate_k_points` d12_constants.py:3077-3147; [D] SHRINK 12 24 | MACE's k density rule, applied to every code (PQ Q5). | d12_constants.py:3077-3147 |
| kmesh.gilat_ratio | * | * | mace_choice | 2 |  | SHRINK ISP required, no default, p. 124 | ISP = 2·IS, d12_writer.py:546-585; [D] SHRINK 12 24 | Denser Gilat net for the Fermi level; CRYSTAL-only. | d12_writer.py:546-585 |
| kmesh.property_mesh | DOSS | * | mace_choice | policy:parent_is |  | NEWK IS required, p. 346 | NEWK = the parent's IS and ISP (rule B); [DD] NEWK 12 24 | Property meshes inherit the SCF mesh. | Crystal_d3/CRYSTALOptToD3.py (NEWK); blueprint §3.3 rule B |
| transport.k_spacing | TRANSPORT | Standard | mace_choice | {3: 0.064, 2: 0.015, 1: 0.009} |  | NEWK IS required, p. 346 | `TRANSPORT_K_STANDARD` d3_config.py:363 (1/Å, 2π included), never below the parent's IS; [TR] NEWK 16 32 | Measured on HPCC: σ within 5% and S within 5 µV/K of the densest run (rule C). | d3_config.py:355-366 |
| transport.k_spacing | TRANSPORT | VeryTight | mace_choice | {3: 0.045, 2: 0.010, 1: 0.006} |  | NEWK IS required, p. 346 | `TRANSPORT_K_FINE` d3_config.py:364 (the "fine" preset) | The fine preset (rule C). | d3_config.py:364-365 |
| opt.grad_rms_tol | OPT | Standard | none |  |  | TOLDEG 0.0003 Ha/bohr (RMS), p. 189 | TOLDEG 0.0003, `OPT_CONVERGENCE_PRESETS["1"]` d12_constants.py:1246; [D] | MACE's Standard equals the manual. | d12_constants.py:1246; manual p. 189 |
| opt.grad_rms_tol | OPT | Tight | factor |  | 0.3333333333333333 | TOLDEG 0.0003, p. 189 | TOLDEG 0.0001, d12_constants.py:1247 | Tight optimization level, 3× tighter. | d12_constants.py:1247 |
| opt.grad_rms_tol | OPT | VeryTight | factor |  | 0.1 | TOLDEG 0.0003, p. 189 | TOLDEG 0.00003, d12_constants.py:1248 | Very tight optimization level, 10× tighter. | d12_constants.py:1248 |
| opt.disp_rms_tol | OPT | Standard | none |  |  | TOLDEX 0.0012 bohr (RMS), p. 189 | TOLDEX 0.0012, d12_constants.py:1246; [D] | MACE's Standard equals the manual. | d12_constants.py:1246; manual p. 189 |
| opt.disp_rms_tol | OPT | Tight | factor |  | 0.3333333333333333 | TOLDEX 0.0012, p. 189 | TOLDEX 0.0004, d12_constants.py:1247 | Tight optimization level, 3× tighter. | d12_constants.py:1247 |
| opt.disp_rms_tol | OPT | VeryTight | factor |  | 0.1 | TOLDEX 0.0012, p. 189 | TOLDEX 0.00012, d12_constants.py:1248 | Very tight optimization level, 10× tighter. | d12_constants.py:1248 |
| opt.energy_tol | OPT | Standard | none |  |  | OPTGEOM TOLDEE 7 (10⁻⁷ Ha between steps), p. 189 | OPTGEOM TOLDEE 7, d12_constants.py:1246; [D] | MACE's Standard equals the manual. | d12_constants.py:1246; manual p. 189 |
| opt.energy_tol | OPT | Tight | factor |  | 0.1 | OPTGEOM TOLDEE 7, p. 189 | OPTGEOM TOLDEE 8, d12_constants.py:1247 | Tight optimization level, 10× tighter. | d12_constants.py:1247 |
| opt.energy_tol | OPT | VeryTight | factor |  | 0.01 | OPTGEOM TOLDEE 7, p. 189 | OPTGEOM TOLDEE 9, d12_constants.py:1248 | Very tight optimization level, 100× tighter. | d12_constants.py:1248 |
| opt.max_steps | OPT | * | factor |  | 8 | OPTGEOM MAXCYCLE 100, pp. 189, 195 | OPTGEOM MAXCYCLE 800, `OPT_CONVERGENCE_PRESETS` d12_constants.py:1246-1248; [D] | Large cells and soft modes need more steps than 100. | d12_constants.py:1246-1248; manual p. 195 |
| opt.cell_relax | OPT | * | none |  |  | FULLOPTG (atoms and cell) is the default since CRYSTAL14, pp. 188, 191 | FULLOPTG, `DEFAULT_OPT_SETTINGS["type"]` d12_constants.py:1727; [D] | MACE writes the manual's default explicitly. | d12_constants.py:1727; manual p. 188 |
| opt.trust_radius_max | OPT | * | none |  |  | MAXTRADIUS: infinite by default, p. 208 | none written; [D] | MACE keeps the manual's step control. | manual p. 208 |
| freq.numderiv | FREQ | * | none |  |  | NUMDERIV: no bracketed default, p. 218; 91/91 corpus FREQ runs without it print SINGLE DISPLACEMENT, so 1 | NUMDERIV omitted unless asked; [F] has none | MACE keeps the manual's one-sided difference. | d12_calc_freq.py:344-350; manual p. 218 |
| freq.step | FREQ | * | none |  |  | STEPSIZE 0.003 Å, p. 218 | none written; [F] | MACE keeps the manual's step. | manual p. 218 |
| freq.intensities | FREQ | * | none |  |  | INTENS off by default, p. 213 | off unless asked (basic template asks with default "no"), d12_calc_freq.py:353-357; templates may turn it on ([F] is a preset with INTENS) | MACE keeps the manual's default. | d12_calc_freq.py:353-357; manual p. 213 |
| elastic.numderiv | ELASTIC | * | none |  |  | ELASTCON NUMDERIV 3, p. 291 | none written (`DEFAULTS["numderiv"]` d12_calc_elastic.py:135 is "written nowhere") | MACE keeps the manual's default. | d12_calc_elastic.py:134-145; manual p. 291 |
| elastic.strain_step | ELASTIC | * | none |  |  | ELASTCON STEPSIZE 0.01, p. 291 | none written, d12_calc_elastic.py:135 | MACE keeps the manual's default. | d12_calc_elastic.py:135; manual p. 291 |
| eos.volume_range | EOS | * | none |  |  | EOS RANGE 0.92 1.08 6, p. 284 | none written (`DEFAULTS["range"]` d12_calc_elastic.py:140) | MACE keeps the manual's default. | d12_calc_elastic.py:140; manual p. 284 |
| phonopy.displacement | PHONOPY | * | mace_choice | 0.01 |  | n/a (phonopy is not part of CRYSTAL; FREQCALC STEPSIZE 0.003 Å, p. 218, is a different scheme) | 0.01 Å, `DEFAULT_AMPLITUDE` d12_calc_phonopy.py:51 (phonopy's own default) | Phonopy's default displacement. | d12_calc_phonopy.py:51 |
| phonopy.supercell_min_length | PHONOPY | * | mace_choice | 10.0 |  | n/a | 10.0 Å, `SUGGESTED_LENGTH` d12_calc_phonopy.py:54 | Each supercell vector at least 10 Å. | d12_calc_phonopy.py:54 |
| band.points | BAND | * | mace_choice | 1000 |  | BAND NSUB required, p. 309 | 1000 points along the path, CRYSTALOptToD3.py:966; [BA] `6 8 1000 1 36 1 0` | Smooth bands at modest cost. | CRYSTALOptToD3.py:966, :1009, :1030 |
| band.path | BAND | * | mace_choice | auto |  | BAND path required, p. 309 | `path = "auto"` (SeeK-path), d3_config.py:920; [BA] | Standard k path per space group. | d3_config.py:572, :920 |
| doss.step | DOSS | * | mace_choice | 0.02 |  | DOSS NPT required, p. 320 | 0.02 eV, `DOSS_DEFAULT_STEP_EV` d3_config.py:50; [DW] 1750 points over 35 eV | The Standard resolution. | d3_config.py:45-58 |
| doss.window | DOSS | * | mace_choice | -20.0 15.0 |  | DOSS INZB/IFNB or BMI/BMA required, p. 320 | −20…15 eV around E_F above 5000 points, `DOSS_DEFAULT_WINDOW_EV` d3_config.py:67; [DW] `-1 -1` with BMI/BMA | The valence band and low conduction bands without the core levels. | d3_config.py:59-67 |
| doss.projection | DOSS | * | mace_choice | element-shell |  | DOSS NPRO required, p. 320 | per element and shell type plus the total; [DD] four projections (C S, P, D, all) | Projections the GUI's PDOS panel shows. | Crystal_d3/CRYSTALOptToD3.py (DOSS) |
| transport.temperature | TRANSPORT | * | mace_choice | 100 800 50 |  | BOLTZTRA TRANGE mandatory, p. 314 | `temperature_range` (100, 800, 50) K, CRYSTALOptToD3.py:1423; [TR] | The range the transport plots use. | CRYSTALOptToD3.py:1423-1426 |
| transport.mu_range | TRANSPORT | * | mace_choice | -2.0 2.0 0.01 |  | BOLTZTRA MURANGE mandatory, p. 314 | E_F ± 2 eV, step 0.01 eV, CRYSTALOptToD3.py:1428; [TR] | Doping range around E_F. | CRYSTALOptToD3.py:1428-1431 |
| transport.tdf_range | TRANSPORT | * | mace_choice | -5.0 5.0 0.01 |  | BOLTZTRA TDFRANGE mandatory, p. 314 | E_F ± 5 eV, step 0.01 eV, CRYSTALOptToD3.py:1433; [TR] | Covers the μ range plus the thermal tails. | CRYSTALOptToD3.py:1433-1436 |
| transport.relaxation_time | TRANSPORT | * | none |  |  | RELAXTIM 10 fs, p. 314 | not written when 10 fs, CRYSTALOptToD3.py:1439-1441; workflow `relaxation_time: default`, mace/workflow/spec.py:52-54; [TR] | MACE keeps the manual's τ unless a TAU step computes one. | CRYSTALOptToD3.py:1439; manual p. 314 |
| charge.grid_points | CHARGE+POTENTIAL | * | mace_choice | 100 |  | ECH3 NP required, p. 322 | ECH3 100, d3_config.py:950-955; [CP] | Grid fine enough for the isosurface views. | d3_config.py:937-960 |
| potential.grid_points | CHARGE+POTENTIAL | * | mace_choice | 100 |  | POT3 NP required, p. 351 | POT3 100, d3_config.py:956-960; [CP] | Same grid as the density. | d3_config.py:956-960 |
| potential.penetration_tol | CHARGE+POTENTIAL | * | none |  |  | POT3 ITOL: suggested 5, p. 351 | ITOL 5, CRYSTALOptToD3.py:1697; [CP] | MACE writes the manual's suggested value. | CRYSTALOptToD3.py:1697 |
| orbitals.kmesh | ORBITALS | * | mace_choice | band_edges |  | NEWK IS required, p. 346 | `kmesh = "band_edges"`, d3_config.py:38-43, :993; [OR] NEWK 1 24 | Orbitals at the band-edge k points. | d3_config.py:38-43, :862, :993 |
| coop.interactions | COOP | * | mace_choice | bonds |  | NINT and its A-B records required, no default, p. 322 | `"interactions": "bonds"`, d3_config.py:1133; d3_coop.default_interactions, d3_coop.py:205 | CRYSTAL has no default interactions; MACE takes the symmetry-distinct bonded pairs. | d3_config.py COOP_DEFAULTS; d3_coop.default_interactions |
| coop.points | COOP | * | mace_choice | auto |  | COOP NPT required, p. 321 | `"n_points": "auto"`, d3_config.py COOP_DEFAULTS: one point per DOSS energy step (doss_step_ev) | DOSS's rule: a COOP curve and a DOS of the parent share their grid. | d3_config.py COOP_DEFAULTS |
| coop.window | COOP | * | mace_choice | bands |  | COOP INZB/IFNB or BMI/BMA required, p. 321 | `"energy_range": "bands"`, d3_config.py COOP_DEFAULTS: the parent's bands by index (doss_band_index_range) | DOSS's rule: the valence and low conduction bands without the core levels. | d3_config.py COOP_DEFAULTS |
| xfac.reflections | XFAC | * | mace_choice | auto |  | XFAC ISS required, no default, p. 357 | `"reflections": "auto"`, d3_config.py XFAC_DEFAULTS: ISS < 0 with the smallest \|ISS\| that holds every reflection of the 5-90° 2θ range (xfac_iss) | The non-equivalent set CRYSTAL generates, enough for the powder pattern MACE draws. | d3_config.py XFAC_DEFAULTS; xfac_iss |
| xfac.cell | XFAC | * | mace_choice | conventional |  | XFAC PC required, p. 357 | `"cell": "conventional"` (PC 1), d3_config.py XFAC_DEFAULTS | The Miller indices of the conventional cell, the PXRD tab's. | d3_config.py XFAC_DEFAULTS |
| xfac.wavelength | XFAC | * | mace_choice | CuKa |  | n/a (XFAC prints structure factors, pp. 357-358) | `"wavelength": "CuKa"` (Cu Kα1), d3_config.py XFAC_DEFAULTS | The pattern MACE draws from the factors takes mace analyze pxrd's default source. | d3_config.py XFAC_DEFAULTS; mace/analysis/pxrd.py SOURCES |
| xfac.xrdspec | XFAC | * | mace_choice | false |  | XRDSPEC optional, p. 360 | `"xrdspec": false`, d3_config.py XFAC_DEFAULTS: not written | On a spin-polarized parent XRDSPEC's intensities are all 0 (measured, CRYSTAL23 on HPCC); MACE draws the pattern from the factors. | d3_config.py XFAC_DEFAULTS |
| spolbp.kmesh | SPOLBP | * | mace_choice | auto |  | NEWK before POLARI, IS at least 4 (comment 4), p. 361 | `"newk": "auto"`, d3_config.py SPOLBP_DEFAULTS: the parents' SCF mesh, IS raised to at least 4, IFE 0 | Both POLARI runs on one mesh, the parents'. | d3_config.py SPOLBP_DEFAULTS; CRYSTALOptToD3.py SPOLBP decks |
| potm.points | CHARGE+POTENTIAL | * | mace_choice | 50 |  | MAPNET NPY required, p. 344 | NPY 50 when the configuration gives no n_points, CRYSTALOptToD3.py _mapnet_records | The 2D map grid of ECHG and POTM alike. | CRYSTALOptToD3.py _mapnet_records |
| potm.penetration_tol | CHARGE+POTENTIAL | * | mace_choice | 5 |  | POTM IDER ITOL required, p. 353 | ITOL 5, CRYSTALOptToD3.py (POTM block) | POT3's suggested value (p. 351) for the map too. | CRYSTALOptToD3.py (POTM block) |
| md.temperature | MD | * | mace_choice | 298.15 |  | n/a (CRYSTAL has no MD) | n/a; ASE path `CalcSpec.temperature` 298.15 K, mace/calculators/base.py:88 | MACE's practice; PL proposes 300 K. | base.py:88; phases/PL.md:14 |
| md.timestep | MD | * | none |  |  | n/a (CRYSTAL has no MD) | n/a; `CalcSpec.timestep` 1.0 fs, base.py:91 (equals LAMMPS metal's default 0.001 ps) | MACE's 1 fs equals the LAMMPS manual default. | base.py:91; LAMMPS timestep.rst |
| md.steps | MD | * | mace_choice | 1000 |  | n/a (CRYSTAL has no MD) | n/a; `CalcSpec.md_steps` 1000, base.py:92 | MACE's practice (1 ps); PL proposes 10 ps. | base.py:92; phases/PL.md:14 |
| md.thermostat | MD | * | mace_choice | langevin |  | n/a (CRYSTAL has no MD) | n/a; NVT uses Langevin, mace/calculators/tasks.py:378-380 | NVT uses a Langevin thermostat. | tasks.py:378-380; SPEC decision 35 |
| md.friction | MD | * | mace_choice | 0.01 |  | n/a (CRYSTAL has no MD) | n/a; `CalcSpec.friction` 0.01 1/fs, base.py:93 | γ = 0.01 fs⁻¹, i.e. LAMMPS damp = 1/γ = 100 fs = 0.1 ps. | base.py:93; tasks.py:380 |
| md.seed | MD | * | mace_choice | policy:random_recorded |  | n/a (CRYSTAL has no MD) | n/a; `CalcSpec.seed` None (fresh RNG), base.py:96; tasks.py:365 | LAMMPS needs a positive integer seed; MACE draws one and records it. | base.py:96; LAMMPS velocity.rst, fix_langevin.rst |
| md.velocity_init | MD | * | mace_choice | maxwell-boltzmann |  | n/a (CRYSTAL has no MD) | n/a; Maxwell-Boltzmann (Gaussian), zero momentum, zero rotation for 0D, tasks.py:368-371 | MACE's practice; LAMMPS's default distribution is uniform. | tasks.py:368-371; LAMMPS velocity.rst |
| md.frame_stride | MD | * | mace_choice | 10 |  | n/a (CRYSTAL has no MD) | n/a; `CalcSpec.interval` 10 steps, base.py:95 | 100 frames over the default run; PL proposes 100 steps. | base.py:95; phases/PL.md:106 |
| md.analysis.mser_batch | MD | * | mace_choice | 5 |  | n/a | n/a; `MSER_BATCH = 5`, contracts/CORE.md §3.2 | MSER-5 equilibration detection (decision 56); no fixed discard fraction. | contracts/CORE.md:261 |
| md.analysis.mser_min_batches | MD | * | mace_choice | 4 |  | n/a | n/a; `MSER_MIN_BATCHES = 4`, contracts/CORE.md §3.2 | Fewer than 4 batches: no detection, last-frame fallback (decision 56). | contracts/CORE.md:262 |
| min.force_tol | OPT | * | mace_choice | 0.02 |  | n/a for force fields (CRYSTAL's TOLDEG is opt.grad_rms_tol) | n/a; `CalcSpec.fmax` 0.02 eV/Å (maximum per-atom force), base.py:81 | MACE's practice for force-field and MLIP minimizations. | base.py:81; phases/PL.md L8 |
| min.force_norm | OPT | * | none |  |  | n/a | n/a; ASE's fmax tests the largest per-atom force | Each code uses its own manual default (LAMMPS: `min_modify norm two`, B5 "c"). | MARCUS_RULINGS B5; LAMMPS min_modify.rst |
| min.max_steps | OPT | * | mace_choice | 500 |  | n/a | n/a; `CalcSpec.steps` 500, base.py:82 | MACE's practice. | base.py:82 |
| min.energy_tol | OPT | * | mace_choice | 0.0 |  | n/a | n/a; ASE optimizers have no energy criterion | Only the force test stops the minimization, as in the ASE path. | LAMMPS minimize.rst |
| min.algorithm | OPT | * | none |  |  | n/a | n/a; `CalcSpec.optimizer` fire, base.py:85 (the ASE path keeps it) | Each code uses its own default (LAMMPS: `min_style cg`). | base.py:85; LAMMPS min_style.rst |
| scf.tier | * | * | mace_choice | Standard |  | n/a (the manual has no tolerance tier: TOLDEE and TOLINTEG are set one by one) | Standard, `SCF_TOLERANCE_PRESETS["1"]` d12_constants.py:1252, the menu default for OPT and SP (:1964) | MACE asks for one SCF tolerance tier that moves every tiered SCF default; Standard is opt2d12's default level, and a follow-up takes the parent's. | d12_constants.py:1251-1255, :1964 |
| opt.tier | * | * | mace_choice | Standard |  | n/a (the manual has no convergence tier: TOLDEG, TOLDEX and TOLDEE are set one by one) | Standard, `OPT_CONVERGENCE_PRESETS["1"]` d12_constants.py:1246 | MACE asks for one optimization convergence tier that moves every tiered optimization default; Standard is opt2d12's default level, and a follow-up takes the parent's. | d12_constants.py:1245-1249 |
| scf.energy_tol | SP | Loose | none |  |  | TOLDEE 6 (10⁻⁶ Ha, SCF single point), p. 130 | TOLDEE 6, `SCF_TOLERANCE_PRESETS["0"]` | Loose uses CRYSTAL23's own single-point default (measured: TOLDEE 6). | d12_constants.py SCF_TOLERANCE_PRESETS; MARCUS_RULINGS fifteenth round Q2 |
| scf.energy_tol | OPT | Loose | none |  |  | TOLDEE 7 (geometry optimization OPTGEOM), p. 130 | TOLDEE 7, `SCF_TOLERANCE_PRESETS["0"]["TOLDEE_OPT"]` (`scf_tolerances("0", "OPT")`) | Loose uses CRYSTAL23's own SCF default inside an optimization (measured: TOLDEE 7). | d12_constants.py SCF_TOLERANCE_PRESETS, scf_tolerances; MARCUS_RULINGS fifteenth round Q2 |
| scf.energy_tol | ELASTIC | Loose | none |  |  | TOLDEE 8, pp. 130, 291 | TOLDEE max(parent, 8) = 8, d12_calc_elastic.py:50, :638 | The module floor wins over a Loose parent. | d12_calc_elastic.py:50 |
| scf.energy_tol | EOS | Loose | none |  |  | TOLDEE 8, p. 285 | TOLDEE 8, d12_calc_elastic.py:50 | The module floor wins over a Loose parent. | d12_calc_elastic.py:50 |
| scf.energy_tol | CPHF | Loose | factor |  | 0.01 | SP default TOLDEE 6, p. 130 | TOLDEE 8, `MODULE_TOLDEE` d12_calc_elastic.py:50 | The 10⁻⁸ floor wins over a Loose parent (equals Standard). | d12_calc_elastic.py:50 |
| scf.energy_tol | QHA | Loose | none |  |  | TOLDEE 10, p. 130 | TOLDEE max(parent, 10) = 10, d12_calc_elastic.py:635 | The floor wins over a Loose parent. | d12_calc_elastic.py:635 |
| scf.energy_tol | PHONOPY | Loose | factor |  | 0.0001 | SP default TOLDEE 6, p. 130 | TOLDEE max(parent, 10) = 10, d12_calc_phonopy.py:49 | The floor wins over a Loose parent (equals Standard). | d12_calc_phonopy.py:49 |
| scf.integral_tol | * | Loose | switch | 6 6 6 6 12 |  | TOLINTEG 6 6 6 6 12 (measured; the p. 130 entry says 7 7 7 7 14) | TOLINTEG 6 6 6 6 12, `SCF_TOLERANCE_PRESETS["0"]` | CRYSTAL23's measured default (the manual's p. 130 entry says 7 7 7 7 14; its tables and the program use 6 6 6 6 12). | d12_constants.py SCF_TOLERANCE_PRESETS; manual pp. 96, 130, 169; MARCUS_RULINGS fifteenth round Q2 |
| opt.grad_rms_tol | OPT | Loose | factor |  | 3 | TOLDEG 0.0003, p. 189 | TOLDEG 0.0009, `OPT_CONVERGENCE_PRESETS["0"]` | Loose optimization level, 3× looser than the manual's TOLDEG (QE `forc_conv_thr` 3e-3 Ry/bohr). | d12_constants.py OPT_CONVERGENCE_PRESETS; MARCUS_RULINGS fifteenth round Q2 |
| opt.disp_rms_tol | OPT | Loose | factor |  | 3 | TOLDEX 0.0012, p. 189 | TOLDEX 0.0036, `OPT_CONVERGENCE_PRESETS["0"]` | Loose optimization level, 3× looser than the manual's TOLDEX (no pw.x counterpart). | d12_constants.py OPT_CONVERGENCE_PRESETS; MARCUS_RULINGS fifteenth round Q2 |
| opt.energy_tol | OPT | Loose | factor |  | 10 | OPTGEOM TOLDEE 7, p. 189 | OPTGEOM TOLDEE 6, `OPT_CONVERGENCE_PRESETS["0"]` | Loose optimization level: OPTGEOM TOLDEE 6, one decade looser than the manual's 7 (QE `etot_conv_thr` 1e-3 Ry). | d12_constants.py OPT_CONVERGENCE_PRESETS; MARCUS_RULINGS fifteenth round Q2 |
| opt.stress_tol | OPT | Standard | none |  |  | n/a (no CRYSTAL counterpart in MACE's decks) | n/a: no CRYSTAL deck needs it | MACE's Standard equals the manual (INPUT_PW `press_conv_thr` 0.5 kbar). | QE.md D25, X18; INPUT_PW press_conv_thr |
| opt.stress_tol | OPT | Tight | factor |  | 0.3333333333333333 | n/a (no CRYSTAL counterpart in MACE's decks) | n/a: no CRYSTAL deck needs it | Tight optimization level, 3× tighter (the `opt.grad_rms_tol` factor). | QE.md D25, QC7 |
| opt.stress_tol | OPT | VeryTight | factor |  | 0.1 | n/a (no CRYSTAL counterpart in MACE's decks) | n/a: no CRYSTAL deck needs it | Very tight optimization level, 10× tighter (the `opt.grad_rms_tol` factor). | QE.md D25, QC7 |
| opt.stress_tol | OPT | Loose | factor |  | 3 | n/a (no CRYSTAL counterpart in MACE's decks) | n/a: no CRYSTAL deck needs it | Loose optimization level, 3× looser (the `opt.grad_rms_tol` factor; QE 1.5 kbar). | QE.md QC7 |
| box.vacuum | * | * | mace_choice | 20.0 |  | n/a (no CRYSTAL counterpart in MACE's decks) | n/a: no CRYSTAL deck needs it | 20 Å total vacuum, MACE's plane-wave box (QE Q4, QC12). | QE.md D31, Q4, QC12 |
| structure.periodicity | * | * | mace_choice | qe_periodicity:detected |  | n/a (no CRYSTAL counterpart in MACE's decks) | n/a: no CRYSTAL deck needs it | MACE writes the dimensionality it detects (QE.md D45). | QE.md D45 |
| opt.cell_dofree | * | * | mace_choice | qe_cell_dofree:dimension |  | n/a (no CRYSTAL counterpart in MACE's decks) | n/a: no CRYSTAL deck needs it | The cell freedom matching the periodic axes: all 3D, 2Dxy 2D, x 1D (QE.md D30, Q4, QC12). | QE.md D30, Q4, QC12 |
| ff.vdw_cutoff | * | * | mace_choice | 12.5 |  | n/a (CRYSTAL has no force field; LAMMPS pair_charmm requires the cutoff, no default) | n/a; UFFCalculator cutoff 12.5 Å, mace/calculators/uff.py:380 | UFF's 12.5 Å van der Waals cutoff of mace calc, so LAMMPS and mace calc give the same UFF energies (LAMMPS.md X19). | LAMMPS.md X19; uff.py:380 |
| ff.vdw_switch_width | * | * | mace_choice | 1.5 |  | n/a (CRYSTAL has no force field; LAMMPS pair_charmm requires the inner cutoff, no default) | n/a; UFF `SWITCH_WIDTH` 1.5 Å, mace/calculators/uff.py:47 | mace calc's UFF switches the van der Waals energy off over the last 1.5 Å before the cutoff; LAMMPS writes the inner cutoff 1.5 Å below it (LAMMPS.md X19). | LAMMPS.md X19; uff.py:47 |
| lammps.box_relax_pressure_tol | OPT | * | mace_choice | 0.05 |  | n/a (the LAMMPS manual has no separate stress threshold; doc `minimize`, `fix_box_relax`) | n/a | 0.05 GPa = 0.5 kbar, QE's `press_conv_thr` default (INPUT_PW "0.5D0 Kbar"): a box relaxation that ends further from the target is minimized once more and then flagged (LAMMPS.md LK30; B5 "c"). | LAMMPS.md LK30, LC5; MARCUS_RULINGS B5 |

Notes on rows the R68 test reads:
- Rows whose `mace_crystal` starts with "n/a" have no CRYSTAL deck value. These are the MD/minimization rows plus `spin.initial_moment`, `spin.float_smearing`, `basis.pw_cutoff` and `basis.pw_density_dual`. R68 should skip the CRYSTAL comparison for them and check only the new code's resolved value.
- The `min.*` rows use `calc_kind = OPT` because minimization is calc kind `OPT` with method class `forcefield` (PL L9). They apply when the method is a force field or MLIP. The DFT `opt.*` rows apply to DFT methods. P1-C needs either a method-class guard or separate setting ids. Separate ids were chosen here so the keys never collide.

## 4. The setting vocabulary (`SETTINGS`)

| id | unit (internal) | meaning | tiered |
|---|---|---|---|
| scf.energy_tol | eV (CRYSTAL TOLDEE n = 10⁻ⁿ Ha) | SCF convergence on the total-energy change between cycles | yes |
| scf.integral_tol | CRYSTAL exponents (5 integers) | TOLINTEG truncation of the bielectronic series (CRYSTAL-only) | yes |
| scf.max_cycles | count | maximum SCF cycles | no |
| scf.max_cycles_floor | count | the fewest SCF cycles a tight-SCF follow-up gets (floor on the parent's value) | no |
| scf.mixing_fraction | fraction | share of the previous Fock/KS matrix (CRYSTAL FMIXING) | no |
| scf.mixing_method | keyword | SCF accelerator (DIIS, BROYDEN, ANDERSON) | no |
| scf.diis_history | count | DIIS history length (CRYSTAL-only) | no |
| scf.level_shift | eV | level shifter (none by default) | no |
| scf.smearing | bool | Fermi-surface smearing on or off | no |
| scf.smearing_width | eV | smearing width when smearing is on and no width is given | no |
| scf.initial_guess | keyword | SCF starting guess (atomic superposition or a previous density) | no |
| scf.direct | bool | direct SCF (integrals recomputed every cycle; CRYSTAL-only) | no |
| scf.bipolar_buffer | words | BIPOSIZE/EXCHSIZE buffer size above 5 atoms (CRYSTAL-only) | no |
| spin.polarized | bool | collinear spin-polarized calculation | no |
| spin.lock | count (nα − nβ) | locked spin difference (none by default) | no |
| spin.initial_moment | fraction per valence electron | starting magnetization per species when the structure carries no moments | no |
| spin.float_smearing | eV | smearing a code needs so a spin-polarized moment can float (pw.x) | no |
| method.functional | name | exchange-correlation functional | no |
| method.dispersion | name | dispersion correction: D3BJ = D3 with BJ damping, two-body; D3BJ-3B adds the Axilrod-Teller-Muto three-body term (CRYSTAL's DFT 3c composites); D3ZERO and D3ZERO-3B use zero damping; HF-3c and HFsol-3c are D3BJ | no |
| basis.set | name | Gaussian basis set (CRYSTAL-only) | no |
| basis.pw_cutoff | hint name | plane-wave cutoff from the pseudo family's hint (`normal`, `high`) | no |
| basis.pw_density_dual | ratio (ecutrho / ecutwfc) | charge-density cutoff as a multiple of the wavefunction cutoff for ultrasoft/PAW pseudopotentials (pw.x `ecutrho`) | no |
| dft.grid | name | DFT integration grid (CRYSTAL-only) | no |
| output.mulliken | bool | Mulliken population printout (CRYSTAL-only) | no |
| kmesh.density | policy | SCF k mesh rule (rule A, `scf_density`) | no |
| kmesh.gilat_ratio | ratio | Gilat net ISP / IS (CRYSTAL-only) | no |
| kmesh.property_mesh | policy | property-run k mesh (rule B, inherit the parent's) | no |
| transport.k_spacing | 1/Å (2π included), by periodic dimensionality | TRANSPORT k spacing (rule C) | yes |
| opt.grad_rms_tol | eV/Å (CRYSTAL TOLDEG in Ha/bohr) | optimization convergence on the RMS gradient | yes |
| opt.disp_rms_tol | Å (CRYSTAL TOLDEX in bohr) | optimization convergence on the RMS displacement | yes |
| opt.energy_tol | eV (CRYSTAL OPTGEOM TOLDEE n = 10⁻ⁿ Ha) | optimization convergence on the energy change between steps | yes |
| opt.max_steps | count | maximum optimization steps (DFT) | no |
| opt.cell_relax | bool | relax the cell together with the atoms | no |
| opt.trust_radius_max | Å | maximum trust radius (none = the code's default) | no |
| freq.numderiv | count | displacements per coordinate for numerical second derivatives | no |
| freq.step | Å | displacement step for numerical frequencies | no |
| freq.intensities | bool | IR intensities | no |
| elastic.numderiv | count | strained points per deformation (ELASTCON) | no |
| elastic.strain_step | dimensionless strain | strain step (ELASTCON) | no |
| eos.volume_range | (min, max, points) | EOS volume range relative to V_eq | no |
| phonopy.displacement | Å | phonopy atomic displacement | no |
| phonopy.supercell_min_length | Å | minimum supercell vector length | no |
| band.points | count | k points along the band path | no |
| band.path | policy | band path source (`auto` = SeeK-path) | no |
| doss.step | eV | DOS energy step | no |
| doss.window | eV relative to E_F (min, max) | DOS energy window | no |
| doss.projection | policy | DOS projections | no |
| transport.temperature | K (min, max, step) | BOLTZTRA temperature range | no |
| transport.mu_range | eV relative to E_F (min, max, step) | chemical-potential range | no |
| transport.tdf_range | eV relative to E_F (min, max, step) | transport distribution function range | no |
| transport.relaxation_time | fs | constant relaxation time τ | no |
| charge.grid_points | count | density grid points along the first direction | no |
| potential.grid_points | count | potential grid points along the first direction | no |
| potential.penetration_tol | CRYSTAL exponent | POT3 penetration tolerance | no |
| orbitals.kmesh | policy | k points for ORBITALS | no |
| coop.interactions | policy | interactions of a COOP/COHP run | no |
| coop.points | policy | energy points of a COOP/COHP run | no |
| coop.window | policy | energy range of a COOP/COHP run | no |
| xfac.reflections | policy | reflections of an XFAC run | no |
| xfac.cell | policy | cell of an XFAC run's Miller indices | no |
| xfac.wavelength | source or Å | X-ray wavelength of the powder pattern | no |
| xfac.xrdspec | on/off | CRYSTAL's own XRD table (XRDSPEC) | no |
| spolbp.kmesh | policy | NEWK mesh of a SPOLBP run's two POLARI runs | no |
| potm.points | count | POTM map grid points along the first direction | no |
| potm.penetration_tol | CRYSTAL exponent | POTM penetration tolerance | no |
| md.temperature | K | MD target and initial temperature | no |
| md.timestep | fs | MD timestep | no |
| md.steps | count | MD steps | no |
| md.thermostat | name | NVT thermostat | no |
| md.friction | 1/fs | Langevin friction γ (LAMMPS damp = 1/γ) | no |
| md.seed | policy | random seed policy | no |
| md.velocity_init | name | initial velocity distribution | no |
| md.frame_stride | count (steps) | steps between saved frames and thermo lines | no |
| md.analysis.mser_batch | count | MSER batch size | no |
| md.analysis.mser_min_batches | count | fewest batches for equilibration detection | no |
| min.force_tol | eV/Å | force-field minimization force tolerance | yes |
| min.force_norm | name | force norm the tolerance tests (`max`, `two`, `inf`) | no |
| min.max_steps | count | force-field minimization steps | no |
| min.energy_tol | dimensionless (relative) | energy-change stop criterion of a minimization (0 = off) | no |
| min.algorithm | name | minimizer (none = the code's default) | no |
| scf.tier | name | SCF tolerance tier (Loose, Standard, Tight, VeryTight) | no |
| opt.tier | name | optimization convergence tier (Loose, Standard, Tight, VeryTight) | no |
| opt.stress_tol | GPa (QE press_conv_thr in kbar) | optimization convergence on the cell stress | yes |
| box.vacuum | Å | vacuum added around a 2D, 1D or 0D structure in a plane-wave box | no |
| structure.periodicity | periodic axes | how many cell axes the written run treats as periodic | no |
| opt.cell_dofree | keyword | which cell parameters a cell optimization moves | no |
| ff.vdw_cutoff | Å | van der Waals cutoff of a force field | no |
| ff.vdw_switch_width | Å | width over which a force field's van der Waals energy is switched off before the cutoff | no |
| lammps.box_relax_pressure_tol | GPa | largest allowed deviation of a periodic pressure-tensor diagonal from the box-relaxation target before MACE minimizes again and flags | no |

## 10. Code-scoped rows (one code only)

Rows that `deviation_for(setting, calc_kind, tier, code)` consults before §3's table for that code (`CODE_DEVIATIONS` in
`mace/calculations/deviations.py`).

| code | setting | calc_kind | tier | kind | value | factor | code_manual | mace_value | reason | source |
|---|---|---|---|---|---|---|---|---|---|---|
| qe | scf.max_cycles | * | * | factor |  | 3 | electron_maxstep 100 (INPUT_PW) | electron_maxstep 300 | A QE SCF that has not converged in a few hundred cycles needs its mixing changed (QL-J's recovery lowers mixing_beta), not more cycles; 300 = 3 × pw.x's 100. | MARCUS_RULINGS round 52 Q3 (b); INPUT_PW electron_maxstep |
| qe | opt.grad_rms_tol | OPT | Tight | factor |  | 0.3 | forc_conv_thr 1.0D-3 Ry/bohr (INPUT_PW) | forc_conv_thr 3e-4 Ry/bohr | A round native value, slightly tighter than Standard/3 (3.33e-4): 3e-4 Ry/bohr. | MARCUS_RULINGS round 52 Q4 (a); INPUT_PW forc_conv_thr |
| qe | scf.energy_tol | OPT | Loose | factor |  | 10 | conv_thr 1.0D-6 Ry (INPUT_PW) | conv_thr 1e-5 Ry | Loose is one decade looser than Standard, as for SP (1e-6 vs 1e-7); before this row QE OPT Loose and Standard both resolved to pw.x's 1e-6 Ry. Only the Loose tier changes; the default tier and the golden inputs are unchanged. | MARCUS_RULINGS round 71 item 3 ("both"); INPUT_PW conv_thr |
| lammps | min.force_tol | OPT | Loose | mace_choice | 0.06 |  | minimize ftol: none (doc minimize, "Default: none") | minimize ftol 0.06 eV/Å | Loose optimization level, 3× looser than Standard 0.02 eV/Å (decision 33, the opt.grad_rms_tol factor): 0.06 eV/Å. | MARCUS_RULINGS round 70 Q6a; LAMMPS minimize (ftol) |
| lammps | min.force_tol | OPT | Tight | mace_choice | 0.006 |  | minimize ftol: none (doc minimize, "Default: none") | minimize ftol 0.006 eV/Å | Tight optimization level: Standard 0.02 eV/Å / 3 = 0.0067, rounded to the tighter round value 0.006 eV/Å (decision 33; never looser than the factor, round 52 Q4 (a)). | MARCUS_RULINGS round 70 Q6a; LAMMPS minimize (ftol) |
| lammps | min.force_tol | OPT | VeryTight | mace_choice | 0.002 |  | minimize ftol: none (doc minimize, "Default: none") | minimize ftol 0.002 eV/Å | Very tight optimization level, 10× tighter than Standard 0.02 eV/Å (decision 33, the opt.grad_rms_tol factor): 0.002 eV/Å. | MARCUS_RULINGS round 70 Q6a; LAMMPS minimize (ftol) |
