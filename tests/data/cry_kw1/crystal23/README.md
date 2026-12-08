# CRY-KW1 part a: CRYSTAL23 dev-node runs

Node dev-amd20 (MSU HPCC), 2026-11-10, `module purge; module load CRYSTAL/23-intel-2023a`
(`$EBROOTCRYSTAL` = `/opt/software-current/2023.06/x86_64/amd/zen2/software/CRYSTAL/23-intel-2023a`), the serial
`crystal < x.d12 > x.out` under `timeout`, one node-local folder removed by exact path after the run (decision 36).
The decks were written by `mace_cli` at `e4960c902` (the CLI routes as `tests/test_cry_kw1_a.py` drives them;
`test_the_route_writes_the_deck_crystal23_ran` checks two of them byte for byte). Each `*.excerpt.txt` holds the
lines of the output that show the keyword taken (output line numbers); the outputs themselves are not kept.

| Deck | What it tests | Result | sha256 of the full output |
| --- | --- | --- | --- |
| `dia_sp_shrink.d12` | SHRINK 6 12, HSE06-D3 diamond SP | `SHRINK. FACT.(MONKH.) 6 6 6 ... 16` k points, Gilat 12; SCF converged in 6 cycles (649 s) | `33ad0b2898fc1bae9aef36ae2e3daea354f41ec81536c6291dd9e31a9ab56cf4` |
| `dia_sp_guessp.d12` | opt2d12 SP follow-up of that run, GUESSP Yes (its `.f9` staged as `.f20`, run as fort.20) | `INFORMATION **** GUESSP **** SCF GUESS FROM A PREVIOUS RUN DENSITY MATRIX`; SCF converged in 2 cycles (from scratch: 6), same energy to 1e-10 | `5330b7b6a84f2dd467ad0432bcba4cbdb26d0a55bf1cbce847953ea118f12998` |
| `dia_opt_extpress.d12` | EXTPRESS 1 GPa (3.3989e-05), HSE06-D3 FULLOPTG, MACE's auto mesh 12 24 | the external stress echoed (3.3989E-05 on the diagonal); first SCF cycles reached; `timeout 600` ended it | `9645bdec679b71da9e48eaef31adc2e749551900216e21a09aa480524f0add3e` |
| `dia_pbe_opt_extpress.d12` | the same pressure, PBE-D3, SHRINK 6 12 (a run short enough to finish) | `NOW EXTERNAL STRESS TAKEN INTO ACCOUNT`; converged in 9 points; cell 44.90077 Å³ | `48f118feb6112c7ce30d3480ecb1fab1e95c7f52a78db6e0579399dbb534f1c4` |
| `dia_pbe_opt_p0.d12` | the same deck without EXTPRESS (reference) | converged in 5 points; cell 44.99988 Å³ | `081c70a2ba09c2ad6ff24d68b76117d9f8d6c27b8583173e532dcaf32d57be3b` |
| `hbn_opt_extpress.d12` | EXTPRESS on a 2D slab (hBN, P1, FULLOPTG) | refused at input: `ERROR **** EXTPRESS **** ONLY POSSIBLE IN 3 DIMENSIONS` | `04a7464838d39ae87165a656580adaf6471bf6d0aed4316062bb53712ba82483` |

The sign and unit check: +1 GPa shrinks the converged cell by 0.220 % (44.99988 → 44.90077 Å³), a bulk modulus of
1 GPa / 0.00220 = 454 GPa, near diamond's measured 443 GPa; so a positive EXTPRESS compresses, and MACE's
GPa / 29421.016 is the unit CRYSTAL prints ("1 HARTREE/BOHR^3 = 29421 GIGAPASCAL").

# CRY-KW1 part b: CRYSTAL23 probes b0 and b0b (dispersion forms, GCPAUTO, FRAGMENT)

Node dev-amd24, 2026-11-10, the same module and serial run, under `timeout`. The decks were written by hand
(`probes_b.decks.txt`: b0 from `dia_sp_shrink.d12` without SPIN and from the base EC and hBN decks; b0b's `in_*`
decks differ only in the functional and the VERSION); `probes_b.excerpt.txt` holds each output's lines that show the
record taken or refused, with the full output's sha256. The outputs themselves are not kept.

| Probe | What it tests | Result |
| --- | --- | --- |
| `dia_hse06_d3bj3b` | p. 154's block `DFTD3` / `ABC` / `END` on HSE06 | refused: `NO DFTD3 VERSION NUMBER PROVIDED IN INPUT`, `ERROR **** DFTD3_INPUT **** ERROR IN DFTD3 INPUT` |
| `cyc_hse06_v4abc`, `full_pbe_v4abc` | `DFTD3` / `VERSION` / `4` / `ABC` / `END` (MACE's D3(BJ) + three-body) | taken: `DFT-D3(BJ) IN THE BECKE-JOHNSON DAMPING SCHEME`; PBE to the end, `E6(ABC)` printed |
| `full_pbe_v3abc`, `full_pbe_v3`, `full_pbe_v2`, `dia_hse06_d3zero*` | VERSION 3 with and without ABC, VERSION 2 | taken; ABC prints `E6(ABC)` with VERSION 3 as with 4 |
| `in_<functional>_v<2,3,4>` | the plain keyword + `DFTD3` / `VERSION` n / `END` on each of the ten -D3 functionals (25 s each) | `functional name unknown` for VERSION 2 on HSE06, HSEsol, LC-wPBE, M06, mPW1PW91; VERSION 3 on mPW1PW91; VERSION 4 on M06, mPW1PW91; `KEYWORD B97 NOT RECOGNIZED` for B97 (all three); the rest taken. This is `d12_constants.DISPERSION_FORM_REFUSED` (checked by `test_the_refused_table_is_the_runs`) |
| `dia_hse06d3_pobtzvp_gcpauto` | GCPAUTO with POB-TZVP | taken: `GCP_INPUT **** WITH AUTOMATIC PARAMETER SETUP`; SCF ended |
| `dia_hse06d3_rev2_gcpauto` | GCPAUTO with POB-TZVP-REV2 (MACE's default basis) | refused: `gCP BASIS NOT KNOWN`, `ERROR **** GCP_INPUT **** ERROR IN GCP INPUT` |
| `ec_atomonly_frag`, `ec_fulloptg_frag` | FRAGMENT (atom 1 fixed) on the EC molecule (0D, P1), ATOMONLY and FULLOPTG | `FRAGMENT OF 9 ATOMS`; `OPT END - CONVERGED` in 21 points; atom 1 ends at its input coordinates |
| `hbn_atomonly_frag`, `hbn_fulloptg_frag` | FRAGMENT (B fixed, N free) on hBN (2D, P1, two atoms) | `ERROR **** INTERNAL_FIND **** SCHLEGEL ALGO. FAILED` under both types |

# CRY-KW1 part b: gate (ii), fixed atoms (FRAGMENT) on MACE-written decks

Node dev-amd24, 2026-11-10 (run `b5g`), the same module and serial run, under `timeout`. The decks were written by
`mace_cli convert` (the CLI route, PBE-D3 for run time, fixed atom 1) at `d65b00b09` (`gate_ii.decks.txt`); the
slab rerun `b5r` (dev-amd24, 2026-11-10) wrote the 2×2 hBN decks at `bb0793daa` with atom 2 (N, free) moved
0.05 Å along x and ran them with Pcrystal on 4 processes under `timeout 6900`;
`gate_ii.excerpt.txt` holds, per run, FRAGMENT's echo, the first and the last atom table, and OPT END, with the
run's exit code and time and the full output's sha256. `gate_ii_dia3_fulloptg.out` is the one output kept: the real
symmetrized parent `test_cry_kw1_b.py` numbers a follow-up's fixed atoms from (its last atom table) and drives
opt2d12 from. In every run CRYSTAL23's "FRAGMENT OF n ATOMS - INPUT LIST" is the labels MACE wrote, "SYMMETRY MAY BE
BROKEN" is printed, and the fixed atoms end where they started (dia3's atom 2 reads -0.5 then +0.5: the same site
one lattice vector away).

| Run | Deck | Result | sha256 of the full output |
| --- | --- | --- | --- |
| `dia3_atomonly` | diamond 3 (Fd-3m, symmetrized, 2 irreducible atoms), atom 1 (orbit of 2) fixed, ATOMONLY | converged in 5 points (87 s) | `6388bf11b5419d21772b2c8c59b821d03bdd9ef6c4f591bc265cda9210d2638d` |
| `dia3_fulloptg` | the same, FULLOPTG | converged in 5 points (110 s) | `93a8a500d6030b907d34ba49b7d0c156912905455df2c3f4aff375461878ddd0` |
| `hbn22_atomonly` | hBN 2×2 slab (P1, 8 atoms), atom 1 fixed, ATOMONLY | converged in 1 point (339 s): at equilibrium nothing moved | `a00268add58ee11072674f944086dc3ff52c0f4533b8e86070a609036efa43b4` |
| `hbn22_fulloptg` | the same, FULLOPTG | `timeout 2400` ended it after 8 points (rc 124), no OPT END and no ERROR | `8dd6d9d07cfab68286691151c1fc5d222861c821a5c8ec67aca4b7f6491319ef` |
| `pa_atomonly` | polyacetylene (1D, P1), atom 1 fixed, ATOMONLY | converged in 12 points (217 s) | `8ed82144e6e290a6c94d9f5e04ff68dbbae0ca81612d4536cf3b34fccc177bb3` |
| `pa_fulloptg` | the same, FULLOPTG | converged in 13 points (237 s) | `70fac3ef1d8e81caebe2b9b883132fabfb3c45438726bc7b3c32dd009ab3c7bc` |
| `ec_atomonly` | EC molecule (0D, P1), atom 1 fixed, ATOMONLY | converged in 20 points (958 s) | `bc24271e20964ed676fcb781241b76cef25e2d8debd411c5849c50372b40852c` |
| `ec_fulloptg` | the same, FULLOPTG | converged in 20 points (962 s) | `0fdfdbb2dbc58712fa75b4434b062f4b02175923ea4d2ece67c91fccd37a6bc4` |
| `hbn22d_atomonly` (`b5r`) | hBN 2×2 slab (P1, 8 atoms), atom 2 moved 0.05 Å, atom 1 fixed, ATOMONLY | converged in 17 points (1378 s) | `a79447cc34f8002240c2cd9616372843d8dcbcde3442ba93d1439a5e8fd2326b` |
| `hbn22d_fulloptg` (`b5r`) | the same, FULLOPTG | converged in 18 points (1571 s) | `e91c434930a5f31d30514985462ed4a780d5f81de39472d3f9d56f8dff037206` |

So fixed atoms are offered for 3D, 2D, 1D and 0D under both types. `b5g`'s two slab runs verified neither type
(one ran out of time, the other had nothing to move); `b5r`'s displaced reruns converged under both with atom 1
unchanged, so `d12_constants.FIXED_ATOMS_UNVERIFIED` is empty (`test_gate_ii_runs_that_did_not_end_are_the_unverified_pairs`
ties the table to these runs). A slab with one free atom stays refused (probe b0's hBN above).

# CRY-KW1 part b: run b5d, the D3 forms and GCPAUTO on MACE-written decks

Node dev-amd24, 2026-11-10 (run `b5d`), the same module, Pcrystal on 2 processes under `timeout 2400`. The decks were
written by `mace_cli convert` (the CLI route: diamond SP, the advanced settings opened, the form or gCP chosen from its
list) at `d1a760935` (`b5_forms.decks.txt`); one deck, `_hand`, is MACE's PBE-D3 / POB-TZVP deck with GCPAUTO added
by hand (MACE grays that entry). `b5_forms.excerpt.txt` holds, per run, the lines that show the record taken or
refused, the SCF end and the correction's energy, with the run's exit code and time and the full output's sha256.
Every MACE-written deck ran its SCF to the end in 6 cycles.

| Run | Deck | Result | sha256 of the full output |
| --- | --- | --- | --- |
| `dia_hse06_d3bj3b` | HSE06, D3(BJ) + three-body (`DFTD3` / `VERSION` / `4` / `ABC` / `END`) | `DFT-D3(BJ) IN THE BECKE-JOHNSON DAMPING SCHEME`, `E6(ABC)` printed (229 s) | `a7021ee4c43db5f936414a0a0f4064e1cbdec074ffbf1644d4d4ad3f741ceafe` |
| `dia_hse06_d3zero` | HSE06, D3(zero) (`VERSION` / `3`) | `DFT-D3 IN THE ZERO DAMPING SCHEME` (228 s) | `fa050939fc8fef01ecc132071282db30dabcd668487d5c7b7a9208e621c72d28` |
| `dia_hse06_d3zero3b` | HSE06, D3(zero) + three-body (`VERSION` / `3` / `ABC`) | `DFT-D3 IN THE ZERO DAMPING SCHEME`, `E6(ABC)` printed (229 s) | `944bed6825b35a23356a550f207b14b58f9f2b19b28b9c61a63c045633e02993` |
| `dia_pbe_d2` | PBE, D2 (`VERSION` / `2`) | `DFT-D2` (21 s) | `9afc667d9a5b8002ff51da646eb34875aae90c16f7db0b9bc0e2e691ef65bbb7` |
| `dia_hse06_pobtzvp_gcpauto` | HSE06-D3, POB-TZVP, GCPAUTO | `GCP_INPUT **** WITH AUTOMATIC PARAMETER SETUP`, `GCP ENERGY (AU) 1.4211056946162E-02` (132 s) | `40542e5e9f4eb7e606cb617dfd19c55a95613a114e91fc6d18755326dc5a37c1` |
| `dia_pbe_pobtzvp_gcpauto_hand` | PBE-D3, POB-TZVP, GCPAUTO by hand | refused (rc 1, 4 s): `BASIS SET NOT PARAMETRIZED`, `ERROR **** JGB_SETPARAM **** ERROR IN GCP INPUT` | `0052045da63dd6fbb3fbbd84fa12643cf7325c2ccb27b9c1336767e337d1e106` |

So the four non-BJ forms MACE writes run on HSE06 or PBE as the menu offers them, GCPAUTO runs with POB-TZVP on a
hybrid, and the GGA column's refusal of POB-TZVP (manual p. 155) is CRYSTAL23's: `d12_constants.gcp_refusal` quotes
`BASIS SET NOT PARAMETRIZED` for a basis set the table lists for the other kind, and `gCP BASIS NOT KNOWN` (probe b0,
POB-TZVP-REV2) for one it does not list.
