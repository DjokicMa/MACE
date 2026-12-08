# tests/data/lowdim_groups/freq_chains: CRYSTAL23's frequency calculation in a rod group (PB-SYM-c2, 2026-11-19)

A report a CRYSTAL developer can act on; the reason MACE never writes a chain's FREQ or QHA deck in a rod group
above 1 (`NewCifToD12.ROD_FREQ_GROUP1`) and the data of the mode-count guard's chain cases
(`tests/test_lowdim_group_keys.py`).

**Program:** CRYSTAL23, public 1.0.1 (October 2022), `Pcrystal` (module CRYSTAL/23-intel-2023a), 2 MPI processes,
dev-amd20 of the MSU HPCC. **Method:** RHF / STO-3G, TOLINTEG 9 9 9 11 38, TOLDEE 11, `FREQCALC` / `NUMDERIV 2` /
`INTENS`, Γ only.

**What happens:** the same chain, at the same geometry, written once with every atom in rod group 1 (`*_B_*`)
and once with its unique atoms in its rod group (`*_C_*`), gives two Γ lists that agree for most modes (within
0.04 cm⁻¹) and disagree for three: in the group the turn about the chain's axis is no longer a zero mode (3 modes
at 0.0000 instead of 4) and two more modes move by hundreds of cm⁻¹. Return code 0, no warning. Both B runs are
sound (4 zero modes, no imaginary mode, their one-sided lists within 2 cm⁻¹ of the central ones).

**The cell is the same:** CRYSTAL's printed cell of each C run equals its B run's atom for atom (largest
distance 1.6e-16 Å for polyethylene, 8.9e-11 Å for the HF chain), the lattice parameter is the same, and both
print "NUMBER OF SCF+GRADIENT CALCULATIONS" for their own displacements (13 in each group run).

**The decks:** `polyethylene_{B,C}_freq_nd2.deck` (the zigzag of polyethylene optimized in rod group 30,
P 21/m 2/m 2/a, a = 2.56798 Å; 6 atoms, 2 listed in C) and `hf_zigzag_{B,C}_freq_nd2.deck` (the planar zigzag
chain of solid HF optimized in rod group 21, P 21 a m, a = 3.60131 Å; 4 atoms, 2 listed). The outputs:
`*.out.txt`. Both groups have a 2₁ screw axis along the chain; polyacetylene in rod group 14 (P 1 2/m 1, no screw
axis) agreed within 0.13 cm⁻¹ in the same comparison (not recorded here).

**The two lists, sorted by frequency (cm⁻¹; IR intensity in km/mol; C's irrep):**

polyethylene: mode | B (rod group 1) cm-1 (IR km/mol) | C (rod group 30) cm-1 irrep (IR km/mol)
|---|---|---|
| 1 | 0.0000 (0.00) | 0.0000 B1u (0.00) |
| 2 | 0.0000 (0.00) | 0.0000 B3u (0.00) |
| 3 | 0.0000 (0.00) | 0.0000 B2u (0.00) |
| 4 | 0.0000 (0.00) | 568.5694 B1g (0.00) |
| 5 | 633.5918 (0.00) | 833.6416 B3u (2.03) |
| 6 | 833.8607 (2.03) | 986.7682 B1g (0.00) |
| 7 | 1261.0482 (0.00) | 1181.5573 B2g (0.00) |
| 8 | 1276.6140 (0.00) | 1261.0313 B3g (0.00) |
| 9 | 1341.7988 (0.00) | 1276.6143 Au (0.00) |
| 10 | 1436.3904 (9.69) | 1341.8288 Ag (0.00) |
| 11 | 1513.7596 (0.00) | 1436.3977 B1u (9.70) |
| 12 | 1765.6924 (0.00) | 1765.7096 B3g (0.00) |
| 13 | 1826.1460 (0.00) | 1826.1223 Ag (0.00) |
| 14 | 1854.7868 (0.00) | 1854.7586 B2u (0.00) |
| 15 | 3601.1660 (0.00) | 3601.2042 Ag (0.00) |
| 16 | 3607.1010 (8.85) | 3607.0174 B2u (8.84) |
| 17 | 3708.6306 (0.00) | 3708.5958 B1g (0.00) |
| 18 | 3732.7546 (7.95) | 3732.7298 B3u (7.95) |

hf_zigzag: mode | B (rod group 1) cm-1 (IR km/mol) | C (rod group 21) cm-1 irrep (IR km/mol)
|---|---|---|
| 1 | 0.0000 (170.01) | 0.0000 A1 (0.00) |
| 2 | 0.0000 (4.62) | 0.0000 B2 (0.00) |
| 3 | 0.0000 (0.00) | 0.0000 B1 (0.00) |
| 4 | 0.0000 (0.00) | 324.3681 A2 (0.00) |
| 5 | 331.1283 (7.06) | 681.8128 A1 (208.56) |
| 6 | 681.8053 (208.87) | 930.7228 A1 (9458.24) |
| 7 | 930.7306 (9457.90) | 997.9555 B1 (0.16) |
| 8 | 997.9530 (0.16) | 1031.4729 B2 (355.22) |
| 9 | 1399.6176 (308.21) | 1055.4649 A2 (0.00) |
| 10 | 1474.2625 (173.53) | 1399.6383 A1 (308.21) |
| 11 | 2171.7679 (147.17) | 2171.7528 B1 (147.18) |
| 12 | 3797.9045 (697.18) | 3797.8988 B1 (697.18) |

Polyethylene: B's 0 (the turn), 633.59 and 1513.76 have no partner in C, whose 568.57 (B1g), 986.77 (B1g) and
1181.56 (B2g) have none in B; every other mode agrees within 0.04 cm⁻¹. HF chain: B's 0, 331.13 and 1474.26
against C's 324.37 (A2), 1031.47 (B2), 1055.46 (A2); the others within 0.03 cm⁻¹. CRYSTAL's one-sided derivative
gives the same disagreement (largest 567.9 and 351.9 cm⁻¹).
