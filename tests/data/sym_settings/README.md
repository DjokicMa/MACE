# tests/data/sym_settings

CIFs of one structure in several settings of its space group, with and without their symmetry operators,
for `tests/test_cif_setting_reader.py`, `tests/test_cif_settings.py` and `tests/test_sym_roundtrip.py`.

## Where the numbers come from

- **CaTiO3** (`pnma_std_*`, `pbnm_*`, `catio3_*`, `n5_noise`, `split_sites`, `pbnm_x3`): an orthorhombic
  perovskite written in P b n m (a 5.3812, b 5.4405, c 7.6436 Å; Ca (0.9938, 0.0349, 1/4), Ti (1/2, 0, 0),
  O (0.0714, 0.4841, 1/4), O (0.7103, 0.2894, 0.0369)); the other settings hold the same atoms on permuted
  axes. The values are test geometry: nothing here is a reference structure.
- **The monoclinic files** (`p21c_std_*`, `p21n_*`, `p1121b_c_*`, `p21a`, `p21b_a`, `i2a_*`, `c2c_*`,
  `nosym_gamma`, `p21n_90`, `p21c_90`): made up on purpose, three atoms on general positions
  ((0.12, 0.23, 0.34), (0.41, 0.17, 0.62), (0.75, 0.40, 0.11)) so that every setting of No. 14 holds 12
  atoms and every setting of No. 15 holds 24.
- **Calcite** (`calcite_*`): Ca (0, 0, 0), C (0, 0, 1/4), O (0.257, 0, 1/4) on hexagonal axes (4.99, 17.06 Å),
  the same cell on rhombohedral axes (6.375 Å, 46.08°), on reverse hexagonal axes and with a moved origin.
- **Spinel** (`spinel_*`): Mg, Al, O in F d -3 m (8.08 Å) in origin choice 1, in origin choice 2 and with the
  origin moved by (0.05, 0, 0).
- **Larger cells** (`n3_supercell`, `n2_c4mmm`): Cu and O in P 4/m m m, as a 1 x 1 x 2 cell and as the a·√2
  centered cell ("C 4/m m m").
- `pm1_quarter`: P -1 with its center at (1/4, 1/4, 1/4). `pbnm_ideal`: P b n m's operators over atoms of
  higher symmetry. `identity_neither`: the P b n m records under "P n m a" and an operator loop that holds
  only x,y,z. `p2m_export`: the tags and cell of a CIF MACE exports for a CRYSTAL-optimized monoclinic
  cell with β near 90° (made-up atoms).

The operator loops of the files were written from spglib's Hall table. The tests never trust that table as a
source: they apply each file's own loop to its own records, and compare with operator sets copied by hand
from the International Tables for Crystallography, Volume A (`ita_operators.json`) and with what CRYSTAL23
printed.

## Files

- `expected.json`: per case the space group, the kind of cell (`standard`, `setting`, `origin`, `axes`,
  `larger_cell`, `mismatch`), the verdict of `mace convert` (`written`, `moved`, `kept as given`, `refused`
  with the first words of the reason, `read` for a file the reader alone is tested on), the atom count of
  the cell with its arithmetic from the Wyckoff multiplicities, and the file whose operators give its atoms.
- `ita_operators.json`: the hand-copied operator sets.
- `base/`: the decks of the cases that are in the standard setting, written before the change (they must
  stay byte-equal).
- `crystal/`: CRYSTAL23 `TESTGEOM` outputs (the geometry part: the group, the cell, the atoms of the unit
  cell and, for a centered cell, of the primitive cell in the conventional axes), the geometry block of the
  deck each ran (`.deck`: a geometry block, not a complete deck), and `runs.json` (which CIF each deck is for, how it was made, and the change of
  cell of a moved deck). `ra*`: decks of standard CIFs. `rb_pbnm_fix`, `rd1_p21n_fix`, `rd3_calrev_fix`,
  `rf1_n3_fix`, `rf3_n2_fix`: decks typed by hand as the fix writes them. `rc_pbnm_116`, `rd2_p21n_116`,
  `rd4_calrev_116`, `rf2_n3_116`: the decks 1.1.6 wrote, which are not the CIFs' structures.
