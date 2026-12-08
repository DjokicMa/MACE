# CRYSTAL23 TESTGEOM outputs

Each `<run>.testgeom` is the geometry part of the output of one `Pcrystal` run (one MPI rank) of the deck whose
geometry block is `<run>.deck`, with `TESTGEOM` after the atom records, so CRYSTAL stops after building the
structure. Run on 2026-11-18 with the CRYSTAL23 module of a university cluster (`CRYSTAL/23-intel-2023a`,
the output banner: "CRYSTAL23, public : 1.0.1 - October 2022"), all sixteen in one group on an Intel
development node. `runs.json` names the CIF of `tests/data/sym_settings/` each deck is for and how the deck
was made.

| Run | Deck |
|---|---|
| `ra1_pnma`, `ra2_p21c`, `ra3_c2c`, `ra4_calcite_hex`, `ra5_calcite_rho`, `ra6_spinel_o1`, `ra7_spinel_o2` | written by `mace convert` from the standard-setting CIFs, before the change |
| `rb_pbnm_fix`, `rd1_p21n_fix`, `rd3_calrev_fix` | typed by hand: the CIF's records in the standard setting |
| `rf1_n3_fix`, `rf3_n2_fix` | typed by hand: a larger cell with one record per orbit of the group's operators |
| `rc_pbnm_116`, `rd2_p21n_116`, `rd4_calrev_116`, `rf2_n3_116` | the decks MACE 1.1.6 wrote for the same CIFs |

What the tables hold: `ATOMS IN THE UNIT CELL` counts the primitive cell; for a centered or hexagonal
input the table `COORDINATES IN THE CRYSTALLOGRAPHIC CELL` lists those primitive-cell atoms in the
conventional axes (12 rows for C 2/c, 10 for calcite, 14 for spinel).
