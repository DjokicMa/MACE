# Structures that cross the CIF cell boundary

Test data for `tests/test_fix_p3b_whole.py` and `tests/test_fix_p3b_spins.py`. Every CIF here was made by MACE's
own checks with ASE (`ase.io.write`, P1), not taken from a database.

- `water_neg.cif`: water centered on the cell origin of a 15 Å cubic cell (O at 0, 0, 0.1173 Å; H at 0, ±0.7572,
  -0.4692 Å), so ASE writes O at fractional z 0.0078 and both H at 0.9687, one H at y 0.0505 and one at 0.9495.
- `water_mid.cif`: the same molecule in the middle of the same cell (whole as given).
- `water_shifted.cif`: `water_mid.cif`'s molecule written with fractions outside [0, 1) (x -0.5, z 1.27-1.31);
  whole once the reader wraps it.
- `bilayer_wrapped.cif`: an AA' hBN bilayer at z = ±1.665 Å in a cell with c = 20 Å, wrapped (fractional z
  0.08325 and 0.91675), so the layers are 3.33 Å apart across the boundary.
- `O2_far2.cif`: O₂ (1.21 Å) at z = 30.9 and 32.11 Å of a 60 Å cubic cell (whole, far from the origin).
- `chain_wrapped.cif`: a trans-polyacetylene-like C₂H₂ chain along a (a = 2.46 Å) at z = ±0.35 Å (C) and ±1.44 Å (H)
  in a 15 Å box, wrapped across z = 0.
- `chain_mid.cif`: the same chain in the middle of the box (whole as given).
- `pair_far.cif`: two N₂ (1.10 Å, along a) at fractional z 0.1 and 0.7667 of a 30 Å cubic cell: 20 Å apart inside the
  cell, 10 Å apart across the c face (the reviewer's probe of FIX-P3b with molecules; nothing touches).
- `bilayer_gap6.cif`: `bilayer_wrapped.cif`'s layers at z = ±3.0 Å (fractional z 0.15 and 0.85): 6 Å apart across the
  boundary, farther than a contact, and 14 Å apart inside the cell.
- `water_pair_hbond.cif`: two water molecules with a hydrogen bond across the c face of a 15 Å cell, built by hand:
  the donor O at fractional z 0.9 with its H at 0.964, the acceptor O at 0.0907 (O···O 2.8605 Å, H···O 1.9005 Å).
- `hbn_n2_adsorbed.cif`: an hBN layer at fractional z 0.98 of c = 20 Å and an N₂ standing on end at 0.13 and 0.185,
  3.0 Å above the layer across the boundary.
- `water_sym.cif`: `water_neg.cif`'s molecule written by hand in Pmm2 (No. 25): the asymmetric unit O1 and H1.
- `chain_sym.cif`: `chain_wrapped.cif`'s atoms written by hand in Pm (No. 6), all on the mirror.

`base/` holds what M_P3 (`6624b379`) wrote for the whole structures, recorded with its `mace_cli` through the test
file's own helpers: `water_mid` and `water_shifted` as QE (`.pwi`) and LAMMPS (`.data`) inputs, and the CRYSTAL SLAB
deck of `bilayer_wrapped.cif` with the hand-off's SP options (`bilayer_wrapped_SLAB.d12`); with the same options the
MOLECULE decks of `water_mid.cif` and `O2_far2.cif` and the POLYMER deck of `chain_mid.cif`; and the child
`mace opt2d12 --d12-file examples/suite/2-dense-3d/diamond/OPT/diamond_opt.d12 --non-interactive --calc-type SP`
wrote (`diamond_opt_followup_parent_sp_B3LYP-D3.d12`, a parent without ATOMSPIN, for
`tests/test_fix_p3b_held_atomspin.py`).

For the rule "only what touches is joined" (FIX-P3r-b), recorded the same way: `pair_far.pwi`, `pair_far.data`,
`pair_far_MOLECULE.d12` and `water_neg.pwi`, `water_neg.data`, `water_neg_MOLECULE.d12` are what M_P3 (`6624b379`)
wrote (the file's own positions: what `rejoin` = `touching` writes for the far pair and `off` for the water);
`pair_far_nearest.pwi`, `.data` and `pair_far_nearest_MOLECULE.d12` are what `7010cdb44` wrote (always the nearer
side: what `rejoin` = `nearest` writes).
