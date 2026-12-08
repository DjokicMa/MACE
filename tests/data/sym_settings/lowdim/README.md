# Low-dimensional cases (SLAB, POLYMER, MOLECULE)

CIFs with symmetry, three species on general positions unless a case needs a special one, for
`tests/test_low_dim_symmetry.py` and the low-dimensional rows of `tests/test_sym_roundtrip.py`.

| File | What it is |
|---|---|
| `mol_oh2`, `mol_cno` | molecules in a 15 A box, P m m m about the box center: O on the one-fold site with H on a two-fold one (3 atoms); C, N, O on general positions (24 atoms) |
| `mol_p1` | the first molecule with every atom listed and no symmetry |
| `rod3`, `rod3_pos`, `rod3_half` | a chain along a with the twofold axis along it (rod group 3, P211): atoms on both sides of y = 0 and z = 0; all on the positive side; the first chain moved onto y = z = 1/2 |
| `l11_ok`, `l11_turned`, `l11_shift` | a slab with one mirror: perpendicular to a through the origin (layer group 11, p m 1 1), perpendicular to b, at x = 1/4 |
| `l11_higher` | the first slab with its atoms on the mirrors perpendicular to b as well (layer group 23, p m m 2), the file still listing only the two operators of group 11 |
| `l61_half`, `l61_z03` | a p4/mmm slab centered on z = 1/2 and on z = 0.3 |
| `p4mm_shifted` | a p4mm slab with its fourfold axis at (1/4, 1/4) |
| `l<n>_std`, `l<n>_cry` (n = 20, 27-36, 52, 54, 62, 64) | one structure per group: in spglib's standard layer setting, and the same structure on the axes and origin CRYSTAL uses for the group |

`expected.json`: the slabs' atoms (element, fractional x and y, height in Angstrom over the layer's plane)
made with each CIF's own operators when the files were written. `base/`: the decks written before the
change for the structures that were already written right. `crystal/`: 47 CRYSTAL23 TESTGEOM runs
(`<run>.deck` is the geometry block that ran, `<run>.testgeom` the atoms CRYSTAL built, `runs.json` whether
they are the CIF's): CRYSTAL23 "public : 1.0.1 - October 2022", module `CRYSTAL/23-intel-2023a` of a
university cluster, one MPI rank, 2026-11-18. Runs named `*_116`, `*_std`, `l11_turned`, `l11_shift` and
`l61_z03` are decks as they were written before the change; `*_fix` and `*_cry` as they are written now.
