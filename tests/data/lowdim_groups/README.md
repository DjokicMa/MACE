# tests/data/lowdim_groups

Data for `tests/test_lowdim_finder.py` and `tests/test_lowdim_deck_read.py`.

- `crystal/`: excerpts (`NAME.txt`) of CRYSTAL23 (public 1.0.1, October 2022) geometry-test outputs (`TESTGEOM`, no SCF):
  the banner's two version lines, the geometry section up to "NUMBER OF SYMMETRY OPERATORS", the unit-cell
  count line and the printed SYMMOPS.
  - `rp_01` … `rp_47`: `MOLECULE`, point group n, three species (H, He, Li) at general positions; `rp_01b`
    is group 1 with a fourth species.
  - `rr_01` … `rr_99`: `POLYMER`, rod group n, a = 5.0 Å, the same three species.
  - `rm_*` (15 molecules) and `rc_*` (4 chains): decks with the unique atoms of structures written out in
    full in `expected.json`.
  - `rx_*`: one atom moved off a symmetry element by 1e-8 … 1e-2 Å (how close images must be for CRYSTAL to
    merge them).
  - `proved.json`: the result of the check per group; the source of `POINT_GROUP_PROVED` and
    `ROD_GROUP_PROVED` in `mace/utils/lowdim_groups.py`.
- `decks/`: hand-written decks (the CRYSTAL23 manual's methane, urea and (SN)x; benzene) in a group above 1,
  their every-atom twins, and a slab pair. They are stored as `NAME.deck` and copied to `NAME.d12` by the
  tests.
- `base_reads.json`: what the deck reader returned before it read groups above 1 (the group-1 decks' atoms
  and the refusal sentences).
- `parents/`: three real optimizations (HF, STO-3G): methane in point group 44 and in group 1, (SN)x in rod
  group 4, with their decks (`*.deck`) and whole outputs (`*.out.txt`), and the follow-up decks written from them, and from the methane and
  (SN)x decks used as their own parents, before follow-ups carried a point group (`*.base.deck`).
- `chains/`: chains as P1 CIFs (PB-SYM-c2): c0's R-C chains ((SN)x, polyacetylene, polyethylene, the threefold-screw
  chain Se3H3), the helix of trigonal selenium (Se3), the zigzag chain of solid HF, a fivefold helix, polyacetylene in a cell of two repeat units
  and with 2e-4 Å of noise; each turned about x and moved, `chains.json` holds the coordinates before that.
  `chains/base/NAME.deck`: the POLYMER decks written from them before rod groups were found (5a469e819).
- `c2/NAME_C.txt`: excerpts of CRYSTAL23 runs of the POLYMER decks mace convert writes from `chains/` (HF/STO-3G
  single points of PB-SYM-c2's comparison runs): the version lines, "POLYMER GROUP N." and the first atom table.
- `parents/c2_polyacetylene14_opt.*`: the suite's polyacetylene in rod group 14, optimized by CRYSTAL23 (HF/STO-3G):
  its deck and whole output.
