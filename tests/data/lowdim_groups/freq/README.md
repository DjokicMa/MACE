# tests/data/lowdim_groups/freq

Real CRYSTAL23 outputs (public 1.0.1, October 2022; HF, STO-3G, `FREQCALC` with `INTENS`) of ammonia at its
optimized geometry in point group 29 (C_3v) and of CO2 in point group 16, stored whole as `NAME.out.txt`, with
the two decks that differ only in which hydrogen of the orbit they list (`NAME.deck`).

| File | Deck | Modes CRYSTAL prints |
|---|---|---|
| `ammonia29_central_image` | `NUMDERIV 2`; the unique H listed at 120 degrees from the xz plane | 7 at 0.0000 and 5 vibrations (E 2076.2593, A1 3833.1876, E 4108.2696): **the A1 mode near 1411.6 is missing**, return code 0, no warning |
| `ammonia29_central_onxz` | the same atoms, the unique H listed on the xz plane (y = 0) | 6 and 6: A1 1411.6226, E 2076.2594, A1 3833.1876, E 4108.2693 |
| `ammonia29_onesided_image` | the first deck with CRYSTAL's default one-sided derivative | 6 and 6: A1 1403.8205, E 2073.9383, A1 3837.2525, E 4111.4323 |
| `co2_16_central` | CO2, linear, `NUMDERIV 2` | 5 and 4 |

The first deck is also right without `INTENS`, with `STEPSIZE 0.0015`, in the other C_3v row (30), in the
subgroup C_s (7), in point group 1 (A1 1411.5565) and with HSE06-D3 / POB-TZVP-REV2. MACE lists the atom on a
coordinate plane or axis of each orbit (`mace.utils.lowdim_groups.on_axes`) and counts a molecule's vibrations
after every frequency run (`mace.utils.imaginary_modes.missing_vibrations`).
