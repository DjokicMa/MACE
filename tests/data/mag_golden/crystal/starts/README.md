# Real CRYSTAL starts of the NiO decks (MAG-c row 6)

Outputs of `mace run` on a dev node of the cluster (Intel Xeon Gold 6148, 8 MPI ranks), CRYSTAL23 1.0.1 (the cluster's
`CRYSTAL/23-intel-2023a` module), 2026-12-03, one run at a time:

- `NiO_FM.out`, `NiO_AFM-1.out`, `NiO_AFM-2.out`: `../FM.d12`, `../AFM-1.d12` and `../AFM-2.d12` with MAXCYCLE cut
  from 800 to 3 in a copy (nothing else changed); each ends "SCF ENDED - TOO MANY CYCLES" after cycle 3.
- `NiO_default.out`: the default deck of NiO's primitive cell, `NiO_CRYSTAL_SP_symm_HSE06-D3_POB-TZVP-REV2.d12`: the
  options file `mace convert` saves with Enter at every question (Magnetic order: Not set) with its calculation type
  set to SP, written by `mace convert --batch`. It equals `../FM.d12` without the ATOMSPIN block (SPIN, no ATOMSPIN),
  with Ni listed before O. Run to SCF convergence.

Commands (each in its own folder; `--scratch .mace_scratch` keeps CRYSTAL's work folder beside the deck):

    mace run -n 8 --timeout 30m --scratch .mace_scratch NiO_FM.d12        (MAXCYCLE 3)
    mace run -n 8 --timeout 30m --scratch .mace_scratch NiO_AFM-1.d12     (MAXCYCLE 3)
    mace run -n 8 --timeout 30m --scratch .mace_scratch NiO_AFM-2.d12     (MAXCYCLE 3)
    mace run -n 8 --timeout 60m --scratch .mace_scratch NiO_CRYSTAL_SP_symm_HSE06-D3_POB-TZVP-REV2.d12

Wall time per SCF cycle (TELAPSE of the NUMDFT line, cycle 0 to the last cycle): FM 9.2 s, AFM-1 36.5 s, AFM-2
27.5 s, default 8.7 s (9 cycles, 87.8 s in CRYSTAL).

`tests/test_mag_c_starts.py` reads them: each start prints its deck's space group and the atomic spins set and no
"NEW SYMMETRY" stop; the default run's last ALPHA-BETA Mulliken block has every atomic spin under 0.1 muB (T-17).
