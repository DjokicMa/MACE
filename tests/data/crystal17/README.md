# CRYSTAL17 outputs of the example suite's decks

Test data for `tests/test_crystal17_outputs.py`: each output here is read by every reader MACE runs on a
CRYSTAL output and compared, value by value, with its CRYSTAL23 twin in `examples/suite/` (the suite's output
of the same deck). `VERDICTS.json` holds the result per feature (supported, difference, refused, untested)
with the reason for every difference; `MANIFEST.json` holds the sha256 of every file.

## Source

- **Code:** CRYSTAL17, module `CRYSTAL/17-intel-2023a-1.0.2` (the standard build: `Pcrystal`, `Pproperties`)
  on the MSU HPCC. Banner: `CRYSTAL17` `public : 1.0.2 - March 1st, 2018`. The CRYSTAL23 twins are
  `public : 1.0.1 - October 2022`.
- **Decks:** the suite's decks, unchanged (each deck's sha256 equals the suite deck's; `MANIFEST.json`,
  `same_as_suite_deck`). The `.d3` runs start from the CRYSTAL17 SP run's own wavefunction
  (`diamond_sp.f9`), as the suite's CRYSTAL23 properties runs start from the CRYSTAL23 SP's.
- **Runs:** `mace run <folder> -n 8 --timeout <T> --scratch <dir>` on development nodes, 8 MPI ranks, a
  test site file naming the CRYSTAL17 module (`crystal_minimum = crystal_maximum = "17"`), 2026-11-14;
  FREQ, PHONON_BAND and PHONON_DOS (7 h, 3.5 h and 3.5 h with CRYSTAL23 on 16 cores, too long for a
  development node) as `mace submit` SLURM jobs of 16 ranks on 2026-11-04 and 05. Node, date and wall time
  of each run are in `MANIFEST.json` (`runs`).
- **Approval:** Marcus Djokic, 2026-10-28 (decision 36): "i approve" (every HPCC test run of MACE 1.2.0 development
  within the usual limits); 2026-10-08: "I give full permission to run real job tests"; 2026-10-22: "let the example
  suit know if it needs to run quicker things, mace run might be better to avoid the slurm queues";
  2026-11-04 (the three SLURM jobs): "you can run stuff on [account] if needed, so for question 1 goa ahead /
  For Q2, ok to run stuff".

## Layout and forms

The suite's: `<archetype>/<material>/<CALC>/<stem>.*`, with the files the twin's folder has (a CIF the suite
wrote from its CRYSTAL23 output is not repeated). As `examples/gui/build_suite.py` makes the suite: files
over 32 KB are xz-compressed (`lzma` preset 9 | extreme), and cube grids are decimated by 2 along each axis
(its `decimate_cube`, as the twins' cubes are). No wavefunction (`.f9`) is kept. The outputs are otherwise
as the runs wrote them, without their last line: the job script `mace run` uses (not CRYSTAL) ended each with
`scratch: removed ...` or `scratch: kept ...` naming the HPCC scratch path, and that line was removed from the 18
outputs on Marcus Djokic's answer of 2026-11-16 (`MANIFEST.json`: `run_file_sha256` is the run's file,
`content_sha256` the committed content, `note` says so).

| Folder | Run | Verdict (`VERDICTS.json`) |
|---|---|---|
| `2-dense-3d/diamond/SP` | SP | difference (no exchange/correlation energy lines) |
| `2-dense-3d/diamond/OPT` | OPT | supported |
| `2-dense-3d/diamond/FREQ` | FREQ with IR and Raman intensities, spectra | supported |
| `2-dense-3d/diamond/CPHF` | CPHF | difference (no exchange/correlation energy lines) |
| `2-dense-3d/diamond/PHONON_BAND` | phonon dispersion | difference (supercell energy 2.3e-8 Ha apart; frequencies within 0.12 cm⁻¹) |
| `2-dense-3d/diamond/PHONON_DOS` | phonon DOS | difference (as PHONON_BAND) |
| `2-dense-3d/diamond/ELASTIC` | ELASTCON | difference (no exchange/correlation energy lines; PPAN printed where CRYSTAL23 prints FREQCALC) |
| `2-dense-3d/diamond/EOS` | EOS | difference (no exchange/correlation energy lines) |
| `2-dense-3d/diamond/QHA` | QHA | difference (the Grüneisen-model table is printed without its volume column) |
| `2-dense-3d/diamond/BAND` | BAND (properties) | supported |
| `2-dense-3d/diamond/DOSS` | DOSS (properties) | supported |
| `2-dense-3d/diamond/TRANSPORT` | BOLTZTRA (properties) | supported |
| `2-dense-3d/diamond/CHARGE+POTENTIAL` | ECH3 + POT3 (properties) | supported |
| `2-dense-3d/diamond/ORBITALS` | ORBITALS, Molden (properties) | supported |
| `1-porous/SOD/SP`, `3-slab-2d/hBN/SP`, `4-polymer-1d/polyacetylene/SP`, `5-molecule-0d/EC/SP` | SP, one per dimensionality | refused |

**Refused:** every suite deck of the other materials uses the basis `BASISSET` / `SOLDEF2MSVP` (of MACE's
default HSEsol-3c method), which CRYSTAL17 does not have. It stops on input after the geometry with
`ERROR **** CRYSTA **** SELECTED BASIS SET IS UNAVAILABLE OR WRONG KEYWORD`; one SP deck per dimensionality
was run to show it. Their properties decks have no CRYSTAL17 parent and are untested.
