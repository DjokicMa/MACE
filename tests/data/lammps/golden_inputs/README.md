# LAMMPS golden inputs

Each folder holds the three files `mace/codes/lammps/write.py` writes for one case of
`tests/test_codes_lammps_write.py` (`CASES`): `job.lmp` (the input script), `job.data` (the data file)
and `job.mace.json` (the run record). A file above 32 KiB is stored gzip-compressed (`.gz`, written with
mtime 0). The test compares them token by token: the same tokens and lines in the same order, numbers
within 1e-12 relative, and the MACE version in line 1 normalized.

The cases are EC, diamond (`ase.build.bulk("C", "diamond", a=3.5668)`, LAMMPS.md LK15), hBN,
polyacetylene and SOD, each as SP, OPT and MD with UFF4MOF, plus diamond OPT with box relaxation (UFF)
and EC MD with the Nosé-Hoover thermostat. The MD seed is 777 (the test patches `secrets.randbelow`).

Regenerate them only when a change to the writer is intended, then read the diff:

    MACE_REGEN_LAMMPS_GOLDEN=1 python -m pytest tests/test_codes_lammps_write.py -k golden_inputs

Never set `MACE_REGEN_LAMMPS_GOLDEN` in CI.
