`lmp_h_2Aug2023_update2.txt`: the text `lmp -h` prints for HPCC's reference LAMMPS build (the version, the installed packages and every style), read by `mace.codes.lammps.capabilities.parse_help` in `tests/test_code_versions.py`.
Captured with `module purge; module load LAMMPS/2Aug2023_update2-foss-2023a-kokkos; lmp -h < /dev/null` on dev-amd20 (MSU HPCC), 2026-11-06; 457 lines, 29,250 bytes; no other file written.
sha256 `6501a547554edc1bd15e59687b9d40c6afbca4ef31e757931badd7cc8601a57e` (byte-identical to the 2026-10-30 capture of the same build).
