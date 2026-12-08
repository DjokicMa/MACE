# Packing test data

`LTA.cif`: the LTA framework (zeolite A topology, pure SiO2, space group Pm-3m, a = 11.919 Å, 72 atoms in the
cell) from the Database of Zeolite Structures of the Structure Commission of the International Zeolite
Association (IZA-SC), Ch. Baerlocher and L. B. McCusker, http://www.iza-structure.org/databases/, downloaded
2026-11-12 from https://europe.iza-structure.org/IZA-SC/cif/LTA.cif and kept unmodified, with its header
(1,671 bytes, sha256 `fe090b64a2101c211d8d3868307a9c4764fbb5ecdcb5e6f91a1486a12ca4a146`). The database states
"Copyright © 2017-2025 Structure Commission of the International Zeolite Association (IZA-SC)" and publishes no
license file; the file is used as test data only, cited as the database asks in its header.

Why LTA: its large cages connect through 8-ring windows into channels a nitrogen probe passes, while its
sodalite cages are closed pockets for the same probe, so `tests/test_bld_packing.py` checks that guests go in the
accessible pores and not in the pockets. The suite's SOD (sodalite) has pockets only, so it is the refusal case.
