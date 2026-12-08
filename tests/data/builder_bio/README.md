# Biomolecule test data for tests/test_bld_bio.py (PB-G1)

| File | What | License | Attribution |
|---|---|---|---|
| `1P9I.pdb` | PDB entry 1P9I in the PDB format (version 3.3): every `_atom_site` row of model 1 of `../builder_fetch/rcsb/1P9I.cif`, alternate locations and the 32 waters included, with the entry's `CRYST1` (C 2 2 21, a = 18.098 Å) | CC0-1.0 (wwPDB: the PDB archive files are under CC0 1.0) | PDB entry 1P9I, "Coiled-coil X-ray structure at 1.17 A resolution" (Ivaninskii, S., and co-authors as listed in the mmCIF file's `_audit_author`) |
| `write_pdb.py` | writes `1P9I.pdb` from the mmCIF file with the standard library only (`python tests/data/builder_bio/write_pdb.py`); the test checks that its output is this file byte for byte | as MACE | — |
| `fiber_B-DNA_ACGT.pdb` | the B-DNA duplex of ACGT from `bio.nucleic` (MACE's Arnott fiber model), written with `mace.builder.bio._pdb_text` and two REMARK lines that say so; it stands in for a 3DNA `fiber` output in the `bio.nucleic_3dna` parser and fake-program tests (3DNA is in no test environment, and its output is not copied) | as MACE (the coordinates: `mace/builder/data/fiber/README.md`) | — |

The crambin model the trim cases use is `../builder_fetch/afdb/AF-P01542-F1-model_v6.cif` (AlphaFold DB, CC-BY-4.0;
attribution in that folder's README).
