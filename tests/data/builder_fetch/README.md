# Recorded answers for tests/test_bld_fetch.py (PB-R1)

HTTPS answers of the five data sources the Builder's fetch kinds read, recorded on 2026-11-11 with
`tests/tools/record_builder_fetch.py` (bodies only, byte for byte; never a request or response header).
`MANIFEST.json` lists each file with its URL, status, size, sha256, date, license and attribution;
entries marked `"synthetic": true` were written by hand from the provider's published schema.

| Folder | Source | License | Attribution |
|---|---|---|---|
| `cod/` | Crystallography Open Database, www.crystallography.net | CC0-1.0 ("All data in the COD and the database itself are dedicated to the public domain and licensed under the CC0 License. Users of the data should acknowledge the original authors of the structural data.") | COD entry 1000053: S. Sasaki, K. Fujino, Y. Takéuchi, Proc. Jpn. Acad. Ser. B 55, 43-48 (1979), doi:10.2183/pjab.55.43; the search rows name their own entries |
| `rcsb/` | RCSB Protein Data Bank, files.rcsb.org | CC0-1.0 (rcsb.org usage policy: the PDB archive files are under CC0 1.0) | PDB entry 1P9I (Ivaninskii, S., and co-authors as listed in the file's `_audit_author` and `_citation_author`) |
| `afdb/` | AlphaFold Protein Structure Database (EMBL-EBI), alphafold.ebi.ac.uk | CC-BY-4.0 ("Data is available for academic and commercial use, under a CC-BY-4.0 licence") | AlphaFold DB (EMBL-EBI); model AF-P01542-F1 v6, "AlphaFold Data Copyright (2021) DeepMind Technologies Limited" (the file's `_pdbx_data_usage`) |
| `oqmd/` | The Open Quantum Materials Database, oqmd.org | CC-BY-4.0 ("The data in OQMD is licensed under CC-BY 4.0") | Saal et al., JOM 65, 1501-1509 (2013), doi:10.1007/s11837-013-0755-4; Kirklin et al., npj Computational Materials 1, 15010 (2015), doi:10.1038/npjcompumats.2015.10 |
| `mp/` | Materials Project, api.materialsproject.org | CC-BY-4.0 (the `BY-C` data, under the Materials Project terms) | Jain et al., APL Materials 1, 011002 (2013), doi:10.1063/1.4812323 |

The Materials Project files: `401.json` is the API's answer without a key. `mp-149.json` is the summary
document of mp-149 (silicon, 2 sites; `builder_meta.license` `BY-C`, database 2026.09.28), recorded on
2026-11-12 from
`https://api.materialsproject.org/materials/summary/?material_ids=mp-149&license=BY-C&_fields=builder_meta,material_id,nsites,structure`
(1123 bytes, sha256 `9f94248ebde84d0eb47c6311803da1ab317c5ea7ad88427ba09b9fcd32c51fd5`); it is Materials Project
`BY-C` data under CC BY 4.0, attribution: Materials Project (materialsproject.org), Jain et al., APL Materials 1,
011002 (2013), doi:10.1063/1.4812323. `mp-149_default_fields.json` is the earlier keyed answer to the same URL
without `_fields` (only `material_id`). The key itself is in no file. The two `*.synthetic.json` documents are
hand-written from the openapi schema (`Response[SummaryDoc]`, `TypedStructureDict`): a `BY-NC` copy of silicon
from ASE's reference data, so no non-commercial data is committed, and an empty answer for `mp-0`.
