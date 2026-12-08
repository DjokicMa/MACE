# tests/data/db_record

`ids_m_p1.json`: the materials and calculations of a folder build of the example suite made with the material-id
rule of the MACE 1.2.0 development tree before the fix that files a material's CPHF, ELASTIC, EOS, QHA and phonon runs
under it (26 materials for the 8 systems of `examples/suite/README.md`, 63 calculations). Each material keeps its
formula, space group, dimensionality and its calculations' types and files (paths relative to the suite folder).

Made with

    mace examples copy suite
    mace analyze --extract-properties suite --db-path dbbuild/materials.db --register --skip-unchanged

then dumped from `dbbuild/materials.db` (the `materials` and `calculations` tables). `tests/test_db_record.py`
rebuilds those rows with `MaterialDatabase` to test `mace database --action merge-materials` on a database the old
rule built, so the test needs no git history (CI clones one commit).
