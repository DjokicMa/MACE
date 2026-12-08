# A MACE 1.1.6 database of a Batch Setup over CIFs of one name

`materials.db.xz` is a `materials.db` written by MACE 1.1.6 (tag v1.1.6, `b2eb67b9e`), xz-compressed as
`tests/data/db_116/` keeps its database. `make.py` beside it wrote it:

    python tests/data/names/db_116_batch/make.py --mace-116 <a v1.1.6 tree> --work <a new folder>
    xz -9 tests/data/names/db_116_batch/materials.db

What 1.1.6 did, step by step (all in the folder `<work>/proj`, paths as 1.1.6 recorded them, under `/opt/w/tmp/work`):

1. A Batch Setup over `slab/NiO.cif`, `bulk/NiO.cif`, `pbe/NiO.cif`, `pbe/MgO.cif`, `hse/NiO.cif`, `hse/MgO.cif`:
   each CIF converted by 1.1.6's `mace convert --batch` with a 1.1.6 batch's options
   (`tests/data/names/batch_old/options/g1_options.json`) and its deck moved into `batch/decks/` under the prefix
   1.1.6's Batch Setup gives a file whose name repeats (`mace.gui.batch.same_name_prefixes`): `slab_NiO_...`,
   `bulk_NiO_...`, `pbe_NiO_...`, `pbe_MgO_...`, `hse_NiO_...`, `hse_MgO_...`.
2. Each deck submitted with 1.1.6's `mace submit --track` against the fake SLURM of `tests/fake_slurm.py`.
3. A real CRYSTAL output copied beside each deck under the deck's name (NiO:
   `tests/data/handoff_structures/nio_afm_scf_start.out`; MgO: `tests/data/handoff_structures/mgo_doping.out`) and
   1.1.6's `mace analyze --extract-properties batch/decks --register` run: each run's values stored with its
   calculation. The fake queue reports no end, so 1.1.6 leaves each run "submitted".

The result: the materials `slab`, `bulk` and `pbe` (1.1.6's id rule reads the folder's word as the material),
`pbe` holding the NiO run and the MgO run, and `hse_NiO`, `hse_MgO`. The tests of
`mace database --action merge-materials --from ID --into ID` and of `validate`'s list of such materials read it.
