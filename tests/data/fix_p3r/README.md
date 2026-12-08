# Follow-up decks of parents that carry their own dispersion records

Each `<functional>_<block>.d12` is the deck that MACE at commit `6624b3796` (the tree before the dispersion-form
refusal reached the follow-up writer) wrote for

    mace opt2d12 --d12-file p.d12 --non-interactive --calc-type SP

where `p.d12` is `tests/data/crystal_mag/m117qm_cry_nio_afm_CRYSTAL_SP_symm_HSE06-D3_POB-TZVP-REV2.d12` with its
`HSE06-D3` line replaced by `<functional>` and the dispersion block named below put after `ENDDFT`
(`tests/test_fix_p3r_followup.py` builds the same parents and holds the blocks):

| `<block>` | records |
|---|---|
| `grimme` | `GRIMME / 0.75 20. 25. / 2 / 28 10.80 1.562 / 8 0.70 1.342` |
| `v2_s6` | `DFTD3 / VERSION / 2 / S6 / 0.75 / END` |
| `v2` | `DFTD3 / VERSION / 2 / END` |
| `v3` | `DFTD3 / VERSION / 3 / END` |
| `v3_abc` | `DFTD3 / VERSION / 3 / ABC / END` |
| `v4_abc` | `DFTD3 / VERSION / 4 / ABC / END` |

They were made from a `git archive` export of that commit and are not regenerated: a follow-up keeps its parent's
own records, so these bytes are what the writer has to give, with the one listed change made since that commit: the
parent's ATOMSPIN record, which a follow-up now carries (`tests/data/listed_changes/FP3-atomspin-follow-up.json`);
the test adds the parent's three lines before the last `END`. Whether CRYSTAL23 runs each parent is not claimed here.
