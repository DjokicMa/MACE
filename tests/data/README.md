# Test data

Fixtures, goldens and records of real runs the tests read; each folder's own README says where its files come from.

**Records from a real cluster pass one redaction step before they are committed.** A SLURM account, a partition
named after it, the login of whoever ran the job, and home and scratch paths become placeholders: `lab_q` (and
`lab_q_long`) for an account and its partition, `user` for a login, `/mnt/scratch/user/...` for a path. Every other
character stays as the program printed it, and the record says what was replaced (a README line, or a `redacted`
entry in a listed change's `evidence`). `tests/test_no_private_tokens.py` checks the tracked tree for the account
built into MACE 1.1.6 and the owner's login (kept in `tests/_private_tokens.py` only as digests).
