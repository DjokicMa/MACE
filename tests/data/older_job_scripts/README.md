# Job scripts the generators of MACE 1.1.4 and the 1.1.5 preview wrote, and the 1.1.5 preview's template

The account name is replaced by `lab_q`; every other byte is the release's (the comment after it included). The
tests recognize them as the release's own through the test hook `MACE_TEST_HOOKS=1` with
`MACE_TEST_OLDER_ACCOUNT=lab_q` (`mace/submission/job_script_age.py`, which knows the account those versions wrote
only by its digest).
