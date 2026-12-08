# PORMAKE worker transcript

`tests/test_bld_frameworks.py` part A runs the framework kinds without PORMAKE: `replay_worker.py` stands in for
`mace/builder/workers/pormake_worker.py` and answers each request with the answer the real worker gave.

- `transcript.jsonl`: the worker's hello line, then one `{"request", "answer"}` line per request (the topology
  tables, HKUST-1 from `tbo` with `N10` and `N409`, four refused builds, the `E41` edge swap and a 70-combination
  enumeration over `pcu` and `cds`).
- `record_transcript.py`: makes it again, in an environment that `mace build setup pormake` created:
  `python tests/data/builder_frameworks/record_transcript.py tests/data/builder_frameworks/transcript.jsonl`
  (delete the old file first; `tee_worker.py` appends).
- `tee_worker.py`: sits between MACE and the real worker and writes the transcript.
- `replay_worker.py`: replays it.

Recorded 2026-11-23 with PORMAKE 0.2.3 on Python 3.12.16, with the pins of `mace.builder.envs.PORMAKE_PINS`
(ase 3.29.0, jax and jaxlib 0.12.0.1, networkx 3.7, numpy 2.5.4, pymatgen 2026.10.24, scipy 1.18.1).

## Licenses and attribution

The structures in `transcript.jsonl` were built by PORMAKE (MIT License; S. Lee et al., ACS Appl. Mater.
Interfaces 13, 23647 (2021), doi:10.1021/acsami.1c02471) on net topologies from RCSR (M. O'Keeffe, M. A. Peskov,
S. J. Ramsden and O. M. Yaghi, Acc. Chem. Res. 41, 1782 (2008), doi:10.1021/ar800124u). PORMAKE's block library
draws on ToBaCCo (Y. J. Colón, D. A. Gómez-Gualdrón and R. Q. Snurr, Cryst. Growth Des. 17, 5801 (2017),
doi:10.1021/acs.cgd.7b00848) and CoRE MOF 2019 (Y. G. Chung et al., J. Chem. Eng. Data 64, 5985 (2019),
doi:10.1021/acs.jced.9b00835). MACE asserts no license on the generated structures; upstream terms for reference:
PORMAKE MIT, ToBaCCo code LGPL-3.0 / GPL-3.0, CoRE MOF 2019 dataset CC BY 4.0. The topology and block names and counts in
the `topologies` answer are read from PORMAKE's library files.
HKUST-1 itself is the published structure of S. S.-Y. Chui, S. M.-F. Lo, J. P. H. Charmant, A. G. Orpen and
I. D. Williams, Science 283, 1148 (1999), doi:10.1126/science.283.5405.1148.
