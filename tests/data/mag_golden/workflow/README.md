# Several magnetic orderings in one workflow: the test data

- `plans/`: the plans `mace workflow --spec ... --write-plan` wrote for three workflow files without orderings before
  orderings were built into workflow files (`tests/test_mag_m_spec.py`: a plan without `inputs.magnetic` is the same).
- `plain_first_step.json`: the first step of a workflow of diamond alone (its job script, metadata file and row) as
  `mace workflow --execute` wrote it before the first step took a job name (`tests/test_mag_m_fanout.py`).
- `branches/`: the first step folder of NiO with three orderings as `mace workflow --execute` writes it (the study,
  one folder per ordering with its deck and pointer).
- `sampled_status.json`: `mace workflow --status` (text and document) of the sampled-frame workflow of
  `tests/test_engine_branch_crystal.py` as it read before orderings were shown in the status
  (`tests/test_mag_m_status.py`).
- `qe_opt/<ordering>/`: three Quantum ESPRESSO optimizations of NiO at PBE (FM, AFM-1, AFM-2), each from the input
  the workflow's OPT step writes after the example suite's single point of that ordering
  (`examples/suite/qe/2-dense-3d/NiO/MAGNETIC/`), run once to replay them in `tests/test_mag_m_branches.py`: the
  input (`.pwi`), its MACE record (`.mace.json`), the output (`.pwo`) and pw.x's XML (`.xml`), a file over 32 KiB
  compressed (`.xz`). Run on an AMD EPYC 9654 node (8 MPI ranks), Quantum ESPRESSO 7.4.1 (foss-2023b), with
  `mace run -n 8 --timeout 60m --scratch .mace_scratch <input>`; the pseudopotentials are MACE's bundled family
  (`.pseudo.sha256`).
