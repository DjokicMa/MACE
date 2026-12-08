# The real run of the choice among magnetic orderings (MAG-SPEC §12.5)

One workflow per code, run end to end on a 192-core AMD EPYC cluster development node through MACE's local queue
(scheduler backend `none`, 8 cores, one job at a time): each job, then its own completion step, with no command
typed between `mace workflow --execute` and the end. The node is a cluster node, so MACE's detection of one was
turned off as MACE's own tests do it: `qsub` and `qstat` left out of `PATH` (a folder of links to the node's tools
without those two), `MACE_SLURM_CONF_PATHS` empty. Nothing else was changed.

- Codes: Quantum ESPRESSO 7.4.1 (pw.x, PBE, PseudoDojo NC SR PBE v0.4.1), CRYSTAL23 (Pcrystal, HSEsol-3c /
  SOLDEF2MSVP, the example suite's `cif2d12_options.json`), each from its environment module.
- Structure: the example suite's `NiO.cif` (a = 4.17 Å), sha256 `0656126f449e4c81e9347d5c91fef76414e99416d3d87b847dbf835affc7c993`.
- Commands, per leg: `mace workflow --spec spec.json --write-plan`; the plan's `post_completion_action` set to
  `archive` (and, for CRYSTAL, the second step made `SP2`: `SP, OPT` on CRYSTAL was not run for real, its
  optimization of the 2x cell was estimated at 20 to 60 minutes, at the 60-minute rule's edge); `mace workflow
  --execute <plan>`; at the end `mace workflow --status`, `mace database --action orderings` and `--select lowest
  --copy-to DIR` on the archived database.
- Files per leg: `spec.json`, `plan.json`, `magnetic_orderings.json` (the study), `magnetic_choice.json` (the
  decision), `status-before.txt` (right after `--execute`), `status-after.txt`, `orderings.txt`,
  `select-lowest.txt`, `rows.txt` (the calculation rows), each job's completion-step lines (`*.o.lines`) and each
  output's last 40 lines (`*.last40`). Paths of the machine read `<run>`, `<scratch>`, `<home>`, `<modules>`.
