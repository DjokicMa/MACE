# PBS recordings for tests/test_scheduler_pbs.py

The two OpenPBS files are recorded from a live OpenPBS 23.06.06 server (2026-11-16): the head node of the Docker
test cluster of `tests/docker/openpbs/` (hosts `head` and `compute`, one execution node with 32 CPUs, job user
`mace`). Each is the unedited output of one `qstat` command, run as `mace` on `head`. Torque is tested against its
documented outputs only (there is no Torque server to record from).

| File | Form | Source |
|---|---|---|
| `openpbs_qstat_f.json` | `qstat -f -F json -t`: running (R), a job array (B) with a running and a queued subjob, queued (Q, with the scheduler's comment), user-held (H, Hold_Types u), operator-held (H, Hold_Types o), another user's job | Live, see "How the OpenPBS files were recorded". |
| `openpbs_qstat_xf.json` | `qstat -x -f -F json -t`: finished jobs (F) with Exit_status 0, 1, -29 (walltime), -27 (memory), none (deleted before it ran); a finished array (F, its subjobs F); a running array (B) whose first subjob has ended (X) while the second runs (R) | Live, the same way. |
| `torque_qstat_f.txt` | `qstat -f` (`Job Id:` header, one `attribute = value` line each, folded lines) | Jobs 179 and 180 are Torque 6.1.2 "Job Exit Status" Examples 3-15 and 3-17, verbatim (folded continuation lines kept, indented with a tab). Jobs 301, 302 and the array subjobs `189[0]`, `189[299]` follow the same form; the subjob ids and names are qstat's `-t` example ("189[299].napali STDIN[299]"). |

`qstat --version` on that server printed `pbs_version = 23.06.06` (the form the fake tools print). Torque prints
`Version: <version>` (not in the Torque 6.1 qstat page: unverified, there is no server to ask).

## How the OpenPBS files were recorded

Every job is a script `<name>.sh` (`#!/bin/bash`, `#PBS -N <name>`, `#PBS -j oe`, the `#PBS -l` lines below and one
command), submitted with `qsub` from its own folder under `/shared/job/calc/`. Job ids count from 0 on a new server.

`openpbs_qstat_f.json` (ids 0 to 5), in this order:

| Id | Role | Script lines and commands |
|---|---|---|
| `0.head` | running | `-l select=1:ncpus=8:mem=1gb`, `-l walltime=01:00:00`, `sleep 600`; `qsub 2_mgo.sh` |
| `1[].head` | array; `1[0]` runs, `1[1]` waits for CPUs | `-l select=1:ncpus=16:mem=1gb`, `-l walltime=01:00:00`, `-J 0-1`, `sleep 600`; `qsub mace_arr_d12_0.sh` |
| `2.head` | queued with a comment (8 of 32 CPUs are free) | `-l select=1:ncpus=32:mpiprocs=32:ompthreads=1:mem=160gb`, `-l walltime=168:00:00`, `-A proj`; `qsub 1_dia.sh` |
| `3.head` | user-held | `qsub -h 3_held.sh` |
| `4.head` | operator-held | `qsub -h 4_ophold.sh`, then as root (the server's manager) `qhold -h o 4.head`, then as `mace` `qrls -h u 4.head` |
| `5.head` | another user's job | a user `other` made on the head node for the recording (`useradd`); as `other`: `echo 'sleep 600' \| qsub -l select=1:ncpus=32:mem=1gb` |

Then `qmgr -c 'set server scheduling = true'` as root (a scheduling cycle writes the comments), a wait until the
running job reports its use (`resources_used`, `pbs_mom`'s first poll), and `qstat -f -F json -t`.

`openpbs_qstat_xf.json` (ids 0 to 6), on a new server, after `$enforce mem` was added to the compute node's
`/var/spool/pbs/mom_priv/config` and `pbs_mom` sent SIGHUP (without cgroups `pbs_mom` enforces a job's `mem` only
when told to):

| Id | Role | Script lines and commands |
|---|---|---|
| `0.head` | ended with 0 | `sleep 3` |
| `1.head` | ended with 1 | `exit 1` |
| `2.head` | ended by PBS at its walltime (Exit_status -29) | `-l walltime=00:00:10`, `sleep 900` |
| `3.head` | ended by PBS over its memory (Exit_status -27) | `-l select=1:ncpus=1:mem=50mb`, `python3 -c 'import time; a = bytearray(600 * 1024 * 1024); time.sleep(900)'` |
| `4.head` | deleted before it ran (no Exit_status) | `qsub -h deleted_queued.sh`, then `qdel 4.head` |
| `5[].head` | a finished array | `-J 0-1`, `sleep 3` |
| `6[].head` | an array still running: `6[0]` ended, `6[1]` runs | `-J 0-1`, `sleep $((3 + 900 * PBS_ARRAY_INDEX))` |

Then a wait until every job but `6[]` has finished and `6[0]` has ended, and `qstat -x -f -F json -t`.

What the live output shows that the documentation's examples do not: a subjob's `array_index` is a JSON number;
a queued subjob carries neither `array_id` nor `array_index` and repeats its array's comment ("Job Array Began at
..."); an ended subjob is `X` only while its array is still active, and `F` once the array has finished; a job
deleted before it ran has no `Exit_status`; times are the server's local time (the containers run on UTC).

## Sources (each read 2026-11-12)
- OpenPBS manual pages, https://github.com/openpbs/openpbs/tree/master/doc/man1: `qsub.1B`, `qstat.1B`,
  `qdel.1B`, `qrls.1B`, `pbs_job_attributes.7B`, `pbs_resources.7B`; and
  https://github.com/openpbs/openpbs/blob/master/src/include/job.h (job exit codes),
  https://github.com/openpbs/openpbs/blob/master/src/resmom/start_exec.c (the job's `PBS_ARRAY_INDEX`,
  `PBS_ARRAY_ID`, `PBS_JOBNAME`, `PBS_JOBID`).
- Torque 6.1.2 Administrator Guide, https://docs.adaptivecomputing.com/torque/6-1-2/adminGuide/: qsub
  (`Content/topics/torque/commands/qsub.htm`), qstat (`.../commands/qstat.htm`), Exported Batch
  Environment Variables (`.../2-jobs/exportedBatchEnvVar.htm`), Requesting Resources
  (`.../2-jobs/requestingRes.htm`), Job Exit Status (`.../2-jobs/jobExitStatus.htm`).
- Slurm sbatch, https://slurm.schedmd.com/sbatch.html (`SLURM_ARRAY_JOB_ID` "Job array's master job ID
  number", `SLURM_ARRAY_TASK_ID` "Job array ID (index) number").

## The quotes the backend's choices rest on
- The start folder: OpenPBS qsub(1B) `PBS_O_WORKDIR` "Absolute path to directory where qsub is run";
  Torque qsub `-d` "If the -d option is not specified, the default working directory is the home
  directory". So the compatibility block enters `$PBS_O_WORKDIR`.
- The shell: OpenPBS qsub(1B) "By default, PBS uses your login shell to run your script ... You can
  specify a different interpreter in the first line of your script"; Torque qsub `-S` "If the -S
  option is not specified ... the execution will use the user's login shell on the execution host".
  So Torque scripts carry `#PBS -S /bin/bash`; OpenPBS ones keep the `#!/bin/bash --login` line.
- The job name: OpenPBS `Job_Name` "up to 236 characters, first character must be alphabetic or
  numeric"; Torque `-N` "It must consist of printable, nonwhite space characters with the first
  character alphabetic". A deck whose name starts otherwise gets the job name `M<deck>`.
- Output: OpenPBS `-j oe` "Standard error and standard output are merged into standard output";
  "If the -o option is not specified, PBS copies the standard output to the current working
  directory where the qsub command was executed ... <job name>.o<sequence number>"; Torque the same
  ("job_name.osequence_number").
- The request: OpenPBS `-l select=[<N>:]<chunk>`, a chunk `<resource name>=<value>[:...]`;
  `ncpus`, `mpiprocs` ("Number of MPI processes for this chunk"), `ompthreads` ("Default: Value of
  ncpus"; NCPUS and OMP_NUM_THREADS are set to it), `mem` ("Can be requested only inside of a
  select statement"), `walltime` ("Can be requested only outside of a select statement");
  `#PBS -l select=1:ncpus=3:mem=1gb`, `#PBS -l walltime=1:00:00` (qsub(1B) examples). Torque
  `nodes=<n>[:ppn=<ppn>][:gpus=<gpu>]`, `pmem` "Maximum amount of physical memory used by any single
  process of the job", `mem` "will only work for single-node jobs. If your job requires multiple
  nodes, use pmem instead", walltime "seconds, or [[HH:]MM:]SS", sizes "mem=1024mb, mem=320kb,
  mem=1gb". OpenPBS's manual pages define no GPU resource (sites name their own), so a LAMMPS job
  with GPUs is refused on PBS Pro / OpenPBS.
- Arrays: OpenPBS `-J <range> [%<max subjobs>]`, "Indices must be greater than or equal to zero";
  Torque `-t` "qsub script.sh -t 0-299%5"; Torque `PBS_ARRAYID` "Zero-based value of job array
  index for this job".
- Holds: OpenPBS `-h` "Applies a User hold to the job"; Torque `-h` "Specifies that a user hold be
  applied to the job at submission time".
- Queue reads: OpenPBS qstat `-u` belongs to the alternate format only ("Alternate format: qstat
  [-a | -H | -i | -r ] ... [-u <user list>]"), Torque likewise ("-u: Job status is displayed in the
  alternative format"), so MACE reads the full format and keeps the user's jobs by `Job_Owner`.
- States: OpenPBS qstat(1B) "B Array job has at least one subjob running, E Job is exiting after
  having run, F Job is finished, H Job is held, M Job was moved to another server, Q Job is queued,
  R Job is running, S Job is suspended, T Job is being moved to new location, U Cycle-harvesting job
  is suspended due to keyboard activity, W Job is waiting for its submitter-assigned start time to
  be reached, X Subjob has completed execution or has been deleted"; Torque "C Job is completed after
  having run, E ..., H Job is held, Q Job is queued, eligible to run or routed, R Job is running, T Job
  is being moved to new location, W Job is waiting for its execution time (-a option) to be reached,
  S (Unicos only) Job is suspended". Torque's end codes: "JOB_EXEC_OVERLIMIT_MEM -10 Job exceeded a
  memory limit", "JOB_EXEC_OVERLIMIT_WT -11 Job exceeded a walltime limit".
