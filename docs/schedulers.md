# Job schedulers: SLURM, PBS and the local queue

MACE writes a job script for every deck or input it submits and hands it to a
job scheduler: SLURM, PBS Pro, OpenPBS or Torque on a cluster, or MACE's own
local queue on a laptop or workstation that has none. This page says how MACE
picks the scheduler, what each one gets, what differs from SLURM, and how each
was tested. Read it when you use MACE on a cluster other than the one it was
developed on (MSU HPCC, a SLURM cluster), on a PBS cluster, or on your own
machine. The settings themselves are described in
[Site settings](cli.md#site-settings-mace-site-sitetoml); this page links to
them instead of repeating them.

```
mace site check                          # which scheduler MACE uses here, and whether it works
mace site set scheduler.backend pbs      # name it yourself instead of auto
mace submit diamond.d12 --nosubmit       # write the job script, submit nothing
```

## Which scheduler MACE uses

The setting `[scheduler] backend` in your `site.toml` names the scheduler:

| Value | MACE submits with |
|---|---|
| `auto` | the first of the list below that works on this machine (the default) |
| `slurm` | SLURM (`sbatch`, `squeue`, `scontrol`) |
| `pbs` | PBS Pro, OpenPBS or Torque (`qsub`, `qstat`, `qdel`) |
| `none` | MACE's local queue: the jobs run on this machine |

With `auto`, MACE takes, in this order:

1. **`slurm`**, where `sbatch`, `squeue` and `scontrol` are all on your `PATH`;
2. **`pbs`**, where `qsub`, `qstat` and `qdel` are all on your `PATH` and are
   not SLURM's PBS-compatible wrappers;
3. **`none`**, the local queue, except on a login or gateway node.

An SGE/UGE site, whose `qsub`, `qstat` and `qdel` share PBS's names, has not
been tried with MACE and may be taken as PBS.

A machine counts as a login or gateway node when another job scheduler's
commands are on its `PATH` (`qsub`, `qstat`, `bsub`; `sinfo` without the rest
of SLURM), its host name starts with `login` or `gateway`, or it has a SLURM
configuration (`SLURM_CONF` set, or `/etc/slurm/slurm.conf`) but no SLURM
commands. On such a node, when neither SLURM nor PBS is found, `auto` stays
with `slurm`: a submit fails with SLURM's own message ("sbatch could not be
run") instead of running a job on the login node.

`mace site check` names the scheduler in use (see
[Checking a site](#checking-a-site)). To choose one yourself:

```
mace site set scheduler.backend none     # or slurm, pbs; auto is the default
mace site unset scheduler.backend        # back to auto
```

or in `site.toml`:

```toml
[scheduler]
backend = "none"
```

A scheduler you name is used only where it can act. Where it cannot, MACE
submits nothing and says why; for the local queue on a login node, for
example:

> This is a login node (qsub is on PATH): MACE's local queue does not run jobs here; submit from a node with SLURM, or use your own machine

## SLURM

SLURM is the scheduler MACE was developed on and is used with in production
(MSU HPCC). On a SLURM cluster nothing this page describes for PBS and the
local queue appears in your job scripts: no `#PBS` line and no compatibility
block. What a SLURM job script carries and how to change it (the job size,
the partition, QOS and constraint, extra `#SBATCH` lines, the modules, the
scratch folder) is in [Site settings](cli.md#site-settings-mace-site-sitetoml);
the queue budget that keeps you below your submit limit is in
[mace queue](cli.md#mace-queue).

## PBS Pro, OpenPBS and Torque

MACE treats PBS Pro and OpenPBS as one dialect (they share one code base and
the same `qsub` and `qstat`) and Torque as the other. `[scheduler]
pbs_variant` says which one this is:

| `pbs_variant` | Meaning |
|---|---|
| `auto` | ask `qstat --version` (the default): `pbs_version = ...` is PBS Pro or OpenPBS, `Version: ...` is Torque |
| `openpbs` | PBS Pro or OpenPBS |
| `torque` | Torque |

```toml
[scheduler]
backend = "pbs"
pbs_variant = "openpbs"
```

When MACE cannot tell (no `qstat` here, or an answer it does not know), it
writes no job script and asks you to set it:

> MACE cannot tell OpenPBS from Torque here (qstat is not on PATH); set it: mace site set scheduler.pbs_variant openpbs, or torque

Some SLURM clusters install `qsub` and `qstat` wrappers that send PBS
commands to SLURM. MACE recognizes them and does not count them as PBS:

> qsub and qstat here are SLURM's PBS-compatible wrappers, not PBS: SLURM's own commands submit on this machine

### What a PBS job script gets

MACE writes the job script from the same settings as on SLURM (`[resources]`
and its per-type tables, `[slurm] partition`), first in SLURM's form; on a
PBS site its `#SBATCH` header then becomes `#PBS` lines with the same values,
followed by the [compatibility block](#the-compatibility-block). The rest of
the script is the SLURM script's, unchanged. For this SLURM header (16 tasks
on 2 nodes, 2 CPUs per task, 2 GB per CPU, one day, partition `batch`):

```
#!/bin/bash --login
#SBATCH -J diamond
#SBATCH -o diamond-%J.o
#SBATCH --cpus-per-task=2
#SBATCH --ntasks=16
#SBATCH -N 2
#SBATCH -t 1-00:00:00
#SBATCH --mem-per-cpu=2G
#SBATCH -p batch
```

PBS Pro and OpenPBS get one `select` chunk per node, its memory the node's
share:

```
#!/bin/bash --login
#PBS -N diamond
#PBS -j oe
#PBS -l select=2:ncpus=16:mpiprocs=8:ompthreads=2:mem=32gb
#PBS -l walltime=24:00:00
#PBS -q batch
```

Torque gets `nodes=` and `ppn=`, the memory per process, and bash as the
job's shell:

```
#!/bin/bash --login
#PBS -N diamond
#PBS -j oe
#PBS -l nodes=2:ppn=16
#PBS -l pmem=4gb
#PBS -l walltime=24:00:00
#PBS -q batch
#PBS -S /bin/bash
```

### The account line

A PBS job script names an account only when you set one; MACE has none built
in. With nothing set there is no account line and the site's default applies;
`mace submit` says so once:

> MACE: no account line in PBS job scripts (the site's default applies; a site that requires one refuses the job at qsub). To name one: mace site set slurm.account <name>, or MACE_SLURM_ACCOUNT; scheduler.pbs_account_directive chooses the line.

The account is the one you set for SLURM (`[slurm] account`, for example
`mace site set slurm.account my_project`, or `MACE_SLURM_ACCOUNT`), or the
value of an environment variable when the script is written
(`[scheduler] pbs_account_default = "env:NAME"`). The line that names it is
`[scheduler] pbs_account_directive`:

| Setting | Line | Where |
|---|---|---|
| `pbs_account_directive = "account"` (default) | `#PBS -A <name>` | PBS Pro, OpenPBS, Torque |
| `pbs_account_directive = "project"` | `#PBS -P <name>` | PBS Pro and OpenPBS only |
| `pbs_account_directive = "group_list"` | `#PBS -W group_list=<name>` (one group) | PBS Pro, OpenPBS, Torque |

On Torque `-P` names a proxy user, so the job script is not written:

> the setting [scheduler] pbs_account_directive = "project" writes #PBS -P, which on Torque names a proxy user, not a project; set account or group_list (mace site set scheduler.pbs_account_directive account)

A site that requires the line refuses the job at `qsub`. When its text is
"qsub: Account_Name is required to be set.", MACE adds:

> This PBS site refused the job over its account line. Name yours: mace site set slurm.account <name> (the line: scheduler.pbs_account_directive = account, project or group_list); mace site shows what MACE writes.

`mace site`, `mace site check` and the GUI's Submit dialog show the line.
Torque's account lines are tested on recorded output only.

The job's output goes, as it runs, to `<deck>-<job id>.o` in the submit
folder, the name SLURM's header gives it, where MACE's readers look for it.

### SLURM settings that have no PBS form

A setting that only SLURM understands stops the job script from being
written. The error starts with "this site's jobs go to PBS (PBS Pro /
OpenPBS):" (or "(Torque):"), gives every reason that applies and ends with
"nothing was generated". The reasons:

> the SLURM setting [slurm] qos has no PBS form; unset it for a PBS site (mace site unset slurm.qos)

> the SLURM setting [slurm] constraint has no PBS form; unset it for a PBS site (mace site unset slurm.constraint)

> the SLURM setting [crystal] node_features (a --constraint) has no PBS form; unset it for a PBS site (mace site unset crystal.node_features)

> node exclusion (#SBATCH --exclude, from mace submit's --exclude-* options) has no PBS form; submit without it on a PBS site

> the SLURM directive --gres=gpu:1 ([slurm] extra) has no PBS form; remove it for a PBS site (mace site unset slurm.extra)

> the SLURM setting [slurm] partition = 'batch,long' is a list SLURM picks from, and a PBS job goes to one queue (qsub -q &lt;destination>): set one (mace site set slurm.partition &lt;queue>)

> the setting [mpi] launcher = "srun" starts MPI through SLURM; set it to mpirun for a PBS site (mace site set mpi.launcher mpirun)

For example, with `[slurm] qos` set:

```
$ mace submit diamond.d12 --nosubmit
Error: this site's jobs go to PBS (PBS Pro / OpenPBS): the SLURM setting [slurm] qos has no PBS form; unset it for a PBS site (mace site unset slurm.qos); nothing was generated
```

A job script written for SLURM before (a `<deck>.sh` with `#SBATCH` lines
beside the deck, which `mace submit` reuses) is not sent to PBS:

> diamond.sh was written for SLURM (it has #SBATCH lines and no #PBS line); write it again for this PBS site: mace submit --overwrite-sh

> diamond.sh has #SBATCH lines that PBS does not read (#SBATCH --exclude=node-042); SLURM-only settings such as node exclusion have no PBS form in this release: write the script again without them (mace submit --overwrite-sh)

**GPUs.** On Torque a GPU job asks for `:gpus=<n>` on its `nodes=` line. PBS
Pro and OpenPBS have no built-in GPU resource, so MACE stops a GPU job's
script from being written there:

> ERROR: MACE cannot ask PBS Pro or OpenPBS for GPUs (they have no built-in GPU resource; each site names its own): run this job without GPUs on this PBS site

### Job arrays, job ids and states

`mace submit --array` sends a folder of decks as one PBS job array (`-J` on
PBS Pro and OpenPBS, `-t` on Torque) with the request its tasks share; decks
that ask for different resources are refused ("submit these decks without
--array"). `--max-running N` becomes the array's limit of tasks at once.

MACE records a PBS job by its sequence number, as it records a SLURM job:
`1234` for a job or a whole array, `1234_5` for task 5 of an array (PBS
prints `1234.server`, `1234[].server` and `1234[5].server`). That number is
what `mace submit` prints, what `materials.db` stores and what the Jobs panel
shows; MACE turns it back into PBS's form for `qstat`, `qdel` and `qrls`.

The states are SLURM's words: `Q`, `W`, `T`, `M` and `H` are PENDING (`H` is a
user's or an operator's hold), `R` and `B` RUNNING, `E` COMPLETING, `S` and
`U` SUSPENDED. A finished job (`F`, `X`, Torque's `C`) is COMPLETED when it
exited with 0, TIMEOUT or OUT_OF_MEMORY when PBS ended it for its walltime or
its memory, FAILED for any other exit code, and UNKNOWN when PBS kept no exit
status (a job deleted before it ran).

### What stays SLURM-only on a PBS site

- `mace cluster` (nodes, partitions, limits, `mace cluster fit`) reads SLURM
  only. On a PBS cluster it prints, with exit code 3:

  > No SLURM on this machine (sinfo not found). mace cluster reads the cluster you are logged in to; run it on a login or development node.

- The queue budget (`mace queue`, `[queue]`) is SLURM's submit limit. PBS has
  no MaxSubmitJobs to read, so PBS jobs are submitted at once and never held
  under the budget; `mace queue status` names the scheduler and counts your
  queued jobs from its list.
- `mace site check` skips its partition and job-size items:

  > a SLURM check; the PBS version of this check is not in this release

### How PBS support was tested

- **OpenPBS, live:** an OpenPBS 23.06.06 cluster (a head node and a compute
  node, built from the OpenPBS release source) in Docker containers. On it
  `mace submit` sent a job, a tracked single point, a tracked optimization and
  a two-step workflow (optimization, then single point). Each job finished
  (COMPLETED, read with MACE's own state reader); the completion step ran on
  the compute node and stored each tracked job in `materials.db`, and the
  workflow's single point was written and submitted with `qsub` by the
  optimization's completion step, from the compute node. CRYSTAL there is a
  stand-in that replays recorded CRYSTAL23 outputs (a 3D diamond single point
  and optimization). The OpenPBS `qstat` outputs MACE's tests read were
  recorded from that server.
- **PBS Pro:** not run on its own; MACE handles it as OpenPBS (one code base,
  the same `qsub` and `qstat`).
- **Torque:** tested against the outputs its documentation shows, not on a
  live server.

## The local queue (no scheduler)

On a laptop or workstation without a job manager, `mace submit` and
`mace workflow` still work: MACE's local queue runs the jobs on this machine,
one after another or a few at once under a core limit, and after each job it
runs the same completion step a cluster job runs, so workflows go on to their
next step. `auto` picks it where no SLURM or PBS is found (and the machine is
not a login node), or you name it:

```toml
[scheduler]
backend = "none"

[scheduler.none]
cores = 8          # at most 8 cores in use at once (default: half this machine's cores)
keep_days = 14     # how long finished jobs stay in the list (default 7)

[qe]
pools = 1          # Quantum ESPRESSO: one k-point pool, whatever the cores granted
```

- **The core limit.** `[scheduler.none] cores` is how many cores the queue's
  jobs use at once; the default is half of this machine's cores (at least 1),
  so the machine stays usable. On a machine with more than one core the queue
  never grants all of them: at most the machine's cores less one. A job that
  asks for more cores than the limit runs on the limit, and `mace submit`
  says so: "Queued on this machine (MACE's local queue, at most 8 cores at
  once); it asked for 32 cores and runs on 8". A changed limit reaches the
  next job that starts.
- **Quantum ESPRESSO** jobs choose their k-point pools for the cores they ask
  for; when the queue grants fewer, the job lowers them to fit and says so in
  its log.
- **Finished jobs** stay in the queue's list for `[scheduler.none]
  keep_days` days (default 7), for the GUI's recent jobs and the completion
  step's state reads; the next submit removes older ones.
- **Job arrays** (`mace submit --array`) become one queue entry per task,
  `<array>_<task>`, and `--max-running N` runs at most N of them at once.
- **Holding, releasing and canceling** happen in the GUI's Jobs panel (see
  [Submit and Jobs](gui.md#submit-and-jobs)): a held job shows Release, and
  Cancel stops a pending or running one. `mace workflow --cancel ID` cancels
  a workflow's own jobs. The queue's own commands are internal; `mace status`
  lists the jobs MACE tracks.
- **The queue folder** is `local-<host>` under `~/.cache/mace/queue/` (under
  `$XDG_CACHE_HOME/mace/queue/` when that is set); it holds `queue.json`, the
  list of jobs. The environment variable `MACE_LOCAL_QUEUE_DIR` puts it
  elsewhere; it is not a site setting.
- **Not on a login node.** On a cluster's login node the local queue refuses
  to run jobs (see [Which scheduler MACE uses](#which-scheduler-mace-uses)).
  Where the queue folder cannot be written, it says:

  > MACE's local queue cannot write its folder on this machine (/home/you/.cache/mace/queue/local-ws1): use mace run to run here

**`mace submit` or `mace run`?** [`mace run`](cli.md#mace-run) runs a deck
now, in your terminal, and returns when it is done. The local queue is for
jobs you hand off: they wait their turn under the core limit, and their
completion steps record them and start a workflow's next step.

### How the local queue was tested

Live on a workstation: a tracked single point and a two-step workflow
(optimization, then single point), with the same CRYSTAL stand-in as the
cluster tests. Live with the real programs on a cluster node made to look
like a machine without a job manager: a Quantum ESPRESSO 7.4.1 and a LAMMPS
(2Aug2023 update 2) single point, each submitted with `mace submit --track`,
run by the local queue and stored by its completion step.

## The compatibility block

A MACE job script's body reads a few SLURM variables (`DIR=$SLURM_SUBMIT_DIR`,
`mpirun -n "$SLURM_NTASKS"`, the array task's `$SLURM_ARRAY_TASK_ID`). Under
PBS and the local queue the body runs unchanged after a short block that sets
those variables from the scheduler's own values. The block knows seven:

`SLURM_SUBMIT_DIR`, `SLURM_JOB_ID`, `SLURM_NTASKS`, `SLURM_CPUS_PER_TASK`,
`SLURM_ARRAY_TASK_ID`, `SLURM_JOB_NAME`, `SLURM_ARRAY_JOB_ID`

On PBS it comes right after the `#PBS` lines; for the request above it reads:

```bash
# MACE scheduler compatibility block: the SLURM variables the job script below reads
if [ -n "${PBS_JOBID:-}" ]; then
  cd "${SLURM_SUBMIT_DIR:-$PBS_O_WORKDIR}" || exit 1
  export SLURM_SUBMIT_DIR="${SLURM_SUBMIT_DIR:-$PBS_O_WORKDIR}"
  export SLURM_JOB_ID="${SLURM_JOB_ID:-${PBS_JOBID%%.*}}"
  export SLURM_NTASKS="${SLURM_NTASKS:-16}"
  export SLURM_CPUS_PER_TASK="${SLURM_CPUS_PER_TASK:-2}"
  export SLURM_JOB_NAME="${SLURM_JOB_NAME:-$PBS_JOBNAME}"
fi
```

It does nothing outside a PBS job (`PBS_JOBID` unset), so `mace run` and
`bash diamond.sh` run the script as before, and it keeps a variable that is
already set (a task of a MACE job array, whose array script sets them
first). A PBS job array's script sets the two array variables. The local
queue does not change your script: it runs a copy with the block, with this
job's values, after the first line. A SLURM job script never has the block.

## Settings that make MACE portable

MACE's job scripts carry built-in values from MSU HPCC: a CRYSTAL module,
Python modules for the completion step, queue limits and a fallback scratch
folder. On another cluster MACE checks them and replaces what does not apply
(see [Using MACE on another cluster](../INSTALLATION.md#using-mace-on-another-cluster)),
and your [Site settings](cli.md#site-settings-mace-site-sitetoml) replace
them; on PBS and on the local queue the same settings apply.

- **Modules:** `[modules]` names the CRYSTAL, Python, Quantum ESPRESSO and
  LAMMPS modules a job loads; `[crystal] bin_dir` runs CRYSTAL without a
  module.
- **Scratch:** a job tries `$SCRATCH`, then `[paths] scratch`, then
  `[paths] scratch_fallback` (built-in `/mnt/scratch/$USER`, MSU HPCC's), then
  the submit folder, then `$TMPDIR`. On another cluster, set the fallback to a
  folder every compute node shares, or to `""` for none; the environment
  variable `MACE_SCRATCH_FALLBACK` overrides it (an example follows this
  list). A workflow plan stores the scratch settings it was planned with, and
  its later steps use them; a change reaches workflows planned after it.
- **GPUs (LAMMPS):** `[lammps] gpu_type` adds the GPU type to a SLURM GPU
  request (`#SBATCH --gpus=<type>:<n>` instead of `--gpus=<n>`).
- **Basis-set libraries:** a workflow step whose deck uses the external
  triple-zeta or double-zeta library looks first at `MACE_TZ_BASIS_PATH` or
  `MACE_DZ_BASIS_PATH` (or under `MACE_BASIS_DIR`, a folder that holds both),
  then at the copies that come with MACE.

```toml
[paths]
scratch = "/scratch/$USER"
scratch_fallback = ""
```

**The account on PBS:** set it only where the site asks for one ([The
account line](#the-account-line)). A site whose `qsub` needs `-A <project>`:

```toml
[slurm]
account = "my_project"
```

A site that charges the project in `$PROJECT` with `-P <project>`:

```toml
[scheduler]
pbs_account_directive = "project"
pbs_account_default = "env:PROJECT"
```

A site that charges a Unix group with `-W group_list=<group>`:

```toml
[slurm]
account = "my_group"

[scheduler]
pbs_account_directive = "group_list"
```

A site that takes its own default needs nothing.

## Checking a site

`mace site check` tests the settings on the machine you are on and prints one
line per item, with a fix for each problem (see [mace site](cli.md#mace-site)).
Its second item is the scheduler:

- **SLURM:** "sbatch, squeue and scontrol found"; then the account, the
  partition, QOS and constraint, the job size against the nodes, and a dry
  submission that writes job scripts for a small test deck and asks
  `sbatch --test-only` whether SLURM would take them.
- **PBS:** an item named PBS with the dialect found, for example "qsub, qstat
  and qdel found: PBS Pro / OpenPBS (pbs_version = 23.06.06); [scheduler]
  backend = "auto" submits with PBS". The account item names the line MACE
  writes (a warning for `-P` on Torque); the partition and job-size items are
  skipped; the dry submission writes the PBS job scripts and checks them with
  `bash -n`. If only `qsub` is found:

  > qsub found, but qstat and qdel are missing: MACE needs qsub, qstat and qdel for PBS/Torque

- **The local queue:** "MACE's local queue runs jobs on this machine
  ([scheduler] backend = "auto"; at most 12 cores at once)", a warning when
  `[scheduler.none] cores` is not below this machine's cores.
- **No scheduler MACE can use** (LSF, or none at all on a login node): the
  item fails with

  > MACE found no SLURM or PBS/Torque commands here; LSF and SGE/UGE arrive in MACE 1.2.1. mace run runs decks on this node.

  and, where the local queue could run here, its fix names
  `mace site set scheduler.backend none`.

## What works where

| What | SLURM | PBS Pro, OpenPBS, Torque | The local queue |
|---|---|---|---|
| `mace submit` | `sbatch`, under the queue budget | `qsub`, never held | queued here, under the core limit |
| `mace submit --array` | a job array | a PBS job array (1) | one entry per task |
| `mace workflow` | yes | yes (live) | yes (live) |
| `mace monitor`, `mace status` | yes | yes | yes |
| `mace queue` | yes | SLURM only (2) | SLURM only (2) |
| `mace cluster` | yes | SLURM only (3) | SLURM only (3) |
| `mace recover` | yes | yes (4) | yes (4) |
| completion step and drain | yes | yes (5) | yes (5) |
| GUI: Submit dialog | yes | yes (6) | yes (6) |
| GUI: Jobs panel | yes | list, release, cancel | list, release, cancel |
| MCP: `job_submit`, `job_status`, `job_cancel` | yes | yes (7) | yes (7) |
| MCP: `cluster_info` | yes | SLURM only (3) | SLURM only (3) |

1. `-J` (PBS Pro, OpenPBS) or `-t` (Torque) with the tasks' shared request;
   tasks that ask for different resources are refused.
2. The budget `mace queue status` shows is SLURM's submit limit; PBS and
   local-queue jobs are never held under it.
3. "No SLURM on this machine (sinfo not found)." with exit code 3; MCP's
   `cluster_info` answers with that note.
4. `mace recover` reads your queued jobs from the site's scheduler and
   resubmits with it: `qsub` on PBS (a job script written for SLURM is
   refused until `mace submit --overwrite-sh` writes it for the PBS site),
   and on the local queue `mace recover` itself queues the job script. The
   commands its `--dry-run` and `--prepare-only` print say the same.
5. The completion step runs at the end of each job (on the compute node on
   PBS; after each job in the local queue) and submits a workflow's next step
   with the site's scheduler. A drain (`mace queue drain`, every completion
   step) submits held jobs of the workflows this MACE install registered and
   of the databases named to it; other installs' are left to them. Since
   PBS and local-queue jobs are never held under the queue budget, a drain
   there finds nothing of theirs to submit.
6. The dialog's preview runs the real `mace submit` on a copy of the folder:
   on PBS it records `qsub` instead of submitting, for the local queue it
   queues nothing. "Run on" names the queue: PBS, or "This machine's queue
   (MACE's local queue)".
7. `job_status` lists the Jobs panel's rows; `job_cancel` uses the Jobs
   panel's checks (your job, queued or running, a task rather than a whole
   array).

The tests behind each row are in `tests/test_scheduler_pbs.py`,
`tests/test_scheduler_local.py`, `tests/test_mcp_jobs_local.py` and
`tests/test_fix_p2b_submit.py`; "live" means the runs of
[How PBS support was tested](#how-pbs-support-was-tested) and
[How the local queue was tested](#how-the-local-queue-was-tested).

## For developers: the test clusters

The live runs above are opt-in tests in `tests/test_docker_clusters.py`
(marker `docker`): a small SLURM or OpenPBS cluster in Docker, or SLURM in
Singularity/Apptainer, with a stand-in CRYSTAL; they never run in CI.
`MACE_DOCKER_TESTS=1` runs the Docker clusters, `MACE_SINGULARITY_TESTS=1`
with `MACE_SLURM_SIF` (a built image) the Singularity one, and
`MACE_LOCAL_QUEUE_LIVE=1` the local-queue runs of
`tests/test_local_queue_live.py`. How to build and run each, what each
image fetches and its licenses: [tests/docker/README.md](../tests/docker/README.md).

```bash
unset PYTHONPATH
MACE_DOCKER_TESTS=1 python -m pytest -m docker tests/test_docker_clusters.py -ra
```
