# Container test clusters (SLURM and OpenPBS)

Optional tests that run MACE against a real scheduler: a small SLURM or OpenPBS cluster in containers, a job
submitted with `mace submit` from its head node, and a stub CRYSTAL on its compute node. They are opt-in, never run
in CI, and skip with the reason when their runtime is missing (`tests/test_docker_clusters.py`, marker `docker`).

| Cluster | Runtime | Nodes | Started from |
|---|---|---|---|
| SLURM | Docker | `head` (MariaDB, munged, slurmdbd, slurmctld), `compute` (munged, slurmd) | `slurm/docker-compose.yml` |
| SLURM | Singularity / Apptainer, user space | instances `head` and `compute` (one munged, the head's) | `slurm/slurm.def` |
| OpenPBS | Docker | `head` (pbs_server, pbs_sched, pbs_comm, data service), `compute` (pbs_mom) | `openpbs/docker-compose.yml` |

OpenPBS has no Singularity form: `pbs_server` and `pbs_mom` run as root. Torque is not covered.

## What each image fetches, and the licenses

Nothing of SLURM or OpenPBS is committed to this repository or shipped with MACE: the images fetch them at build
time and they run only inside these test containers.

- **Every image:** an Ubuntu base image (`ubuntu:24.04` for SLURM, `ubuntu:22.04` for OpenPBS), Ubuntu's Python
  and its `venv` module, and MACE's Python requirements (`requirements.txt`) from PyPI into `/opt/venv`.
- **SLURM** (Docker and Singularity): Ubuntu 24.04's `slurm-wlm` and `slurmdbd` packages (SLURM,
  GPL-2.0-or-later), `munge` (GPL-3.0-or-later, its library LGPL-3.0-or-later) and `mariadb-server` (MariaDB,
  GPL-2.0) for the accounting database that `sacct` reads.
- **OpenPBS** (Docker): the OpenPBS 23.06.06 release source from GitHub
  (`https://github.com/openpbs/openpbs/archive/refs/tags/v23.06.06.tar.gz`, checked against the sha256 pinned in
  `openpbs/Dockerfile`), built in the image (OpenPBS, AGPL-3.0), with Ubuntu 22.04's build tools, libraries and
  PostgreSQL (its data service). The base is 22.04 because OpenPBS 23.06.06 builds against the system Python and
  does not compile with 24.04's Python 3.12; MACE runs on the image's Python 3.11. The build uses
  `OPENPBS_MAKE_JOBS` parallel make jobs (a build argument, default 4).

The munge key of the Docker SLURM image is made at build time; the Singularity cluster makes its key in the run
folder at its first start. No key is committed.

## Files

- `stub_crystal.py`: the stub CRYSTAL. Installed as `Pcrystal` and `Pproperties` in `$EBROOTCRYSTAL/bin/`
  (`/opt/crystal-stub/bin/`), it reads the deck the job script staged as `INPUT` and writes a real CRYSTAL23
  output of `examples/suite/2-dense-3d/diamond/` to stdout (the job script sends it to `<deck>.out`): the
  optimization for a deck with OPTGEOM, else the single point. It writes `fort.9` (and `fort.34` for the
  optimization) as short placeholders where those runs wrote them, and logs the job's `SLURM_*` variables to
  `stub_crystal.log` in the submit folder. Any other deck (another calculation type or dimensionality) and every
  `Pproperties` run exit 2. There is no QE or LAMMPS binary in the images.
- `stub_install.sh`: run at build time; the `Pcrystal`/`Pproperties` wrappers, an `mpirun` that runs the program
  once, and `/etc/profile.d/mace-test-cluster.sh` (the job environment: `/opt/venv/bin` on `PATH`,
  `EBROOTCRYSTAL`, `SCRATCH=/shared/scratch`, `SLURM_CONF`).
- `clusters.py`: the tests' harness (the skip reasons; `Compose` and `Instances` start, use and remove a cluster).
- `slurm/slurm.conf`: the SLURM configuration template; `slurm/entrypoint.sh` renders it (and `slurmdbd.conf`)
  for its mode and starts the daemons of one node: `MACE_CLUSTER_MODE=docker` (root, hosts `head` and `compute`,
  ports 6817-6820) or `userspace` (Singularity: every daemon as the user, address 127.0.0.1, ports
  `MACE_CLUSTER_PORT` to +3, default 16817-16820). No cgroups in either: `proctrack/linuxproc`, `task/none`
  (and a `cgroup.conf` naming `cgroup/v1`, the plugin slurmd 23.11 can load without a cgroup tree or D-Bus).
- `slurm/build_sif.sh`: builds the image of `slurm/slurm.def` without root where `singularity build --fakeroot`
  cannot (see Run).
- `openpbs/entrypoint.sh`: writes `/etc/pbs.conf` for its node and starts its services; the head declares the
  node `compute` with 32 CPUs and 192 GB.
- `openpbs/ds_wait.sh`: put into OpenPBS's `pbs_db_utility` by the Dockerfile, before the head's first start makes
  the datastore: waits (at most 120 s, `pg_isready`) until the data service accepts connections.

The MACE checkout is mounted read-only at `/opt/mace` and `mace_cli` is called by path (`PYTHONPATH` unset). The
Docker build context is the repository root (`build: {context: ../../.., dockerfile: tests/docker/<cluster>/Dockerfile}`),
because the Dockerfiles copy `requirements.txt` before that mount exists; `slurm.def` is built from the repository
root for the same reason.

## Run

The live cases, for each cluster (each starts the cluster, building the images the first time, waits for the
compute node, works on the head node as the job user and removes the cluster):

- **a job:** `examples/suite/2-dense-3d/diamond/SP/diamond_sp.d12` in `/shared/job/`,
  `python /opt/mace/mace_cli submit diamond_sp.d12 --walltime 0:10:00 --yes`, the job id read with MACE's own
  readers, the job followed through MACE's scheduler state reads to COMPLETED (at most 120 s), `diamond_sp.out`
  classified (a finished SP), the completion callback's lines in the job's output and the `SLURM_*` variables in
  the stub's log;
- **a tracked SP job and a tracked OPT job:** `mace submit <deck> --track --walltime 0:10:00 --yes`, then the row of
  the folder's `materials.db`: completed, of its type, under the job id the scheduler knows as COMPLETED, its output
  a finished run of that type, its job's output holding the completion callback for that row;
- **a two-step workflow:** a spec with the sequence OPT, SP, `mace workflow --spec spec.json --write-plan --json`,
  the launch command the plan names (`mace submit --progress-plan <plan> <deck>`); the OPT job's completion
  callback, on the compute node, writes the SP deck from the OPT's output and submits it; both rows end completed
  and the SP's names the OPT as its parent.

OpenPBS numbers its jobs from 0 and prints `0.head`; MACE's job id is the number (`job 0`).

No live case can reach another scheduler. Before its first submit the harness requires the scheduler commands on
the head node to be the image's own (`/usr/bin/sbatch`, `squeue`, `scancel`; `/opt/pbs/bin/qsub`, `qstat`, `qdel`;
for the Singularity cluster also `SLURM_CONF` naming the file the cluster rendered in its run folder) and refuses
otherwise, naming what it found. During a case, stand-ins for `sbatch squeue sacct scancel scontrol qsub qstat qdel`
are first on this machine's `PATH`: a call of one is logged and fails, and the case requires the log to be empty.

Set `MACE_CLUSTER_TRANSCRIPTS=<folder>` to keep each run's transcript (every command, its output and time, and the
daemons' log tails).

**Docker** (SLURM and OpenPBS; a Linux host where the user runs `docker` without sudo, privileged containers
allowed, network access to pull `ubuntu:24.04` and the packages, about 5 GB of disk):

```bash
cd <repository>
unset PYTHONPATH
MACE_DOCKER_TESTS=1 python -m pytest -m docker tests/test_docker_clusters.py -ra
```

Each case removes its project with `docker compose down -v --rmi local` (containers, the shared volume and the
images it built) and then requires that no container, volume, network or image of the project is left; nothing is
pruned, so the build cache stays (a later run builds from it in seconds). To check by hand: `docker ps -a`,
`docker images`, `docker volume ls` and `docker network ls` list no `mace-test-*` name afterwards. The base
images (`ubuntu:24.04`, `ubuntu:22.04`) are fetched once and are not removed. The OpenPBS image compiles OpenPBS
with `OPENPBS_MAKE_JOBS` jobs (default 4; `docker compose build --build-arg OPENPBS_MAKE_JOBS=<n>` to change it).

**Singularity** (SLURM only; SingularityCE 4 or Apptainer, no root, user namespaces for `--fakeroot`):

```bash
cd <repository>
unset PYTHONPATH
singularity build --fakeroot <run folder>/mace-slurm.sif tests/docker/slurm/slurm.def
MACE_SINGULARITY_TESTS=1 MACE_SLURM_SIF=<run folder>/mace-slurm.sif \
  python -m pytest -m docker tests/test_docker_clusters.py -ra --basetemp=<run folder>/bt
rm <run folder>/mace-slurm.sif
```

On a setuid SingularityCE where the user has no `/etc/subuid` range, `--fakeroot` stops with "could not use
fakeroot: no mapping entry found in /etc/subuid". There, build the same image without root with
`slurm/build_sif.sh` (it needs `unshare` and `fakeroot` on the host), from the repository root:

```bash
tests/docker/slurm/build_sif.sh <run folder>/mace-slurm.sif <run folder>/build
```

It unpacks `ubuntu:24.04` into a sandbox in `<run folder>/build`, copies the definition's `%files`, runs its `%post`
as root in a user namespace (`unshare -U -r`; `fakeroot` answers the package scripts' `chown` to other users), writes
its `%environment` and `%startscript`, packs the image and deletes `<run folder>/build`.

The two instances (`mace-test-head-<pid>`, `mace-test-compute-<pid>`) share the host's network: pick free ports
with `MACE_CLUSTER_PORT` if 16817-16820 are taken. Their state (MariaDB, spools, logs, the job folder) is in the
case's temporary folder, which the case deletes when it ends; `singularity instance list` shows none of them
afterwards. Never run these tests against a production cluster's SLURM: the instances use only the configuration
they render.

## The local queue (no container)

`tests/test_local_queue_live.py` runs the same tracked job and two-step workflow through MACE's local queue
(scheduler backend `none`) on this machine, with the stub CRYSTAL installed into a temporary folder
(`stub_install.sh` with `MACE_STUB_PREFIX`), `[scheduler.none] cores = 2`, and every home, site file, queue folder
and scratch folder inside the test's temporary folder. It is opt-in because it starts real background runs:

```bash
cd <repository>
unset PYTHONPATH
MACE_LOCAL_QUEUE_LIVE=1 python -m pytest tests/test_local_queue_live.py -ra
```

With `MACE_LOCAL_QUEUE_LIVE_SITE=<file>` naming a `site.toml` fragment that says how the machine runs them, it also
runs a Quantum ESPRESSO and a LAMMPS single point of diamond with the real programs through the local queue:

```toml
[modules]
qe = ["QuantumESPRESSO/7.4.1-foss-2023b"]          # or [qe] bin_dir = "<folder of pw.x>"
lammps = ["LAMMPS/2Aug2023_update2-foss-2023a-kokkos"]   # or [lammps] bin_dir
[qe]
pseudo_root = "<folder of the installed pseudopotential families>"
```

Set `PYTHONUSERBASE` when the Python a job's completion callback loads keeps its packages in a user base outside
the test's temporary home.
