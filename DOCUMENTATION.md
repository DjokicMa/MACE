# MACE Technical Documentation

## MACE - Mendoza Automated CRYSTAL Engine

**Developed by**: Marcus Djokic (Primary Developer)  
**Contributors**: Daniel Maldonado Lopez, Brandon Lewis, William Comaskey  
**Advisor**: Prof. Jose Luis Mendoza-Cortes  
**Institution**: Michigan State University, Mendoza Group  

## Repository Overview

MACE (Mendoza Automated CRYSTAL Engine) is a scientific computing toolkit for **CRYSTAL** quantum chemistry software workflows. CRYSTAL is used for periodic and molecular calculations of electronic structure, properties, and materials science applications. The codebase provides automation scripts, utilities, and analysis tools for the entire CRYSTAL computational workflow on HPC clusters. Since 1.2.0 MACE also runs Quantum ESPRESSO and LAMMPS ([docs/QE.md](docs/QE.md), [docs/LAMMPS.md](docs/LAMMPS.md)), and a workflow's steps can run in different codes ([docs/workflows.md](docs/workflows.md)).

**What this file is for.** It explains how MACE's CRYSTAL machinery works
inside: `mace run`, job arrays, the workflow manager, the queue manager and
its completion callbacks, recovery, the database and file storage, and the
repository's layout. It is not the user guide: the guides are in `docs/`
(the [README's Documentation list](README.md#documentation)), every command
and option is in [docs/cli.md](docs/cli.md), and installation is in
[INSTALLATION.md](INSTALLATION.md).

## Installation and Setup

### Initial Setup
1. Clone or download the MACE repository
2. Navigate to the repository root directory
3. Run the setup script:

```bash
# Interactive setup (recommended)
python setup_mace.py --add-to-path

# Specify shell directly
python setup_mace.py --shell zsh --add-to-path
python setup_mace.py --shell both --add-to-path  # Configure both bash and zsh

# Setup without PATH modifications
python setup_mace.py --shell zsh
```

### Environment Variables
The setup script configures:
- `MACE_HOME`: Points to the repository root
- `PATH`: Adds all script directories (with `--add-to-path`)

### Activation
After setup:
```bash
# Apply changes to current session
source ~/.zshrc  # or ~/.bashrc

# Or use the activation script for temporary use
source activate_mace.sh
```

### Repository layout
```
MACE/
├── README.md                  # Overview and quick start
├── INSTALLATION.md            # Installation and requirements
├── DOCUMENTATION.md           # This file
├── CHANGELOG.md               # Changes and upgrade notes
│
├── mace_cli                   # Main MACE command-line interface
├── setup_mace.py              # Automated installation script
├── activate_mace.sh           # Environment activation script
│
├── mace/                      # Core MACE automation framework
│   ├── README.md              # The package, folder by folder
│   ├── codes/                 # The code registry; crystal/, qe/, lammps/ (one package per code)
│   │   └── crystal/
│   │       ├── d12/           # D12 decks: NewCifToD12.py, CRYSTALOptToD12.py, README.md, basis_sets/, example_configs/
│   │       └── d3/            # D3 property decks: CRYSTALOptToD3.py, d3_kpoints.py, README.md, example_configs/
│   ├── workflow/              # Workflow planning and execution
│   ├── queue/                 # HPC queue management
│   ├── database/              # Material tracking database
│   ├── submission/            # Job scripts, site settings and submission
│   ├── recovery/              # Error detection and recovery
│   ├── magnetic/              # Magnetic orderings (collinear spin orderings)
│   ├── builder/               # `mace build`: the Builder
│   ├── plotting/              # `mace plotting` (band/DOS/structure/cube/FREQ/IR/Raman)
│   ├── gui/                   # `mace gui`: the MACE GUI in your browser
│   ├── mcp_server/            # `mace mcp`: tools over the Model Context Protocol
│   ├── preopt/                # `mace preopt`, `mace mlip`: starting geometries
│   ├── cluster/               # `mace cluster`: SLURM nodes, limits, quotas, job progress
│   ├── defects/               # `mace defects`: point-defect deck sets and analysis
│   ├── phonopy_bridge/        # phonons through phonopy (opt2d12 PHONOPY, `mace analyze phonopy`)
│   └── utils/                 # Analysis, themed terminal UI, utility tools
│                              # (mace/README.md lists the other folders)
│
├── docs/                      # Guides (gui.md, cli.md, builder.md, QE.md, LAMMPS.md, workflows.md, schedulers.md, versions.md, mcp.md, preopt.md, analysis.md, properties.md, calculators.md, defects/, citations.md, developer/) and the logo (logo/)
├── examples/                  # gui/ (the MACE GUI's example folder), suite/ (`mace examples`), workflows/
├── scripts/                   # mace gui connect for computers without MACE (bash, PowerShell)
├── tests/                     # The test suite (pytest)
│
├── Crystal_d12/, Crystal_d3/  # The old paths of mace/codes/crystal/d12/ and d3/; they keep working until after MACE 1.2.0
│
└── code/                      # Legacy scripts (preserved for compatibility)
    ├── Check_Scripts/         # Status checking utilities
    ├── Post_Processing_Scripts/ # Analysis utilities
    └── Band_Alignment/        # Band alignment calculations
```

## Common Commands

### Running Scripts
All scripts are Python-based and run directly:
```bash
python script_name.py
```

### MACE Commands (Primary Interface)
```bash
# Interactive workflow planning
mace workflow --interactive
python mace_cli workflow --interactive  # Or with full path

# Submit calculations (runs exactly what you submit; no workflow is inferred)
mace submit my_calculation.d12
mace submit property.d3
mace submit --track my_calculation.d12           # also record in materials.db

# Submit and plan what follows (opt-in; implies --track)
mace submit --progress full_electronic my_calculation.d12
mace submit --progress interactive my_calculation.d12

# Many decks at once as SLURM job arrays (see "Job arrays" below)
mace submit --array --max-running 10 my_calculations/

# Run decks on this dev node now, without SLURM (quick SP, BAND/DOSS/POTC, MATDUMP)
mace run dia_sp.d12 dia_band.d3

# Monitor calculations
mace monitor
mace manager --status

# Analyze results
mace analyze --extract-properties .

# Convert CIF files
mace convert --cif-dir ./cifs

# Plot outputs (band/DOS/structure/cube/FREQ/IR/Raman)
mace plotting

# The MACE GUI in your browser (docs/gui.md; on a cluster it prints the ssh tunnel line)
mace gui --dir . --open

# Quick workflow execution
mace workflow --quick-start --cif-dir ./cifs --workflow full_electronic

# Check calculation completion status
mace completion                           # Check current directory
mace completion --recursive               # Scan subdirectories (workflow structures)
mace completion --detailed                # Show detailed file listings
mace completion --remove-zombie-jobs      # Detect and cancel failed jobs still running in SLURM
mace completion --recursive --remove-zombie-jobs  # Full workflow zombie detection
mace completion --organize                # Sort files by status into folders
```

### Run on a dev node (`mace run`)

For calculations that take seconds or minutes - a MATDUMP, BAND/DOSS/POTC
properties, a small SP, a quick rerun - `mace run` runs the decks at once on
the node you are logged in to (a development or interactive node of your
cluster), without SLURM:

```bash
ssh <dev-node>                                   # not the login node (MSU HPCC: dev-amd20)
mace run dia_sp.d12                              # one SCF deck, 4 MPI ranks
mace run dia_sp.d12 dia_band.d3 dia_doss.d3      # SCF first, then BAND and DOSS from its .f9
mace run decks/ -n 8 --timeout 45m               # every .d12/.d3 in a directory
mace run -n 1 dia_band.d3                        # one rank is plenty for a BAND
mace run --dry-run decks/                        # the order and .f9 hand-offs; runs nothing
mace run --track dia_sp.d12                      # also record it in ./materials.db
```

Each deck runs through the job script `mace submit` would submit. It is
written to `.mace_local/<job>.sh` beside the deck (a `<job>.sh` of your own is
left alone) and run under `bash --login` with `SLURM_SUBMIT_DIR` and
`SLURM_NTASKS` set. Staging, scratch and copy-back are therefore the SLURM
job's: `INPUT`, `<job>.f20`/`.f9` as `fort.20`, `<job>.ext` as `fort.34`, the
scratch directory `$SCRATCH/crys23/<job>` (`crys23/prop/<job>` for properties;
a same-named deck from another folder uses
`$SCRATCH/crys23/.mace_by_dir/<checksum>/<job>`), and the results `<job>.out`, `<job>.f9`, `<job>.BAND.DAT`, `<job>.DOSS.DAT`,
`<job>.f25`, ... beside the deck. `mace completion`, `mace analyze`, `opt2d3`
and `opt2d12` read them as they read a SLURM job's. Two things differ: the job
log is `<job>-local.o` (a SLURM job writes `<job>-<jobid>.o`), and no
completion callback runs, so nothing is submitted afterwards.

- **Order.** The `.d12` decks run first, one after another, then each `.d3`
  after the SCF it was made from: the one named the way `opt2d3` names its
  decks (`x_sp.d12` or `x.d12` feeds `x_band.d3`, `x_doss2.d3`,
  `x_charge+potential.d3`). That SCF's new `.f9` is copied to `<d3>.f9`. A
  `.d3` whose SCF is not in the same run uses its own `<d3>.f9`. A deck whose
  SCF failed, or with two possible SCFs in the run, is skipped. A failed deck
  does not stop the others.
- **Limits.** `-n` is 1-16 MPI ranks (default 4); dev nodes are shared, so
  4-8 is polite. `--timeout` (default 30m) applies to each deck, and is at most
  1h55m: development nodes often stop a process after 2 hours of CPU time (MSU
  HPCC's do), and a run
  never reaches that limit. OPT and FREQ decks rarely fit and get a warning.
- **Stopping.** Ctrl-C, a lost connection or the timeout stops the running
  deck and all its CRYSTAL processes; nothing is copied back, its scratch
  directory is kept, and the decks after it are not run. A line `mace run:
  STOPPED ...` at the end of its `<job>.out` says why, and `mace completion`
  lists the deck as "Time limit exceeded" or "Stopped by mace run before it
  finished", not as the crash that mpirun's "BAD TERMINATION" banner suggests. Under `nohup` a lost
  connection does not stop it. If `mace run` itself is killed, `<job>-local.o`
  names the command that stops the job (`pkill -s <session>`).
- **Refused,** with nothing written: on the login gateway (it says which dev
  nodes to use), inside a SLURM job, where the `CRYSTAL/23-intel-2023a` module
  cannot be loaded, for a deck path the job script cannot use (spaces and
  other shell characters), and for a job name another `mace run` (on this
  node or any other) or a SLURM job of yours already has - they would share
  `$SCRATCH/crys23/<job>`. (`mace submit` does not check the other way.) A run
  on another node is seen through a claim file in `$SCRATCH/.mace_run/`, which
  the run refreshes every 15 s and removes when it ends; the claim of a run
  that was killed is taken over once it is 2 minutes old (at once on the node
  it ran on).
- **`--track`** records each run in `./materials.db` as `mace submit --track`
  does, with no SLURM job id. A failure is stored as `local_<error>`, so error
  recovery never resubmits it to SLURM; `--track` is refused inside a workflow
  directory.
- **Exit status:** 0 every deck completed, 1 a deck failed or was skipped, 2
  refused, 124 a deck timed out, 128+signal when stopped (130 for Ctrl-C).

Each deck reuses `$SCRATCH/crys23/<job>`, as SLURM jobs do. Only files this
run wrote are copied back (a properties deck's scratch directory is emptied
first; fort.9 only when this run wrote it).

### Job arrays (`mace submit --array`)

Submitting many decks at once can go to SLURM as job arrays instead of one
job per deck. It is opt-in; without `--array` nothing changes.

```bash
mace submit --array my_calculations/                    # one array per resource request
mace submit --array --max-running 10 my_calculations/   # at most 10 tasks of each array at once
mace submit --array --track my_calculations/            # also record the tasks in materials.db
mace submit --array --progress opt_sp my_calculations/  # first wave as arrays, later steps per material
mace workflow --quick-start --d12-dir ./decks --workflow opt_sp --array --max-running 10
mace workflow --execute workflow_plan_<id>.json --array
```

- **What shares an array.** Every deck still gets the job script `mace submit`
  writes for it. Decks whose scripts ask for exactly the same resources (the
  `#SBATCH` lines at the top of the script, job name and output file aside)
  share one array, one task per deck. Requests are compared as written:
  nothing is rounded, and `--mem=5G` and `--mem=5120M` are different requests.
  The wrapper asks for that same request: a line that names the job and asks
  for resources at once (`#SBATCH -J x -t 2-00:00:00 --mem=40G`) keeps its
  resources there (`#SBATCH --time=2-00:00:00 --mem=40G`).
  A deck whose request no other deck has, or whose script sets its own
  `--chdir` or `--dependency`, is submitted as a normal job, and the summary
  says which and why.
- **Ids.** A task is `<array id>_<task>`, e.g. `12345678_7`; squeue shows the
  pending tasks of an array as one line, `12345678_[3-49%10]`.
  `scancel 12345678_7` cancels that task; `scancel 12345678` cancels every task
  of the array. MACE itself only ever cancels or restarts single tasks.
- **Files.** Each array has a folder `.mace_arrays/arr_<date>_<time>_<k>/` next
  to the decks (for a workflow, `mace submit --progress` and `--progress-plan`
  included, in its step's folder `workflow_outputs/<id>/step_NNN_<TYPE>/`):
  `manifest.tsv` (task, directory, job, script, calculation), the wrapper script
  that runs the deck's own script for its task, `submitted.json`, and `logs/`
  with one SLURM log per task. The log is also linked into the deck's folder as
  `<job>-<array id>_<task>.o`, where MACE reads job ids and walltime kills. Each
  task runs its deck's script in that deck's folder, with its own scratch
  directory, exactly as a normal job does.
- **Throttle.** `--max-running N` is per array (`--array=0-M%N`): two resource
  requests give two arrays, up to `2N` tasks at once. Change it for a running
  array with `scontrol update JobId=<array id> ArrayTaskThrottle=N`. Recovery
  resubmissions (timeout, memory, FINALRUN loop) are normal jobs and are not
  limited.
- **Limits.** Every task counts against SLURM's MaxSubmitJobs and takes one
  slot of MACE's queue budget (`mace queue` in docs/cli.md). The tasks that
  fit are submitted as the array; the rest are held (with `--track`) or
  listed as not submitted. Arrays larger than the
  cluster's `max_array_tasks` are split. The arrays of one submission are
  submitted held and released once their rows are recorded; if SLURM refuses
  any of them, the ones already submitted are removed, so nothing is left half
  submitted.
- **Workflows.** `--array` (or the plan's `"job_arrays": {"first_step": true,
  "max_running": N}`) covers the first wave only. Each task's own completion
  callback then submits that material's next step as a normal job, as always.
  A plan whose step script is a finished SLURM script rather than a script
  generator has that script run as the task, as the default route submits it;
  it is never run on the submitting host.
  The callbacks of tasks that end together wait up to 15 minutes for the queue
  lock (inside the task's walltime) instead of 60 seconds; a task that cannot
  get it records its own result, and the next callback (or `mace manager
  --callback-mode completion`) submits its next step.
- **Status.** `mace monitor --status` lists task rows with `[array A, task T]`.
  A task is recorded as finished only from its own output or a SLURM record of
  that task. SLURM keeps no record at all of a task canceled while it was
  pending, so such a task is marked canceled only after about 10 minutes in
  which neither the queue, the accounting nor its own output shows it, seen by
  two status checks (any job callback, or `mace manager --callback-mode
  status_check`).
- `mace run` has no `--array` (it runs decks one after another on the node it
  is on), and it refuses a deck that is currently a queued or running array
  task.

### One D12 Template for Many Structures (`mace opt2d12`)
```bash
# Save the settings chosen for one structure as a template
mace opt2d12 --out-file optimized.out --save-options --options-file sp_template.json

# Apply the template to every .out in a directory, or to the files a glob names
mace opt2d12 --directory opts --config-file sp_template.json --output-dir sp
mace opt2d12 --out-file opts/*.out --config-file sp_template.json --output-dir sp --yes
```
- `--out-file` takes one or more paths; with `--out-file`, `--directory` is ignored. Without either, the current directory is used. Each `.out` is read with the `.d12` of the same name beside it, if there is one
- `--config-file` is a settings JSON: one saved with `--save-options`, or a file from `mace/codes/crystal/d12/example_configs/`. Each structure keeps its own geometry and symmetry. It is read once before any file, and an unreadable one stops the run
- With several files, the plan is printed and asked about once (`Apply to all N files?`), only when run at a terminal; `--yes` (`-y`) skips that question. No per-file questions are asked: a file that would need an answer fails with the reason and the others carry on
- `--output-dir` is created if missing (default: beside each `.out`). The run exits non-zero if any file failed or nothing was written

### Pre-optimization (`mace preopt`, `mace mlip`)

```bash
# A better starting geometry for CRYSTAL (springs, GFN-FF via xtb, an ML potential, or auto)
mace preopt hand_built.cif --method auto            # -> hand_built_preopt.cif + .json
mace mlip setup                                      # how to make the ML environment
mace mlip fetch acesuit-mace-mpa-0-medium            # the MACE-MPA-0 weights (asks first)
```

The result is a starting geometry only: CRYSTAL still optimizes it, and the
next CRYSTAL step must be an OPT. Nothing about the calculation (OPTGEOM,
functional, basis, tolerances, charge/spin keywords) is touched. See
[docs/preopt.md](docs/preopt.md) for the methods, refusals, licenses and
citations; the GUI's Clean Geometry runs the same pipeline.

### Phonons with phonopy (`mace opt2d12` choice 8, `mace analyze phonopy`)
Finite-displacement phonon dispersion, DOS and thermal properties for a 3D
crystal, with CRYSTAL computing the forces and phonopy (optional dependency,
`pip install 'phonopy<5'`) doing the rest. phonopy runs on the machine where you
type the commands (and in the completion callback of the set's last job, where
it is installed); the cluster only runs CRYSTAL.
```bash
# 1. Displaced supercells from a finished OPT (or SP) parent: opt2d12 choice 8, or
mace opt2d12 --out-file mat_opt.out --calc-type PHONOPY --non-interactive --dim 2 2 2   # reads mat_opt.d12 beside it
# 2. Run them - a plain submission, NOT --track or --progress, with the walltime step 1 printed
mace submit mat_opt_ph222_PBE0_optimized --walltime 2:00:00
# 3. Check the outputs, then forces -> band.yaml, mesh.yaml, total_dos.dat, thermal_properties.yaml
#    (the completion callback of the last job runs this; or by hand, e.g. for NAC)
mace analyze phonopy mat_opt_ph222_PBE0_optimized [--nac-from mat_freq.out] [--plot]
```
- **opt2d12 writes the set** as it writes any deck of the parent: the method,
  basis, tolerance, SCF and spin questions come first with the parent's values
  as their defaults (`--non-interactive` keeps the parent's settings), then
  phonopy's (supercell, displacement, plus/minus, CRY_SYM, SHRINK). The set is a
  folder named as a deck of the parent would be, with the supercell as its type
  (`mat_opt_ph222_PBE0_optimized/`), holding one deck per displaced supercell,
  `<folder>_disp-NNN.d12`, with its geometry in `<folder>_disp-NNN.ext`. The deck
  starts with `EXTERNAL` (manual p.21) and the job script copies the `.ext` to
  `fort.34` before CRYSTAL starts (format: manual pp.450-451). Job names carry the
  parent's name and the supercell, so two sets never share a scratch directory. It
  also writes `phonopy_disp.yaml` (the displacements) and `mace_phonopy.json`
  (parent paths and checksums, the edits, versions).
- **The parent's method is kept.** Every deck is written by opt2d12's own deck
  writer: `EXTERNAL`, the basis set (`BASISSET` replaces the END of the geometry
  block, manual p.28; an explicit basis follows its END), the parent's SCF block
  as opt2d12 writes it, then `GRADCAL` (manual p.111) just before the final `END`.
  The edits, each printed: TOLDEE at least 10 (the parent's tighter value, or a
  tighter answer, is kept); MAXCYCLE at least 200 (as for the other decks with a
  tighter TOLDEE); GUESSP dropped; `BIPOSIZE`/`EXCHSIZE 110000000` for a supercell
  of more than 5 atoms when the parent had neither (d12_writer's rule).
  SHRINK is divided by the supercell size in each direction, so the supercell is
  sampled as densely as the parent (diamond, parent `SHRINK 12 24`: `6 12` for 2x2x2,
  `4 8` for 3x3x3); where the size does not divide the parent's value it is rounded
  up, never coarser than the parent, and a note says so. A non-diagonal `--dim`
  keeps the parent's SHRINK with a warning; `--keep-shrink` keeps it always.
  Refused before anything is asked: a parent without its `.d12`, and the parents
  below.
- **Refused parents** (each with its reason): not 3D (use CRYSTAL's FREQCALC +
  SCELPHONO + DISPERSI, manual pp.73, 232); not terminated normally; SCF not converged;
  an optimization without `OPT END - CONVERGED`; a FREQCALC output as the geometry
  source; CHEMOD/CHARGED/DOPING, ATOMSPIN/SPINLOCK/BETALOCK or GHOSTS (atom labels and
  electron counts do not carry over to a supercell yet); a magnetic parent (Mulliken
  spin above 0.1 on an atom) with no spin lock; an SCF block with a second END before
  the last record (CRYSTAL stops at the first, so the displaced decks would stop before
  GRADCAL); and any SCF-block keyword not known to be safe in a P1 supercell, which is
  named. An SP parent is accepted with a warning
  that its geometry is assumed relaxed; a parent cell that is not primitive (P1,
  SUPERCEL) gives a folded-bands warning.
- `--dim` takes 3 integers or a 9-integer matrix (default: each supercell lattice
  vector at least 10 A); `--amplitude` (default 0.01 A) and `--pm auto|yes|no` are
  phonopy's. The set's folder goes in `--output-dir` (default: beside the parent); a
  non-empty one is refused unless `--force` (asked at a terminal), and so is one
  inside `workflow_outputs/`.
- `--cry-sym` (opt-in) writes the symmetry operators of each displaced cell into its
  `.ext`, as phonopy does when a `CRY_SYM` file exists (one is written to the set
  directory). The displaced cell keeps more symmetry than P1, so CRYSTAL needs fewer
  k-points: measured on CRYSTAL23 for diamond (Fd-3m, 2x2x2), the same frequencies as
  P1 to 0.04 cm-1 at about a third of the core hours. phonopy warns that some space
  groups do not work this way (e.g. R-3m); a rhombohedral parent gets a louder
  warning, and the analysis still checks that each output's printed geometry is its
  displaced cell. Compare with a P1 set before trusting a new structure type.
- **Walltime.** A displaced supercell costs far more than its parent, and a job that
  runs out of walltime leaves no forces. opt2d12 prints a walltime per job, at
  `mace submit`'s 32 tasks, for `mace submit DIR --walltime ...`: k-points times
  atoms cubed, calibrated on the heaviest case measured on CRYSTAL23 (diamond,
  B3LYP-D3 with SPIN and XLGRID, 2x2x2 in P1, SHRINK 6: 3160 s on 64 tasks) with a
  1.5x margin, never below 2 h and at most 7 days (with a warning). For that
  diamond it gives 3 h at 2x2x2 and 30 h at 3x3x3, where the measured 3x3x3 job
  had not finished its SCF after 2 h on 64 tasks. Lighter methods and `--cry-sym`
  run faster than the estimate (Si, PBE0, 4x4x4: 1.7 h measured); it is not
  shortened for them, since a job that runs out of time leaves no forces. It is
  also recorded as `walltime` in `mace_phonopy.json`.
- **Do not use `--track` or `--progress`** with these decks: the completion callback
  would record the displaced supercells as calculations of the parent's material.
- **`mace analyze phonopy`** first checks every output: present, terminated normally, SCF converged,
  one force row per supercell atom, and the geometry CRYSTAL printed equal (to 1e-4 A)
  to that deck's displaced cell - a converged run of the wrong geometry (a stale job
  script that never staged the `.ext`; resubmit with `--overwrite-sh`) would otherwise
  give silently wrong force constants. A run that ended normally with no forces
  usually means an END before GRADCAL in its deck, and is reported as such. Any
  problem is listed per file and nothing is written; `--check` stops after the
  checks. Forces are then read one output at a time, so an output phonopy cannot
  parse is named, and `FORCE_SETS` is checked to exist before anything else is
  written (phonopy's own `phonopy-init -f` exits 0 when it fails). Then it writes `FORCE_SETS`,
  `phonopy_params.yaml`, `band.yaml` (`--band auto` uses SeeK-path on the parent's
  primitive cell, converted to CRYSTAL's reciprocal basis; or give phonopy BAND points
  with `--band "0 0 0  1/2 0 1/2, ..."` and `--band-labels`; `--band none` skips it),
  `mesh.yaml` (`--mesh 100.0` or `"a b c"`), `total_dos.dat` and
  `thermal_properties.yaml` (`--tmin/--tmax/--tstep`), and `band_dos.pdf` with `--plot`.
  Frequencies are in THz (x 33.35641 = cm-1). Modes below -0.1 THz away from Gamma are
  reported; thermal properties skip imaginary modes.
- **Masses differ from CRYSTAL's.** phonopy uses its own table of standard atomic
  masses (natural-abundance averages); CRYSTAL's FREQCALC uses its own isotopic
  masses. The same force constants therefore give slightly different frequencies:
  about 1 cm-1 at 540 cm-1 for Si (measured, MACE phonopy against a CRYSTAL
  FREQCALC). Compare the two only after setting phonopy's masses to CRYSTAL's
  (phonopy's `MASS` tag or `--mass`).
- **phonopy's own commands** (phonopy 4.7.2 syntax) work on the same set, run in its
  directory, e.g. to plot with a `band.conf` of your own:
  ```bash
  phonopy-init --crystal -f mat_opt_ph222_PBE0_optimized_disp-*.out   # -> FORCE_SETS (mace analyze phonopy writes it too)
  phonopy --factor=521.47083 --config band.conf        # band.yaml in cm-1 (default THz)
  ```
  `phonopy-init -f` exits 0 even when it cannot read an output: check that
  `FORCE_SETS` exists. Since phonopy 4 the setup options (`-d`, `--dim`, `-c`, `-f`)
  belong to `phonopy-init`; `phonopy` itself takes no `--crystal` (the calculator is
  in `phonopy_disp.yaml`); a configuration file needs `--config` (a bare
  `phonopy` with a .conf as its argument computes nothing); and there is no `--nac`:
  a `BORN` file in the directory (as `mace analyze phonopy --nac-from` writes) switches the
  non-analytical correction on, `--nonac` off. The `.ext` files and `phonopy_disp.yaml`
  are phonopy's own (byte for byte what `phonopy-init --crystal -d` writes); the decks
  are opt2d12's, so the set has no phonopy `TEMPLATE`: rewrite a set with opt2d12, not
  with `phonopy-init -d`.
- **NAC** (`--nac-from`): a Gamma FREQCALC of the same material with `INTENS` and
  `INTCPHF`, same functional and basis as the displaced decks (its `.d12` must sit
  beside the output). The Born
  charges and dielectric tensor are read with phonopy-crystal-born and written to
  `BORN`; the run is refused unless its cell has the same cartesian orientation, atoms
  and positions as the phonopy cell and CRYSTAL's asymmetric unit is phonopy's.

Please cite phonopy (and SeeK-path for the default band path) when you
publish these results; see [docs/citations.md](docs/citations.md#phonons-phonopy).

In the GUI, **Calculation Setup › 8 Phonopy** on the parent output (also
**Calculation › Regular Calculations › 8**) runs opt2d12 and hands the set to
Submit with the suggested walltime; **Analysis › Phonons with Phonopy…** runs
`mace analyze phonopy` and plots the phonon bands, the DOS and the thermal
properties (THz or cm⁻¹).

### Elastic, piezoelectric, photoelastic constants and EOS (`mace opt2d12` choices 4-7, `mace analyze elastic`)
CRYSTAL23's mechanical-property modules (manual ch. 12-13), the quasi-harmonic
approximation (ch. 9) and the CPHF/KS dielectric response (ch. 10) as follow-up decks of
an optimized structure: `mace opt2d12` choices 4 ELASTIC, 5 EOS, 6 QHA and 7
CPHF. The deck keeps the parent's functional, basis, spin and SCF settings (the
same questions as any opt2d12 deck, the parent's values their defaults); the
module block is the last record of the geometry input, with only the
sub-keywords that differ from CRYSTAL's defaults. A parent that is not a
finished OPT or SP run is refused before anything is asked.
```bash
O="mace opt2d12 --out-file mat_opt.out --non-interactive"
$O --calc-type ELASTIC --elastic-settings '{"print": true}'                 # ELASTCON, CRYSTAL's defaults + PRINT
$O --calc-type ELASTIC --elastic-settings '{"nuchess": true, "hessnum2": true, "print": true}'
$O --calc-type ELASTIC --elastic-settings '{"mode": "ELAPIEZO", "print": true}'   # + piezoelectric tensors
$O --calc-type ELASTIC --elastic-settings '{"mode": "PHOTOELA", "dynamic": 589, "print": true}'
$O --calc-type EOS --elastic-settings '{"range": [0.92, 1.08, 8], "prange": [-5, 10, 16], "print": true}'
$O --calc-type QHA --elastic-settings '{"points": 7, "temperat": [100, 10, 1000]}'
$O --calc-type CPHF --elastic-settings '{"third": true}'
mace submit mat_opt_elastcon_PBE0_optimized.d12
mace analyze elastic mat_opt_elastcon_PBE0_optimized.out [--json]
```
| Module | What | Manual | Notes |
|---|---|---|---|
| `ELASTCON` | elastic constants C, compliance S, seismic velocities | p. 290 | 1D-3D; `PRESSURE`/`PRESSEOS` for C under pressure (3D) |
| `ELAPIEZO` | C plus direct (e) and converse (d) piezoelectric tensors | p. 298 | Pcrystal only; none for a centrosymmetric crystal |
| `PIEZOCON` | direct piezoelectric tensor e (Berry phase) | p. 296 | Pcrystal only; insulators |
| `PIEZOCP` | direct piezoelectric tensor e (CPHF/KS) | p. 298 | 3D only |
| `PHOTOELA` | elasto-optic (Pockels) and piezo-optic tensors | p. 301 | `DYNAMIC` for a finite wavelength |
| `EOS` | E(V) scan fitted to Murnaghan, Birch-Murnaghan, Poirier-Tarantola, Vinet | p. 284 | 3D only |
| `QHA` | quasi-harmonic V(T), K_T(T), thermal expansion, Cp-Cv (`--calc-type QHA`) | p. 253 | 1D, 2D and 3D (p. 14), not a molecule; `"scelphono": "2 2 2"` for dispersion (3D only); SCF TOLDEE 10 |
| `CPHF` | polarizability, dielectric tensor, hyperpolarizabilities β (`"third"`), γ (`"fourth"`) (`--calc-type CPHF`) | p. 270 | 0D-3D; `"cphf_dynamic"` (DYNAMIC) needs a pure LDA/GGA functional |

- **Settings**: every sub-keyword of the manual, asked by opt2d12's module
  questions, or as JSON in `--elastic-settings` (the keys in lower case: `numderiv`,
  `stepsize`, `deform`, `clampion`, `nuchess`, `hessnum2`, `modepart`, `hessstep`,
  `preoptgeom`, `pressure`, `presseos`, `seismdir`, `awesome`, `tolalpha`, `dynamic`,
  `range`, `vrange`, `prange`, `qstep`, `points`, `temperat`, `scelphono`, `neglefre`,
  `third`, `fourth`, `cphf_dynamic`, `damping`, `restart`, `print`; a config file's
  `"elastic_settings"`; see [docs/cli.md](docs/cli.md#mechanical-properties-and-phonopy-opt2d12-choices-4-8)). MACE refuses what the
  manual excludes (an EOS of a slab, DEFORM along a non-periodic direction,
  NUCHESS with CLAMPION, PIEZOCON/ELAPIEZO with an `MPPcrystal` site, ...).
- **SCF threshold**: the modules converge the SCF to TOLDEE 8 themselves; a
  parent's looser TOLDEE in block 3 would override that, so MACE writes 8 (a
  tighter parent value is kept).
- **Two-component (SOC) parents are refused**: the modules optimize strained
  cells, and CRYSTAL23 stops a 2c SCF that optimizes.
- **`mace analyze elastic`** reads the symmetrized C, S, the seismic velocities, the
  piezoelectric, Pockels and piezo-optic tensors, the EOS fits and the QHA V(T),
  K(T) and thermal-expansion tables, and derives the
  Voigt, Reuss and Hill bulk and shear moduli, Young's modulus, Poisson's ratio,
  the universal anisotropy index, Born stability (the eigenvalues of C), the sound
  velocities and the Debye temperature (in-plane moduli for a slab). The moduli
  equal the table CRYSTAL prints with PRINT; `mace analyze --extract-properties`
  files them in the database (category `mechanical`).
- **What is flagged and not stored.** The report (`WARNING:` lines), the
  `--json` `warnings` list and the GUI's results document flag results that are
  not physical, and the database leaves them out:
  - a mechanically unstable C (not positive definite): the Voigt/Reuss/Hill
    averages, the eigenvalues and `elastic_born_stable` are stored, but not
    Young's modulus, Poisson's ratio, A^U, the Debye temperature or any derived
    number (directional extremes, sound velocities, Pugh, hardness, κ_min,
    piezoelectric coupling): those of an unstable tensor are meaningless
    (E_min of -4e8 GPa and the like);
  - a Chen hardness its formula puts below zero (a soft solid outside the fit)
    is shown as 0 with the formula's value, and not stored;
  - a dielectric tensor less symmetric than the space group allows (cubic:
    isotropic; tetragonal, hexagonal, trigonal: uniaxial) or with a
    non-positive principal value: the class-dependent results (principal n,
    birefringence, 2V, optic sign) and the LO-TO splitting are not stored. An
    unstable CPHF (its DIIS test above 1e3; stable runs stay below 10) is
    flagged too;
  - a β or γ table CRYSTAL printed as overflow (`-8.9595+158`, no E) or with
    values above 1e6 (β) or 1e10 a.u. (γ) has diverged; it and an incomplete
    table give no SHG analysis and no "centrosymmetric" conclusion.
- **Directions** are Cartesian (x, y, z): a symmetry direction is written as a
  combination of the axes (`x+y`, `x−z`) or, in a cubic crystal, as the
  lattice direction `[1 1 0]` (the two agree only there); any other direction
  by its components, never rounded to integers.
- In the GUI: **Calculation Setup › 4 ELASTIC, 5 EOS, 6 QHA, 7 CPHF** on the
  parent output writes the deck (also **Calculation › Regular
  Calculations › 4-7**); **Analysis › Results…** shows the
  tensors, moduli and E(V).

Measured on HPCC (CRYSTAL23, diamond, B3LYP-D3): ELASTCON gives C11 1150.4,
C12 122.7, C44 618.3 GPa and K_H 465.2 GPa; the EOS of the same structure gives
B0 464.5 GPa (Birch-Murnaghan).

### Transport relaxation time (`mace tau`)
BOLTZTRA works in the constant relaxation-time approximation: sigma and the
electronic thermal conductivity scale with RELAXTIM (default 10 fs), the Seebeck
coefficient does not (manual p. 314). `mace tau` estimates tau from simulation
data with deformation-potential theory (longitudinal acoustic phonons; Bardeen &
Shockley 1950, 2D Takagi 1994 / Qiao 2014, 1D Beleznay 2003), and prints where
each input came from.
```bash
mace tau estimate --dim 3 --m-star 0.26 --e1 9.5 --c 165     # m* (m_e), E1 (eV), C (GPa; N/m in 2D, J/m in 1D)
mace tau estimate --mobility 1400 --m-star 0.26              # tau = mu m*/e from a mobility you have
mace tau strain mat_sp.d12 --axis x                          # strains -1, -0.5, 0, +0.5, +1 % (ELASTIC, manual p. 47)
mace submit .                                                # run the five decks
mace tau fit mat_sp_dp_x_*.out --carrier electron --c-from mat_elastcon.out --save tau.json   # m* from BAND/DOSS beside them
```
- **E1** is the slope of the band edge (CBM for electrons, VBM for holes) against
  strain; **C** the curvature of the total energy (clamped ions; with the D3, gCP and
  SRB terms, and E0 with SMEAR), or the relaxed-ion C_ii of an ELASTCON run (`--c-from`). **m*** is given (`--m-star`) or,
  by default, fitted from the BAND and DOSS outputs beside the series (or `--band`,
  `--dos`): tau takes the density-of-states mass m_d, the mobility the band mass m_c
  along the axis. m_c is a parabola fitted within 40 meV of the band edge along the
  path segment that runs along the axis; m_d the geometric mean of the band's masses
  along the path directions through the edge, or (when the path samples too few) a
  fit of the integrated DOS, divided by N_v^(2/3) for N_v equivalent valleys. Every
  band meeting at the edge is listed, and the output says where each mass came from.
  A DOS mass depends on CRYSTAL's Fourier-Legendre smoothing (NPOL) and the k mesh;
  band curvature is preferred. Diamond (B3LYP-D3): electrons m_l 1.62 (literature
  1.4-1.56), per-valley m_d 0.55 (0.50-0.57); holes along [100] 0.30/0.48 (0.29/0.54).
- The fit warns when the scatter of the energies (taken as 5e-6 Ha at least) can put C
  off by a tenth or more: CRYSTAL's integral noise (1e-6 to 1.5e-5 Ha in our runs) can exceed the strain energy of a soft
  direction, and the correction terms. Then write and run the set again from a
  parent deck with TOLINTEG 12 12 12 14 40 (3 to 6 times the time), or use `--c-from`.
- The fit flags a non-linear edge (a degenerate edge that splits under the
  strain, or an edge that moves to another k point): use another strain axis or
  give `--e1`. In a 3D crystal the printed eigenvalues move with the cell's
  average potential, so a 3D E1 is approximate (slabs and polymers are referenced
  to the vacuum).
- 3D results include tau(E) = tau_0 (E/kT)^-1/2 above the band edge. The estimate
  is the acoustic-phonon limit: optical, polar, impurity and boundary scattering
  lower tau further.
- Use it as `RELAXTIM <tau fs>` in a TRANSPORT deck, or rescale a finished run:
  `mace analyze --extract-properties DIR --kappa-lattice K --tau-fs <tau fs>` (or `--tau-fs tau.json`,
  the file `--save` wrote: the database's `transport_zt_total_tau_source` then names its method).
- In the GUI: **Analysis › Transport Relaxation Time…**.

### Job Management (Direct Script Access)
```bash
# Enhanced queue management with material tracking
mace manager --d12-dir /path/to/materials --max-jobs 200

# Submit all .d12 files in directory
./mace/submission/submitcrystal23.sh

# Submit properties calculations (.d3 files)
./mace/submission/submit_prop.sh
```

### Material Tracking System
```bash
# Fix failed tracked runs and resubmit them (asks first; --dry-run shows the
# changes and the sbatch commands, --prepare-only only writes the fixed files)
mace recover --dry-run
mace recover --max-recoveries 10

# View recovery statistics
mace recover --action stats

# Workflow automation and progression
mace engine --action process

# Check workflow status for specific material
mace engine --action status --material-id material_name

# Material monitoring dashboard
mace monitor --action dashboard --interval 30

# Database health and statistics
mace database --action stats

# Every property the database stores, and what the GUI computes that it does not
# (docs/properties.md: the inventory and the derived-property registry)
mace analyze --list-properties --calc-type FREQ
mace analyze --list-properties --gui

# File organization and management
python -m mace.utils.file_manager --action organize --material-id material_name   # from the MACE checkout
```

### Workflow Manager
```bash
# Interactive workflow planning (recommended for first use)
mace workflow --interactive

# Quick start with predefined templates
mace workflow --quick-start --cif-dir ./cifs --workflow full_electronic

# Execute a saved workflow plan
mace workflow --execute workflow_plan_20250618_145837.json

# Check workflow status
mace workflow --status

# Show available templates
mace workflow --show-templates
```

### Dependency Installation

#### Core Dependencies (Required)
```bash
# Scientific computing stack
pip install 'numpy>=1.21.0' 'matplotlib>=3.5.0' 'ase>=3.22.0' 'spglib>=1.16.0' 'seekpath>=2.1,<3'

# Material tracking system dependencies
pip install 'pyyaml>=6.0' 'pandas>=1.3.0'

# Plots: cube and FREQ rendering, static image export, cube grid interpolation
pip install "plotly>=5.0.0,<6.2" "scipy>=1.10.0" kaleido==0.2.1
```

#### One-Line Installation
```bash
pip install -r requirements.txt   # numpy matplotlib ase spglib seekpath rich pyyaml pandas plotly scipy kaleido
```

#### Package Purposes
- **numpy**: Numerical computing and array operations
- **matplotlib**: Plotting, visualization, and multi-page PDFs
- **ase**: Atomic Simulation Environment for structure storage and manipulation
- **spglib**: Space group operations and symmetry analysis
- **pyyaml**: YAML configuration file handling for workflow automation
- **pandas**: Data analysis and CSV processing
- **rich**: Themed terminal UI (status lines, tables, progress bars, live dashboards); installed by requirements.txt, and without it MACE still runs, in plain text
- **plotly / scipy / kaleido**: Cube and FREQ plot rendering — HTML output needs only plotly; kaleido adds static PNG/SVG/PDF export; scipy interpolates non-orthogonal cube grids
- **seekpath**: The HPKOT band k-path of a 3D cell (Hinuma et al., Comp. Mat. Sci. 128, 140 (2017)), computed from the structure; MACE writes it in CRYSTAL's reciprocal basis, with the lattice-dependent points of that cell and its discontinuities. The static tables (`d3_kpoints.seekpath_data`) hold SeeK-path's numbers in SeeK-path's standard cell, which for many lattices is not CRYSTAL's. Without seekpath a 3D SeeK-path BAND deck or SeeK-path phonon dispersion stops with the install command; `--static-kpath` (opt2d3, opt2d12) or `MACE_STATIC_KPATH=1` writes the static path instead. On MSU HPCC install it into the module Python the jobs use (see INSTALLATION.md, "HPC / SLURM clusters")

#### Optional Dependencies
```bash
# Cube isosurfaces (mace plotting --cube)
pip install scikit-image

# Finite-displacement phonons (mace opt2d12 --calc-type PHONOPY, mace analyze phonopy)
pip install 'phonopy<5'
```

#### Package Purposes (Optional)
- **scikit-image**: Isosurface extraction for cube plots (in requirements-optional.txt); without it an isosurface picture is refused and `--view slice` still works
- **phonopy**: `mace opt2d12 --calc-type PHONOPY` and `mace analyze phonopy` (finite-displacement phonons, NAC); 4.7.2 tested

#### Installation Verification
```bash
python -c "import numpy, matplotlib, ase, spglib, seekpath, rich, yaml, pandas, plotly, scipy; print('All dependencies installed successfully')"
```

## Architecture Overview

### Workflow Categories

The codebase is organized into distinct workflow stages:

1. **Input Preparation** (`mace/codes/crystal/d12/`)
   - Convert CIF files to CRYSTAL .d12 format
   - Add ghost atoms for surface calculations
   - Extract optimized geometries from completed calculations

2. **Job Management** (`mace/queue/`, `mace/submission/`)
   - SLURM-based queue management with fault tolerance
   - Automated job submission, monitoring, and recovery
   - Resource allocation and scratch space management
   - **Material tracking database** - SQLite + ASE integration
   - **Automated error recovery** - Configurable fixes for common errors
   - **Workflow automation** - OPT → SP → BAND/DOSS/TRANSPORT/CHARGE+POTENTIAL progression

3. **Status Monitoring** (`code/Check_Scripts/`)
   - Categorize job completion status based on CRYSTAL error patterns
   - Automatically sort completed/errored jobs into organized folders
   - Fix common input errors (e.g., SHRINK parameters)

4. **Input Generation** (`mace/codes/crystal/d3/`)
   - Generate DOS, band structure, transport, and charge density/potential input files
   - Template-based creation using crystal symmetry information
   - Basis set management for different calculation types
   - RCSR database integration for 2P and 3P periodic structures
   - Band plotting templates for different crystal systems
   - CRYSTALOptToD3.py: Unified D3 generation with basic/advanced/expert configuration modes

5. **Analysis & Visualization** (`mace plotting` / `Plotting/`, `code/Band_Alignment/`, `code/Post_Processing_Scripts/`)
   - Extract electronic properties (band gaps, work functions)
   - Generate publication-quality plots and multi-page PDFs
   - Material property analysis and comparison
   - Automated phonon band structure plotting from f25 files
   - Crystal symmetry analysis and labeling utilities

6. **Workflow Manager** (`mace/run_mace.py`, `mace workflow`)
   - Complete end-to-end workflow planning and execution system
   - Interactive configuration with three customization levels
   - Integration with all existing tools (NewCifToD12.py, CRYSTALOptToD12.py, etc.)
   - Automated workflow templates and custom sequence design
   - SLURM resource management with intelligent defaults
   - JSON-based configuration persistence and reproducibility

### Key Design Patterns

- **File-based workflows**: Scripts process batches of files in directories
- **CSV output**: Results stored in CSV format for further analysis
- **Error-tolerant parsing**: Handles variations in CRYSTAL output files
- **Modular design**: Each script focuses on specific workflow stage
- **HPC integration**: Sophisticated SLURM job management with resource optimization

### Common File Types

- **.d12**: CRYSTAL input files for SCF calculations
- **.d3**: CRYSTAL input files for properties calculations
- **.out**: Main CRYSTAL calculation output files
- **.f9**: Binary wavefunction files (fort.9)
- **.f25**: CRYSTAL phonon calculation output files
- **.cif**: Crystallographic Information Files
- **.band**: Band structure template files for different crystal systems
- **.param**: Parameter files for different calculation types (1c, 2c, opt, soc)
- **CSV files**: Analysis results, job status tracking, and RCSR structure data
- **SQLite database**: Material tracking, calculation history, and workflow state
- **YAML files**: Configuration for error recovery and workflow automation

### CRYSTAL-Specific Keywords

The scripts recognize specific CRYSTAL output patterns:
- `INDIRECT ENERGY BAND GAP:` / `DIRECT ENERGY BAND GAP:` - Band gap extraction
- `TOP OF VALENCE BANDS` / `BOTTOM OF CONDUCTION BANDS` - Band edge positions
- `FERMI ENERGY` - Electronic structure analysis
- `LATTICE PARAMETERS` - Structural information
- `ETOT(AU)` - Total energy extraction
- `POSSIBLY CONDUCTING STATE` - Electronic state classification

### Bundled Basis Sets

MACE's external basis sets live in `mace/codes/crystal/d12/basis_sets/`, one
library file per family, read by `mace/codes/crystal/d12/basis_library.py`:

| family | menu (external basis) | what it is |
|---|---|---|
| `full.basis.doublezeta` | 1: DZVP-REV2 | pob-DZVP-rev2 (H-Br), pob-DZVP 2018 (Rb-I), shared ERD / rev2 records for Tc, Cs-Bi and Ac-Es |
| `full.basis.triplezeta` | 2: TZVP-REV2 (default) | pob-TZVP-rev2 (H-Br, Cs, Ba, Hf-Bi), pob-TZVP 2018 (Rb-I), ERD 2017 (Tc, La-Lu small-core with 4f in the valence, Ac-Es) |
| `full.basis.triplezeta.rev2022` | 4: TZVP-REV2 (2022 update) - Rb-I, La-Lu | triplezeta with X_POB_TZVP_rev2 for Rb-I (not Tc) and X_pob_TZVP_rev2 for La-Lu; La has a 46-electron core here |
| `stuttgart` | - | legacy Stuttgart-type records used by the SOC tooling |
| `pob-tzvp-rev2-soc` | - | X_pob_TZVP_rev2_SOC (STUTSC) records for two-component SOC decks; data only, `basis_library.soc_basis_record(z)` |

- **Paths.** A path such as `mace_config.DEFAULT_TZ_PATH`
  (`.../basis_sets/full.basis.triplezeta/`) still names its family, also when
  typed at menu option 3 (custom path). Only these exact paths are served from
  the library; any other directory is read from disk as numbered files.
- **Configuration files.** `"external_basis_family": "tz"`, `"dz"` or
  `"tz-rev2022"` selects a family without writing a path.
- **Provenance.** Each record carries its source set, reference, DOI and how it
  was identified. `basis_sets/PROVENANCE.md` is the generated summary.
- **Rebuilding.** `basis_sets/build_library.py` rebuilds the files: `--check`
  compares them with the committed files, `--fetch CACHE` rebuilds the families
  fetched from crystal.unito.it, and `--verify CACHE` compares the site's
  records with the bundled ones.
- **Format.** In a `.lib` file each record is stored as `#%record <n>
  bytes=<N>`, then `#%  field value` lines, then exactly N bytes of the record
  as CRYSTAL reads it.
- **Record names.** A record's name is the old file name: Z for all-electron
  records and 200 + Z for ECP records, which MACE also writes in the geometry.

### HPC Environment Requirements

- **SLURM** workload manager with `squeue`, `sbatch`, `scancel`
  (PBS Pro, OpenPBS and Torque: [docs/schedulers.md](docs/schedulers.md))
- **CRYSTAL17/23** quantum chemistry software (Quantum ESPRESSO and LAMMPS:
  [INSTALLATION.md](INSTALLATION.md#quantum-espresso-and-lammps))
- **Intel MPI** runtime environment
- **Module system** for software environment management
- High-performance scratch storage with InfiniBand interconnect

### RCSR Database Integration

The codebase integrates with the Reticular Chemistry Structure Resource (RCSR):
- **2P Structures**: 2-periodic (layered) materials with space group and vertex coordination data
- **3P Structures**: 3-periodic (framework) materials
- **Structure Data**: Each topology includes lattice parameters, atomic positions, vertex symbols, and coordination information
- **CSV Format**: All RCSR data organized in structured CSV files for automated processing
- **Template Generation**: Automatic CRYSTAL input file generation from RCSR topologies

### Error Handling Strategies

Scripts implement multiple layers of fault tolerance:
- CRYSTAL-specific error pattern recognition
- Automatic job recovery and resubmission
- Graceful degradation for file system issues
- Atomic file operations for data integrity
- Multiple backup locations for critical status files

## Workflow Manager

The workflow manager (`mace/run_mace.py`, run as `mace workflow`) provides a unified interface for planning and executing complex CRYSTAL calculation workflows. It integrates all existing tools into a cohesive, user-friendly system.

### Core Components

#### **1. Interactive Workflow Planner (`mace/workflow/planner.py`)**
- **Purpose**: Plan complete calculation sequences with full configuration
- **Features**:
  - Input type detection (CIF files, existing D12s, or mixed)
  - Three-level CIF customization system
  - Workflow template selection and modification
  - SLURM resource planning with intelligent defaults
  - JSON configuration persistence

#### **2. Workflow Executor (`mace/workflow/executor.py`)**
- **Purpose**: Execute planned workflows with error handling and progress tracking
- **Features**:
  - Batch CIF conversion with timeout protection
  - Dependency-aware job submission
  - Progress monitoring and error recovery
  - File organization and cleanup

#### **3. Main Interface (`mace workflow`, `mace/run_mace.py`)**
- **Purpose**: User-friendly entry point for all workflow operations
- **Modes**:
  - `--interactive`: Full interactive planning
  - `--quick-start`: Rapid deployment with templates
  - `--execute`: Run saved workflow plans
  - `--status`: Monitor active workflows
  - `--show-templates`: Display available templates

### Workflow Templates

#### **Pre-defined Templates**
1. **`basic_opt`**: OPT only
   - Single geometry optimization
   - Walltime: 7 days
   
2. **`opt_sp`**: OPT → SP
   - Optimization followed by single point
   - Walltimes: 7 days (OPT), 3 days (SP)
   
3. **`full_electronic`**: OPT → SP → BAND → DOSS
   - Complete electronic structure characterization
   - Walltimes: 7d → 3d → 2h → 2h
   
4. **`double_opt`**: OPT → OPT2 → SP
   - Two-stage optimization for difficult systems
   - Enhanced convergence criteria for OPT2
   
5. **`complete`**: OPT → SP → BAND → DOSS → FREQ
   - Full characterization including vibrational analysis
   - Property extraction for every step

6. **`transport_analysis`**: OPT → SP → TRANSPORT
   - Transport properties calculation (conductivity, Seebeck coefficient)
   - Walltimes: 7d → 3d → 2h

7. **`charge_analysis`**: OPT → SP → CHARGE+POTENTIAL
   - Charge density and electrostatic potential analysis
   - Walltimes: 7d → 3d → 2h

8. **`combined_analysis`**: OPT → SP → BAND → DOSS → TRANSPORT
   - Electronic structure with transport properties
   - Walltimes: 7d → 3d → 2h → 2h → 2h

#### **Custom Workflows**
- Interactive workflow designer
- Dependency validation
- Custom calculation sequences
- Resource optimization per step

### CIF Customization Levels

#### **Level 1: Basic**
- DFT functional selection
- Basis set choice
- Uses sensible defaults for all other settings

#### **Level 2: Advanced**
- Method selection (DFT/HF)
- Functional categories (LDA, GGA, Hybrid, meta-GGA)
- Basis set types (internal/external)
- Dispersion correction options
- Spin polarization settings
- Optimization type selection

#### **Level 3: Expert**
- Full NewCifToD12.py integration
- Complete interactive configuration
- Custom tolerances and convergence criteria
- Advanced symmetry handling options

### SLURM Integration

#### **Intelligent Resource Defaults**
```bash
# Optimization calculations
Cores: 32, Memory: 5G, Walltime: 7-00:00:00, Account: my_account

# Single point calculations  
Cores: 32, Memory: 4G, Walltime: 3-00:00:00, Account: my_account

# Properties calculations (BAND/DOSS/TRANSPORT/CHARGE+POTENTIAL)
Cores: 8, Memory: 80G, Walltime: 2:00:00, Account: my_account

# Frequency calculations
Cores: 32, Memory: 7G, Walltime: 7-00:00:00, Account: my_account
```

#### **Dynamic Script Generation**
- **Individual SLURM scripts**: Each material gets its own script (e.g., `mat_1_dia.sh`)
- **Template-based generation**: Uses workflow-generated templates as base
- **Custom resource allocation**: Per-step resource configuration
- **Scratch directory management**: `$SCRATCH/{workflow_id}/step_{num}_{type}/{material}/`
- **Automatic job submission**: Direct `sbatch` execution with job ID tracking

#### **Enhanced Execution Features**
```bash
# Automatic material name extraction and cleanup
1_dia_opt_BULK_OPTGEOM_symm_CRYSTAL_OPT_symm_B3LYP-D3_POB-TZVP-REV2.d12
  ↓ Cleaned to: mat_1_dia

# Individual folder structure creation
workflow_outputs/workflow_20250618_160317_3fa9/step_001_OPT/mat_1_dia/
├── mat_1_dia.d12     # Material input file
├── mat_1_dia.sh      # Individual SLURM script
├── mat_1_dia.out     # CRYSTAL output (after job completion)
└── mat_1_dia.o12345  # SLURM output file

# Customized SLURM script generation
--job-name=mat_1_dia_opt
--output=mat_1_dia_opt.o%j
export scratch=$SCRATCH/workflow_20250618_160317_3fa9/step_001_OPT/mat_1_dia
```

### Configuration Management

#### **JSON Persistence**
All workflow configurations are saved as JSON files for:
- **Reproducibility**: Exact recreation of workflows
- **Sharing**: Transfer configurations between users/systems
- **Version Control**: Track changes in calculation setups
- **Batch Processing**: Automated execution of saved plans

#### **Configuration Structure**
```json
{
  "created": "2025-06-18T14:58:37",
  "input_type": "cif",
  "input_directory": "/path/to/cifs",
  "workflow_sequence": ["OPT", "SP", "BAND", "DOSS"],
  "step_configurations": {
    "OPT_1": { "source": "cif_conversion", ... },
    "SP_2": { "source": "CRYSTALOptToD12.py", ... }
  },
  "cif_conversion_config": { ... },
  "execution_settings": { ... }
}
```

`execution_settings.guessp_restart` (default `false`; only `true` turns it on):
SP, FREQ and OPTn steps built from a completed OPT or SP start their SCF from
that step's density matrix (GUESSP, with its `.f9` staged as `<job>.f20`), when
both decks have the same symmetry, atom list, basis set and spin treatment.
The engine reads the plan each time a step completes, so the setting can be
added to `workflow_configs/workflow_plan_<id>.json` of a running workflow.
Only the engine applies it: the executor's older step generator
(`WorkflowExecutor.generate_inputs_with_crystal_opt`, which normal workflows
no longer reach) writes its decks without GUESSP and says so.

### Integration with Existing Tools

#### **Tool Integration**
- **NewCifToD12.py**: CIF → D12 conversion with full configuration
- **CRYSTALOptToD12.py**: OPT → SP/FREQ generation
- **CRYSTALOptToD3.py**: Band structure / DOS / transport input generation (`--calc-type BAND|DOSS|TRANSPORT|CHARGE|POTENTIAL|CHARGE+POTENTIAL|ORBITALS`)
- **Enhanced Queue Manager**: Job submission and monitoring
- **Material Database**: Calculation tracking and provenance

#### **File Dependencies**
The workflow manager automatically handles file dependencies:
```
CIF → OPT.d12 → OPT.out/.gui → SP.d12 → SP.out/.f9 → BAND.d3/DOSS.d3
```

### Usage Examples

#### **Interactive Planning**
```bash
mace workflow --interactive
# 1. Select input type (CIF/D12/Mixed)
# 2. Choose CIF customization level (Basic/Advanced/Expert)  
# 3. Select workflow template or design custom
# 4. Configure SLURM resources
# 5. Save configuration and execute
```

#### **Quick Start**
```bash
# Process CIFs with full electronic workflow
mace workflow --quick-start --cif-dir ./cifs --workflow full_electronic

# Use existing D12s for optimization only
mace workflow --quick-start --d12-dir ./d12s --workflow basic_opt
```

#### **Batch Execution**
```bash
# Execute saved workflow plan
mace workflow --execute workflow_plan_20250618_145837.json

# Monitor progress
mace workflow --status
```

### Error Handling and Recovery

#### **Error Management**
- **CIF Conversion**: Timeout protection, file existence checks
- **Job Submission**: SLURM integration with retry logic
- **File Operations**: Atomic operations with rollback capability
- **Configuration**: Validation and fallback to defaults

#### **Progress Tracking**
- Real-time workflow status monitoring
- Integration with material database for provenance
- Detailed logging and error reporting
- Recovery from partial failures

### Directory Structure

The workflow manager creates organized directory structures with individual calculation folders:

```
working_directory/
├── workflow_configs/          # JSON configuration files
│   ├── cif_conversion_config.json
│   └── workflow_plan_*.json
├── workflow_scripts/          # Generated SLURM script templates
│   ├── submitcrystal23_opt_1.sh
│   └── submit_prop_band_3.sh
├── workflow_inputs/           # Initial input files
│   └── step_001_OPT/
├── workflow_outputs/          # Individual calculation folders
│   └── workflow_20250618_160317_3fa9/
│       └── step_001_OPT/
│           ├── mat_1_dia/      # Individual material folder
│           │   ├── mat_1_dia.d12
│           │   ├── mat_1_dia.sh  # Individual SLURM script
│           │   └── mat_1_dia.out
│           ├── mat_2_dia2/     # Individual material folder
│           │   ├── mat_2_dia2.d12
│           │   ├── mat_2_dia2.sh
│           │   └── mat_2_dia2.out
│           └── ...
└── temp/                      # Temporary files
```

#### Individual Calculation Management
Each material gets its own isolated calculation environment:
- **Unique folders**: `mat_1_dia/`, `mat_2_dia2/`, etc.
- **Individual SLURM scripts**: Generated from templates with material-specific settings
- **Isolated scratch space**: `$SCRATCH/workflow_ID/step_001_OPT/material_name/`
- **Independent job submission**: Each material submitted as separate SLURM job

### Best Practices

#### **Workflow Planning**
1. **Start with Templates**: Use predefined templates as starting points
2. **Resource Planning**: Consider walltime requirements for your systems
3. **Test with Small Sets**: Validate workflows with 1-2 structures first
4. **Save Configurations**: Persist successful setups for reuse

#### **Execution Management**
1. **Monitor Progress**: Use `--status` to track workflow execution
2. **Error Recovery**: Check logs and use error recovery tools
3. **Resource Optimization**: Adjust SLURM settings based on system performance
4. **Database Integration**: Use material tracking for large studies

### Advanced Features

#### **Custom Workflow Design**
- Interactive workflow builder
- Dependency validation
- Resource optimization suggestions
- Custom calculation parameters

#### **Batch Processing**
- Multiple workflow execution
- Resource sharing and optimization
- Progress aggregation
- Parallel execution management

The workflow manager ties the CRYSTAL automation tools together behind one interface for complex calculation workflows while keeping the flexibility of the underlying components.

### Material Tracking System

The enhanced system provides material lifecycle tracking:

#### **Core Components**
- **`mace/database/`**: SQLite database with ASE integration for structure storage
- **`mace/queue/manager.py`**: Enhanced queue manager with material tracking and callback system
- **`mace/recovery/`**: Automated error detection and recovery with YAML configuration
- **`mace/workflow/engine.py`**: Orchestrates OPT → SP → BAND/DOSS/TRANSPORT/CHARGE+POTENTIAL workflow progression
- **`mace/utils/file_manager.py`**: Organized file management by material ID and calculation type
- **`mace/material_monitor.py`**: Real-time monitoring dashboard and health checks
- **`mace/utils/property_extractor.py`**: Complete property extraction from CRYSTAL output files
- **`mace/utils/formula_extractor.py`**: Chemical formula and space group extraction from input/output files

#### **Key Features**
- **Material ID Consistency**: Handles complex file naming from NewCifToD12.py and CRYSTALOptToD12.py
- **Isolated Script Execution**: Creates clean directories for CRYSTALOptToD3.py (BAND/DOSS/TRANSPORT) requirements
- **Automated Workflow Progression**: OPT completion triggers SP generation, SP completion triggers BAND/DOSS/TRANSPORT/CHARGE+POTENTIAL
- **Error Recovery**: Configurable fixes for SHRINK errors, memory issues, convergence problems
- **Enhanced Callback System**: Multi-location queue manager detection checking both local and parent directories
- **Directory Organization**: `base_dir/calc_type/` structure for efficient file management
- **Database Integration**: Complete calculation history and provenance tracking

#### **Database Schema**
```sql
materials:        # Core material information and metadata
calculations:     # Individual calculation tracking with SLURM integration  
properties:       # Extracted material properties from completed calculations
files:           # File association and integrity tracking
workflow_templates: # Reusable calculation sequences
workflow_instances: # Active workflow state tracking
```

#### **Configuration Files**
- **`mace/config/recovery_config.yaml`**: Error recovery strategies and retry policies
- **`materials.db`**: SQLite database for material tracking
- **`structures.db`**: ASE database for atomic structure storage

#### **Enhanced Callback System**
All SLURM job scripts now include an enhanced callback mechanism that automatically detects and calls the appropriate queue manager upon job completion:

**Multi-Location Detection:**
- Checks for queue manager in multiple locations
- Falls back through parent directories
- Also checks for legacy `crystal_queue_manager.py`
- Ensures workflows continue regardless of execution context

**Callback Logic** (abridged from the generated script; see `mace/submission/submitcrystal23.sh`):
```bash
# Callback appended to all SLURM scripts: resolve the queue manager, then
# run it in completion mode. Search order:
#   1. $MACE_HOME/mace/queue/manager.py   (or $MACE_HOME/enhanced_queue_manager.py)
#   2. mace/queue/manager.py relative to the job dir (walking up parents)
#   3. legacy enhanced_queue_manager.py / crystal_queue_manager.py fallbacks
if [ ! -z "$QUEUE_MANAGER" ]; then
    python "$QUEUE_MANAGER" --max-jobs 950 --reserve 50 --max-submit 10 --callback-mode completion \
        --max-recovery-attempts 3 --db-path "$MACE_DB_PATH"
fi
```

The 950 and 50 are the old completion-step line; since 1.1.6 the queue
budget (`[queue]` in site.toml, see `mace queue` in docs/cli.md) caps it, so
a completion step keeps at most the smaller of 900 and your budget queued.

**Benefits:**
- Works with various directory structures and workflow execution contexts
- No manual intervention required for job progression
- Supports both current and legacy queue manager locations

### Complete File Storage and Provenance System

The file storage system provides calculation provenance tracking, addressing the need to store D12/D3 input files with all settings and maintain complete calculation history.

#### **File Storage**

**Purpose**: Store and manage all calculation files with complete settings extraction and integrity verification.

**Key Features:**
- **Complete File Preservation**: Stores all calculation files (D12/D3 inputs, outputs, binary files, scripts)
- **Settings Extraction**: Automatically extracts and parses all CRYSTAL calculation parameters from D12/D3 files
- **Integrity Verification**: SHA256 checksums ensure file integrity over time
- **Organized Storage**: Files organized by calculation ID with metadata preservation
- **Database Integration**: File records and extracted settings stored in materials database

#### **Supported File Types**
```
Input Files:     .d12, .d3, .input files with complete settings extraction
Output Files:    .out, .output, .log files with property extraction coordination
Binary Files:    .f9, .f25, fort.9, fort.25, .wf, .prop (wavefunction, phonon data)
Property Files:  .BAND, .DOSS, .OPTC, .ELPH calculation results
Script Files:    .sh, .slurm, .job SLURM submission scripts
Plot Files:      .png, .pdf, .eps, .svg generated visualizations
Data Files:      .csv, .json, .yaml, .xml analysis results
Config Files:    .conf, .cfg, .ini, .param configuration files
```

#### **Settings Extraction Capabilities**
The system automatically extracts settings from D12/D3 input files:

**CRYSTAL Keywords**: OPTGEOM, DFT, EXCHANGE, CORRELAT, NONLOCAL, SHRINK, TOLINTEG, etc.
**Calculation Parameters**: SHRINK factors, TOLINTEG values, TOLDEE, MAXCYCLE, FMIXING
**Basis Set Information**: Internal vs external basis sets, basis set file references
**Geometry Settings**: Optimization parameters, convergence criteria
**Exchange-Correlation**: Functional types, dispersion corrections
**SCF Parameters**: Convergence thresholds, mixing algorithms

#### **Usage**
File storage runs automatically when the queue manager registers a completed
job — no manual step is needed. Stored files, extracted settings, and
properties are queried through the database command:

```bash
# Database health and statistics
mace database --action stats

# Query calculations for a material
mace database --action query --material-id diamond

# Show extracted properties
mace database --action properties --material-id diamond

# Export results (CSV / Excel)
mace database --action export --format excel --output results.xlsx   # needs openpyxl
```

#### **Automatic Integration**
The file storage system is automatically integrated into the enhanced queue manager:

**On Job Completion:**
1. **File Storage**: All calculation files automatically stored with settings extraction
2. **Property Extraction**: Properties extracted from output files and stored in database
3. **Material Updates**: Formula and space group information updated
4. **Workflow Progression**: Next calculation steps planned and submitted

**Storage Organization:**
```
calculation_storage/
├── calculations/
│   ├── calc_diamond_opt_001/
│   │   ├── diamond.d12          # Input file
│   │   ├── diamond.out          # Output file
│   │   ├── diamond.sh           # SLURM script
│   │   ├── fort.9               # Wavefunction
│   │   ├── fort.25              # Phonon data
│   │   └── calc_diamond_opt_001_metadata.json
│   └── calc_diamond_sp_002/
│       ├── diamond_sp.d12
│       ├── diamond_sp.out
│       └── ...
└── materials/
    └── diamond/
        ├── material_metadata.json
        └── ...
```

#### **Database Schema Extensions**
The file storage system extends the existing database schema:

**Files Table**: Complete file tracking with checksums and metadata
**Settings Storage**: Extracted D12/D3 settings stored in calculations.settings_json
**File Categories**: Automatic categorization by importance and type
**Integrity Tracking**: Checksum verification and corruption detection

#### **Benefits**
- **Complete Provenance**: Every calculation can be exactly reproduced
- **Settings Analysis**: Parameter analysis across materials and calculation types
- **Error Debugging**: Access to all files for failed calculation analysis
- **Data Mining**: Systematic analysis of successful parameter combinations
- **Backup and Recovery**: Complete calculation reconstruction capability
- **Research Reproducibility**: Full documentation of all calculation parameters

### Workflow isolation

MACE now supports **workflow isolation** to prevent conflicts when running multiple workflows in the same directory. This feature addresses database contamination, material ID collisions, and queue manager conflicts that occurred when multiple workflows shared resources.

#### Isolation Modes

1. **Isolated** (Recommended) - Complete separation with workflow-specific databases
2. **Shared** - Traditional behavior with shared database (backward compatible)
3. **Hybrid** - Shared schema with isolated data

#### How It Works

The workflow isolation system provides:
- **Separate databases** per workflow to prevent material ID collisions
- **Independent job queues** with per-workflow limits and management
- **Isolated file storage** for calculation tracking and results
- **Automatic cleanup** and archival of completed workflows

#### Directory Structure with Isolation

```
working_directory/
├── .mace_context_workflow_123/       # Hidden context directory
│   ├── materials.db                  # Isolated database
│   ├── structures.db                 # Isolated ASE database
│   ├── calculation_storage/          # Isolated file storage
│   ├── .queue_locks/                # Isolated locks
│   └── context_config.json          # Context metadata
├── workflow_configs/                # Shared configurations
└── workflow_outputs/                # Calculation outputs
```

#### Using Workflow Isolation

##### Interactive Mode
In `mace workflow --interactive`, answer y to "Advanced workflow options (isolation, clean-up, queue)?" in Step 5 to choose an isolation mode; otherwise the workflow is isolated.

##### Running Multiple Workflows Safely
```bash
# Terminal 1: Workflow for project A
cd /shared/calculations
mace workflow --interactive
# Select: Isolated mode

# Terminal 2: Workflow for project B (same directory!)
cd /shared/calculations  
mace workflow --interactive
# Select: Isolated mode

# Both workflows run independently without conflicts
```

##### Programmatic Usage
```python
from mace.workflow.context import workflow_context
from mace.database.materials_contextual import ContextualMaterialDatabase

# Execute workflow with isolation
with workflow_context("my_workflow", isolation_mode="isolated") as ctx:
    db = ContextualMaterialDatabase()
    # All database operations are isolated
```

#### Benefits

- **No conflicts**: Multiple workflows can run in the same directory without interference
- **Clean organization**: Each workflow has its own hidden context directory
- **Easy cleanup**: Archive or delete entire workflow contexts when done
- **Backward compatible**: Existing scripts work unchanged in shared mode

For technical details, see the implementation in `mace/workflow/context.py` and
[the isolation migration guide](mace/workflow/ISOLATION_MIGRATION_GUIDE.md).

## Development Notes

- Scripts use **Python 3.x** with scientific computing stack (numpy, matplotlib, ase)
- Plotting pins a headless matplotlib backend (`Agg`) so it runs on compute nodes
- All file paths should be absolute, not relative
- Scripts designed for batch processing of hundreds of calculations
- Job queue manager implements intelligent throttling and resource management
- External basis sets are one library file per family in `mace/codes/crystal/d12/basis_sets/` (see Bundled Basis Sets); records are keyed by atomic number (200 + Z for ECP records)
- RCSR database provides extensive 2P and 3P periodic structure templates with symmetry data
- Phonon calculations supported with automatic band structure plotting from f25 files
- Crystal symmetry analysis integrated for automated structure classification